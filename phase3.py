"""
phase3.py  -  Phase 3 of the variable-size CALM plan: what predicts CALM's errors?

CALM-M reads the true text so far (teacher forcing) and, for every chunk
position, its generator head samples a vector for the next 4 tokens. Decoding
that vector with the autoencoder gives a guess for the chunk. Sampling it S
times per chunk estimates how often CALM gets the whole chunk right
(p_correct) and the share of its tokens it gets right (token_acc). Exact
chunks are almost never right at temperature 1, so the error measure is
1 - token_acc.

Then: which signal predicts those errors?
  surprisal     how hard Llama 3.2 1B finds the chunk (sees context)
  unigram_bits  how rare the chunk's tokens are (word frequency, no context)
  vae_std       the autoencoder's uncertainty for the chunk
  logit_gap     how close the autoencoder decoder is to another token

Rules for the decision are in PREREGISTRATION_PHASE3.md (commit it first).

Run on a GPU (Kaggle T4 is fine):
    python phase3.py --skip-docs 2    # full run, about 5,000 chunks (skips smoke-test documents)
    python phase3.py --limit-docs 3   # quick test
    python phase3.py --analyze-only
Outputs: phase3_results.csv, phase3_report.txt
"""

import argparse
import csv
import os
import re
import sys
import time

import numpy as np
import torch

RESULTS = "phase3_results.csv"
REPORT = "phase3_report.txt"
FREQ_FILE = "unigram_counts.npy"
WIKI_VAL_URL = "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-103-raw-v1/validation-00000-of-00001.parquet"
WIKI_TRAIN_URL = "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-103-raw-v1/train-00000-of-00002.parquet"
CNN_URL = "https://huggingface.co/datasets/abisee/cnn_dailymail/resolve/main/3.0.0/test-00000-of-00001.parquet"
FIELDS = ["doc", "source", "chunk_index", "chunk_text", "p_correct", "token_acc",
          "surprisal_bits", "unigram_bits", "vae_std", "logit_gap"]


# ------------------------------------------------------------------ data (same as Phase 1b)

def read_column(url, cache, column):
    import pyarrow.parquet as pq
    if not os.path.exists(cache):
        import urllib.request
        print(f"Downloading {url}", flush=True)
        urllib.request.urlretrieve(url, cache)
    return pq.read_table(cache, columns=[column]).column(column).to_pylist()


def detok_wikitext(s):
    s = s.replace(" @-@ ", "-").replace(" @,@ ", ",").replace(" @.@ ", ".")
    s = re.sub(r" ([.,;:!?%)\]}])", r"\1", s)
    s = re.sub(r"([(\[{$]) ", r"\1", s)
    s = re.sub(r" '(s|re|ve|ll|d|m)\b", r"'\1", s)
    s = s.replace(" n't", "n't")
    s = re.sub(r'" (.*?) "', r'"\1"', s)
    return re.sub(r"\s+", " ", s).strip()


def clean_cnn(a):
    i = a.find("(CNN)")
    if i < 0 or i > 120:
        return None
    a = re.sub(r"^\s*--\s*", "", a[i + 5:])
    a = re.sub(r"\s+", " ", a).strip()
    return a if len(a) > 300 else None


def load_docs():
    wiki = [detok_wikitext(r) for r in read_column(WIKI_VAL_URL, "wikitext103_val.parquet", "text")
            if r.strip() and not r.strip().startswith("=")]
    wiki = [w for w in wiki if len(w) > 300]
    cnn = [c for c in (clean_cnn(a) for a in read_column(CNN_URL, "cnndm_test.parquet", "article")) if c]
    return [("wiki_val", wiki), ("cnn", cnn)]


def unigram_counts(tok):
    if os.path.exists(FREQ_FILE):
        return np.load(FREQ_FILE)
    rows = read_column(WIKI_TRAIN_URL, "wikitext103_train0.parquet", "text")
    texts = [detok_wikitext(r) for r in rows[::4] if r.strip() and not r.strip().startswith("=")]
    counts = np.zeros(len(tok), dtype=np.int64)
    for i in range(0, len(texts), 2000):
        for ids in tok(texts[i:i + 2000], add_special_tokens=False).input_ids:
            counts += np.bincount(ids, minlength=len(counts))
    np.save(FREQ_FILE, counts)
    print(f"Token frequencies from {counts.sum():,} WikiText-103 training tokens", flush=True)
    return counts


# ------------------------------------------------------------------ models

def load_calm(calm_repo, device):
    sys.path.insert(0, os.path.abspath(calm_repo))
    from models.configuration_calm import CALMConfig
    from models.modeling_energy import EnergyTransformer
    cfg = CALMConfig.from_pretrained("cccczshao/CALM-M")
    cfg.ae_path = "cccczshao/CALM-Autoencoder"  # the config points at the authors' own disk
    model = EnergyTransformer.from_pretrained("cccczshao/CALM-M", config=cfg, torch_dtype=torch.float32)
    model.ae_model.decoder.lm_head_weight = model.ae_model.encoder.embed_tokens.weight
    return model.to(device).eval()


@torch.no_grad()
def calm_p_correct(model, ids, samples, device):
    """ids: [1, n*4] true tokens. Returns p_correct and token accuracy for chunks 1..n-1."""
    K = model.patch_size
    n = ids.shape[1] // K
    emb = model.transformer.embed_tokens(ids.to(device)).reshape(1, n, -1)
    hidden = model.transformer(inputs_embeds=model.embed_proj(emb))[0][0, :-1]  # predicts chunks 1..n-1
    target = ids.view(n, K)[1:].to(device)
    hits = torch.zeros(n - 1, device=device)
    tok_hits = torch.zeros(n - 1, device=device)
    for _ in range(samples // 16):
        h = hidden.unsqueeze(0).repeat(16, 1, 1)                     # [16, n-1, H]
        lat = model.generative_head.sample(h).reshape(-1, 1, model.config.latent_size)
        # decode in slices: each decoded chunk makes a 4 x 128k logit table
        pred = torch.cat([model.ae_model.decoder(latent_states=lat[i:i + 256]).argmax(-1)
                          for i in range(0, lat.shape[0], 256)])
        pred = pred.view(16, n - 1, K)
        eq = pred == target.unsqueeze(0)
        hits += eq.all(-1).float().sum(0)
        tok_hits += eq.float().mean(-1).sum(0)
    s = (samples // 16) * 16
    return (hits / s).cpu().numpy(), (tok_hits / s).cpu().numpy()


@torch.no_grad()
def ae_measures(ae, chunks):
    lat = ae.encoder(input_ids=chunks)
    mean, log_std = torch.chunk(lat.squeeze(1), 2, dim=-1)
    logits = ae.decoder(latent_states=mean.unsqueeze(1)).float()
    top2 = logits.topk(2, dim=-1).values
    return log_std.exp().mean(-1).cpu().numpy(), (top2[..., 0] - top2[..., 1]).min(-1).values.cpu().numpy()


@torch.no_grad()
def surprisal(lm, ids, device):
    """ids starts with BOS. Bits for every token after the first; BOS position gets 0."""
    x = ids.to(device)
    logp = torch.log_softmax(lm(x).logits.float(), -1)[0, :-1]
    s = -logp.gather(-1, x[0, 1:, None]).squeeze(1) / np.log(2)
    return torch.cat([torch.zeros(1, device=device), s]).cpu().numpy()


# ------------------------------------------------------------------ measuring

def measure(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else ""), flush=True)
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained("cccczshao/CALM-M")
    calm = load_calm(args.calm_repo, device)
    print("CALM-M loaded", flush=True)
    lm = None
    if not args.no_lm:
        dtype = torch.float16 if device == "cuda" else torch.bfloat16
        lm = AutoModelForCausalLM.from_pretrained("unsloth/Llama-3.2-1B", torch_dtype=dtype).to(device).eval()
        print("Llama 3.2 1B loaded", flush=True)
    counts = unigram_counts(tok)
    logp_uni = np.log2((counts + 1) / (counts.sum() + len(counts)))

    t0, total = time.time(), 0
    with open(RESULTS, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for source, docs in load_docs():
            got = 0
            for d, text in enumerate(docs):
                if d < args.skip_docs:
                    continue  # documents already seen in the smoke test
                if got >= args.target or (args.limit_docs and d >= args.limit_docs):
                    break
                ids = tok(text, return_tensors="pt").input_ids[:, :args.max_tokens]  # starts with BOS, as in training
                n = ids.shape[1] // 4
                if n < 2:
                    continue
                ids = ids[:, :n * 4]
                p, tacc = calm_p_correct(calm, ids, args.samples, device)
                chunks = ids.view(n, 4)
                vstd, gap = ae_measures(calm.ae_model, chunks.to(device))
                surp = surprisal(lm, ids, device).reshape(n, 4).mean(-1) if lm is not None else np.full(n, np.nan)
                uni = -logp_uni[chunks.numpy()].mean(-1)
                for i in range(1, n):  # chunk 0 has no prediction
                    w.writerow({
                        "doc": f"{source}-{d}", "source": source, "chunk_index": i,
                        "chunk_text": tok.decode(chunks[i].tolist()),
                        "p_correct": round(float(p[i - 1]), 4), "token_acc": round(float(tacc[i - 1]), 4),
                        "surprisal_bits": round(float(surp[i]), 4), "unigram_bits": round(float(uni[i]), 4),
                        "vae_std": round(float(vstd[i]), 6), "logit_gap": round(float(gap[i]), 4),
                    })
                got += n - 1
                total += n - 1
                f.flush()
            print(f"  {source}: {got} chunks ({(time.time() - t0) / 60:.1f} min so far)", flush=True)


# ------------------------------------------------------------------ analysis

def ranks(a):
    from scipy.stats import rankdata
    return rankdata(a)


def spearman(x, y):
    return float(np.corrcoef(ranks(x), ranks(y))[0, 1])


def partial_spearman(x, y, covs):
    Z = np.column_stack([np.ones(len(x))] + [ranks(c) for c in covs])
    rx, ry = ranks(x), ranks(y)
    ex = rx - Z @ np.linalg.lstsq(Z, rx, rcond=None)[0]
    ey = ry - Z @ np.linalg.lstsq(Z, ry, rcond=None)[0]
    return float(np.corrcoef(ex, ey)[0, 1])


def auroc(score, label):
    """Probability that a random failing chunk scores higher than a random correct one."""
    r = ranks(score)
    pos = label.astype(bool)
    n1, n0 = pos.sum(), (~pos).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def doc_bootstrap(docs, stat, n=1000, seed=0):
    uniq = np.unique(docs)
    idx = {d: np.flatnonzero(docs == d) for d in uniq}
    rng = np.random.default_rng(seed)
    vals = [stat(np.concatenate([idx[d] for d in rng.choice(uniq, len(uniq))])) for _ in range(n)]
    return np.nanpercentile(vals, [2.5, 97.5])


def cv_logistic_auroc(X, y, docs, folds=5):
    """AUROC of a logistic regression on several signals, cross-validated by document."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    uniq = np.unique(docs)
    folds = min(folds, len(uniq))
    rng = np.random.default_rng(0)
    fold_of = dict(zip(uniq, rng.permutation(len(uniq)) % folds))
    f = np.array([fold_of[d] for d in docs])
    out = np.zeros(len(y))
    for k in range(folds):
        tr, te = f != k, f == k
        if te.sum() == 0 or len(np.unique(y[tr])) < 2:
            continue
        sc = StandardScaler().fit(X[tr])
        m = LogisticRegression(max_iter=1000).fit(sc.transform(X[tr]), y[tr])
        out[te] = m.predict_proba(sc.transform(X[te]))[:, 1]
    return auroc(out, y)


def analyze():
    rows = list(csv.DictReader(open(RESULTS, encoding="utf-8")))
    col = lambda k: np.array([float(r[k]) for r in rows])
    docs = np.array([r["doc"] for r in rows])
    p = col("p_correct")
    tacc = col("token_acc")
    err = 1 - tacc                                   # share of the chunk's tokens CALM gets wrong
    fail = (tacc < np.median(tacc)).astype(int)      # the harder half of chunks
    pos = np.log1p(col("chunk_index"))
    sig = {"surprisal": col("surprisal_bits"), "unigram": col("unigram_bits"),
           "vae_std (neg)": -col("vae_std"), "logit_gap (neg)": -col("logit_gap")}
    lines = []
    say = lambda x="": (print(x), lines.append(x))

    say(f"Phase 3 report - {len(rows)} chunks, {len(np.unique(docs))} documents, CALM-M with teacher forcing")
    say("Rules: PREREGISTRATION_PHASE3.md. 95% CIs bootstrap whole documents.\n")
    say(f"Sampling at temperature 1, CALM-M writes a chunk exactly right {p.mean():.1%} of the time on average;")
    say(f"it gets {tacc.mean():.1%} of tokens right (median chunk {np.median(tacc):.1%}).")
    say("Error measure: 1 - token accuracy. 'Failure' for AUROC: the harder half of chunks.\n")

    say("Each signal vs CALM's errors (vae_std and logit_gap are negated, so for every row")
    say("a positive number means 'harder chunk -> more errors'):")
    say(f"  {'signal':<16} {'Spearman with error':>20} {'95% CI':>18}   {'AUROC (harder half)':>20}")
    best = {}
    for name, s in sig.items():
        rho = spearman(s, err)
        ci = doc_bootstrap(docs, lambda j: spearman(s[j], err[j]))
        a = auroc(s, fail)
        best[name] = (rho, ci)
        say(f"  {name:<16} {rho:>+20.3f}  [{ci[0]:+.3f}, {ci[1]:+.3f}]   {a:>20.3f}")
    X_all = np.column_stack(list(sig.values()) + [pos])
    X_ctx = np.column_stack([sig["unigram"], sig["vae_std (neg)"], sig["logit_gap (neg)"], pos])
    a_all = cv_logistic_auroc(X_all, fail, docs)
    a_noctx = cv_logistic_auroc(X_ctx, fail, docs)
    say(f"  AUROC, all signals combined (logistic regression, 5-fold by document): {a_all:.3f}")
    say(f"  AUROC, all but surprisal:                                             {a_noctx:.3f}\n")

    h1_name, (h1_a, h1_ci) = max(best.items(), key=lambda kv: kv[1][0])
    h1 = h1_a >= 0.30 and h1_ci[0] >= 0.25
    r2 = partial_spearman(sig["surprisal"], err, [sig["unigram"], pos])
    c2 = doc_bootstrap(docs, lambda j: partial_spearman(sig["surprisal"][j], err[j], [sig["unigram"][j], pos[j]]))
    h2 = r2 >= 0.10 and c2[0] > 0
    say("PRE-REGISTERED TESTS")
    say(f"  H1  best single signal ({h1_name}): Spearman with error = {h1_a:+.3f}, CI {h1_ci[0]:+.3f} to {h1_ci[1]:+.3f}"
        f"   need >= +0.30 and CI bottom >= +0.25  ->  {'PASS' if h1 else 'FAIL'}")
    say(f"  H2  surprisal vs error, controlling word frequency + position = {r2:+.3f}, CI {c2[0]:+.3f} to {c2[1]:+.3f}"
        f"   need >= +0.10 and CI bottom > 0  ->  {'PASS' if h2 else 'FAIL'}")
    if h1 and h2:
        v = "A signal predicts CALM's errors, and context adds to word frequency. A context-driven router is viable: go to Phase 4."
    elif h1:
        v = "A signal predicts CALM's errors, but context adds little beyond word frequency. A router can use frequency; the context-aware case is weaker."
    else:
        v = "No signal clearly predicts CALM's errors. A router built on them would not work; rethink before Phase 4."
    say(f"  Decision: {v}\n")

    # Exploratory: how much text could take bigger steps?
    easy = tacc >= 0.5
    say(f"EXPLORATORY (not pre-registered): chunks where CALM gets at least half the tokens right: {easy.mean():.1%}")
    for L in (2, 4):
        covered = np.zeros(len(rows), bool)
        i = 0
        while i < len(rows):
            j = i
            while j < len(rows) and easy[j] and docs[j] == docs[i]:
                j += 1
            if j - i >= L:
                covered[i:j] = True
            i = max(j, i + 1)
        say(f"  chunks inside a run of >= {L} such chunks ({4 * L}+ tokens): {covered.mean():.1%}")
    open(REPORT, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print(f"\nWrote {REPORT}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--calm-repo", default="calm")
    ap.add_argument("--samples", type=int, default=64, help="generator samples per chunk (multiple of 16)")
    ap.add_argument("--target", type=int, default=2500, help="chunks per source")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--limit-docs", type=int, default=0)
    ap.add_argument("--skip-docs", type=int, default=0, help="skip the first N documents of each source")
    ap.add_argument("--no-lm", action="store_true", help="skip Llama surprisal (for a CPU smoke test)")
    ap.add_argument("--analyze-only", action="store_true")
    args = ap.parse_args()
    if not args.analyze_only:
        measure(args)
    analyze()


if __name__ == "__main__":
    main()
