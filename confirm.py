"""
confirm.py  -  Phase 1b: confirm the prose signal on fresh data.

Runs the tests fixed in PREREGISTRATION.md (committed before this script ran):
  H1  Spearman(surprisal, vae_std) <= -0.20, CI upper bound < -0.10
  H2  partial Spearman controlling for unigram surprisal (token frequency) and
      log position <= -0.10, CI upper bound < 0
CIs: 95%, bootstrap over whole documents. logit_gap and per-source results are
secondary.

Run:
    python confirm.py                 # measure + report
    python confirm.py --analyze-only  # report again from confirm_results.csv
"""

import argparse
import csv
import math
import os
import re
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import phase1  # noqa: E402
import probe_calm  # noqa: E402

WIKI_VAL_URL = "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-103-raw-v1/validation-00000-of-00001.parquet"
WIKI_TRAIN_URL = "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-103-raw-v1/train-00000-of-00002.parquet"
CNN_URL = "https://huggingface.co/datasets/abisee/cnn_dailymail/resolve/main/3.0.0/test-00000-of-00001.parquet"
TARGET = 2500  # chunks per source
RESULTS = "confirm_results.csv"
REPORT = "confirm_report.txt"
FREQ_FILE = "unigram_counts.npy"
FIELDS = ["doc", "source", "chunk_index", "chunk_text", "surprisal_bits", "unigram_bits", "vae_std", "logit_gap"]


def read_column(url, cache, column):
    import pyarrow.parquet as pq
    if not os.path.exists(cache):
        import urllib.request
        print(f"Downloading {url}", flush=True)
        urllib.request.urlretrieve(url, cache)
    return pq.read_table(cache, columns=[column]).column(column).to_pylist()


def clean_cnn(a):
    i = a.find("(CNN)")
    if i < 0 or i > 120:
        return None
    a = a[i + 5:]
    a = re.sub(r"^\s*--\s*", "", a)
    a = re.sub(r"\s+", " ", a).strip()
    return a if len(a) > 300 else None


def unigram_counts(tok):
    if os.path.exists(FREQ_FILE):
        return np.load(FREQ_FILE)
    rows = read_column(WIKI_TRAIN_URL, "wikitext103_train0.parquet", "text")
    texts = [phase1.detok_wikitext(r) for r in rows[::4] if r.strip() and not r.strip().startswith("=")]
    counts = np.zeros(len(tok), dtype=np.int64)
    for i in range(0, len(texts), 2000):
        for ids in tok(texts[i:i + 2000], add_special_tokens=False).input_ids:
            counts += np.bincount(ids, minlength=len(counts))
    np.save(FREQ_FILE, counts)
    print(f"Token frequencies from {counts.sum():,} WikiText-103 training tokens", flush=True)
    return counts


def measure(args):
    tok, ae = probe_calm.load_autoencoder(argparse.Namespace(calm_repo="calm", ae=args.ae, device="cpu"))
    counts = unigram_counts(tok)
    logp = np.log2((counts + 1) / (counts.sum() + len(counts)))  # add-one smoothing

    wiki = [phase1.detok_wikitext(r) for r in read_column(WIKI_VAL_URL, "wikitext103_val.parquet", "text")
            if r.strip() and not r.strip().startswith("=")]
    wiki = [w for w in wiki if len(w) > 300]
    cnn = [c for c in (clean_cnn(a) for a in read_column(CNN_URL, "cnndm_test.parquet", "article")) if c]

    from transformers import AutoModelForCausalLM
    lm = AutoModelForCausalLM.from_pretrained(args.lm, torch_dtype=torch.float32).eval()
    print(f"Models loaded. {len(wiki)} wiki paragraphs, {len(cnn)} CNN articles available", flush=True)

    with open(RESULTS, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for source, texts in (("wiki_val", wiki), ("cnn", cnn)):
            got = 0
            for d, text in enumerate(texts):
                if got >= TARGET:
                    break
                ids, _ = phase1.tokenize(tok, text)
                if len(ids) == 0:
                    continue
                chunks = ids.view(-1, 4)
                mean, std = probe_calm.encode(ae, chunks)
                gaps = phase1.logit_gaps(ae, mean)
                surp = probe_calm.surprisal_per_token(lm, ids, "cpu").view(-1, 4).mean(-1)
                uni = -logp[chunks.numpy()].mean(-1)
                for i in range(chunks.shape[0]):
                    w.writerow({
                        "doc": f"{source}-{d}", "source": source, "chunk_index": i,
                        "chunk_text": tok.decode(chunks[i].tolist()),
                        "surprisal_bits": round(float(surp[i]), 4), "unigram_bits": round(float(uni[i]), 4),
                        "vae_std": round(float(std[i].mean()), 6), "logit_gap": round(float(gaps[i]), 4),
                    })
                got += chunks.shape[0]
                f.flush()
            print(f"  {source}: {got} chunks", flush=True)


# ------------------------------------------------------------------ stats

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


def doc_bootstrap(docs, stat, n=1000, seed=0):
    uniq = np.unique(docs)
    idx_by_doc = {d: np.flatnonzero(docs == d) for d in uniq}
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        pick = rng.choice(uniq, len(uniq), replace=True)
        vals.append(stat(np.concatenate([idx_by_doc[d] for d in pick])))
    return np.percentile(vals, [2.5, 97.5])


def analyze():
    rows = list(csv.DictReader(open(RESULTS, encoding="utf-8")))
    col = lambda k: np.array([float(r[k]) for r in rows])
    docs = np.array([r["doc"] for r in rows])
    src = np.array([r["source"] for r in rows])
    s, uni = col("surprisal_bits"), col("unigram_bits")
    pos = np.log1p(col("chunk_index"))
    lines = []
    say = lambda x="": (print(x), lines.append(x))

    say(f"Phase 1b confirmation - {len(rows)} chunks, {len(np.unique(docs))} documents "
        f"({(src == 'wiki_val').sum()} WikiText-103 validation, {(src == 'cnn').sum()} CNN)")
    say("Rules: PREREGISTRATION.md (committed before this run). 95% CIs bootstrap whole documents.\n")

    def tests(measure, sel=None, label="all"):
        sel = np.ones(len(rows), bool) if sel is None else sel
        ii = np.flatnonzero(sel)
        m = col(measure)
        r1 = spearman(s[ii], m[ii])
        c1 = doc_bootstrap(docs[ii], lambda j: spearman(s[ii][j], m[ii][j]))
        r2 = partial_spearman(s[ii], m[ii], [uni[ii], pos[ii]])
        c2 = doc_bootstrap(docs[ii], lambda j: partial_spearman(s[ii][j], m[ii][j], [uni[ii][j], pos[ii][j]]))
        return r1, c1, r2, c2

    r1, c1, r2, c2 = tests("vae_std")
    h1 = r1 <= -0.20 and c1[1] < -0.10
    h2 = r2 <= -0.10 and c2[1] < 0
    say("PRIMARY (vae_std, both sources together)")
    say(f"  H1  Spearman(surprisal, vae_std)          = {r1:+.3f}  CI {c1[0]:+.3f} to {c1[1]:+.3f}   "
        f"need <= -0.20 and CI top < -0.10  ->  {'PASS' if h1 else 'FAIL'}")
    say(f"  H2  partial, controlling frequency+position = {r2:+.3f}  CI {c2[0]:+.3f} to {c2[1]:+.3f}   "
        f"need <= -0.10 and CI top < 0      ->  {'PASS' if h2 else 'FAIL'}")
    if h1 and h2:
        verdict = "H1 and H2 pass: the signal is real and goes beyond word frequency. Next: Phase 3 using vae_std."
    elif h1:
        verdict = "H1 passes, H2 fails: the signal is mostly word frequency. Rethink what 'spare room' adds before Phase 3."
    else:
        verdict = "H1 fails: the prose signal does not replicate. Rethink the core idea before Phase 4."
    say(f"  Decision: {verdict}\n")

    say("SECONDARY (not deciding)")
    say(f"  {'measure':<10} {'subset':<9} {'rho':>7} {'CI':>17}   {'partial':>7} {'CI':>17}")
    for meas in ("vae_std", "logit_gap"):
        for label, sel in (("all", None), ("wiki_val", src == "wiki_val"), ("cnn", src == "cnn")):
            if meas == "vae_std" and label == "all":
                a, ca, b, cb = r1, c1, r2, c2
            else:
                a, ca, b, cb = tests(meas, sel, label)
            say(f"  {meas:<10} {label:<9} {a:>+7.3f} [{ca[0]:+.3f}, {ca[1]:+.3f}]   {b:>+7.3f} [{cb[0]:+.3f}, {cb[1]:+.3f}]")
    say(f"\n  For context: Spearman(surprisal, unigram surprisal) = {spearman(s, uni):+.3f}, "
        f"Spearman(vae_std, unigram surprisal) = {spearman(col('vae_std'), uni):+.3f}")

    open(REPORT, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print(f"\nWrote {REPORT}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ae", default="cccczshao/CALM-Autoencoder")
    p.add_argument("--lm", default="unsloth/Llama-3.2-1B")
    p.add_argument("--analyze-only", action="store_true")
    args = p.parse_args()
    if not args.analyze_only:
        measure(args)
    analyze()


if __name__ == "__main__":
    main()
