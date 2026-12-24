"""
phase4_eval.py  -  Phase 4 analysis: does easy text pack into bigger chunks?

Rules: PREREGISTRATION_PHASE4.md (committed before this was run).

Three steps, which can run on different machines:
  python phase4_eval.py --difficulty      # build 16-token spans, Llama surprisal + rarity -> phase4_spans.csv
  python phase4_eval.py --reconstruct k8=phase4_out/ae_k8.pt k16=phase4_out/ae_k16.pt ref4=released
                                          # which spans each autoencoder rebuilds -> phase4_eval_results.csv
  python phase4_eval.py --analyze         # pre-registered tests -> phase4_eval_report.txt

A span "survives at K" if every K-token piece of it rebuilds exactly from its mean vector.
"""

import argparse
import csv
import os
import re
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

SPANS = "phase4_spans.csv"
RESULTS = "phase4_eval_results.csv"
REPORT = "phase4_eval_report.txt"
SPAN = 16
TARGET = {"wiki_val": 2000, "cnn": 2000, "code": 600}


# ------------------------------------------------------------------ step 1: spans and difficulty

def difficulty(args):
    import phase1
    import phase3
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained("cccczshao/CALM-Autoencoder")
    counts = phase3.unigram_counts(tok)
    logp_uni = np.log2((counts + 1) / (counts.sum() + len(counts)))
    lm = AutoModelForCausalLM.from_pretrained("unsloth/Llama-3.2-1B", torch_dtype=torch.float32).eval()
    print("Llama 3.2 1B loaded", flush=True)
    sources = phase3.load_docs() + [("code", list(phase1.code_blocks()))]
    with open(SPANS, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["doc", "source", "span_index", "token_ids", "text", "surprisal_bits", "unigram_bits"])
        w.writeheader()
        for source, docs in sources:
            got = 0
            for d, text in enumerate(docs):
                if got >= TARGET[source]:
                    break
                ids = tok(text, add_special_tokens=False).input_ids[:512]
                n = len(ids) // SPAN
                if n == 0:
                    continue
                ids = ids[:n * SPAN]
                with torch.no_grad():
                    x = torch.tensor([[128000] + ids])
                    logp = torch.log_softmax(lm(x).logits.float(), -1)[0, :-1]
                    bits = (-logp.gather(-1, x[0, 1:, None]).squeeze(1) / np.log(2)).numpy()
                for i in range(n):
                    sp = ids[i * SPAN:(i + 1) * SPAN]
                    w.writerow({"doc": f"{source}-{d}", "source": source, "span_index": i,
                                "token_ids": " ".join(map(str, sp)), "text": tok.decode(sp),
                                "surprisal_bits": round(float(bits[i * SPAN:(i + 1) * SPAN].mean()), 4),
                                "unigram_bits": round(float(-logp_uni[sp].mean()), 4)})
                got += n
                f.flush()
            print(f"  {source}: {got} spans", flush=True)


# ------------------------------------------------------------------ step 2: reconstruction

def load_released_k4():
    """The released CALM autoencoder, mapped into phase4_train_ae.Autoencoder (see phase4_check_arch.py)."""
    from huggingface_hub import hf_hub_download
    from phase4_train_ae import Autoencoder
    path = None
    for fname in ("model.safetensors", "pytorch_model.bin"):
        try:
            path = hf_hub_download("cccczshao/CALM-Autoencoder", fname)
            break
        except Exception:
            pass
    if path.endswith("safetensors"):
        from safetensors.torch import load_file
        sd = load_file(path)
    else:
        sd = torch.load(path, map_location="cpu", weights_only=False)
    new = {}
    for k, v in sd.items():
        k2 = k.replace("encoder.embed_tokens", "embed").replace("decoder.lm_head_weight", "embed.weight")
        mm = re.match(r"(encoder|decoder)\.(encoder|decoder)_layers\.(\d)\.(.*)", k2)
        if mm:
            side, _, i, rest = mm.groups()
            blk = {"encoder": ["enc1.0", "enc2.0"], "decoder": ["dec1.0", "dec2.0"]}[side][int(i)]
            rest = (rest.replace("mlp.gate_proj", "gate").replace("mlp.up_proj", "up")
                        .replace("mlp.down_proj", "down").replace("layernorm", "norm"))
            k2 = f"{blk}.{rest}"
        k2 = (k2.replace("encoder.squeeze_layer", "squeeze").replace("encoder.norm", "enc_norm")
                .replace("encoder.hidden_to_latent", "to_latent").replace("decoder.latent_to_hidden", "from_latent")
                .replace("decoder.expand_layer", "expand").replace("decoder.norm", "dec_norm"))
        new[k2] = v
    m = Autoencoder(4)
    m.load_state_dict(new)
    return m.eval()


def reconstruct(args):
    from phase4_train_ae import Autoencoder
    rows = list(csv.DictReader(open(SPANS, encoding="utf-8")))
    ids = torch.tensor([[int(t) for t in r["token_ids"].split()] for r in rows])  # [N, 16]
    if os.path.exists(RESULTS):  # add to earlier results (e.g. K=2 and K=4 arriving later)
        old = list(csv.DictReader(open(RESULTS, encoding="utf-8")))
        if len(old) == len(rows):
            rows = old
    for spec in args.reconstruct:
        name, path = spec.split("=")
        if path == "released":
            m, k = load_released_k4(), 4
        else:
            k = int(re.sub(r"\D", "", name))
            m = Autoencoder(k)
            m.load_state_dict({kk: v.float() for kk, v in torch.load(path, map_location="cpu").items()})
            m.eval()
        pieces = ids.view(-1, k)                                   # [N * 16/k, k]
        ok = torch.cat([m.exact_recon(pieces[i:i + 128]) for i in range(0, len(pieces), 128)])
        span_ok = ok.view(len(rows), SPAN // k).all(-1)
        for r, s in zip(rows, span_ok.tolist()):
            r[f"survive_{name}"] = int(s)
        print(f"  {name}: {span_ok.float().mean():.1%} of spans survive", flush=True)
        del m
    with open(RESULTS, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


# ------------------------------------------------------------------ step 3: analysis

def ranks(a):
    from scipy.stats import rankdata
    return rankdata(a)


def partial_spearman(x, y, covs):
    Z = np.column_stack([np.ones(len(x))] + [ranks(c) for c in covs])
    rx, ry = ranks(x), ranks(y)
    ex = rx - Z @ np.linalg.lstsq(Z, rx, rcond=None)[0]
    ey = ry - Z @ np.linalg.lstsq(Z, ry, rcond=None)[0]
    return float(np.corrcoef(ex, ey)[0, 1])


def doc_bootstrap(docs, stat, n=1000, seed=0):
    uniq = np.unique(docs)
    idx = {d: np.flatnonzero(docs == d) for d in uniq}
    rng = np.random.default_rng(seed)
    vals = [stat(np.concatenate([idx[d] for d in rng.choice(uniq, len(uniq))])) for _ in range(n)]
    return np.nanpercentile(vals, [2.5, 97.5])


def analyze():
    rows = list(csv.DictReader(open(RESULTS, encoding="utf-8")))
    models = [c.replace("survive_", "") for c in rows[0] if c.startswith("survive_")]
    order = sorted(models, key=lambda m: (int(re.sub(r"\D", "", m)), m))
    col = lambda rs, k: np.array([float(r[k]) for r in rs])
    lines = []
    say = lambda x="": (print(x), lines.append(x))
    prose = [r for r in rows if r["source"] in ("wiki_val", "cnn")]
    docs = np.array([r["doc"] for r in prose])
    s, u = col(prose, "surprisal_bits"), col(prose, "unigram_bits")
    pos = np.log1p(col(prose, "span_index"))
    q1, q3 = np.percentile(s, [25, 75])
    easy, hard = s <= q1, s >= q3

    say(f"Phase 4 report - {len(rows)} spans of 16 tokens ({len(prose)} prose, "
        f"{sum(r['source'] == 'code' for r in rows)} code)")
    say("Rules: PREREGISTRATION_PHASE4.md. 95% CIs bootstrap whole documents.")
    say("ref4 = released CALM K=4 autoencoder (about 75x more training data): reference only.\n")

    say("Share of spans that survive (all pieces rebuilt exactly):")
    say(f"  {'model':<6} {'wiki':>7} {'cnn':>7} {'code':>7}   {'prose: easiest 25%':>18} {'hardest 25%':>12}")
    for m in order:
        by = {src: col([r for r in rows if r["source"] == src], f"survive_{m}").mean() for src in ("wiki_val", "cnn", "code")}
        sv = col(prose, f"survive_{m}")
        say(f"  {m:<6} {by['wiki_val']:>7.1%} {by['cnn']:>7.1%} {by['code']:>7.1%}   {sv[easy].mean():>18.1%} {sv[hard].mean():>12.1%}")
    say()

    def tests(m):
        sv = col(prose, f"survive_{m}")
        diff = sv[easy].mean() - sv[hard].mean()
        ci = doc_bootstrap(docs, lambda j: sv[j][easy[j]].mean() - sv[j][hard[j]].mean())
        fail = 1 - sv
        p = partial_spearman(s, fail, [u, pos])
        cp = doc_bootstrap(docs, lambda j: partial_spearman(s[j], fail[j], [u[j], pos[j]]))
        raw_s = float(np.corrcoef(ranks(s), ranks(fail))[0, 1])
        raw_u = float(np.corrcoef(ranks(u), ranks(fail))[0, 1])
        return diff, ci, p, cp, raw_s, raw_u

    if "k16" in models:
        d, ci, p, cp, rs, ru = tests("k16")
        h1 = d >= 0.10 and ci[0] > 0
        h2 = cp[0] > -0.10 and cp[1] < 0.10
        say("PRE-REGISTERED TESTS (K=16, prose)")
        say(f"  H1  easiest minus hardest quarter = {d * 100:+.1f} points, CI {ci[0] * 100:+.1f} to {ci[1] * 100:+.1f}"
            f"   need >= +10 and CI bottom > 0  ->  {'PASS' if h1 else 'FAIL'}")
        say(f"  H2  surprisal vs failure, controlling rarity + position = {p:+.3f}, CI {cp[0]:+.3f} to {cp[1]:+.3f}"
            f"   predicted inside (-0.10, +0.10)  ->  {'SUPPORTED' if h2 else 'NOT SUPPORTED'}")
        say(f"      (without controls: surprisal vs failure {rs:+.3f}, rarity vs failure {ru:+.3f})")
        if h1:
            say("  Decision: easy text packs into 16-token chunks more often than hard text. Go to Phase 5.")
        else:
            say("  Decision: packability is not clearly tied to difficulty. Rethink before Phase 5.")
        say()

    say("SECONDARY (not deciding)")
    for m in order:
        if m == "k16":
            continue
        d, ci, p, cp, rs, ru = tests(m)
        say(f"  {m}: easiest minus hardest = {d * 100:+.1f} points (CI {ci[0] * 100:+.1f} to {ci[1] * 100:+.1f}); "
            f"partial surprisal|rarity = {p:+.3f} (CI {cp[0]:+.3f} to {cp[1]:+.3f})")

    four = "k4" if "k4" in models else ("ref4" if "ref4" in models else None)
    if "k16" in models and "k8" in models and four:
        say(f"\n  Oracle variable chunking (largest K in 16/8/4 that survives; K=4 from {four}; upper bound):")
        for label, rs in (("prose", prose), ("code", [r for r in rows if r["source"] == "code"])):
            s16, s8, s4 = (col(rs, f"survive_{m}") for m in ("k16", "k8", four))
            vecs = np.where(s16 == 1, 1, np.where(s8 == 1, 2, 4))
            say(f"    {label:<6} {16 / vecs.mean():.1f} tokens per vector on average (fixed K=4: 4.0); "
                f"16: {np.mean(vecs == 1):.0%}, 8: {np.mean(vecs == 2):.0%}, 4: {np.mean(vecs == 4):.0%} "
                f"(of which fail even at 4: {np.mean((vecs == 4) & (s4 == 0)):.1%})")

    if "k16" in models and "k8" in models:
        wiki = [r for r in prose if r["source"] == "wiki_val"]
        cnn = [r for r in prose if r["source"] == "cnn"]
        def policy(rs, t):
            uu, s16, s8 = col(rs, "unigram_bits"), col(rs, "survive_k16"), col(rs, "survive_k8")
            use16 = uu < t
            err = np.where(use16, 1 - s16, 1 - s8).mean()
            tpv = 16 / np.where(use16, 1, 2).mean()
            return err, tpv, use16.mean()
        base_err = 1 - col(wiki, "survive_k8").mean()
        ts = np.percentile(col(wiki, "unigram_bits"), np.arange(0, 101, 2))
        ok = [t for t in ts if policy(wiki, t)[0] <= base_err + 0.01]
        t = max(ok) if ok else ts[0]
        e_w, tpv_w, f_w = policy(wiki, t)
        e_c, tpv_c, f_c = policy(cnn, t)
        say(f"\n  Rarity router (K=16 if rarity < {t:.2f} bits else K=8; threshold chosen on WikiText so its")
        say(f"  error is at most fixed K=8's + 1 point):")
        say(f"    WikiText: {tpv_w:.1f} tokens/vector, K=16 for {f_w:.0%} of spans, spans lost {e_w:.1%} (fixed K=8: {base_err:.1%})")
        say(f"    CNN (unseen): {tpv_c:.1f} tokens/vector, K=16 for {f_c:.0%} of spans, spans lost {e_c:.1%} "
            f"(fixed K=8: {1 - col(cnn, 'survive_k8').mean():.1%})")
    open(REPORT, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print(f"\nWrote {REPORT}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--difficulty", action="store_true")
    ap.add_argument("--reconstruct", nargs="*", default=None, help="name=path pairs, e.g. k8=phase4_out/ae_k8.pt ref4=released")
    ap.add_argument("--analyze", action="store_true")
    args = ap.parse_args()
    if args.difficulty:
        difficulty(args)
    if args.reconstruct:
        reconstruct(args)
    if args.analyze:
        analyze()


if __name__ == "__main__":
    main()
