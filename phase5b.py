"""Phase 5b: draft-and-check (PREREGISTRATION_PHASE5B.md) and, exploratory, flexible chunk boundaries.

  python phase5b.py --draft      # decoder confidence for K=16 drafts -> phase5b_draft.csv + report
  python phase5b.py --flexible   # oracle cover with 16/8/4 chunks starting anywhere -> report
Needs ae_k16.pt, ae_k8.pt, phase4_eval_results.csv; --flexible also the released K=4 (via phase4_eval).
"""
import argparse
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from phase4_train_ae import Autoencoder

torch.set_grad_enabled(False)
RNG = np.random.default_rng(0)


def load(k, path):
    m = Autoencoder(k)
    m.load_state_dict({a: v.float() for a, v in torch.load(path, map_location="cpu").items()})
    return m.eval()


def decode_stats(m, chunks, noise=0.0, seed=0):
    """Per chunk: all tokens right?, min chosen-token probability, min top-2 logit gap."""
    g = torch.Generator().manual_seed(seed)
    ok, conf, gap = [], [], []
    for i in range(0, len(chunks), 48):
        c = chunks[i:i + 48]
        mean, log_std = m.encode(c)
        z = mean + noise * log_std.exp() * torch.randn(mean.shape, generator=g) if noise else mean
        logits = m.decode(z)
        p = logits.softmax(-1)
        top2 = logits.topk(2, -1).values
        ok.append((logits.argmax(-1) == c).all(-1))
        conf.append(p.max(-1).values.min(-1).values)
        gap.append((top2[..., 0] - top2[..., 1]).min(-1).values)
    return torch.cat(ok).numpy(), torch.cat(conf).numpy(), torch.cat(gap).numpy()


def policy(df, conf, t):
    keep = conf >= t
    lost = np.where(keep, 1 - df.ok16, 1 - df.survive_k8)
    steps = np.where(keep, 1, 3)
    return lost.mean(), 16 / steps.mean(), keep.mean()


def boot(df, f, n=2000):
    docs = df.doc.unique()
    idx = {d: np.flatnonzero(df.doc.values == d) for d in docs}
    v = []
    for _ in range(n):
        k = np.concatenate([idx[d] for d in RNG.choice(docs, len(docs))])
        v.append(f(k))
    return np.percentile(v, [2.5, 97.5])


def draft(args, say):
    d = pd.read_csv(args.results)
    ids = torch.tensor([[int(t) for t in s.split()] for s in d.token_ids])
    m16 = load(16, args.k16)
    d["ok16"], d["conf"], d["gap"] = decode_stats(m16, ids)
    assert (d.ok16.astype(int) == d.survive_k16).mean() > 0.999, "K=16 survival does not match Phase 4"
    for s in (1, 2, 4):
        okn, cn, _ = decode_stats(m16, ids, noise=s, seed=s)
        d[f"ok16_n{s}"], d[f"conf_n{s}"] = okn, cn
    d.drop(columns=["token_ids", "text"]).to_csv("phase5b_draft.csv", index=False)

    dev, test = d[d.source == "wiki_val"].reset_index(drop=True), d[d.source == "cnn"].reset_index(drop=True)
    budget = 1 - dev.survive_k8.mean() + 0.01
    t = next((t for t in np.round(np.arange(0, 1.0001, 0.01), 2) if policy(dev, dev.conf.values, t)[0] <= budget), 1.01)
    say(f"Phase 5b report - draft-and-check with the own K=16 autoencoder ({len(dev)} WikiText dev, {len(test)} CNN test spans)")
    say("Rules: PREREGISTRATION_PHASE5B.md. Confidence = lowest chosen-token probability over the 16 decoded tokens.")
    say(f"Threshold t = {t:.2f} (set on WikiText: spans lost <= fixed K=8 + 1 point).")
    say()
    say(f"  {'set':<10}{'AUROC':>8}{'tokens/step':>13}{'spans lost':>12}{'drafts kept':>13}{'fixed K=8 lost':>16}{'perfect detection':>19}")
    for name, df in (("WikiText", dev), ("CNN", test)):
        l, tps, kept = policy(df, df.conf.values, t)
        perfect = 16 / np.where(df.ok16 == 1, 1, 3).mean()
        say(f"  {name:<10}{roc_auc_score(df.ok16, df.conf):>8.3f}{tps:>13.1f}{l:>12.1%}{kept:>13.0%}"
            f"{1 - df.survive_k8.mean():>16.1%}{perfect:>19.1f}")
    auc = roc_auc_score(test.ok16, test.conf)
    ci_auc = boot(test, lambda k: roc_auc_score(test.ok16.values[k], test.conf.values[k]))
    l, tps, _ = policy(test, test.conf.values, t)
    ci_tps = boot(test, lambda k: 16 / np.where(test.conf.values[k] >= t, 1, 3).mean())
    base = 1 - test.survive_k8.mean()
    h1 = auc >= 0.85 and ci_auc[0] >= 0.80
    h2 = tps >= 10.0 and ci_tps[0] > 8.0 and l <= base + 0.02
    say()
    say("PRE-REGISTERED TESTS (CNN)")
    say(f"  H1  AUROC = {auc:.3f}, CI {ci_auc[0]:.3f} to {ci_auc[1]:.3f}   need >= 0.85, CI bottom >= 0.80  ->  {'PASS' if h1 else 'FAIL'}")
    say(f"  H2  {tps:.1f} tokens/step, CI {ci_tps[0]:.1f} to {ci_tps[1]:.1f}; spans lost {l:.1%} (limit {base + 0.02:.1%})"
        f"   need >= 10.0, CI bottom > 8.0  ->  {'PASS' if h2 else 'FAIL'}")
    say()
    say("SECONDARY (not deciding)")
    say(f"  top-2 logit gap instead of probability: AUROC CNN {roc_auc_score(test.ok16, test.gap):.3f}")
    for s in (1, 2, 4):
        say(f"  noise {s}x posterior std: K=16 drafts right {test[f'ok16_n{s}'].mean():.1%}, "
            f"AUROC {roc_auc_score(test[f'ok16_n{s}'], test[f'conf_n{s}']):.3f} (CNN)")
    code = d[d.source == "code"]
    say(f"  code spans: K=16 right {code.ok16.mean():.1%}, AUROC {roc_auc_score(code.ok16, code.conf) if code.ok16.nunique() > 1 else float('nan'):.3f}")


def flexible(args, say):
    """Exploratory: cover each document with chunks of 16/8/4 tokens starting at any multiple of 4."""
    from phase4_eval import load_released_k4
    d = pd.read_csv(args.results).sort_values(["doc", "span_index"])
    models = {16: load(16, args.k16), 8: load(8, args.k8), 4: load_released_k4().eval()}
    say()
    say("EXPLORATORY: flexible chunk boundaries (not pre-registered; an upper bound like the Phase 4 oracle)")
    say("  Chunks of 16, 8 or 4 tokens may start at any multiple of 4; dynamic programming finds the cover with")
    say("  the fewest lost chunks, then the fewest vectors. 'Aligned' forces 16s to start at multiples of 16, 8s at 8.")
    res = []
    for doc, g in d.groupby("doc", sort=False):
        ids = [int(t) for s in g.token_ids for t in s.split()]
        n = len(ids)
        ok = {}
        for k, m in models.items():
            starts = list(range(0, n - k + 1, 4))
            ch = torch.tensor([ids[s:s + k] for s in starts])
            r = torch.cat([m.exact_recon(ch[i:i + 256]) for i in range(0, len(ch), 256)]).numpy()
            ok[k] = dict(zip(starts, r))
        for mode in ("aligned", "flexible"):
            best = [(0, 0)] + [(10 ** 9, 10 ** 9)] * (n // 4)   # (lost chunks, vectors) to cover first 4*i tokens
            for i in range(1, n // 4 + 1):
                end = 4 * i
                for k in (16, 8, 4):
                    s = end - k
                    if s < 0 or (mode == "aligned" and s % k):
                        continue
                    pl, pv = best[s // 4]
                    cand = (pl + (0 if ok[k][s] else 1), pv + 1)
                    if cand < best[i]:
                        best[i] = cand
            lost, vec = best[-1]
            res.append(dict(doc=doc, source=g.source.iloc[0], mode=mode, tokens=n, vectors=vec, lost=lost))
    r = pd.DataFrame(res)
    say(f"  {'source':<10}{'mode':<10}{'tokens/vector':>15}{'lost chunks per 1k tokens':>27}")
    for (src, mode), g in r.groupby(["source", "mode"]):
        say(f"  {src:<10}{mode:<10}{g.tokens.sum() / g.vectors.sum():>15.1f}{1000 * g.lost.sum() / g.tokens.sum():>27.2f}")
    r.to_csv("phase5b_flexible.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="phase4_eval_results.csv")
    ap.add_argument("--k16", default="ae_k16.pt")
    ap.add_argument("--k8", default="ae_k8.pt")
    ap.add_argument("--draft", action="store_true")
    ap.add_argument("--flexible", action="store_true")
    ap.add_argument("--report", default="phase5b_report.txt")
    args = ap.parse_args()
    out = []
    say = lambda s="": (print(s, flush=True), out.append(s))
    if args.draft:
        draft(args, say)
    if args.flexible:
        flexible(args, say)
    open(args.report, "w", encoding="utf-8").write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
