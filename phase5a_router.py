"""Phase 5a: chunk-size routers for variable-size CALM (rules in PREREGISTRATION_PHASE5A.md).

  python phase5a_router.py --surprisal token_surprisal.npz            # dev only: WikiText out-of-fold
  python phase5a_router.py --surprisal token_surprisal.npz --test     # also score the frozen routers on CNN

Inputs: phase4_eval_results.csv (Phase 4), unigram_counts.npy (Phase 3),
token_surprisal.npz (per-token Llama 3.2 1B surprisal, from token_feats.py).
"""
import argparse
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score

SPAN_FEATS = ["rar_mean", "rar_max", "n_rare", "sur_mean", "sur_max", "f_digit", "f_upper", "f_punct"]
RNG = np.random.default_rng(0)


def build(args):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("cccczshao/CALM-Autoencoder")
    counts = np.load(args.unigram)
    rar = -np.log2((counts + 1) / (counts.sum() + len(counts)))
    sur = np.load(args.surprisal)
    d = pd.read_csv(args.results).sort_values(["doc", "span_index"]).reset_index(drop=True)
    pieces = {}
    rows = []
    for doc, g in d.groupby("doc", sort=False):
        bits = sur[doc]
        for j, r in enumerate(g.itertuples()):
            ids = [int(t) for t in r.token_ids.split()]
            strs = [pieces.setdefault(i, tok.decode([i])) for i in ids]
            rr = rar[ids]
            ss = bits[j * 16:(j + 1) * 16]
            rows.append(dict(
                rar_mean=rr.mean(), rar_max=rr.max(), n_rare=(rr > 16).sum(),
                sur_mean=ss.mean(), sur_max=ss.max(),
                f_digit=np.mean([any(c.isdigit() for c in s) for s in strs]),
                f_upper=np.mean([any(c.isupper() for c in s) for s in strs]),
                f_punct=np.mean([not any(c.isalnum() for c in s) for s in strs])))
    f = pd.concat([d, pd.DataFrame(rows)], axis=1)
    assert np.allclose(f.sur_mean, f.surprisal_bits, atol=0.02), "per-token surprisal does not match Phase 4"
    f["log_pos"] = np.log1p(f.span_index)
    # causal features: previous span in the same document
    g = f.groupby("doc", sort=False)
    for c in SPAN_FEATS + ["survive_k16", "survive_k8"]:
        f["prev_" + c] = g[c].shift(1)
    f["doc_rate16"] = g["survive_k16"].transform(lambda s: s.shift(1).expanding().mean())
    f["first"] = f.prev_rar_mean.isna().astype(float)
    return f


R1 = SPAN_FEATS + ["log_pos"]
R2 = ["prev_" + c for c in SPAN_FEATS] + ["prev_survive_k16", "prev_survive_k8", "doc_rate16", "log_pos", "first"]


def fill(x, means):
    return x.fillna(means)


def model(kind):
    if kind == "logit":
        return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
    return HistGradientBoostingClassifier(random_state=0)


def oof(dev, cols, target, kind):
    means = dev[cols].mean()
    x, y, p = fill(dev[cols], means).values, dev[target].values, np.zeros(len(dev))
    for tr, te in GroupKFold(5).split(x, y, dev.doc):
        p[te] = model(kind).fit(x[tr], y[tr]).predict_proba(x[te])[:, 1]
    return p


def fit_apply(dev, test, cols, target, kind):
    means = dev[cols].mean()
    m = model(kind).fit(fill(dev[cols], means).values, dev[target].values)
    return m.predict_proba(fill(test[cols], means).values)[:, 1]


def policy(df, use16):
    lost = np.where(use16, 1 - df.survive_k16, 1 - df.survive_k8)
    vec = np.where(use16, 1, 2)
    return lost.mean(), 16 / vec.mean(), use16.mean()


def pick_t(dev, p):
    budget = 1 - dev.survive_k8.mean() + 0.01
    for t in np.round(np.arange(0.0, 1.0001, 0.01), 2):
        if policy(dev, p >= t)[0] <= budget:
            return t
    return 1.01


def boot_ci(df, stat, n=2000):
    docs = df.doc.unique()
    idx = {d: np.flatnonzero(df.doc.values == d) for d in docs}
    vals = []
    for _ in range(n):
        take = np.concatenate([idx[d] for d in RNG.choice(docs, len(docs))])
        vals.append(stat(take))
    return np.percentile(vals, [2.5, 97.5])


def three_level(df, p16, t16, p8, t8):
    k = np.where(p16 >= t16, 16, np.where(p8 >= t8, 8, 4))
    lost = np.where(k == 16, 1 - df.survive_k16, np.where(k == 8, 1 - df.survive_k8, 1 - df.survive_ref4))
    vec = np.select([k == 16, k == 8], [1, 2], 4)
    return lost.mean(), 16 / vec.mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="phase4_eval_results.csv")
    ap.add_argument("--unigram", default="unigram_counts.npy")
    ap.add_argument("--surprisal", default="token_surprisal.npz")
    ap.add_argument("--report", default="phase5a_report.txt")
    ap.add_argument("--test", action="store_true")
    args = ap.parse_args()
    f = build(args)
    dev = f[f.source == "wiki_val"].reset_index(drop=True)
    test = f[f.source == "cnn"].reset_index(drop=True)
    out = []
    say = lambda s="": (print(s), out.append(s))

    say(f"Phase 5a report - routers for K=16 vs K=8 on prose ({len(dev)} WikiText dev spans, {len(test)} CNN test spans)")
    say("Rules: PREREGISTRATION_PHASE5A.md. Thresholds set on WikiText out-of-fold: spans lost <= fixed K=8 + 1 point.")
    say()
    # R0: rarity rule from Phase 4, re-derived the same way
    base_dev = 1 - dev.survive_k8.mean()
    ts = np.percentile(dev.rar_mean, np.arange(0, 101, 2))
    t0 = max([t for t in ts if policy(dev, dev.rar_mean.values < t)[0] <= base_dev + 0.01] or [ts[0]])
    routers = {"R0 rarity rule": (lambda df: df.rar_mean.values < t0, -dev.rar_mean.values, lambda df: -df.rar_mean.values)}
    fitted = {}
    for name, cols in (("R1 content", R1), ("R2 causal", R2)):
        for kind in ("logit", "hgb"):
            p_dev = oof(dev, cols, "survive_k16", kind)
            t = pick_t(dev, p_dev)
            p_test = fit_apply(dev, test, cols, "survive_k16", kind) if args.test else None
            fitted[(name, kind)] = (p_dev, t, p_test, cols)
    say("WikiText (development, out-of-fold):")
    say(f"  {'router':<26}{'tokens/vector':>14}{'spans lost':>12}{'K=16 used':>11}{'AUROC':>8}")
    say(f"  {'fixed K=8':<26}{8.0:>14.1f}{base_dev:>12.1%}{0:>11.0%}{'':>8}")
    l, tpv, u = policy(dev, dev.rar_mean.values < t0)
    say(f"  {'R0 rarity rule':<26}{tpv:>14.1f}{l:>12.1%}{u:>11.0%}{roc_auc_score(dev.survive_k16, -dev.rar_mean):>8.3f}")
    for (name, kind), (p_dev, t, _, _) in fitted.items():
        l, tpv, u = policy(dev, p_dev >= t)
        say(f"  {name + ' (' + kind + ')':<26}{tpv:>14.1f}{l:>12.1%}{u:>11.0%}{roc_auc_score(dev.survive_k16, p_dev):>8.3f}")
    l, tpv, u = policy(dev, dev.survive_k16.values == 1)
    say(f"  {'R3 round-trip (= oracle)':<26}{tpv:>14.1f}{l:>12.1%}{u:>11.0%}")
    if not args.test:
        open(args.report, "w", encoding="utf-8").write("\n".join(out) + "\n")
        return

    say()
    base = 1 - test.survive_k8.mean()
    say("CNN (test, frozen models and thresholds):")
    say(f"  {'router':<26}{'tokens/vector':>14}{'spans lost':>12}{'K=16 used':>11}{'AUROC':>8}")
    say(f"  {'fixed K=8':<26}{8.0:>14.1f}{base:>12.1%}{0:>11.0%}{'':>8}")
    use0 = test.rar_mean.values < t0
    l0, tpv0, u0 = policy(test, use0)
    say(f"  {'R0 rarity rule':<26}{tpv0:>14.1f}{l0:>12.1%}{u0:>11.0%}{roc_auc_score(test.survive_k16, -test.rar_mean):>8.3f}")
    res = {}
    for (name, kind), (_, t, p_test, _) in fitted.items():
        l, tpv, u = policy(test, p_test >= t)
        res[(name, kind)] = (l, tpv)
        say(f"  {name + ' (' + kind + ')':<26}{tpv:>14.1f}{l:>12.1%}{u:>11.0%}{roc_auc_score(test.survive_k16, p_test):>8.3f}")
    l, tpv, u = policy(test, test.survive_k16.values == 1)
    say(f"  {'R3 round-trip (= oracle)':<26}{tpv:>14.1f}{l:>12.1%}{u:>11.0%}")

    def tpv_of(use, take):
        return 16 / np.where(use[take], 1, 2).mean()
    p1, t1 = fitted[("R1 content", "logit")][2], fitted[("R1 content", "logit")][1]
    p2, t2 = fitted[("R2 causal", "logit")][2], fitted[("R2 causal", "logit")][1]
    use1, use2 = p1 >= t1, p2 >= t2
    d1 = tpv_of(use1, slice(None)) - tpv0
    ci1 = boot_ci(test, lambda k: tpv_of(use1, k) - tpv_of(use0, k))
    d2 = tpv_of(use2, slice(None)) - 8.0
    ci2 = boot_ci(test, lambda k: tpv_of(use2, k) - 8.0)
    l1, l2 = res[("R1 content", "logit")][0], res[("R2 causal", "logit")][0]
    h1 = d1 >= 1.0 and ci1[0] > 0 and l1 <= base + 0.02
    h2 = d2 >= 0.5 and ci2[0] > 0 and l2 <= base + 0.02
    say()
    say("PRE-REGISTERED TESTS (CNN, logistic routers)")
    say(f"  H1  R1 minus R0 = {d1:+.2f} tokens/vector, CI {ci1[0]:+.2f} to {ci1[1]:+.2f}; spans lost {l1:.1%} "
        f"(limit {base + 0.02:.1%})   need >= +1.0, CI bottom > 0  ->  {'PASS' if h1 else 'FAIL'}")
    say(f"  H2  R2 minus fixed K=8 = {d2:+.2f} tokens/vector, CI {ci2[0]:+.2f} to {ci2[1]:+.2f}; spans lost {l2:.1%} "
        f"(limit {base + 0.02:.1%})   need >= +0.5, CI bottom > 0  ->  {'PASS' if h2 else 'FAIL'}")

    say()
    say("SECONDARY (not deciding)")
    for name, cols in (("R1 content", R1), ("R2 causal", R2)):
        p16d, t16, p16t, _ = fitted[(name, "logit")]
        p8d = oof(dev, cols, "survive_k8", "logit")
        p8t = fit_apply(dev, test, cols, "survive_k8", "logit")
        budget = 1 - dev.survive_k8.mean() + 0.01
        best = None
        for t8 in np.round(np.arange(0, 1.0001, 0.02), 2):
            for tt in np.round(np.arange(0, 1.0001, 0.02), 2):
                l, tpv = three_level(dev, p16d, tt, p8d, t8)
                if l <= budget and (best is None or tpv > best[0]):
                    best = (tpv, tt, t8)
        l, tpv = three_level(test, p16t, best[1], p8t, best[2])
        say(f"  three-level 16/8/4, {name}: CNN {tpv:.1f} tokens/vector, spans lost {l:.1%} (dev {best[0]:.1f})")
    m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
    m.fit(fill(dev[R1], dev[R1].mean()).values, dev.survive_k16)
    say("  R1 logistic weights (standardized): " + ", ".join(f"{c} {w:+.2f}" for c, w in zip(R1, m[-1].coef_[0])))
    m.fit(fill(dev[R2], dev[R2].mean()).values, dev.survive_k16)
    say("  R2 logistic weights (standardized): " + ", ".join(f"{c} {w:+.2f}" for c, w in zip(R2, m[-1].coef_[0])))
    same = test.survive_k16.values == test.prev_survive_k16.values
    say(f"  CNN: span survives at K=16 exactly when the previous one did: {np.nanmean(same[~test.prev_survive_k16.isna()]):.1%} "
        f"(base rate of survival {test.survive_k16.mean():.1%})")
    open(args.report, "w", encoding="utf-8").write("\n".join(out) + "\n")
    print(f"\nWrote {args.report}")


if __name__ == "__main__":
    main()
