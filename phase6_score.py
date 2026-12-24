"""Score the Phase 6 pilot against PREREGISTRATION_PHASE6.md.

  python phase6_score.py metrics_fixed4.json metrics_draft16.json   # -> phase6_report.txt, phase6_curve.png
Accepts the metrics_*.json written by training or the eval_*.json written by `phase6_generator.py eval`.
"""
import json
import sys
import numpy as np

T = 0.50          # pre-registered threshold
RNG = np.random.default_rng(0)


def load(path):
    d = json.load(open(path))
    return d["eval"] if isinstance(d, dict) else d


def blm(per):
    m = np.clip(per.mean(0), 1e-9, None)
    return 100 * np.exp(np.log(m).mean())


def main(f4, f16, report="phase6_report.txt", plot="phase6_curve.png"):
    base = load(f4)[0]
    runs = {r["threshold"]: r for r in load(f16)}
    if T not in runs:
        raise SystemExit(f"threshold {T} missing from {f16}")
    p4 = np.array(base["per_position_brier"])
    r = runs[T]
    p16, passes = np.array(r["per_position_brier"]), np.array(r["per_position_passes"])
    assert len(p4) == len(p16), "the two runs must use the same evaluation positions"
    n = len(p16)
    tpp = 16 / passes.mean()
    ratio = blm(p16) / blm(p4)
    boots_t, boots_r = [], []
    for _ in range(2000):
        k = RNG.integers(0, n, n)
        boots_t.append(16 / passes[k].mean())
        boots_r.append(blm(p16[k]) / blm(p4[k]))
    ci_t, ci_r = np.percentile(boots_t, [2.5, 97.5]), np.percentile(boots_r, [2.5, 97.5])
    out = []
    say = lambda s="": (print(s), out.append(s))
    say(f"Phase 6 pilot report ({n} held-out positions; rules: PREREGISTRATION_PHASE6.md)")
    say()
    say(f"  {'model':<30}{'tokens/pass':>12}{'BrierLM':>10}{'Brier-1':>9}{'Brier-4':>9}{'token acc':>11}")
    say(f"  {'fixed4 (baseline)':<30}{4.0:>12.1f}{base['brierlm']:>10.2f}{base['brier_1_4'][0]:>9.3f}"
        f"{base['brier_1_4'][3]:>9.4f}{base['token_acc']:>11.1%}")
    for t in sorted(runs):
        x = runs[t]
        name = "draft16, always fall back (=K8)" if t > 1 else f"draft16, t = {t:.2f}"
        say(f"  {name:<30}{x['tokens_per_pass']:>12.1f}{x['brierlm']:>10.2f}{x['brier_1_4'][0]:>9.3f}"
            f"{x['brier_1_4'][3]:>9.4f}{x['token_acc']:>11.1%}")
    say()
    h1 = tpp >= 10.0
    h2 = ratio >= 0.90
    say("PRE-REGISTERED TESTS (t = 0.50)")
    say(f"  H1  {tpp:.1f} tokens/pass, CI {ci_t[0]:.1f} to {ci_t[1]:.1f}   need >= 10.0  ->  {'PASS' if h1 else 'FAIL'}")
    say(f"  H2  BrierLM ratio draft16 / fixed4 = {ratio:.3f}, CI {ci_r[0]:.3f} to {ci_r[1]:.3f}   need >= 0.90"
        f"  ->  {'PASS' if h2 else 'FAIL'}")
    if base["brierlm"] < 1:
        say("  Note: baseline BrierLM is below 1, so the ratio is noisy; read it with the Brier-1 column.")
    open(report, "w", encoding="utf-8").write("\n".join(out) + "\n")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        ts = sorted(runs)
        fig, ax = plt.subplots(figsize=(7, 4.5), dpi=150)
        ax.plot([runs[t]["tokens_per_pass"] for t in ts], [runs[t]["brierlm"] for t in ts], "o-", color="#2A6F97",
                label="draft16, thresholds")
        for t in ts:
            ax.annotate("K8" if t > 1 else f"t={t:g}", (runs[t]["tokens_per_pass"], runs[t]["brierlm"]),
                        textcoords="offset points", xytext=(6, 4), fontsize=8, color="#444")
        ax.plot([4], [base["brierlm"]], "s", color="#E4572E", ms=8, label="fixed4 baseline")
        ax.set_xlabel("tokens per backbone pass (higher = faster)")
        ax.set_ylabel("BrierLM (higher = better)")
        ax.set_title("Phase 6 pilot: speed vs quality", fontsize=11)
        ax.grid(alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(plot)
        print(f"Wrote {report}, {plot}")
    except ImportError:
        print(f"Wrote {report} (no matplotlib, no plot)")


if __name__ == "__main__":
    main(*sys.argv[1:3])
