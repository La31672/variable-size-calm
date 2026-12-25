"""Score Phase 8 against PREREGISTRATION_PHASE8.md.

  python phase8_score.py metrics_phase8.json   # -> phase8_report.txt, phase8_curve.png
"""
import json
import sys
import numpy as np

RNG = np.random.default_rng(0)


def blm(per):
    m = np.clip(per.mean(0), 1e-9, None)
    return 100 * np.exp(np.log(m).mean())


def row(name, x):
    return (f"  {name:<34}{x['tokens_per_pass']:>12.2f}{x['brierlm']:>10.2f}{x['brier_1_4'][0]:>9.3f}"
            f"{x['brier_1_4'][3]:>9.4f}{x['token_acc']:>11.1%}")


def main(f, report="phase8_report.txt", plot="phase8_curve.png"):
    d = json.load(open(f))
    t = d["chosen_t"]
    tune, test = d["tune"], d["test"]
    base = [r for r in test if r["threshold"] is None][0]
    main_run = [r for r in test if r["threshold"] == t][0]
    p4 = np.array(base["per_position_brier"])
    pl, passes = np.array(main_run["per_position_brier"]), np.array(main_run["per_position_passes"])
    assert len(p4) == len(pl), "the runs must use the same evaluation positions"
    n = len(pl)
    tpp = 16 / passes.mean()
    ratio = blm(pl) / blm(p4)
    ratio1 = pl[:, 0].mean() / p4[:, 0].mean()
    bt, br, b1 = [], [], []
    for _ in range(2000):
        k = RNG.integers(0, n, n)
        bt.append(16 / passes[k].mean())
        br.append(blm(pl[k]) / blm(p4[k]))
        b1.append(pl[k, 0].mean() / p4[k, 0].mean())
    ci_t, ci_r, ci_1 = (np.percentile(b, [2.5, 97.5]) for b in (bt, br, b1))
    out = []
    say = lambda s="": (print(s), out.append(s))
    say(f"Phase 8 report (rules: PREREGISTRATION_PHASE8.md)")
    say()
    say(f"Tuning set ({len(tune[0]['per_position_passes'])} positions): pick the smallest t whose BrierLM >= "
        f"{d['args']['tune_ratio']} x CALM-M's")
    say(f"  {'model':<34}{'tokens/pass':>12}{'BrierLM':>10}{'Brier-1':>9}{'Brier-4':>9}{'token acc':>11}")
    for x in tune:
        say(row("CALM-M" if x["threshold"] is None else f"lookahead, t = {x['threshold']:.2f}", x))
    say(f"  -> chosen t = {t}")
    say()
    say(f"Test set ({n} held-out positions, the same as Phase 7), run once:")
    say(f"  {'model':<34}{'tokens/pass':>12}{'BrierLM':>10}{'Brier-1':>9}{'Brier-4':>9}{'token acc':>11}")
    for x in test:
        th = x["threshold"]
        name = ("CALM-M" if th is None else "lookahead, never keep (=CALM-M)" if th > 1
                else "lookahead, always keep (16/pass)" if th == 0 else f"lookahead, t = {th:.2f} (chosen)")
        say(row(name, x))
    say()
    h1 = tpp >= 6.0 and ci_t[0] > 4.0
    h2 = ratio >= 0.90
    say(f"PRE-REGISTERED TESTS (test set, t = {t})")
    say(f"  H1  {tpp:.2f} tokens/pass, CI {ci_t[0]:.2f} to {ci_t[1]:.2f}   need >= 6.0 and CI bottom > 4.0"
        f"  ->  {'PASS' if h1 else 'FAIL'}")
    say(f"  H2  BrierLM ratio lookahead / CALM-M = {ratio:.3f}, CI {ci_r[0]:.3f} to {ci_r[1]:.3f}   need >= 0.90"
        f"  ->  {'PASS' if h2 else 'FAIL'}")
    say(f"      (secondary: Brier-1 ratio {ratio1:.3f}, CI {ci_1[0]:.3f} to {ci_1[1]:.3f})")
    log = d.get("log") or []
    if log:
        last = log[-10:]
        mean = lambda k: np.mean([x[k] for x in last if k in x]) if any(k in x for x in last) else float("nan")
        say()
        say("SANITY (not deciding): skill on the next chunk, last 10 log lines")
        say(f"  our fresh head {mean('skill1_ours'):.4f}   CALM-M's own head {mean('skill1_calm'):.4f}"
            f"   (pass if ours is within 0.01)")
        say(f"  lookahead skill: chunk +2 {mean('skill2'):.4f}, +3 {mean('skill3'):.4f}, +4 {mean('skill4'):.4f}")
    open(report, "w", encoding="utf-8").write("\n".join(out) + "\n")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 4.5), dpi=150)
        tr = [x for x in tune if x["threshold"] is not None]
        ax.plot([x["tokens_per_pass"] for x in tr], [x["brierlm"] for x in tr], "o-", color="#9BB7D4", label="lookahead, tuning set")
        for x in tr:
            ax.annotate(f"t={x['threshold']:g}", (x["tokens_per_pass"], x["brierlm"]), textcoords="offset points",
                        xytext=(6, 4), fontsize=8, color="#555")
        ax.plot([main_run["tokens_per_pass"]], [main_run["brierlm"]], "o", color="#2A6F97", ms=9, label=f"lookahead, test (t={t:g})")
        ax.plot([4], [base["brierlm"]], "s", color="#E4572E", ms=8, label="CALM-M, test")
        ax.axhline(0.9 * base["brierlm"], color="#E4572E", lw=0.8, ls="--", alpha=0.6)
        ax.axvline(6.0, color="#2A6F97", lw=0.8, ls="--", alpha=0.6)
        ax.set_xlabel("tokens per backbone pass (higher = faster)")
        ax.set_ylabel("BrierLM (higher = better)")
        ax.set_title("Phase 8: speed vs quality (dashed: H1 and H2 bars)", fontsize=11)
        ax.grid(alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(plot)
        print(f"Wrote {report}, {plot}")
    except ImportError:
        print(f"Wrote {report} (no matplotlib, no plot)")


if __name__ == "__main__":
    main(sys.argv[1])
