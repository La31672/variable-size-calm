"""Phase 5c: per-half fallback for draft-and-check (PREREGISTRATION_PHASE5C.md).

  python phase5c.py      # needs ae_k16.pt, ae_k8.pt, phase4_eval_results.csv, phase5b_draft.csv
"""
import numpy as np
import pandas as pd
import torch
from phase5b import load, boot

torch.set_grad_enabled(False)


def half_stats(m16, m8, ids):
    ok_h, conf_h, ok8 = [], [], []
    for i in range(0, len(ids), 48):
        c = ids[i:i + 48]
        logits = m16.decode(m16.encode(c)[0])
        right = (logits.argmax(-1) == c).view(-1, 2, 8)
        p = logits.softmax(-1).max(-1).values.view(-1, 2, 8)
        ok_h.append(right.all(-1))
        conf_h.append(p.min(-1).values)
        ok8.append(m8.exact_recon(c.reshape(-1, 8)).view(-1, 2))
    return torch.cat(ok_h).numpy(), torch.cat(conf_h).numpy(), torch.cat(ok8).numpy()


def per_half(okh, confh, ok8, t, take=slice(None)):
    keep = confh[take] >= t
    good = np.where(keep, okh[take], ok8[take]).all(-1)
    steps = 1 + (~keep).sum(-1)
    return 1 - good.mean(), 16 / steps.mean()


def whole(df, t, take=slice(None)):
    keep = df.conf.values[take] >= t
    good = np.where(keep, df.ok16.values[take], df.survive_k8.values[take])
    return 1 - good.mean(), 16 / np.where(keep, 1, 3).mean()


def main():
    d = pd.read_csv("phase4_eval_results.csv")
    b = pd.read_csv("phase5b_draft.csv")
    assert (b.doc.values == d.doc.values).all()
    d["conf"], d["ok16"] = b.conf.values, b.ok16.astype(int).values
    ids = torch.tensor([[int(t) for t in s.split()] for s in d.token_ids])
    okh, confh, ok8 = half_stats(load(16, "ae_k16.pt"), load(8, "ae_k8.pt"), ids)
    assert (ok8.all(-1).astype(int) == d.survive_k8.values).mean() > 0.999
    out = []
    say = lambda s="": (print(s, flush=True), out.append(s))
    dev, test = (d.source == "wiki_val").values, (d.source == "cnn").values
    D, T = d[dev].reset_index(drop=True), d[test].reset_index(drop=True)
    budget = 1 - D.survive_k8.mean() + 0.01
    t = next((t for t in np.round(np.arange(0, 1.0001, 0.01), 2)
              if per_half(okh[dev], confh[dev], ok8[dev], t)[0] <= budget), 1.01)
    say("Phase 5c report - per-half fallback (rules: PREREGISTRATION_PHASE5C.md)")
    say(f"Threshold t = {t:.2f} (set on WikiText: spans lost <= fixed K=8 + 1 point). Phase 5b whole-draft threshold: 0.41.")
    say()
    say(f"  {'set':<10}{'policy':<22}{'tokens/step':>13}{'spans lost':>12}")
    for name, m, df in (("WikiText", dev, D), ("CNN", test, T)):
        l, tps = per_half(okh[m], confh[m], ok8[m], t)
        lw, tw = whole(df, 0.41)
        perfect = 16 / (1 + (~okh[m]).sum(-1)).mean()
        say(f"  {name:<10}{'per-half (5c)':<22}{tps:>13.1f}{l:>12.1%}")
        say(f"  {'':<10}{'whole draft (5b)':<22}{tw:>13.1f}{lw:>12.1%}")
        say(f"  {'':<10}{'fixed K=8':<22}{8.0:>13.1f}{1 - df.survive_k8.mean():>12.1%}")
        say(f"  {'':<10}{'per-half, perfect':<22}{perfect:>13.1f}")
    oh, ch, o8 = okh[test], confh[test], ok8[test]
    l, tps = per_half(oh, ch, o8, t)
    ci1 = boot(T, lambda k: per_half(oh, ch, o8, t, k)[1])
    diff = tps - whole(T, 0.41)[1]
    ci2 = boot(T, lambda k: per_half(oh, ch, o8, t, k)[1] - whole(T, 0.41, k)[1])
    base = 1 - T.survive_k8.mean()
    h1 = tps >= 10.0 and ci1[0] > 8.0 and l <= base + 0.02
    h2 = diff >= 0.5 and ci2[0] > 0
    say()
    say("PRE-REGISTERED TESTS (CNN)")
    say(f"  H1  {tps:.1f} tokens/step, CI {ci1[0]:.1f} to {ci1[1]:.1f}; spans lost {l:.1%} (limit {base + 0.02:.1%})"
        f"   need >= 10.0, CI bottom > 8.0  ->  {'PASS' if h1 else 'FAIL'}")
    say(f"  H2  per-half minus whole-draft = {diff:+.2f}, CI {ci2[0]:+.2f} to {ci2[1]:+.2f}   need >= +0.5, CI bottom > 0"
        f"  ->  {'PASS' if h2 else 'FAIL'}")
    say()
    br = ~oh.all(-1)
    say(f"  Secondary: of CNN drafts with an error, {np.mean(oh[br].sum(-1) == 1):.0%} have exactly one broken half.")
    open("phase5c_report.txt", "w", encoding="utf-8").write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
