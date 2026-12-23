"""Does the result depend on how the noise is scaled?

Crosses two datasets (the 5 original built-in samples, the 40 Phase 1 test
samples) with two scalings (per sample as in probe_calm.py, one global scale
as in phase1.py) and prints Spearman(surprisal, margin) for each.
"""
import argparse, csv, json, sys, os
import torch
from scipy.stats import spearmanr
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import probe_calm, phase1

tok, ae = probe_calm.load_autoencoder(argparse.Namespace(calm_repo="calm", ae="cccczshao/CALM-Autoencoder", device="cpu"))
gscale = torch.load(phase1.SCALE_FILE)
from transformers import AutoModelForCausalLM
lm = AutoModelForCausalLM.from_pretrained("unsloth/Llama-3.2-1B", torch_dtype=torch.float32).eval()

def run(texts, label):
    res = {"per-sample": ([], []), "global": ([], [])}
    for i, t in enumerate(texts):
        ids, _ = phase1.tokenize(tok, t)
        if len(ids) == 0:
            continue
        ch = ids.view(-1, 4)
        mean, _ = probe_calm.encode(ae, ch)
        surp = probe_calm.surprisal_per_token(lm, ids, "cpu").view(-1, 4).mean(-1).tolist()
        local = mean.std(dim=0, keepdim=True).clamp_min(1e-6)
        for name, sc in (("per-sample", local), ("global", gscale)):
            g = torch.Generator().manual_seed(i)
            m = phase1.margins_fixed_scale(ae, ch, mean, sc, 16, 0.9, g).tolist()
            res[name][0].extend(surp); res[name][1].extend(m)
    for name, (s, m) in res.items():
        r, p = spearmanr(s, m)
        print(f"{label:<28} {name:<11} n={len(s):>4}  rho={r:+.3f}  p={p:.2g}", flush=True)

run(list(probe_calm.SAMPLES.values()), "original 5 samples")
run([t for k, t in probe_calm.SAMPLES.items() if k != "albanian"], "original, English only")
ids = {int(r["sample_id"]) for r in csv.DictReader(open(phase1.RESULTS_FILE, encoding="utf-8"))}
samples = [json.loads(l) for l in open(phase1.SAMPLES_FILE, encoding="utf-8")]
run([s["text"] for s in samples if s["id"] in ids], "phase1 test (40 samples)")
