"""
run_phase4.py  -  run Phase 4 training on Kaggle (or any machine with 1-2 GPUs).

Tokenizes the corpus once, then trains K = 4, 8, 2, 16 with the same token
budget. With two GPUs it runs two queues side by side: GPU 0 trains K=4 then
K=2, GPU 1 trains K=8 then K=16. Prints progress every few minutes.

    python run_phase4.py                 # default 200M tokens per K
    python run_phase4.py --tokens 100e6  # shorter run
"""

import argparse
import glob
import json
import os
import subprocess
import sys
import time

import torch

ap = argparse.ArgumentParser()
ap.add_argument("--tokens", default="200e6")
ap.add_argument("--data-dir", default="/tmp")          # big files here, so they are not saved as notebook output
ap.add_argument("--out", default="phase4_out")
ap.add_argument("--ks", default="4,8,2,16")
ap.add_argument("--poll-minutes", type=float, default=5)
ap.add_argument("--extra", default="", help="extra arguments passed to phase4_train_ae.py (for tests)")
args = ap.parse_args()

data = os.path.join(args.data_dir, "fineweb_tokens.bin")
corpus = os.path.join(args.data_dir, "fineweb_edu_000.parquet")
common = ["--data", data, "--corpus-file", corpus, "--out", args.out, "--tokens", args.tokens] + args.extra.split()
script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "phase4_train_ae.py")

print("Step 1: tokenize the training corpus (once)", flush=True)
subprocess.run([sys.executable, script, "--prepare-only"] + common, check=True)
if os.path.exists(corpus):
    os.remove(corpus)  # free disk; the token file is all we need now

ks = [int(k) for k in args.ks.split(",")]
n_gpu = max(1, torch.cuda.device_count())
queues = [ks[i::n_gpu] for i in range(n_gpu)]
print(f"Step 2: train on {n_gpu} GPU(s). Queues: {queues}", flush=True)
os.makedirs(args.out, exist_ok=True)

shell = []
for g, q in enumerate(queues):
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    cmds = " && ".join(f"{sys.executable} {script} --k {k} --device {device} " + " ".join(common) +
                       f" > {args.out}/stdout_k{k}.txt 2>&1" for k in q)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g))
    shell.append(subprocess.Popen(cmds, shell=True, env=env))

def last_line(k):
    p = f"{args.out}/train_k{k}.log"
    if not os.path.exists(p):
        return "waiting"
    lines = open(p).read().strip().splitlines()
    return lines[-1] if lines else "starting"

t0 = time.time()
while any(p.poll() is None for p in shell):
    time.sleep(args.poll_minutes * 60)
    print(f"--- {(time.time() - t0) / 3600:.2f} h", flush=True)
    for k in ks:
        print("   ", last_line(k), flush=True)

for p in shell:
    if p.returncode:
        print(f"A training queue failed (exit {p.returncode}); see {args.out}/stdout_k*.txt", flush=True)
print("\nResults (validation exact chunk reconstruction):")
for f in sorted(glob.glob(f"{args.out}/metrics_k*.json"), key=lambda f: json.load(open(f))["k"]):
    m = json.load(open(f))
    print(f"  K={m['k']:<3} {m['val_exact_recon']:.4f}   ({m['tokens'] / 1e6:.0f}M tokens, {m['minutes']:.0f} min)")
