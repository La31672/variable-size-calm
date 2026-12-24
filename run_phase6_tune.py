"""Short Phase 6 tuning runs on Kaggle (training data only; the held-out tokens are not touched).

Two draft16 settings side by side for --minutes each, then the token-LM sanity check.
Judge by 'skill' (0 = no better than guessing a typical vector, 1 = perfect), which is comparable across settings.
  python run_phase6_tune.py --ae8 PATH --ae16 PATH
"""
import argparse, os, subprocess, sys

ap = argparse.ArgumentParser()
ap.add_argument("--ae8", required=True); ap.add_argument("--ae16", required=True)
ap.add_argument("--data", default="/tmp/fineweb_tokens.bin")
ap.add_argument("--minutes", type=float, default=35)
a = ap.parse_args()
here = os.path.dirname(os.path.abspath(__file__))
if not os.path.exists(a.data):
    subprocess.run([sys.executable, os.path.join(here, "phase4_train_ae.py"), "--prepare-only", "--data", a.data,
                    "--corpus-file", "/tmp/fineweb_edu_000.parquet"], check=True)
settings = {
    "A_pilot_recipe": [],
    "B_calm_inp_norm_lr3e-4": ["--calm-inp", "--norm-latents", "--lr", "3e-4", "--warmup", "2000"],
}
procs = []
for i, (name, extra) in enumerate(settings.items()):
    cmd = [sys.executable, os.path.join(here, "phase6_generator.py"), "train", "--mode", "draft16", "--data", a.data,
           "--ae8", a.ae8, "--ae16", a.ae16, "--out", f"tune_{name}", "--hours", str(a.minutes / 60),
           "--log-every", "200", "--eval-n", "256", "--thresholds", "0.5", "1.01"] + extra
    log = open(f"tune_{name}.txt", "w")
    procs.append((name, subprocess.Popen(cmd, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(i)), cwd=here,
                                         stdout=log, stderr=subprocess.STDOUT)))
for name, p in procs:
    p.wait()
    print(f"\n===== {name} =====")
    os.system(f"grep -E 'scale|mean loss|EVAL|Error' tune_{name}.txt | awk 'NR%3==1' | tail -12")
print("\n===== token-LM sanity check (15 min) =====", flush=True)
subprocess.run([sys.executable, os.path.join(here, "phase6_tokenlm.py"), "--data", a.data, "--minutes", "15"], cwd=here)
