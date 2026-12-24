"""Kaggle launcher for Phase 6: fixed4 on GPU 0 and draft16 on GPU 1, in parallel.

  python run_phase6.py --ae8 PATH --ae16 PATH [--ae4 released|PATH] --hours 9.5 --data /tmp/fineweb_tokens.bin
"""
import argparse, os, subprocess, sys, time

ap = argparse.ArgumentParser()
ap.add_argument("--ae4", default="released")
ap.add_argument("--ae8", required=True)
ap.add_argument("--ae16", required=True)
ap.add_argument("--data", default="/tmp/fineweb_tokens.bin")
ap.add_argument("--hours", type=float, default=9.5)
ap.add_argument("--out", default="phase6_out")
ap.add_argument("--extra", default="")
a = ap.parse_args()
here = os.path.dirname(os.path.abspath(__file__))
if not os.path.exists(a.data):
    subprocess.run([sys.executable, os.path.join(here, "phase4_train_ae.py"), "--prepare-only", "--data", a.data,
                    "--corpus-file", "/tmp/fineweb_edu_000.parquet"], check=True)
os.makedirs(a.out, exist_ok=True)
procs = []
n_gpu = int(subprocess.run("nvidia-smi -L | wc -l", shell=True, capture_output=True, text=True).stdout.strip() or 0)
for i, mode in enumerate(["fixed4", "draft16"]):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(i % max(n_gpu, 1)))
    cmd = [sys.executable, os.path.join(here, "phase6_generator.py"), "train", "--mode", mode, "--data", a.data,
           "--ae4", a.ae4, "--ae8", a.ae8, "--ae16", a.ae16, "--out", a.out, "--hours", str(a.hours)] + a.extra.split()
    log = open(os.path.join(a.out, f"stdout_{mode}.txt"), "w")
    procs.append((mode, subprocess.Popen(cmd, env=env, cwd=here, stdout=log, stderr=subprocess.STDOUT), log.name))
    print("started", mode, "on GPU", env["CUDA_VISIBLE_DEVICES"], flush=True)
while any(p.poll() is None for _, p, _ in procs):
    time.sleep(600)
    for mode, p, name in procs:
        lines = [l for l in open(name).read().splitlines() if l.startswith(("step", "--hours", "EVAL", "Traceback", "Resumed"))]
        print(f"[{time.strftime('%H:%M')}] {mode}: {lines[-1] if lines else '(starting)'}", flush=True)
for mode, p, name in procs:
    print(mode, "exit code", p.returncode)
    os.system(f"grep -E 'EVAL|Error' {name}")
