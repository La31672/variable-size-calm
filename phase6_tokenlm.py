"""Sanity check for Phase 6: the same backbone trained as an ordinary next-token model.

If this learns well (loss falls clearly below the unigram entropy) while the vector generator
stays near its 'no context' level, the problem is the vector setup, not the data or pipeline.
  python phase6_tokenlm.py --data /tmp/fineweb_tokens.bin --minutes 30
"""
import argparse, math, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from phase4_train_ae import VOCAB, VAL_TOKENS

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--minutes", type=float, default=30)
ap.add_argument("--d", type=int, default=512); ap.add_argument("--layers", type=int, default=8)
ap.add_argument("--context", type=int, default=512); ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--lr", type=float, default=6e-4)
ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
a = ap.parse_args()
dev = a.device
data = np.memmap(a.data, dtype=np.uint32, mode="r")
end = len(data) - min(VAL_TOKENS, len(data) // 10)
counts = np.bincount(data[:min(end, 50_000_000)], minlength=VOCAB).astype(np.float64) + 1
p = counts / counts.sum()
print(f"unigram entropy (loss of a model that ignores context): {-(p * np.log(p)).sum():.3f} nats", flush=True)
emb = nn.Embedding(VOCAB, a.d).to(dev)
pos = nn.Embedding(a.context, a.d).to(dev)
body = nn.TransformerEncoder(nn.TransformerEncoderLayer(a.d, 8, 4 * a.d, 0.0, "gelu", batch_first=True, norm_first=True), a.layers).to(dev)
norm = nn.LayerNorm(a.d).to(dev)
params = [*emb.parameters(), *pos.parameters(), *body.parameters(), *norm.parameters()]
opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.95), weight_decay=0.1)
use_amp = dev.startswith("cuda")
scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
mask = torch.triu(torch.full((a.context, a.context), float("-inf"), device=dev), 1)
rng = np.random.default_rng(0)
t0, step, window = time.time(), 0, []
while time.time() - t0 < a.minutes * 60:
    s = rng.integers(0, end - a.context - 1, a.batch)
    x = torch.from_numpy(data[s[:, None] + np.arange(a.context + 1)[None]].astype(np.int64)).to(dev)
    for g in opt.param_groups:
        g["lr"] = a.lr * min(1, (step + 1) / 300)
    with torch.autocast(dev.split(":")[0], dtype=torch.float16, enabled=use_amp):
        h = norm(body(emb(x[:, :-1]) + pos(torch.arange(a.context, device=dev)), mask=mask, is_causal=True))
        loss = F.cross_entropy((h @ emb.weight.T).float().reshape(-1, VOCAB), x[:, 1:].reshape(-1))
    opt.zero_grad(set_to_none=True)
    scaler.scale(loss).backward(); scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(params, 1.0); scaler.step(opt); scaler.update()
    step += 1; window.append(loss.item())
    if step % 200 == 0:
        print(f"step {step}  {step * a.batch * a.context / 1e6:.0f}M tokens  mean loss {np.mean(window):.3f} nats", flush=True)
        window = []
