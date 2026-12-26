"""Phase 10: train the lookahead heads for the exact check of Phase 9 (self-distillation with shared noise).

Phase 9 keeps a guessed chunk only if its 4 tokens equal the chunk CALM-M itself writes there with the same noise.
Phases 8/8B trained the heads with an energy score against the *real text*, which is a different target. Here the
target is CALM-M's own sample: for position i, guess r (chunk i+2+r) and a noise vector eps,

    target latent  = CALM-M's head(h_{i+1+r}, eps)          (h from the frozen backbone on the text)
    target tokens  = the decoder's argmax of that latent    (what Phase 9 compares against)
    guess latent   = lookahead head(cond(h_i, chunks i+1 .. i+1+r), eps)

and the loss is cross-entropy of the decoded guess against the target tokens plus a small latent MSE. Training
uses teacher forcing on real text: the chunks the trunk reads are the text's, and the target is what CALM-M would
write after them, which is the same structure as at generation time.

CALM-M stays frozen (the reference model is the released CALM-M). The heads start from Phase 8's look.pt.
Logged: the share of guesses whose 4 tokens equal CALM-M's (a teacher-forced estimate of Phase 9's acceptance).
After training, check the heads with phase9_shared_noise.py.

  python phase10_distill.py --calm-repo ../calm --data /tmp/fineweb_tokens.bin --init look.pt --hours 10 --out phase10_out
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from phase6_generator import Windows
from phase7_heads import load_calm, backbone
from phase8_lookahead import Lookahead, LOOK, chunk_embed
from phase9_shared_noise import head_sample, load_heads


def decoder_logits(m, z):
    """z [N, L] -> logits [N, 4, V] of the released decoder (frozen; gradients flow to z)."""
    return m.ae_model.decoder(latent_states=z.unsqueeze(1)).reshape(len(z), 4, -1)


def loss_fn(look, m, x, pos_n, mse_w, amp_dtype):
    """x [B, T+16]. Returns loss and logged parts."""
    b = x.shape[0]
    p = (x.shape[1] - 16) // 4                                       # positions i = 0 .. p-1
    with torch.no_grad():
        h = backbone(m, x).float()                                   # [B, p+4, d]: h[:, i] has read chunks 0..i
        ch = x.view(b, -1, 4)
        e = chunk_embed(m, ch.reshape(-1, 4)).view(b, p + 4, -1).float()
        sel = torch.randperm(b * p, device=x.device)[: min(pos_n, b * p)]
        bi, ii = sel // p, sel % p
        hi = h[bi, ii]                                               # [N, d]
        ein = torch.stack([e[bi, ii + r] for r in range(1, LOOK + 1)], 1)           # chunks i+1 .. i+LOOK
        hnext = torch.stack([h[bi, ii + 1 + r] for r in range(LOOK)], 1)            # writes chunk i+2+r
        eps = torch.rand(len(sel), LOOK, m.generative_head.noise_size, device=x.device) - 0.5
        zt = torch.stack([head_sample(m.generative_head, hnext[:, r], eps[:, r]) for r in range(LOOK)], 1)
        tt = torch.stack([decoder_logits(m, zt[:, r]).argmax(-1) for r in range(LOOK)], 1)   # [N, LOOK, 4]
        zvar = zt.var().clamp_min(1e-6)
    parts, total = {}, 0
    with torch.autocast(x.device.type, dtype=amp_dtype, enabled=x.device.type == "cuda"):
        o = look.cond(hi, ein)                                       # [N, LOOK, d]
    for r in range(LOOK):
        zg = head_sample(look.head, o[:, r].float(), eps[:, r])     # float32 (CALM's weights overflow in fp16)
        with torch.autocast(x.device.type, dtype=amp_dtype, enabled=x.device.type == "cuda"):
            lg = decoder_logits(m, zg)
        ce = F.cross_entropy(lg.float().reshape(-1, lg.shape[-1]), tt[:, r].reshape(-1))
        mse = F.mse_loss(zg, zt[:, r]) / zvar
        total = total + ce + mse_w * mse
        with torch.no_grad():
            parts[f"match{r + 2}"] = round((lg.argmax(-1) == tt[:, r]).all(-1).float().mean().item(), 4)
            parts[f"ce{r + 2}"] = round(ce.item(), 3)
    return total, parts


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--calm-repo", default="calm")
    ap.add_argument("--data", required=True)
    ap.add_argument("--init", required=True, help="Phase 8 look.pt (frozen backbone)")
    ap.add_argument("--out", default="phase10_out")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--context", type=int, default=512)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--pos-n", type=int, default=384, help="positions per batch the heads train on")
    ap.add_argument("--hours", type=float, default=0)
    ap.add_argument("--steps", type=int, default=20000, help="used if --hours is 0")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--mse-weight", type=float, default=0.1)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--save-minutes", type=float, default=20)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    dev = args.device

    m = load_calm(args.calm_repo, dev, torch.float32)
    look = Lookahead(m, layers=args.layers).to(dev)
    look_st, calm_st = load_heads(args.init, dev)
    assert not calm_st, "Phase 10 starts from Phase 8's heads (frozen CALM-M), not 8B's"
    look.load_state_dict(look_st)
    params = [q for n, q in look.named_parameters() if not n.startswith("sanity")]
    for q in look.sanity.parameters():
        q.requires_grad_(False)
    opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=dev.startswith("cuda"))
    data = Windows(args.data, args.context + 16, args.batch, args.seed)
    os.makedirs(args.out, exist_ok=True)
    ckpt = os.path.join(args.out, "ckpt_look.pt")
    step, total, log = 0, args.steps, []
    if os.path.exists(ckpt):
        c = torch.load(ckpt, map_location=dev, weights_only=False)
        look.load_state_dict(c["look"]); opt.load_state_dict(c["opt"]); scaler.load_state_dict(c["scaler"])
        step, total, log = c["step"], c["total"], c["log"]
        data.rng = np.random.default_rng(args.seed + step)
        print(f"Resumed at step {step}/{total}", flush=True)
    t0, s0, last_save, window, bad = time.time(), step, time.time(), [], 0
    fixed = bool(os.path.exists(ckpt) or not args.hours)
    pos_n = args.pos_n
    print(f"device: {dev}; self-distillation: {sum(q.numel() for q in params) / 1e6:.1f}M trainable parameters, CALM-M frozen", flush=True)
    while step < total:
        if not fixed and step == s0 + 30:
            total = max(step + 1, int(args.hours * 3600 / ((time.time() - t0) / 30)))
            fixed = True
            print(f"--hours {args.hours}: {total} steps", flush=True)
        lr = args.lr * min(1, (step + 1) / args.warmup) * 0.5 * (1 + math.cos(math.pi * min(1, step / max(total, 1))))
        for g in opt.param_groups:
            g["lr"] = lr
        x = data.train().to(dev)
        try:
            loss, parts = loss_fn(look, m, x, pos_n, args.mse_weight, torch.float16)
            opt.zero_grad(set_to_none=True)
            if torch.isfinite(loss):
                scaler.scale(loss).backward()
        except torch.cuda.OutOfMemoryError:
            opt.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            pos_n //= 2
            print(f"out of GPU memory: now {pos_n} positions per batch", flush=True)
            if pos_n < 16:
                raise
            continue
        if not torch.isfinite(loss):
            bad += 1
            print(f"skipped a batch with non-finite loss at step {step} ({bad} in a row)", flush=True)
            if bad >= 20:
                raise FloatingPointError("20 non-finite losses in a row")
            continue
        bad = 0
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt); scaler.update()
        step += 1
        window.append(parts)
        if step % args.log_every == 0 or step == total:
            avg = {k: round(float(np.mean([w[k] for w in window])), 4) for k in window[0]}
            print(f"step {step}/{total}  {avg}  lr {lr:.2e}  {(time.time() - t0) / max(step - s0, 1):.2f}s/step", flush=True)
            log.append({"step": step, **avg})
            window = []
        if time.time() - last_save > args.save_minutes * 60 or step == total:
            torch.save({"look": look.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                        "step": step, "total": total, "log": log}, ckpt)
            last_save = time.time()
    torch.save({"look": look.state_dict(), "calm": {}}, os.path.join(args.out, "look.pt"))
    json.dump({"args": vars(args), "log": log}, open(os.path.join(args.out, "log_phase10.json"), "w"))
    print("saved", os.path.join(args.out, "look.pt"), flush=True)


if __name__ == "__main__":
    main()
