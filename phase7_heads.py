"""Phase 7: draft heads on a frozen CALM-M (rules: PREREGISTRATION_PHASE7.md).

CALM-M's transformer stays frozen. Two new energy-score heads read its hidden state at each 4-token
position: a 16-token head (draft, our K=16 autoencoder) and an 8-token head (fallback, our K=8).
Baseline = CALM-M itself (its own head, released K=4 autoencoder): 4 tokens per backbone pass.
draft16: one pass drafts 16 tokens; each 8-token half the decoder is unsure about is not used
(first half -> the 8-token head from the same pass; second half -> the next pass starts there).

  python phase7_heads.py train --calm-repo calm --data /tmp/fineweb_tokens.bin --ae8 ae_k8.pt --ae16 ae_k16.pt --hours 8
  python phase7_heads.py eval  --calm-repo calm --data ... --ae8 ... --ae16 ... --ckpt phase7_out/heads.pt
Needs transformers < 4.50 (CALM's code), like Phase 3.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

from phase6_generator import EnergyHead, energy_score, skill, load_ae, Windows, brier_parts, brier_lm_from


def load_calm(repo, dev, dtype):
    sys.path.insert(0, os.path.abspath(repo))
    from models.configuration_calm import CALMConfig
    from models.modeling_energy import EnergyTransformer
    cfg = CALMConfig.from_pretrained("cccczshao/CALM-M")
    cfg.ae_path = "cccczshao/CALM-Autoencoder"
    m = EnergyTransformer.from_pretrained("cccczshao/CALM-M", config=cfg, torch_dtype=torch.float32)
    m.ae_model.decoder.lm_head_weight = m.ae_model.encoder.embed_tokens.weight
    for p in m.parameters():
        p.requires_grad_(False)
    return m.to(dev, dtype).eval()


def backbone(m, ids):
    """ids [B, T] (T multiple of 4) -> hidden [B, T/4, H]; position i has read chunks 0..i."""
    b, t = ids.shape
    e = m.transformer.embed_tokens(ids).reshape(b, t // 4, -1)
    return m.transformer(inputs_embeds=m.embed_proj(e))[0]


class Heads(torch.nn.Module):
    def __init__(self, d, hidden):
        super().__init__()
        self.head8, self.head16 = EnergyHead(d, hidden=hidden), EnergyHead(d, hidden=hidden)


def latents(ae, chunks):
    mean, log_std = ae.encode(chunks)
    return mean + log_std.exp() * torch.randn_like(mean)


def loss_fn(heads, m, aes, x, n_samples, amp_dtype):
    """x [B, T+16]: backbone reads T tokens; position i predicts the 8/16 tokens starting at 4(i+1)."""
    b, t = x.shape[0], x.shape[1] - 16
    with torch.no_grad():
        h = backbone(m, x[:, :t]).float()
        p = h.shape[1]
        z8 = latents(aes[8], x.unfold(1, 8, 4)[:, 1:p + 1].reshape(-1, 8)).view(b, p, -1).float()
        z16 = latents(aes[16], x.unfold(1, 16, 4)[:, 1:p + 1].reshape(-1, 16)).view(b, p, -1).float()
    with torch.autocast(x.device.type, dtype=amp_dtype, enabled=x.device.type == "cuda"):
        l8 = energy_score(heads.head8(h, n_samples), z8)
        l16 = energy_score(heads.head16(h, n_samples), z16)
    return l8 + l16, {"es8": round(l8.item(), 4), "es16": round(l16.item(), 4),
                      "skill8": round(skill(l8.item(), z8, n_samples), 4), "skill16": round(skill(l16.item(), z16, n_samples), 4)}


@torch.no_grad()
def decode(ae, z):
    logits = ae.decode(z).float()
    return logits.argmax(-1), logits.softmax(-1).max(-1).values


@torch.no_grad()
def calm_decode(m, z):
    return m.ae_model.decoder(latent_states=z.unsqueeze(1).to(next(m.parameters()).dtype)).reshape(len(z), 4, -1).argmax(-1)


@torch.no_grad()
def write16(m, heads, aes, prefix, mode, t, context):
    """Write 16 tokens after each prefix [B, T]. mode 'calm' (baseline) or 'draft'. Returns tokens [B, 16], passes [B]."""
    b = prefix.shape[0]
    out = [[] for _ in range(b)]
    ctx = [prefix[i] for i in range(b)]
    passes = torch.zeros(b, dtype=torch.long)
    while True:
        todo = [i for i in range(b) if len(out[i]) < 16]
        if not todo:
            break
        groups = {}
        for i in todo:
            groups.setdefault(len(ctx[i]), []).append(i)
        for _, ids in groups.items():
            x = torch.stack([ctx[i][-context:] for i in ids])
            h = backbone(m, x)[:, -1]
            if mode == "calm":
                z = m.generative_head.sample(h)
                new = list(calm_decode(m, z.float()))
            else:
                hf = h.float()
                tok16, c16 = decode(aes[16], heads.head16(hf, 1)[:, 0])
                tok8, _ = decode(aes[8], heads.head8(hf, 1)[:, 0])
                ok1 = c16[:, :8].min(-1).values >= t
                ok2 = c16[:, 8:].min(-1).values >= t
                new = [tok16[j] if ok1[j] and ok2[j] else tok16[j, :8] if ok1[j] else tok8[j] for j in range(len(ids))]
            for j, i in enumerate(ids):
                piece = new[j]
                out[i].extend(piece[:16 - len(out[i])].tolist())
                ctx[i] = torch.cat([ctx[i], piece.to(ctx[i].device)])
                passes[i] += 1
    return torch.tensor(out), passes


@torch.no_grad()
def evaluate(m, heads, aes, data, args, dev):
    heads.eval()
    starts = data.val_starts(args.eval_n, args.context)
    runs = [("calm", None)] + [("draft", t) for t in args.thresholds]
    res = []
    for mode, t in runs:
        A, B, Y, P = [], [], [], []
        for i in range(0, len(starts), args.eval_batch):
            s = starts[i:i + args.eval_batch]
            w = torch.from_numpy(data.data[s[:, None] + np.arange(args.context + 16)[None]].astype(np.int64)).to(dev)
            pre, y = w[:, :args.context], w[:, args.context:]
            a, pa = write16(m, heads, aes, pre, mode, t, args.context)
            bb, pb = write16(m, heads, aes, pre, mode, t, args.context)
            A.append(a); B.append(bb); Y.append(y.cpu()); P.append(((pa + pb) / 2).float())
        a, bb, y, p = torch.cat(A), torch.cat(B), torch.cat(Y), torch.cat(P)
        per = brier_parts(a, bb, y)
        score, parts = brier_lm_from(per)
        r = {"model": "CALM-M (fixed K=4)" if mode == "calm" else "draft16", "threshold": t, "brierlm": score,
             "brier_1_4": parts, "tokens_per_pass": 16 / p.mean().item(), "token_acc": (a == y).float().mean().item(),
             "per_position_brier": per.tolist(), "per_position_passes": p.tolist()}
        print("EVAL", json.dumps({k: v for k, v in r.items() if not k.startswith("per_")}), flush=True)
        res.append(r)
    heads.train()
    return res


def setup(args):
    dev = args.device
    # CALM-M overflows in float16 (all losses NaN on a T4), so it runs in float32, as in Phase 3
    m = load_calm(args.calm_repo, dev, torch.float32)
    aes = {8: load_ae(args.ae8, 8).to(dev), 16: load_ae(args.ae16, 16).to(dev)}
    heads = Heads(m.config.hidden_size, args.head_hidden).to(dev)
    return m, aes, heads


def train(args):
    torch.manual_seed(args.seed)
    dev = args.device
    m, aes, heads = setup(args)
    print(f"heads: {sum(p.numel() for p in heads.parameters()) / 1e6:.1f}M trainable parameters (CALM-M frozen)", flush=True)
    opt = torch.optim.AdamW(heads.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1)
    amp_dtype = torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=dev.startswith("cuda"))
    data = Windows(args.data, args.context + 16, args.batch, args.seed)
    os.makedirs(args.out, exist_ok=True)
    ckpt = os.path.join(args.out, "ckpt_heads.pt")
    step, total, log = 0, math.ceil(args.tokens / (args.batch * args.context)), []
    if os.path.exists(ckpt):
        st = torch.load(ckpt, map_location=dev, weights_only=False)
        heads.load_state_dict(st["heads"]); opt.load_state_dict(st["opt"]); scaler.load_state_dict(st["scaler"])
        step, total, log = st["step"], st["total"], st["log"]
        data.rng = np.random.default_rng(args.seed + step)
        print(f"Resumed at step {step}/{total}", flush=True)
    t0, s0, last_save, fixed, window = time.time(), step, time.time(), bool(os.path.exists(ckpt) or not args.hours), []
    while step < total:
        if not fixed and step == s0 + 30:
            total = max(step + 1, int(args.hours * 3600 / ((time.time() - t0) / 30)))
            fixed = True
            print(f"--hours {args.hours}: {total} steps, {total * args.batch * args.context / 1e6:.0f}M tokens", flush=True)
        lr = args.lr * min(1, (step + 1) / args.warmup) * 0.5 * (1 + math.cos(math.pi * min(1, step / max(total, 1))))
        for g in opt.param_groups:
            g["lr"] = lr
        x = data.train().to(dev)
        loss, parts = loss_fn(heads, m, aes, x, args.samples, amp_dtype)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss at step {step}: {parts}")
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(heads.parameters(), 1.0)
        scaler.step(opt); scaler.update()
        step += 1
        window.append(parts)
        if step % args.log_every == 0 or step == total:
            avg = {k: round(float(np.mean([w[k] for w in window])), 4) for k in window[0]}
            print(f"step {step}/{total}  {avg}  lr {lr:.2e}  "
                  f"{(step - s0) * args.batch * args.context / max(time.time() - t0, 1e-9) / 1e3:.1f}k tok/s", flush=True)
            log.append({"step": step, **avg})
            window = []
        if time.time() - last_save > args.save_minutes * 60 or step == total:
            torch.save({"heads": heads.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                        "step": step, "total": total, "log": log}, ckpt)
            last_save = time.time()
    torch.save(heads.state_dict(), os.path.join(args.out, "heads.pt"))
    res = evaluate(m, heads, aes, data, args, dev)
    json.dump({"args": vars(args), "eval": res, "log": log}, open(os.path.join(args.out, "metrics_phase7.json"), "w"))


def eval_only(args):
    m, aes, heads = setup(args)
    heads.load_state_dict(torch.load(args.ckpt, map_location=args.device))
    data = Windows(args.data, args.context + 16, 1, 0)
    res = evaluate(m, heads, aes, data, args, args.device)
    json.dump({"args": vars(args), "eval": res}, open(os.path.join(args.out, "metrics_phase7.json"), "w"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["train", "eval"])
    ap.add_argument("--calm-repo", default="calm")
    ap.add_argument("--data", required=True)
    ap.add_argument("--ae8", default="ae_k8.pt")
    ap.add_argument("--ae16", default="ae_k16.pt")
    ap.add_argument("--out", default="phase7_out")
    ap.add_argument("--ckpt")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--context", type=int, default=512)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--tokens", type=float, default=1e9)
    ap.add_argument("--hours", type=float, default=0)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--head-hidden", type=int, default=1024)
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--save-minutes", type=float, default=20)
    ap.add_argument("--eval-n", type=int, default=1000)
    ap.add_argument("--eval-batch", type=int, default=32)
    ap.add_argument("--thresholds", type=float, nargs="+", default=[0.0, 0.3, 0.5, 0.7, 0.9, 1.01])
    args = ap.parse_args()
    assert args.context % 16 == 0
    (train if args.cmd == "train" else eval_only)(args)


if __name__ == "__main__":
    main()
