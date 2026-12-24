"""Phase 6: a small CALM-style generator, fixed K=4 vs draft-and-check (16 with 8-token fallback).

Frozen autoencoders turn text into latent vectors; a causal transformer reads the chunks so far
and an energy-score head samples the next latent, as in CALM (Shao et al., 2025). Two modes:

  fixed4   one step = one 4-token chunk (the CALM baseline)
  draft16  the backbone runs over 8-token chunks and has two heads: a 16-token head (draft)
           and an 8-token head (fallback). One backbone pass drafts 16 tokens; each 8-token
           half the decoder is unsure about is replaced (first half: by the 8-token head
           from the same pass; second half: dropped, and the next pass starts there).
           So every backbone pass yields 8 or 16 tokens.

  python phase6_generator.py train --mode fixed4  --data tokens.bin --ae4 released --out out4
  python phase6_generator.py train --mode draft16 --data tokens.bin --ae16 ae_k16.pt --ae8 ae_k8.pt --out out16
  python phase6_generator.py eval  --mode draft16 --data tokens.bin ... --ckpt out16/gen_draft16.pt

Eval (held-out end of the token file, as in Phase 4): from a true prefix, each model writes the
next 16 tokens twice with its own procedure; BrierLM = 100 x geometric mean of Brier-1..4 over
those 16 tokens, following CALM's definition (two-sample unbiased Brier estimate per n-gram).
Steps = backbone passes per 16 tokens. draft16 is reported for several confidence thresholds;
threshold > 1 always falls back, which turns the same model into a fixed K=8 generator.
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from phase4_train_ae import Autoencoder, VOCAB, VAL_TOKENS


# ------------------------------------------------------------------ autoencoders

def load_ae(spec, k):
    if spec == "released":
        from phase4_eval import load_released_k4
        m = load_released_k4()
    else:
        m = Autoencoder(k)
        m.load_state_dict({a: v.float() for a, v in torch.load(spec, map_location="cpu").items()})
    for p in m.parameters():
        p.requires_grad_(False)
    return m.eval()


# ------------------------------------------------------------------ generator

class EnergyHead(nn.Module):
    """Maps (hidden state, noise) to a latent sample; trained with the energy score."""
    def __init__(self, d, latent=128, hidden=1024, layers=3):
        super().__init__()
        self.latent = latent
        self.inp = nn.Linear(d + latent, hidden)
        self.blocks = nn.ModuleList([nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, hidden), nn.SiLU(),
                                                   nn.Linear(hidden, hidden)) for _ in range(layers)])
        self.out = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, latent))

    def forward(self, h, n):                         # h [..., d] -> samples [..., n, latent]
        h = h.unsqueeze(-2).expand(*h.shape[:-1], n, h.shape[-1])
        x = self.inp(torch.cat([h, torch.randn(*h.shape[:-1], self.latent, device=h.device, dtype=h.dtype)], -1))
        for b in self.blocks:
            x = x + b(x)
        return self.out(x)


def energy_score(samples, target):
    """samples [..., n, L], target [..., L]: E|X - y| - 0.5 E|X - X'| (proper scoring rule, lower is better)."""
    n = samples.shape[-2]
    fit = (samples - target.unsqueeze(-2)).float().norm(dim=-1).mean(-1)
    pair = torch.cdist(samples.float(), samples.float()).sum((-1, -2)) / (n * (n - 1))
    return (fit - 0.5 * pair).mean()


class Generator(nn.Module):
    def __init__(self, mode, embed, d=512, layers=8, heads=8, max_chunks=256, calm_inp=False, head_hidden=1024):
        super().__init__()
        self.mode = mode
        self.step = 4 if mode == "fixed4" else 8                  # tokens per backbone position
        self.embed = embed                                        # frozen token embedding (from an autoencoder)
        e = self.step * embed.weight.shape[1]
        # CALM's embed_proj: Linear -> SiLU -> Linear -> LayerNorm (option), else one Linear (pilot default)
        self.inp = nn.Sequential(nn.Linear(e, 2 * d), nn.SiLU(), nn.Linear(2 * d, d), nn.LayerNorm(d)) if calm_inp else nn.Linear(e, d)
        self.register_buffer("z_scale", torch.ones(()))          # latent scale; 1 = no normalization
        self.pos = nn.Embedding(max_chunks, d)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, activation="gelu", batch_first=True, norm_first=True)
        self.body = nn.TransformerEncoder(layer, layers)
        self.norm = nn.LayerNorm(d)
        if mode == "fixed4":
            self.head4 = EnergyHead(d, hidden=head_hidden)
        else:
            self.head8, self.head16 = EnergyHead(d, hidden=head_hidden), EnergyHead(d, hidden=head_hidden)

    def hidden(self, tokens):                                     # tokens [B, T] (T multiple of step) -> [B, T/step, d]
        b, t = tokens.shape
        e = self.embed(tokens).reshape(b, t // self.step, -1)
        x = self.inp(e) + self.pos(torch.arange(t // self.step, device=tokens.device))
        mask = torch.triu(torch.full((x.shape[1], x.shape[1]), float("-inf"), device=x.device), 1)
        return self.norm(self.body(x, mask=mask, is_causal=True))


def latents(ae, chunks, sample=True, scale=1.0):
    """Posterior sample (or mean), divided by `scale` so the generator works on unit-sized vectors."""
    mean, log_std = ae.encode(chunks)
    z = mean + log_std.exp() * torch.randn_like(mean) if sample else mean
    return z / scale


@torch.no_grad()
def skill(loss_model, z, n):
    """1 - ES(model) / ES(guessing): the guess uses n random targets from elsewhere in the batch as its samples.
    0 = no better than knowing what vectors look like in general; 1 = perfect. Comparable across settings."""
    flat = z.reshape(-1, z.shape[-1])
    guess = flat[torch.randint(0, len(flat), (*z.shape[:-1], n), device=z.device)]
    return 1 - loss_model / energy_score(guess, z).item()


def train_loss(gen, aes, tokens, n_samples):
    """tokens [B, T + 16]: the model reads the first T tokens; position i predicts what follows chunk i."""
    b, t16 = tokens.shape
    t = t16 - 16
    h = gen.hidden(tokens[:, :t])                                 # [B, P, d], P = t / step
    p = h.shape[1]
    s = gen.step
    nxt = lambda k: tokens.unfold(1, k, s)[:, 1:p + 1]            # chunk of k tokens starting right after position i
    if gen.mode == "fixed4":
        with torch.no_grad():
            z = latents(aes[4], nxt(4).reshape(-1, 4), scale=gen.z_scale).view(b, p, -1)
        l4 = energy_score(gen.head4(h, n_samples), z)
        return l4, {"skill4": round(skill(l4.item(), z, n_samples), 4)}
    with torch.no_grad():
        z8 = latents(aes[8], nxt(8).reshape(-1, 8), scale=gen.z_scale8).view(b, p, -1)
        z16 = latents(aes[16], nxt(16).reshape(-1, 16), scale=gen.z_scale).view(b, p, -1)
    l8 = energy_score(gen.head8(h, n_samples), z8)
    l16 = energy_score(gen.head16(h, n_samples), z16)
    return l8 + l16, {"es8": l8.item(), "es16": l16.item(),
                      "skill8": round(skill(l8.item(), z8, n_samples), 4), "skill16": round(skill(l16.item(), z16, n_samples), 4)}


# ------------------------------------------------------------------ data

class Windows:
    def __init__(self, path, length, batch, seed):
        self.data = np.memmap(path, dtype=np.uint32, mode="r")
        self.train_end = len(self.data) - min(VAL_TOKENS, len(self.data) // 10)
        self.length, self.batch = length, batch
        self.rng = np.random.default_rng(seed)

    def train(self):
        s = self.rng.integers(0, self.train_end - self.length, self.batch)
        x = self.data[s[:, None] + np.arange(self.length)[None]].astype(np.int64)
        if x.max() >= VOCAB:
            raise ValueError(f"token id {x.max()} >= vocabulary size {VOCAB}")
        return torch.from_numpy(x)

    def val_starts(self, n, context):
        rng = np.random.default_rng(1234)
        return rng.integers(self.train_end, len(self.data) - context - 16, n)


# ------------------------------------------------------------------ generation

@torch.no_grad()
def decode(ae, z):
    logits = ae.decode(z).float()
    p = logits.softmax(-1)
    return logits.argmax(-1), p.max(-1).values


@torch.no_grad()
def write16(gen, aes, prefix, t):
    """Write 16 tokens after each prefix (batch [B, T]); returns tokens [B, 16] and backbone passes [B]."""
    b = prefix.shape[0]
    out = [[] for _ in range(b)]
    passes = torch.zeros(b, dtype=torch.long)
    ctx = [prefix[i] for i in range(b)]
    while True:
        todo = [i for i in range(b) if len(out[i]) < 16]
        if not todo:
            break
        # all prefixes in `todo` have equal length only at the start; run them one length-group at a time
        groups = {}
        for i in todo:
            groups.setdefault(len(ctx[i]), []).append(i)
        for _, ids in groups.items():
            x = torch.stack([ctx[i] for i in ids])
            keep = x.shape[1] // gen.step * gen.step
            h = gen.hidden(x[:, x.shape[1] - keep:][:, -gen.pos.num_embeddings * gen.step:])[:, -1]
            if gen.mode == "fixed4":
                new = [decode(aes[4], gen.head4(h, 1)[:, 0] * gen.z_scale)[0]]
            else:
                tok16, c16 = decode(aes[16], gen.head16(h, 1)[:, 0] * gen.z_scale)
                tok8, _ = decode(aes[8], gen.head8(h, 1)[:, 0] * gen.z_scale8)
                ok1 = c16[:, :8].min(-1).values >= t
                ok2 = c16[:, 8:].min(-1).values >= t
                new = []
                for j in range(len(ids)):
                    if ok1[j] and ok2[j]:
                        new.append(tok16[j])
                    elif ok1[j]:
                        new.append(tok16[j, :8])
                    else:
                        new.append(tok8[j])
            for j, i in enumerate(ids):
                piece = new[0][j] if gen.mode == "fixed4" else new[j]
                need = 16 - len(out[i])
                out[i].extend(piece[:need].tolist())
                ctx[i] = torch.cat([ctx[i], piece.to(ctx[i].device)])
                passes[i] += 1
    return torch.tensor(out), passes


def brier_parts(a, b, y):
    """Per position: two-sample Brier estimate for n = 1..4, averaged over the n-grams in its 16 tokens -> [N, 4]."""
    cols = []
    for n in range(1, 5):
        wa, wb, wy = (v.unfold(1, n, 1) for v in (a, b, y))
        cols.append(((wa == wy).all(-1).float() + (wb == wy).all(-1).float() - (wa == wb).all(-1).float()).mean(-1))
    return torch.stack(cols, -1)


def brier_lm_from(parts):
    """CALM's BrierLM: 100 x geometric mean of Brier-1..4."""
    m = parts.mean(0).clamp(min=1e-9)
    return 100 * m.log().mean().exp().item(), m.tolist()


def brier_lm(a, b, y):
    return brier_lm_from(brier_parts(a, b, y))


@torch.no_grad()
def evaluate(gen, aes, data, args, dev, thresholds):
    gen.eval()
    starts = data.val_starts(args.eval_n, args.context)
    res = []
    for t in thresholds if gen.mode == "draft16" else [None]:
        A, B, Y, P = [], [], [], []
        for i in range(0, len(starts), args.eval_batch):
            s = starts[i:i + args.eval_batch]
            w = torch.from_numpy(data.data[s[:, None] + np.arange(args.context + 16)[None]].astype(np.int64)).to(dev)
            pre, y = w[:, :args.context], w[:, args.context:]
            a, pa = write16(gen, aes, pre, t)
            b, pb = write16(gen, aes, pre, t)
            A.append(a); B.append(b); Y.append(y.cpu()); P.append(torch.cat([pa, pb]).float())
        a, b, y, p = torch.cat(A), torch.cat(B), torch.cat(Y), torch.cat(P)
        per = brier_parts(a, b, y)
        score, parts = brier_lm_from(per)
        res.append({"threshold": t, "brierlm": score, "brier_1_4": parts, "tokens_per_pass": 16 / p.mean().item(),
                    "token_acc": (a == y).float().mean().item(),
                    "per_position_brier": per.tolist(), "per_position_passes": (p[:len(a)] + p[len(a):]).div(2).tolist()})
    gen.train()
    return res


# ------------------------------------------------------------------ main

def build(args, dev):
    aes = {}
    if args.mode == "fixed4":
        aes[4] = load_ae(args.ae4, 4).to(dev)
        embed = aes[4].embed
    else:
        aes[8], aes[16] = load_ae(args.ae8, 8).to(dev), load_ae(args.ae16, 16).to(dev)
        embed = aes[8].embed
    gen = Generator(args.mode, embed, args.d, args.layers, args.heads, args.context // (4 if args.mode == "fixed4" else 8),
                    calm_inp=args.calm_inp, head_hidden=args.head_hidden).to(dev)
    gen.register_buffer("z_scale8", torch.ones((), device=dev))
    return gen, aes


@torch.no_grad()
def set_latent_scale(gen, aes, data, dev):
    """--norm-latents: divide targets by their average norm / sqrt(dim), measured once on 64 training windows."""
    x = data.train()[:64].to(dev)
    def rms(ae, k):
        z = latents(ae, x[:, :x.shape[1] // k * k].reshape(-1, k))
        return z.pow(2).mean().sqrt()
    if gen.mode == "fixed4":
        gen.z_scale.fill_(rms(aes[4], 4))
    else:
        gen.z_scale.fill_(rms(aes[16], 16)); gen.z_scale8.fill_(rms(aes[8], 8))
    print(f"latent scale: {gen.z_scale.item():.3f}" + ("" if gen.mode == "fixed4" else f", K=8 {gen.z_scale8.item():.3f}"), flush=True)


def train(args):
    dev = args.device
    torch.manual_seed(args.seed)
    gen, aes = build(args, dev)
    params = [p for n, p in gen.named_parameters() if p.requires_grad and not n.startswith("embed.")]
    print(f"{args.mode}: {sum(p.numel() for p in params) / 1e6:.1f}M trainable parameters", flush=True)
    opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1)
    use_amp = dev.startswith("cuda")
    bf16 = use_amp and torch.cuda.get_device_capability()[0] >= 8
    amp_dtype = torch.bfloat16 if bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and not bf16)
    data = Windows(args.data, args.context + 16, args.batch, args.seed)
    if args.norm_latents:
        set_latent_scale(gen, aes, data, dev)
    tokens_per_step = args.batch * args.context * args.accum
    total = math.ceil(args.tokens / tokens_per_step)   # replaced after 30 steps when --hours is set
    os.makedirs(args.out, exist_ok=True)
    ckpt = os.path.join(args.out, f"ckpt_{args.mode}.pt")
    step, log = 0, []
    if os.path.exists(ckpt):
        st = torch.load(ckpt, map_location=dev, weights_only=False)
        gen.load_state_dict(st["gen"]); opt.load_state_dict(st["opt"]); scaler.load_state_dict(st["scaler"])
        step, log = st["step"], st["log"]
        total = st.get("total", total)
        data.rng = np.random.default_rng(args.seed + step)
        print(f"Resumed at step {step}", flush=True)
    t0, last_save, s0 = time.time(), time.time(), step
    window = []                                              # losses since the last log line (one batch is noisy)
    fixed_total = os.path.exists(ckpt) and args.hours
    while step < total:
        if args.hours and not fixed_total and step == s0 + 30:
            per_step = (time.time() - t0) / 30
            total = max(step + 1, int(args.hours * 3600 / per_step))
            fixed_total = True
            print(f"--hours {args.hours}: {per_step:.2f} s/step -> {total} steps, {total * tokens_per_step / 1e6:.0f}M tokens", flush=True)
        lr = args.lr * min(1, (step + 1) / args.warmup) * 0.5 * (1 + math.cos(math.pi * min(1, step / total)))
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        for _ in range(args.accum):
            x = data.train().to(dev)
            with torch.autocast(dev.split(":")[0], dtype=amp_dtype, enabled=use_amp):
                loss, parts = train_loss(gen, aes, x, args.samples)
            scaler.scale(loss / args.accum).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt); scaler.update()
        step += 1
        window.append((loss.item(), parts))
        if step % args.log_every == 0 or step == total:
            el = time.time() - t0
            avg = float(np.mean([w[0] for w in window]))
            pavg = {k: round(float(np.mean([w[1][k] for w in window])), 4) for k in window[-1][1]}
            print(f"step {step}/{total}  mean loss {avg:.4f} {pavg}  lr {lr:.2e}  "
                  f"{(step - s0) * tokens_per_step / max(el, 1e-9) / 1e3:.1f}k tok/s", flush=True)
            log.append({"step": step, "loss": avg, **pavg})
            window = []
        if time.time() - last_save > args.save_minutes * 60 or step == total:
            torch.save({"gen": gen.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                        "step": step, "log": log, "total": total}, ckpt)
            last_save = time.time()
    torch.save({k: v.half() for k, v in gen.state_dict().items() if not k.startswith("embed.")},
               os.path.join(args.out, f"gen_{args.mode}.pt"))
    res = evaluate(gen, aes, data, args, dev, args.thresholds)
    json.dump({"args": vars(args), "eval": res, "log": log}, open(os.path.join(args.out, f"metrics_{args.mode}.json"), "w"), indent=1)
    for r in res:
        print("EVAL", json.dumps({k: v for k, v in r.items() if not k.startswith("per_")}), flush=True)


def eval_only(args):
    dev = args.device
    gen, aes = build(args, dev)
    gen.load_state_dict({k: v.float() for k, v in torch.load(args.ckpt, map_location=dev).items()}, strict=False)
    data = Windows(args.data, args.context + 16, 1, 0)
    res = evaluate(gen, aes, data, args, dev, args.thresholds)
    json.dump(res, open(os.path.join(args.out, f"eval_{args.mode}.json"), "w"))
    for r in res:
        print("EVAL", json.dumps({k: v for k, v in r.items() if not k.startswith("per_")}), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["train", "eval"])
    ap.add_argument("--mode", choices=["fixed4", "draft16"], required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--ae4", default="released")
    ap.add_argument("--ae8", default="ae_k8.pt")
    ap.add_argument("--ae16", default="ae_k16.pt")
    ap.add_argument("--out", default="phase6_out")
    ap.add_argument("--ckpt")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--d", type=int, default=512)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--context", type=int, default=512, help="tokens the model reads (multiple of 16)")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--tokens", type=float, default=1e9)
    ap.add_argument("--hours", type=float, default=0, help="if set, train for about this long instead of --tokens")
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--samples", type=int, default=8, help="head samples per position for the energy score")
    ap.add_argument("--calm-inp", action="store_true", help="CALM's input projection (MLP + LayerNorm) instead of one Linear")
    ap.add_argument("--norm-latents", action="store_true", help="scale target latents to unit RMS")
    ap.add_argument("--head-hidden", type=int, default=1024, help="width of the energy head")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--save-minutes", type=float, default=20)
    ap.add_argument("--eval-n", type=int, default=2000)
    ap.add_argument("--eval-batch", type=int, default=64)
    ap.add_argument("--thresholds", type=float, nargs="+", default=[0.0, 0.3, 0.5, 0.7, 0.9, 1.01])
    args = ap.parse_args()
    assert args.context % 16 == 0
    (train if args.cmd == "train" else eval_only)(args)


if __name__ == "__main__":
    main()
