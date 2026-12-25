"""Phase 8: lookahead heads in CALM's own vector space (rules: PREREGISTRATION_PHASE8.md).

Phase 7 failed because a frozen CALM-M could not predict vectors of *our* autoencoders. Phase 8 stays in
CALM's own space: every vector is a released K=4 latent, decoded by the released decoder.

One backbone pass at position i:
  1. CALM-M's own head writes chunk i+1 (4 tokens), exactly as CALM-M does. Always kept.
  2. A small causal "lookahead trunk" reads [h_i, emb(chunk i+1), emb(chunk i+2), ...] and a trainable copy
     of CALM-M's head turns its outputs into guesses for chunks i+2, i+3, i+4.
  3. Each guessed chunk is kept only if the decoder is confident about all 4 of its tokens (min prob >= t);
     the first unsure chunk and everything after it are dropped, and the next backbone pass starts there.
So a pass writes 4 to 16 tokens, and t = 1.01 is exactly CALM-M.

Also trained, not used for generation: a fresh energy head on h_i -> chunk i+1 (sanity check of the
training recipe against CALM-M's own head, which scores skill 0.049).

  python phase8_lookahead.py train --calm-repo calm --data /tmp/fineweb_tokens.bin --hours 8
  python phase8_lookahead.py eval  --calm-repo calm --data /tmp/fineweb_tokens.bin --ckpt phase8_out/look.pt
Needs transformers < 4.50 (CALM's code), like Phases 3 and 7.
"""
import argparse
import copy
import json
import math
import os
import time

import numpy as np
import torch
from torch import nn

from phase6_generator import EnergyHead, energy_score, skill, Windows, brier_parts, brier_lm_from
from phase7_heads import load_calm, backbone

LOOK = 3                       # guessed chunks per pass (chunks i+2 .. i+4)


class Lookahead(nn.Module):
    def __init__(self, m, layers=3, look=LOOK):
        super().__init__()
        d = m.config.hidden_size
        self.look = look
        layer = nn.TransformerEncoderLayer(d, 16, 4 * d, dropout=0.0, activation="gelu", batch_first=True, norm_first=True)
        self.trunk = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.pos = nn.Parameter(torch.zeros(look + 1, d))
        self.norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, d)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)   # at start: o = h (CALM's head on h)
        self.head = copy.deepcopy(m.generative_head).float()               # warm start from CALM-M's own head
        for p in self.head.parameters():
            p.requires_grad_(True)
        self.sanity = EnergyHead(d, hidden=1024)                          # fresh head: h_i -> chunk i+1

    def cond(self, h, e):
        """h [N, d], e [N, j, d] (embeddings of chunks i+1..i+j) -> [N, j, d]; output r predicts chunk i+r+2."""
        x = torch.cat([h[:, None], e], 1) + self.pos[: e.shape[1] + 1]
        mask = nn.Transformer.generate_square_subsequent_mask(x.shape[1], device=x.device, dtype=x.dtype)
        y = self.trunk(x, mask=mask, is_causal=True)[:, 1:]
        return h[:, None] + self.out(self.norm(y))

    def sample(self, o, n):
        """o [..., d] -> samples [..., n, L] from the (trainable copy of the) CALM head."""
        with torch.autocast(o.device.type, enabled=False):   # CALM's weights overflow in float16: keep the head in float32
            s = self.head.sample(o.float().unsqueeze(0).expand(n, *o.shape))
        return s.movedim(0, -2)


@torch.no_grad()
def chunk_embed(m, tok):
    """tok [N, 4] -> [N, d]: CALM-M's own input embedding of a 4-token chunk."""
    return m.embed_proj(m.transformer.embed_tokens(tok).reshape(len(tok), -1))


@torch.no_grad()
def calm_latents(m, chunks):
    """chunks [N, 4] -> posterior sample of the released autoencoder [N, L]."""
    lat = m.ae_model.encoder(input_ids=chunks).reshape(len(chunks), -1)
    mean, log_std = lat.float().chunk(2, -1)
    return mean + log_std.exp() * torch.randn_like(mean)


@torch.no_grad()
def calm_decode(m, z):
    """z [N, L] -> tokens [N, 4], min token probability per chunk [N]."""
    logits = m.ae_model.decoder(latent_states=z.unsqueeze(1).to(next(m.parameters()).dtype)).reshape(len(z), 4, -1).float()
    p = logits.softmax(-1)
    return p.argmax(-1), p.max(-1).values.min(-1).values


def loss_fn(look, m, x, n_samples, amp_dtype, frac=1.0, calm_check=False):
    """x [B, T+16]. Position i (read chunks 0..i) predicts chunks i+1 (sanity) and i+2..i+4 (lookahead).
    frac < 1: the heads train on a random share of the positions (memory); the backbone still reads them all."""
    b, t = x.shape[0], x.shape[1] - 16
    tuned = any(q.requires_grad for q in m.parameters())                    # Phase 8B: top layers + CALM head train
    with torch.set_grad_enabled(tuned):
        h = backbone(m, x[:, :t]).float()                                   # [B, P, d]; frozen layers build no graph
    with torch.no_grad():
        p = h.shape[1]
        ch = x.view(b, -1, 4)                                               # [B, P+4, 4]
        z = calm_latents(m, ch[:, 1:].reshape(-1, 4)).view(b, p + 3, -1)    # z[:, c-1] = chunk c
        e = chunk_embed(m, ch.reshape(-1, 4)).view(b, p + 4, -1).float()    # e[:, c]   = chunk c
        ein = torch.stack([e[:, r: r + p] for r in range(1, LOOK + 1)], 2)  # [B, P, LOOK, d]: chunks i+1..i+3
        tgt = torch.stack([z[:, k - 1: k - 1 + p] for k in range(1, LOOK + 2)], 2)  # [B, P, LOOK+1, L]: chunk i+k
        ein, tgt = ein.reshape(b * p, LOOK, -1), tgt.reshape(b * p, LOOK + 1, -1)
        keep = torch.randperm(b * p, device=x.device)[: max(1, int(b * p * frac))] if frac < 1 else None
    hs = h.reshape(b * p, -1)
    if keep is not None:
        hs, ein, tgt = hs[keep], ein[keep], tgt[keep]
    parts, total = {}, 0
    with torch.autocast(x.device.type, dtype=amp_dtype, enabled=x.device.type == "cuda"):
        o = look.cond(hs, ein)                                              # [N, LOOK, d]
        for r in range(LOOK):
            lk = energy_score(look.sample(o[:, r], n_samples), tgt[:, r + 1])
            total = total + lk
            parts[f"skill{r + 2}"] = round(skill(lk.item(), tgt[:, r + 1], n_samples), 4)
        ls = energy_score(look.sanity(hs, n_samples), tgt[:, 0])
        total = total + ls
        parts["skill1_ours"] = round(skill(ls.item(), tgt[:, 0], n_samples), 4)
    if tuned:      # keep CALM-M's own next-chunk prediction good while its top layers change
        lc = energy_score(m.generative_head.sample(hs.unsqueeze(0).expand(n_samples, *hs.shape)).movedim(0, -2).float(), tgt[:, 0])
        total = total + lc
        parts["skill1_calm"] = round(skill(lc.item(), tgt[:, 0], n_samples), 4)
    elif calm_check:
        with torch.no_grad():
            hc, tc = hs[:512], tgt[:512, 0]
            s = m.generative_head.sample(hc.unsqueeze(0).expand(n_samples, *hc.shape)).movedim(0, -2).float()
            parts["skill1_calm"] = round(skill(energy_score(s, tc).item(), tc, n_samples), 4)
    return total, parts


@torch.no_grad()
def write16(m, look, prefix, t, context):
    """Write 16 tokens after each prefix [B, T]. t = None: CALM-M alone. Returns tokens [B, 16], passes [B]."""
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
            h = backbone(m, x)[:, -1].float()
            tok, _ = calm_decode(m, m.generative_head.sample(h).float())
            pieces = [[tok[j]] for j in range(len(ids))]
            if t is not None:
                need = max(16 - len(out[i]) for i in ids)
                alive = torch.ones(len(ids), dtype=torch.bool, device=h.device)
                embs = [chunk_embed(m, tok).float()]
                for r in range(min(LOOK, (need - 1) // 4)):
                    o = look.cond(h, torch.stack(embs, 1))[:, -1]
                    g, conf = calm_decode(m, look.sample(o, 1)[:, 0])
                    alive &= conf >= t
                    for j in range(len(ids)):
                        if alive[j]:
                            pieces[j].append(g[j])
                    if not alive.any():
                        break
                    embs.append(chunk_embed(m, g).float())
            for j, i in enumerate(ids):
                piece = torch.cat(pieces[j])
                out[i].extend(piece[:16 - len(out[i])].tolist())
                ctx[i] = torch.cat([ctx[i], piece.to(ctx[i].device)])
                passes[i] += 1
    return torch.tensor(out), passes


@torch.no_grad()
def run_eval(m, m0, look, data, starts, ts, args, dev, tag):
    look.eval()
    res = []
    for t in ts:
        A, B, Y, P = [], [], [], []
        for i in range(0, len(starts), args.eval_batch):
            s = starts[i:i + args.eval_batch]
            w = torch.from_numpy(data.data[s[:, None] + np.arange(args.context + 16)[None]].astype(np.int64)).to(dev)
            pre, y = w[:, :args.context], w[:, args.context:]
            mm = m0 if t is None else m                                    # baseline = released CALM-M
            a, pa = write16(mm, look, pre, t, args.context)
            bb, pb = write16(mm, look, pre, t, args.context)
            A.append(a); B.append(bb); Y.append(y.cpu()); P.append(((pa + pb) / 2).float())
        a, bb, y, p = torch.cat(A), torch.cat(B), torch.cat(Y), torch.cat(P)
        per = brier_parts(a, bb, y)
        score, parts = brier_lm_from(per)
        r = {"set": tag, "model": "CALM-M (fixed K=4)" if t is None else "lookahead", "threshold": t, "brierlm": score,
             "brier_1_4": parts, "tokens_per_pass": 16 / p.mean().item(), "token_acc": (a == y).float().mean().item(),
             "per_position_brier": per.tolist(), "per_position_passes": p.tolist()}
        print("EVAL", json.dumps({k: v for k, v in r.items() if not k.startswith("per_")}), flush=True)
        res.append(r)
    look.train()
    return res


def evaluate(m, look, data, args, dev, m0=None):
    """Pre-registered: pick t on a tuning set, then test once on the Phase 7 held-out positions."""
    m0 = m if m0 is None else m0
    rng = np.random.default_rng(4321)
    tune = rng.integers(data.train_end, len(data.data) - args.context - 16, args.tune_n)
    tune_res = run_eval(m, m0, look, data, tune, [None] + args.grid, args, dev, "tune")
    base = tune_res[0]["brierlm"]
    ok = [r for r in tune_res[1:] if r["brierlm"] >= args.tune_ratio * base]
    chosen = min(ok, key=lambda r: r["threshold"])["threshold"] if ok else max(args.grid)
    print(f"CHOSEN t = {chosen} (tune: smallest t with BrierLM >= {args.tune_ratio} x CALM-M's {base:.3f})", flush=True)
    test = data.val_starts(args.eval_n, args.context)                    # seed 1234: the first 1000 are Phase 7's positions
    test_res = run_eval(m, m0, look, data, test, [None, chosen, 1.01, 0.0], args, dev, "test")
    return {"chosen_t": chosen, "tune": tune_res, "test": test_res}


def setup(args):
    m = load_calm(args.calm_repo, args.device, torch.float32)    # float32: CALM-M overflows in float16
    look = Lookahead(m, layers=args.layers).to(args.device)      # (its head copy is taken before any tuning)
    if args.unfreeze:
        for q in list(m.transformer.layers[-args.unfreeze:].parameters()) + list(m.transformer.norm.parameters()) \
                + list(m.generative_head.parameters()):
            q.requires_grad_(True)
    return m, look


def tuned_state(m):
    return {k: v for k, v in m.named_parameters() if v.requires_grad}


def load_tuned(m, st):
    m.load_state_dict({**m.state_dict(), **st})


def train(args):
    torch.manual_seed(args.seed)
    dev = args.device
    m, look = setup(args)
    n_tr = sum(p.numel() for p in look.parameters() if p.requires_grad)
    mt = [q for q in m.parameters() if q.requires_grad]
    print(f"lookahead: {n_tr / 1e6:.1f}M trainable parameters; CALM-M: "
          + (f"top {args.unfreeze} layers + head trainable ({sum(q.numel() for q in mt) / 1e6:.1f}M, lr x {args.backbone_lr_scale})" if mt else "frozen"), flush=True)
    groups = [{"params": [p for p in look.parameters() if p.requires_grad], "scale": 1.0}]
    if mt:
        groups.append({"params": mt, "scale": args.backbone_lr_scale})
    opt = torch.optim.AdamW(groups, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1)
    trainable = [q for g in groups for q in g["params"]]
    amp_dtype = torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=dev.startswith("cuda"))
    data = Windows(args.data, args.context + 16, args.batch, args.seed)
    os.makedirs(args.out, exist_ok=True)
    ckpt = os.path.join(args.out, "ckpt_look.pt")
    step, total, log = 0, math.ceil(args.tokens / (args.batch * args.context)), []
    if os.path.exists(ckpt):
        st = torch.load(ckpt, map_location=dev, weights_only=False)
        look.load_state_dict(st["look"]); load_tuned(m, st.get("calm", {})); opt.load_state_dict(st["opt"]); scaler.load_state_dict(st["scaler"])
        step, total, log = st["step"], st["total"], st["log"]
        data.rng = np.random.default_rng(args.seed + step)
        print(f"Resumed at step {step}/{total}", flush=True)
    t0, s0, last_save, fixed, window, bad = time.time(), step, time.time(), bool(os.path.exists(ckpt) or not args.hours), [], 0
    frac = args.pos_frac
    while step < total:
        if not fixed and step == s0 + 30:
            total = max(step + 1, int(args.hours * 3600 / ((time.time() - t0) / 30)))
            fixed = True
            print(f"--hours {args.hours}: {total} steps, {total * args.batch * args.context / 1e6:.0f}M tokens", flush=True)
        lr = args.lr * min(1, (step + 1) / args.warmup) * 0.5 * (1 + math.cos(math.pi * min(1, step / max(total, 1))))
        for g in opt.param_groups:
            g["lr"] = lr * g["scale"]
        x = data.train().to(dev)
        try:
            loss, parts = loss_fn(look, m, x, args.samples, amp_dtype, frac, calm_check=(step + 1) % args.log_every == 0)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward() if torch.isfinite(loss) else None
        except torch.cuda.OutOfMemoryError:
            opt.zero_grad(set_to_none=True)
            loss = None
            torch.cuda.empty_cache()
            frac /= 2
            print(f"out of GPU memory: heads now train on {frac:.0%} of positions", flush=True)
            if frac < 0.05:
                raise
            continue
        if not torch.isfinite(loss):
            bad += 1
            print(f"skipped a batch with non-finite loss at step {step} ({bad} in a row): {parts}", flush=True)
            if bad >= 20:
                raise FloatingPointError("20 non-finite losses in a row")
            continue
        bad = 0
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        scaler.step(opt); scaler.update()
        step += 1
        window.append(parts)
        if step % args.log_every == 0 or step == total:
            keys = [k for k in window[0] if k != "skill1_calm"]
            avg = {k: round(float(np.mean([w[k] for w in window])), 4) for k in keys}
            if "skill1_calm" in parts:
                avg["skill1_calm"] = parts["skill1_calm"]
            print(f"step {step}/{total}  {avg}  lr {lr:.2e}  "
                  f"{(step - s0) * args.batch * args.context / max(time.time() - t0, 1e-9) / 1e3:.1f}k tok/s", flush=True)
            log.append({"step": step, **avg})
            window = []
        if time.time() - last_save > args.save_minutes * 60 or step == total:
            torch.save({"look": look.state_dict(), "calm": tuned_state(m), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                        "step": step, "total": total, "log": log}, ckpt)
            last_save = time.time()
    torch.save({"look": look.state_dict(), "calm": tuned_state(m)}, os.path.join(args.out, "look.pt"))
    m0 = None
    if args.unfreeze:
        for q in m.parameters():
            q.requires_grad_(False)
        m0 = load_calm(args.calm_repo, dev, torch.float32)       # released CALM-M for the baseline row
    res = evaluate(m, look, data, args, dev, m0)
    json.dump({"args": vars(args), **res, "log": log}, open(os.path.join(args.out, "metrics_phase8.json"), "w"))


def eval_only(args):
    m, look = setup(args)
    st = torch.load(args.ckpt, map_location=args.device)
    look.load_state_dict(st["look"]); load_tuned(m, st["calm"])
    for q in m.parameters():
        q.requires_grad_(False)
    m0 = load_calm(args.calm_repo, args.device, torch.float32) if st["calm"] else None
    data = Windows(args.data, args.context + 16, 1, 0)
    res = evaluate(m, look, data, args, args.device, m0)
    os.makedirs(args.out, exist_ok=True)
    json.dump({"args": vars(args), **res}, open(os.path.join(args.out, "metrics_phase8.json"), "w"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["train", "eval"])
    ap.add_argument("--calm-repo", default="calm")
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="phase8_out")
    ap.add_argument("--ckpt")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--context", type=int, default=512)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--tokens", type=float, default=1e9)
    ap.add_argument("--hours", type=float, default=0)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--unfreeze", type=int, default=0, help="Phase 8B: also train CALM-M's top N layers and its head")
    ap.add_argument("--backbone-lr-scale", type=float, default=0.1)
    ap.add_argument("--pos-frac", type=float, default=0.5, help="share of positions the heads train on per batch")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--save-minutes", type=float, default=20)
    ap.add_argument("--eval-n", type=int, default=4000)
    ap.add_argument("--tune-n", type=int, default=2000)
    ap.add_argument("--eval-batch", type=int, default=32)
    ap.add_argument("--grid", type=float, nargs="+", default=[0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99])
    ap.add_argument("--tune-ratio", type=float, default=0.95)
    args = ap.parse_args()
    assert args.context % 16 == 0
    (train if args.cmd == "train" else eval_only)(args)


if __name__ == "__main__":
    main()
