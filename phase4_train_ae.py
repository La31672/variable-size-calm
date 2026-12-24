"""
phase4_train_ae.py  -  Phase 4: train CALM-style autoencoders with K tokens per vector.

Same architecture as the released CALM autoencoder (hidden 512, 2 encoder and
2 decoder MLP layers, 128-number latent, Llama-3 tokenizer, token dropout 0.15,
latent dropout 0.15, KL weight 1e-3 clamped at 0.5), written in plain PyTorch so
any library version works. Only K changes. Every K gets the same token budget,
so the comparison is fair. phase4_check_arch.py verifies the architecture: the
released CALM weights load into this code and rebuild 99.97% of chunks.

    python phase4_train_ae.py --prepare-only           # tokenize the corpus once
    python phase4_train_ae.py --k 4                    # train (resumes from a checkpoint)
    python phase4_train_ae.py --k 8 --tokens 200e6

Outputs in --out: ae_k{K}.pt (final weights, fp16), metrics_k{K}.json,
train_k{K}.log, ckpt_k{K}.pt (resume point, deleted at the end).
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

VOCAB = 128257          # Llama-3 vocabulary + 1 pad, as in CALM
EOS = 128001
CORPUS_URL = "https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/resolve/main/sample/10BT/000_00000.parquet"
VAL_TOKENS = 2_000_000  # held out at the end of the token file


# ------------------------------------------------------------------ model (CALM architecture)

class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * x.to(dtype)


class MLPLayer(nn.Module):
    """CALM's AELayer: pre-norm SwiGLU MLP with a residual connection."""
    def __init__(self, d, hidden):
        super().__init__()
        self.norm = RMSNorm(d)
        self.gate = nn.Linear(d, hidden, bias=False)
        self.up = nn.Linear(d, hidden, bias=False)
        self.down = nn.Linear(hidden, d, bias=False)

    def forward(self, x):
        h = self.norm(x)
        return x + self.down(F.silu(self.gate(h)) * self.up(h))


class Autoencoder(nn.Module):
    def __init__(self, k, d=512, hidden=1280, latent=128, layers=2):
        super().__init__()
        self.k, self.latent = k, latent
        half = layers // 2
        self.embed = nn.Embedding(VOCAB, d)
        self.enc1 = nn.ModuleList([MLPLayer(d, hidden) for _ in range(half)])
        self.squeeze = nn.Linear(k * d, d)
        self.enc2 = nn.ModuleList([MLPLayer(d, hidden) for _ in range(half)])
        self.enc_norm = RMSNorm(d)
        self.to_latent = nn.Linear(d, 2 * latent)
        self.from_latent = nn.Linear(latent, d)
        self.dec1 = nn.ModuleList([MLPLayer(d, hidden) for _ in range(half)])
        self.expand = nn.Linear(d, k * d)
        self.dec2 = nn.ModuleList([MLPLayer(d, hidden) for _ in range(half)])
        self.dec_norm = RMSNorm(d)
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    def encode(self, chunks):                       # [N, K] -> mean, log_std [N, L]
        h = self.embed(chunks)
        for l in self.enc1:
            h = l(h)
        h = self.squeeze(h.reshape(h.shape[0], -1))
        for l in self.enc2:
            h = l(h)
        mean, log_std = self.to_latent(self.enc_norm(h)).chunk(2, -1)
        return mean, log_std

    def decode(self, z):                            # [N, L] -> logits [N, K, V]
        h = self.from_latent(z)
        for l in self.dec1:
            h = l(h)
        h = self.expand(h).reshape(z.shape[0], self.k, -1)
        for l in self.dec2:
            h = l(h)
        return F.linear(self.dec_norm(h), self.embed.weight)  # tied, as in CALM

    def loss(self, chunks, dropout=0.15, kl_clamp=0.5, kl_weight=1e-3):
        inp = chunks * (torch.rand_like(chunks, dtype=torch.float) > dropout).long()  # token dropout -> id 0
        mean, log_std = self.encode(inp)
        std = log_std.exp()
        z = F.dropout(mean + torch.randn_like(mean) * std, p=dropout, training=True)
        kl = (0.5 * (mean.float() ** 2 + std.float() ** 2 - 1 - 2 * log_std.float())).clamp(min=kl_clamp).sum(-1).mean()
        logits = self.decode(z)
        ce = F.cross_entropy(logits.float().reshape(-1, VOCAB), chunks.reshape(-1))
        acc = (logits.argmax(-1) == chunks).all(-1).float().mean()
        return ce * self.k + kl * kl_weight, ce, kl, acc

    @torch.no_grad()
    def exact_recon(self, chunks):
        mean, _ = self.encode(chunks)
        return (self.decode(mean).argmax(-1) == chunks).all(-1)


# ------------------------------------------------------------------ data

def tokenize_into(tok, src, column, out, pos, target, skip=None, label=""):
    import pyarrow.parquet as pq
    t0 = time.time()
    for batch in pq.ParquetFile(src).iter_batches(batch_size=2000, columns=[column]):
        texts = [t for t in batch.column(0).to_pylist() if t and not (skip and skip in t)]
        for ids in tok(texts, add_special_tokens=False).input_ids:
            ids = ids + [EOS]
            n = min(len(ids), target - pos)
            out[pos:pos + n] = ids[:n]
            pos += n
            if pos >= target:
                break
        print(f"  {label}{pos / 1e6:.0f}M tokens ({(time.time() - t0) / 60:.1f} min)", flush=True)
        if pos >= target:
            break
    return pos


def prepare_mixed(args):
    """FineWeb-Edu plus a share of Python code (codeparrot-clean-valid), interleaved in 1M-token blocks.
    Files carrying the Python Software Foundation licence are dropped, so standard-library code (our test spans) stays out."""
    import urllib.request
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("cccczshao/CALM-Autoencoder")
    target = int(args.prepare_tokens)
    n_code = int(target * args.code_frac)
    code = np.zeros(n_code, dtype=np.uint32)
    got = 0
    for i, url in enumerate(args.code_urls.split(",")):
        f = f"/tmp/code_{i}.parquet"
        if not os.path.exists(f):
            print(f"Downloading {url}", flush=True)
            urllib.request.urlretrieve(url, f)
        got = tokenize_into(tok, f, "content", code, got, n_code, skip="Python Software Foundation", label="code ")
        if got >= n_code:
            break
    code = code[:got]
    if not os.path.exists(args.corpus_file):
        print(f"Downloading {args.corpus_url}", flush=True)
        urllib.request.urlretrieve(args.corpus_url, args.corpus_file)
    text = np.zeros(target - got, dtype=np.uint32)
    nt = tokenize_into(tok, args.corpus_file, "text", text, 0, target - got, label="text ")
    text = text[:nt]
    rng = np.random.default_rng(0)
    blocks = [("t", i) for i in range(0, nt, 1_000_000)] + [("c", i) for i in range(0, got, 1_000_000)]
    order = rng.permutation(len(blocks))
    with open(args.data, "wb") as fh:
        for j in order:
            kind, i = blocks[j]
            (text if kind == "t" else code)[i:i + 1_000_000].tofile(fh)
    print(f"Wrote {nt + got:,} tokens ({got / (nt + got):.1%} code) to {args.data}")


def prepare(args):
    if not os.path.exists(args.data) and args.code_frac > 0:
        return prepare_mixed(args)
    if os.path.exists(args.data):
        n = os.path.getsize(args.data) // 4
        print(f"{args.data} already has {n:,} tokens")
        return
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer
    src = args.corpus_file
    if not os.path.exists(src):
        import urllib.request
        print(f"Downloading {args.corpus_url}", flush=True)
        urllib.request.urlretrieve(args.corpus_url, src)
    tok = AutoTokenizer.from_pretrained("cccczshao/CALM-Autoencoder")
    target = int(args.prepare_tokens)
    out = np.lib.format.open_memmap(args.data + ".tmp.npy", mode="w+", dtype=np.uint32, shape=(target,))
    pos, t0 = 0, time.time()
    for batch in pq.ParquetFile(src).iter_batches(batch_size=2000, columns=["text"]):
        for ids in tok(batch.column(0).to_pylist(), add_special_tokens=False).input_ids:
            ids = ids + [EOS]
            n = min(len(ids), target - pos)
            out[pos:pos + n] = ids[:n]
            pos += n
            if pos >= target:
                break
        print(f"  {pos / 1e6:.0f}M tokens ({(time.time() - t0) / 60:.1f} min)", flush=True)
        if pos >= target:
            break
    out.flush()
    del out
    arr = np.load(args.data + ".tmp.npy", mmap_mode="r")[:pos]
    arr.tofile(args.data)
    os.remove(args.data + ".tmp.npy")
    print(f"Wrote {pos:,} tokens to {args.data}")


class Batches:
    """Random windows from the token file; chunk boundaries fall anywhere in the text."""
    def __init__(self, path, k, chunks_per_batch, seed):
        self.data = np.memmap(path, dtype=np.uint32, mode="r")
        self.train_end = len(self.data) - min(VAL_TOKENS, len(self.data) // 10)
        # sanity check: every token id must fit the vocabulary (a bad id crashes the GPU with an unclear error)
        top = max(int(self.data[i:i + 50_000_000].max()) for i in range(0, len(self.data), 50_000_000))
        if top >= VOCAB:
            raise ValueError(f"token file {path} contains id {top} >= vocabulary size {VOCAB}")
        print(f"Token file checked: {len(self.data):,} tokens, largest id {top}", flush=True)
        self.k, self.n = k, chunks_per_batch
        self.rng = np.random.default_rng(seed)

    def train(self):
        starts = self.rng.integers(0, self.train_end - self.k, self.n)
        idx = starts[:, None] + np.arange(self.k)[None, :]
        return torch.from_numpy(self.data[idx].astype(np.int64))

    def val(self, n_chunks=20000):
        v = self.data[self.train_end:self.train_end + n_chunks * self.k].astype(np.int64)
        return torch.from_numpy(v[:len(v) // self.k * self.k]).view(-1, self.k)


# ------------------------------------------------------------------ training

def train(args):
    os.makedirs(args.out, exist_ok=True)
    dev = args.device
    torch.manual_seed(args.seed)
    bf16 = dev.startswith("cuda") and torch.cuda.is_bf16_supported() and torch.cuda.get_device_capability()[0] >= 8
    amp_dtype = torch.bfloat16 if bf16 else torch.float16
    use_amp = dev.startswith("cuda")
    model = Autoencoder(args.k).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and not bf16)
    chunks_per_micro = args.micro_tokens // args.k
    tokens_per_step = chunks_per_micro * args.k * args.accum
    total_steps = math.ceil(args.tokens / tokens_per_step)
    data = Batches(args.data, args.k, chunks_per_micro, args.seed)
    val = data.val().to(dev)
    ckpt = os.path.join(args.out, f"ckpt_k{args.k}.pt")
    logf = open(os.path.join(args.out, f"train_k{args.k}.log"), "a")
    log = lambda s: (print(s, flush=True), logf.write(s + "\n"), logf.flush())

    step, history = 0, []
    if os.path.exists(ckpt):
        st = torch.load(ckpt, map_location=dev, weights_only=False)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); scaler.load_state_dict(st["scaler"])
        step, history = st["step"], st["history"]
        data.rng = np.random.default_rng(args.seed + step)
        log(f"Resumed K={args.k} at step {step}")
    else:
        log(f"K={args.k}: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M params, {total_steps} steps x "
            f"{tokens_per_step:,} tokens = {total_steps * tokens_per_step / 1e6:.0f}M tokens, "
            f"{'bf16' if bf16 else 'fp16' if use_amp else 'fp32'}, device {dev}")

    def evaluate():
        model.eval()
        with torch.autocast(dev.split(":")[0], dtype=amp_dtype, enabled=use_amp):
            ok = torch.cat([model.exact_recon(val[i:i + 256]) for i in range(0, len(val), 256)])
        model.train()
        return ok.float().mean().item()

    def save_ckpt():
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                    "step": step, "history": history}, ckpt + ".tmp")
        os.replace(ckpt + ".tmp", ckpt)

    model.train()
    t0, last_save, tok_seen = time.time(), time.time(), 0
    while step < total_steps:
        lr = args.lr * min(1.0, (step + 1) / args.warmup)
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        for _ in range(args.accum):
            x = data.train()
            if int(x.max()) >= VOCAB or int(x.min()) < 0:
                raise ValueError(f"bad token id in batch at step {step}: min {int(x.min())}, max {int(x.max())}")
            x = x.to(dev, non_blocking=True)
            with torch.autocast(dev.split(":")[0], dtype=amp_dtype, enabled=use_amp):
                loss, ce, kl, acc = model.loss(x)
            scaler.scale(loss / args.accum).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        step += 1
        tok_seen += tokens_per_step
        if step % args.log_every == 0 or step == 1:
            el = time.time() - t0
            rate = tok_seen / el
            eta = (total_steps - step) * tokens_per_step / rate / 3600
            log(f"K={args.k} step {step}/{total_steps}  ce {ce.item():.4f}  kl {kl.item():.1f}  "
                f"train exact {acc.item():.3f}  {rate / 1e3:.0f}k tok/s  ETA {eta:.1f} h")
        if step % args.eval_every == 0 or step == total_steps:
            r = evaluate()
            history.append({"step": step, "tokens": step * tokens_per_step, "val_exact_recon": r})
            log(f"K={args.k} step {step}  VALIDATION exact chunk reconstruction {r:.4f}")
        if time.time() - last_save > args.save_minutes * 60:
            save_ckpt()
            last_save = time.time()

    final = evaluate()
    torch.save({k: v.half() if v.is_floating_point() else v for k, v in model.state_dict().items()},
               os.path.join(args.out, f"ae_k{args.k}.pt"))
    json.dump({"k": args.k, "tokens": total_steps * tokens_per_step, "steps": total_steps,
               "val_exact_recon": final, "history": history,
               "minutes": (time.time() - t0) / 60}, open(os.path.join(args.out, f"metrics_k{args.k}.json"), "w"), indent=1)
    if os.path.exists(ckpt):
        os.remove(ckpt)
    log(f"K={args.k} DONE: validation exact chunk reconstruction {final:.4f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--tokens", type=float, default=200e6, help="training tokens (same for every K)")
    ap.add_argument("--micro-tokens", type=int, default=4096, help="tokens per micro-batch (memory)")
    ap.add_argument("--accum", type=int, default=16, help="micro-batches per optimizer step")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--save-minutes", type=float, default=20)
    ap.add_argument("--data", default="fineweb_tokens.bin")
    ap.add_argument("--corpus-url", default=CORPUS_URL)
    ap.add_argument("--corpus-file", default="fineweb_edu_000.parquet")
    ap.add_argument("--prepare-tokens", type=float, default=450e6)
    ap.add_argument("--prepare-only", action="store_true")
    ap.add_argument("--code-frac", type=float, default=0.0, help="share of Python code mixed into the token file")
    ap.add_argument("--code-urls", default="https://huggingface.co/api/datasets/codeparrot/codeparrot-clean-valid/parquet/default/train/0.parquet,"
                                           "https://huggingface.co/api/datasets/codeparrot/codeparrot-clean-valid/parquet/default/train/1.parquet")
    ap.add_argument("--out", default="phase4_out")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    prepare(args)
    if not args.prepare_only:
        train(args)


if __name__ == "__main__":
    main()
