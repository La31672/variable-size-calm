"""
probe_calm.py  -  Does every chunk really need the same capacity?

Experiment for the "variable-size CALM" idea.

The released CALM autoencoder packs every 4 tokens into one 128-number vector.
If easy chunks ("on the other hand") survive far more damage to their vector
than hard chunks ("2.646", rare names), then easy chunks are wasting space,
which is evidence that a model choosing its chunk size per step would help.

For every 4-token chunk this script measures:
  - recon     : does the clean vector decode back exactly?
  - margin    : how much random noise the vector survives before decoding
                breaks (bigger = more spare capacity)
  - surprisal : how hard a normal language model finds those tokens
                (optional, needs --lm; same Llama-3 tokenizer)

Then it reports the correlation between margin and surprisal and lists the
easiest and hardest chunks. Results go to a CSV for your own analysis.

Setup (once):
    git clone https://github.com/shaochenze/calm
    pip install torch "transformers>=4.43,<4.50" safetensors scipy

Run:
    python probe_calm.py                      # built-in sample texts
    python probe_calm.py --text-file my.txt   # your own text (blank line = new sample)
    python probe_calm.py --lm unsloth/Llama-3.2-1B   # also measure surprisal (GPU recommended)
"""

import argparse
import csv
import os
import sys

import torch

SAMPLES = {
    "boilerplate": (
        "Thank you very much for your message. We will get back to you as soon as "
        "possible. In the meantime, please do not hesitate to contact us if you have "
        "any other questions. On the other hand, if you would like to cancel your "
        "order, you can do so at any time from your account page."
    ),
    "numbers": (
        "The square root of 7 is 2.6457513, and the square root of 13 is 3.6055513. "
        "Invoice 48213-B was paid on 2026-03-17 for a total of 1,284.66 EUR, while "
        "invoice 48214-C for 93.05 EUR is still open."
    ),
    "code": (
        "def merge(a, b):\n    i = j = 0\n    out = []\n    while i < len(a) and j < len(b):\n"
        "        if a[i] <= b[j]:\n            out.append(a[i]); i += 1\n"
        "        else:\n            out.append(b[j]); j += 1\n    return out + a[i:] + b[j:]\n"
    ),
    "names": (
        "Zhivko Dragomirov met Ngozi Okonkwo-Adeyemi and Thorvaldur Hjaltason in "
        "Kumanovo, then travelled with Quetzalli Xochitl to Gjirokastër and Prizren."
    ),
    "albanian": (
        "Faleminderit shumë për mesazhin tuaj. Do t'ju përgjigjemi sa më shpejt që "
        "të jetë e mundur. Ndërkohë, mos hezitoni të na kontaktoni nëse keni pyetje "
        "të tjera rreth porosisë suaj."
    ),
}

# Fine steps where chunks actually break (~0.3-1.5), coarser above.
NOISE_LEVELS = [0.0] + [round(0.05 * i, 2) for i in range(1, 41)] + [2.5, 3.0, 4.0, 6.0, 8.0]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--calm-repo", default="calm", help="path to the cloned shaochenze/calm repo")
    p.add_argument("--ae", default="cccczshao/CALM-Autoencoder", help="autoencoder on Hugging Face (or local path)")
    p.add_argument("--text-file", help="your own text; samples separated by blank lines")
    p.add_argument("--lm", help="optional Llama-3-tokenizer LM for surprisal, e.g. unsloth/Llama-3.2-1B")
    p.add_argument("--trials", type=int, default=16, help="noise draws per chunk per noise level")
    p.add_argument("--pass-rate", type=float, default=0.9, help="share of draws that must decode exactly")
    p.add_argument("--out", default="calm_probe_results.csv")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def load_texts(args):
    if not args.text_file:
        return SAMPLES
    with open(args.text_file, encoding="utf-8") as f:
        parts = [t.strip() for t in f.read().split("\n\n") if t.strip()]
    return {f"text{i+1}": t for i, t in enumerate(parts)}


def load_autoencoder(args):
    sys.path.insert(0, os.path.abspath(args.calm_repo))
    try:
        from models.modeling_autoencoder import Autoencoder
        from models.configuration_autoencoder import AutoencoderConfig
    except ImportError:
        sys.exit(f"Could not import CALM code from '{args.calm_repo}'. Clone it first:\n"
                 "  git clone https://github.com/shaochenze/calm")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.ae)
    config = AutoencoderConfig.from_pretrained(args.ae)
    ae = Autoencoder.from_pretrained(args.ae, config=config, torch_dtype=torch.float32).to(args.device).eval()
    # Keep the decoder's output layer tied to the loaded embeddings.
    ae.decoder.lm_head_weight = ae.encoder.embed_tokens.weight
    return tok, ae


@torch.no_grad()
def encode(ae, chunks):
    """chunks: [N, K] token ids -> mean, std of each chunk's latent vector [N, L]."""
    lat = ae.encoder(input_ids=chunks)                 # [N, 1, 2L]
    mean, log_std = torch.chunk(lat.squeeze(1), 2, dim=-1)
    return mean, log_std.exp()


@torch.no_grad()
def decode(ae, z):
    """z: [N, L] -> predicted token ids [N, K]."""
    logits = ae.decoder(latent_states=z.unsqueeze(1))  # [N, K, V]
    return logits.argmax(-1)


@torch.no_grad()
def noise_margins(ae, chunks, mean, trials, pass_rate, gen):
    """Largest noise level (in units of the typical latent spread) each chunk survives."""
    n = chunks.shape[0]
    scale = mean.std(dim=0, keepdim=True).clamp_min(1e-6)  # per-dimension spread
    margin = torch.zeros(n)
    alive = torch.ones(n, dtype=torch.bool)
    for level in NOISE_LEVELS[1:]:
        idx = alive.nonzero().squeeze(1)
        if idx.numel() == 0:
            break
        m = mean[idx].repeat_interleave(trials, 0)
        noise = torch.randn(m.shape, generator=gen, device="cpu").to(m.device)
        pred = decode(ae, m + noise * scale * level)
        ok = (pred == chunks[idx].repeat_interleave(trials, 0)).all(-1)
        rate = ok.view(-1, trials).float().mean(-1).cpu()
        survived = rate >= pass_rate
        margin[idx[survived]] = level
        alive[idx[~survived]] = False
    margin[alive] = NOISE_LEVELS[-1]  # survived everything we tried
    return margin


@torch.no_grad()
def surprisal_per_token(lm, ids, device):
    """Mean surprisal (bits) of each token given everything before it."""
    bos = torch.tensor([[128000]], device=device)
    x = torch.cat([bos, ids.view(1, -1).to(device)], dim=1)
    logp = torch.log_softmax(lm(x).logits.float(), -1)[0, :-1]
    tgt = x[0, 1:]
    return (-logp.gather(-1, tgt[:, None]).squeeze(1) / torch.log(torch.tensor(2.0))).cpu()


def spearman(a, b):
    from scipy.stats import spearmanr
    r, p = spearmanr(a, b)
    return r, p


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    gen = torch.Generator().manual_seed(args.seed)
    tok, ae = load_autoencoder(args)
    K = ae.patch_size
    print(f"Autoencoder loaded: {K} tokens -> {ae.config.latent_size} numbers, device={args.device}")

    lm = None
    if args.lm:
        from transformers import AutoModelForCausalLM
        dtype = torch.float16 if args.device == "cuda" else torch.bfloat16
        lm = AutoModelForCausalLM.from_pretrained(args.lm, torch_dtype=dtype).to(args.device).eval()
        print(f"Surprisal model loaded: {args.lm}")

    rows = []
    for name, text in load_texts(args).items():
        ids = tok(text, add_special_tokens=False, return_tensors="pt").input_ids[0]
        n = (len(ids) // K) * K
        if n == 0:
            continue
        ids = ids[:n]
        chunks = ids.view(-1, K).to(args.device)
        mean, std = encode(ae, chunks)
        recon = (decode(ae, mean) == chunks).all(-1).cpu()
        margin = noise_margins(ae, chunks, mean, args.trials, args.pass_rate, gen)
        surp = None
        if lm is not None:
            surp = surprisal_per_token(lm, ids, args.device).view(-1, K).mean(-1)
        for i in range(chunks.shape[0]):
            rows.append({
                "sample": name,
                "chunk_index": i,
                "chunk_text": tok.decode(chunks[i].tolist()),
                "recon_ok": int(recon[i]),
                "noise_margin": float(margin[i]),
                "mean_std": float(std[i].mean()),
                "surprisal_bits": None if surp is None else round(float(surp[i]), 3),
            })

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # ---- Summary ----
    print(f"\n{len(rows)} chunks measured. Full results: {args.out}\n")
    print(f"{'sample':<12} {'chunks':>6} {'exact recon':>11} {'avg margin':>10}" + ("  avg surprisal" if lm else ""))
    for name in dict.fromkeys(r["sample"] for r in rows):
        rs = [r for r in rows if r["sample"] == name]
        line = (f"{name:<12} {len(rs):>6} {sum(r['recon_ok'] for r in rs)/len(rs):>10.1%} "
                f"{sum(r['noise_margin'] for r in rs)/len(rs):>10.2f}")
        if lm:
            line += f"  {sum(r['surprisal_bits'] for r in rs)/len(rs):>13.2f}"
        print(line)

    ranked = sorted(rows, key=lambda r: r["noise_margin"])
    show = lambda r: f"  margin {r['noise_margin']:>5.2f}  [{r['sample']}]  {r['chunk_text']!r}"
    print("\nMost fragile chunks (least spare capacity):")
    for r in ranked[:8]:
        print(show(r))
    print("\nMost robust chunks (most spare capacity):")
    for r in ranked[-8:][::-1]:
        print(show(r))

    if lm:
        rho, p = spearman([r["surprisal_bits"] for r in rows], [r["noise_margin"] for r in rows])
        print(f"\nSpearman(surprisal, margin) = {rho:+.3f}  (p = {p:.2g})")
        print("Strongly negative = easy text has spare capacity -> evidence for variable chunk size.")


if __name__ == "__main__":
    main()
