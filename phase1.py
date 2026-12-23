"""
phase1.py  -  Phase 1 of the variable-size CALM plan: confirm the effect at scale.

Builds an English test set of 5,000+ four-token chunks, labels every chunk by
type, measures each chunk's noise margin (spare room in its CALM vector) and
surprisal (how hard Llama 3.2 1B finds it), then reports Spearman correlations
overall, per source and per type, and draws the margin-vs-surprisal figure.

Sources (downloaded once, cached in phase1_samples.jsonl):
  wiki         WikiText-103 test set (Wikipedia articles)
  news         AG News test set (article bodies, headlines removed)
  code         Python standard-library source files from this computer
  boilerplate  stock email / website / legal phrasing written for this test

Chunk types:
  code, boilerplate        from their source
  id                       a word mixing letters and digits (48213-B, A320, COVID-19)
  number                   any other chunk containing a digit (numbers, dates)
  name                     a capitalised word that does not start a sentence
  prose                    everything else

Differences from probe_calm.py, both deliberate:
  * Noise is scaled by ONE spread computed over all chunks (saved in
    phase1_scale.pt), so margins are comparable across samples. probe_calm.py
    scaled per sample, which is fine for 5 samples but not for thousands.
  * On CPU the surprisal model runs in float32 (faster than bfloat16 here).

Run:
    python phase1.py                 # full run; resumes if interrupted
    python phase1.py --limit 40      # quick test on 40 samples
    python phase1.py --analyze-only  # redo the report and figure from the CSV

Outputs: phase1_results.csv, phase1_report.txt, phase1_scatter.png
"""

import argparse
import csv
import glob
import html
import json
import os
import random
import re
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import probe_calm  # noqa: E402  (reuses its model loading, encode/decode and surprisal)

SAMPLES_FILE = "phase1_samples.jsonl"
RESULTS_FILE = "phase1_results.csv"
SCALE_FILE = "phase1_scale.pt"
REPORT_FILE = "phase1_report.txt"
FIGURE_FILE = "phase1_scatter.png"

WIKI_URL = "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-103-raw-v1/test-00000-of-00001.parquet"
NEWS_URL = "https://huggingface.co/datasets/fancyzhx/ag_news/resolve/main/data/test-00000-of-00001.parquet"

# Target number of chunks per source (boilerplate uses everything below).
TARGETS = {"wiki": 2600, "news": 1300, "code": 1300}
MAX_TOKENS = 512  # longest sample fed to the models

BOILERPLATE = [
    "Thank you for contacting us. We have received your message and a member of our team will get back to you as soon as possible. If your question is urgent, please call our customer service line during normal business hours.",
    "Please do not reply to this email. This mailbox is not monitored and you will not receive a response. If you have any questions, please visit our help center or contact our support team.",
    "We use cookies to improve your experience on our website. By continuing to browse the site, you are agreeing to our use of cookies. You can change your cookie settings at any time.",
    "If you no longer wish to receive these emails, you can unsubscribe at any time by clicking the link at the bottom of this message. Please allow a few days for your request to take effect.",
    "Your order has been confirmed and will be shipped soon. You will receive an email with tracking information once your package is on its way. Thank you for shopping with us.",
    "This email and any attachments are confidential and intended solely for the use of the individual to whom they are addressed. If you have received this email in error, please notify the sender immediately and delete it from your system.",
    "Best regards, and thank you again for your patience. Please let me know if there is anything else I can help you with. I look forward to hearing from you.",
    "We are sorry for any inconvenience this may have caused. Our team is working hard to resolve the issue as quickly as possible, and we appreciate your understanding.",
    "By creating an account, you agree to our terms of service and privacy policy. We will never share your personal information with third parties without your consent.",
    "Your password has been successfully changed. If you did not make this change, please contact our support team immediately so that we can secure your account.",
    "All rights reserved. No part of this publication may be reproduced, distributed, or transmitted in any form or by any means without the prior written permission of the publisher.",
    "The information provided on this website is for general informational purposes only. While we try to keep the information up to date and correct, we make no representations or warranties of any kind about its completeness or accuracy.",
    "I hope this email finds you well. I am writing to follow up on our conversation from last week and to ask whether you have had a chance to review the proposal.",
    "Please find attached the documents you requested. Let me know if you have any questions or if you need any further information from me.",
    "Thank you for your application. We have received it and will review it carefully. If your qualifications match our needs, we will contact you to arrange an interview.",
    "Click here to verify your email address. If you did not create an account, you can safely ignore this message and no further action is required.",
    "We value your feedback. Please take a few minutes to tell us about your experience so that we can continue to improve our products and services.",
    "Your subscription will renew automatically unless you cancel before the end of the current billing period. You can manage your subscription from your account settings.",
    "In the meantime, please do not hesitate to reach out if you have any other questions or concerns. We are always happy to help.",
    "Terms and conditions apply. Offer valid while supplies last. Prices and availability are subject to change without notice.",
    "To reset your password, click the button below and follow the instructions. For your security, this link will expire after a short time.",
    "We have updated our privacy policy to explain more clearly how we collect, use and protect your information. Please take a moment to read the new version.",
    "Thank you for being a valued customer. As a token of our appreciation, we would like to offer you a special discount on your next purchase.",
    "Due to high demand, response times may be longer than usual. We appreciate your patience and will respond to your request as soon as we can.",
    "On behalf of the whole team, I would like to thank you for your hard work and dedication. Your contribution has made a real difference.",
    "If you have any questions about this invoice, please contact our billing department. Payment is due within the period stated in your agreement.",
    "Please read these instructions carefully before using the product. Keep this manual in a safe place for future reference.",
    "We are pleased to inform you that your request has been approved. You will find more details about the next steps in the attached letter.",
]

ORDINAL = re.compile(r"^\d+(st|nd|rd|th|s)$", re.I)
SENTENCE_END = set('.!?:;"\'')


# ---------------------------------------------------------------- data

def detok_wikitext(s):
    s = s.replace(" @-@ ", "-").replace(" @,@ ", ",").replace(" @.@ ", ".")
    s = re.sub(r" ([.,;:!?%)\]}])", r"\1", s)
    s = re.sub(r"([(\[{$]) ", r"\1", s)
    s = re.sub(r" '(s|re|ve|ll|d|m)\b", r"'\1", s)
    s = s.replace(" n't", "n't")
    s = re.sub(r'" (.*?) "', r'"\1"', s)
    return re.sub(r"\s+", " ", s).strip()


def clean_news(s):
    m = re.search(r"\([^)]{1,40}\)\s+\S[^-]{0,40}?\s-{1,2}\s+", s)
    if not m:
        return None
    s = s[m.end():]
    s = s.replace("\\", " ").replace(" #36;", "$").replace("#36;", "$").replace("#39;", "'")
    s = html.unescape(s)
    s = re.sub(r"\s+", " ", s).strip()
    return s if len(s) > 80 else None


def read_parquet_text(url, cache):
    import pyarrow.parquet as pq
    if not os.path.exists(cache):
        import urllib.request
        print(f"Downloading {url}")
        urllib.request.urlretrieve(url, cache)
    return pq.read_table(cache).column("text").to_pylist()


def code_blocks():
    lib = os.path.join(sys.base_prefix, "Lib")
    files = sorted(f for f in glob.glob(os.path.join(lib, "*.py")) if not os.path.basename(f).startswith("_"))
    random.Random(0).shuffle(files)
    for f in files:
        try:
            src = open(f, encoding="utf-8").read()
        except (UnicodeDecodeError, OSError):
            continue
        # split at top-level def/class so each sample is one function or class
        parts = re.split(r"\n(?=(?:def|class) )", src)
        for p in parts[1:]:
            p = p.strip()
            if 200 < len(p) < 4000:
                yield p


def build_samples(tok):
    if os.path.exists(SAMPLES_FILE):
        return [json.loads(l) for l in open(SAMPLES_FILE, encoding="utf-8")]

    def ntok(t):
        return min(len(tok(t, add_special_tokens=False).input_ids), MAX_TOKENS) // 4

    samples = []

    def take(source, texts, target):
        got = 0
        for t in texts:
            if target is not None and got >= target:
                break
            n = ntok(t)
            if n == 0:
                continue
            samples.append({"source": source, "text": t})
            got += n
        print(f"  {source}: {got} chunks")

    print("Building the test set...")
    wiki_rows = read_parquet_text(WIKI_URL, "wikitext103_test.parquet")
    wiki = (detok_wikitext(r) for r in wiki_rows if r.strip() and not r.strip().startswith("="))
    take("wiki", (w for w in wiki if len(w) > 300), TARGETS["wiki"])

    news_rows = read_parquet_text(NEWS_URL, "agnews_test.parquet")
    news = (clean_news(r) for r in news_rows)
    take("news", (n for n in news if n), TARGETS["news"])

    take("code", code_blocks(), TARGETS["code"])
    take("boilerplate", BOILERPLATE, None)

    for i, s in enumerate(samples):
        s["id"] = i
    with open(SAMPLES_FILE, "w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    return samples


# ---------------------------------------------------------------- labels

def chunk_type(source, text, a, b, words):
    if source in ("code", "boilerplate"):
        return source
    ws = [(s, e, w) for s, e, w in words if s < b and e > a]
    if any(re.search(r"[A-Za-z]", w) and re.search(r"\d", w) and not ORDINAL.match(w) for _, _, w in ws):
        return "id"
    if re.search(r"\d", text[a:b]):
        return "number"
    for s, _, w in ws:
        if w[0].isupper() and len(w) > 1 and w[1:].islower():
            prev = text[:s].rstrip()
            if prev and prev[-1] not in SENTENCE_END:
                return "name"
    return "prose"


# ---------------------------------------------------------------- measuring

@torch.no_grad()
def margins_fixed_scale(ae, chunks, mean, scale, trials, pass_rate, gen, batch=128):
    """Like probe_calm.noise_margins, but with one global noise scale."""
    levels = probe_calm.NOISE_LEVELS
    out = torch.zeros(chunks.shape[0])
    for start in range(0, chunks.shape[0], batch):
        c, m0 = chunks[start:start + batch], mean[start:start + batch]
        n = c.shape[0]
        margin = torch.zeros(n)
        alive = torch.ones(n, dtype=torch.bool)
        for level in levels[1:]:
            idx = alive.nonzero().squeeze(1)
            if idx.numel() == 0:
                break
            m = m0[idx].repeat_interleave(trials, 0)
            noise = torch.randn(m.shape, generator=gen)
            pred = probe_calm.decode(ae, m + noise * scale * level)
            ok = (pred == c[idx].repeat_interleave(trials, 0)).all(-1)
            survived = ok.view(-1, trials).float().mean(-1) >= pass_rate
            margin[idx[survived]] = level
            alive[idx[~survived]] = False
        margin[alive] = levels[-1]
        out[start:start + n] = margin
    return out


def tokenize(tok, text):
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = enc.input_ids[:MAX_TOKENS]
    n = (len(ids) // 4) * 4
    return torch.tensor(ids[:n]), enc.offset_mapping[:n]


FIELDS = ["sample_id", "source", "chunk_index", "type", "chunk_text", "recon_ok",
          "noise_margin", "vae_std", "logit_gap", "surprisal_bits"]

# Three ways to measure "spare room" in a chunk's vector:
#   noise_margin  how much random noise it survives (probe_calm.py's measure)
#   vae_std       the autoencoder's own uncertainty for the chunk (mean posterior std)
#   logit_gap     at the clean vector, the smallest gap between the chosen token's
#                 logit and the runner-up, over the 4 positions
MEASURES = ["noise_margin", "vae_std", "logit_gap"]


@torch.no_grad()
def logit_gaps(ae, mean):
    logits = ae.decoder(latent_states=mean.unsqueeze(1)).float()  # [N, K, V]
    top2 = logits.topk(2, dim=-1).values
    return (top2[..., 0] - top2[..., 1]).min(-1).values


def measure(args):
    pa = argparse.Namespace(calm_repo=args.calm_repo, ae=args.ae, device="cpu")
    tok, ae = probe_calm.load_autoencoder(pa)
    samples = build_samples(tok)
    if args.limit:
        rng = random.Random(0)
        samples = rng.sample(samples, min(args.limit, len(samples)))
    print(f"{len(samples)} samples")

    # One global noise scale from every chunk's clean vector.
    if os.path.exists(SCALE_FILE):
        scale = torch.load(SCALE_FILE)
    else:
        all_chunks = torch.cat([tokenize(tok, s["text"])[0].view(-1, 4) for s in build_samples(tok)])
        means = torch.cat([probe_calm.encode(ae, all_chunks[i:i + 2048])[0] for i in range(0, len(all_chunks), 2048)])
        scale = means.std(dim=0, keepdim=True).clamp_min(1e-6)
        torch.save(scale, SCALE_FILE)
        print(f"Noise scale computed from {len(all_chunks)} chunks")

    from transformers import AutoModelForCausalLM
    lm = AutoModelForCausalLM.from_pretrained(args.lm, torch_dtype=torch.float32).eval()
    print(f"Surprisal model loaded: {args.lm}")

    done = set()
    if os.path.exists(RESULTS_FILE):
        with open(RESULTS_FILE, encoding="utf-8") as f:
            done = {int(r["sample_id"]) for r in csv.DictReader(f)}
    new_file = not os.path.exists(RESULTS_FILE)
    todo = [s for s in samples if s["id"] not in done]
    print(f"{len(done)} samples already done, {len(todo)} to go")

    total_chunks = sum(len(tokenize(tok, s["text"])[0]) // 4 for s in todo)
    t0, chunks_done = time.time(), 0
    with open(RESULTS_FILE, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            w.writeheader()
        for k, s in enumerate(todo):
            ids, offsets = tokenize(tok, s["text"])
            if len(ids) == 0:
                continue
            chunks = ids.view(-1, 4)
            mean, std = probe_calm.encode(ae, chunks)
            recon = (probe_calm.decode(ae, mean) == chunks).all(-1)
            gaps = logit_gaps(ae, mean)
            gen = torch.Generator().manual_seed(args.seed + s["id"])
            margin = margins_fixed_scale(ae, chunks, mean, scale, args.trials, args.pass_rate, gen)
            surp = probe_calm.surprisal_per_token(lm, ids, "cpu").view(-1, 4).mean(-1)
            text = s["text"]
            words = [(m.start(), m.end(), m.group()) for m in re.finditer(r"[\w\-]+", text)]
            for i in range(chunks.shape[0]):
                a, b = offsets[4 * i][0], offsets[4 * i + 3][1]
                w.writerow({
                    "sample_id": s["id"], "source": s["source"], "chunk_index": i,
                    "type": chunk_type(s["source"], text, a, b, words),
                    "chunk_text": tok.decode(chunks[i].tolist()),
                    "recon_ok": int(recon[i]), "noise_margin": float(margin[i]),
                    "vae_std": round(float(std[i].mean()), 5), "logit_gap": round(float(gaps[i]), 4),
                    "surprisal_bits": round(float(surp[i]), 3),
                })
            f.flush()
            chunks_done += chunks.shape[0]
            if (k + 1) % 20 == 0 or k + 1 == len(todo):
                el = time.time() - t0
                eta = el / chunks_done * (total_chunks - chunks_done)
                print(f"  {k + 1}/{len(todo)} samples, {chunks_done}/{total_chunks} chunks, "
                      f"{el / 60:.1f} min so far, about {eta / 60:.0f} min left", flush=True)


# ---------------------------------------------------------------- report

def analyze():
    import numpy as np
    from scipy.stats import spearmanr

    rows = list(csv.DictReader(open(RESULTS_FILE, encoding="utf-8")))
    for r in rows:
        r["m"], r["s"], r["ok"] = float(r["noise_margin"]), float(r["surprisal_bits"]), int(r["recon_ok"])
    lines = []
    say = lambda x="": (print(x), lines.append(x))

    def rho(rs):
        if len(rs) < 10:
            return float("nan"), float("nan")
        return spearmanr([r["s"] for r in rs], [r["m"] for r in rs])

    def boot_ci(rs, n=1000):
        s, m = np.array([r["s"] for r in rs]), np.array([r["m"] for r in rs])
        rng = np.random.default_rng(0)
        vals = []
        for _ in range(n):
            i = rng.integers(0, len(s), len(s))
            vals.append(spearmanr(s[i], m[i])[0])
        return np.percentile(vals, [2.5, 97.5])

    say(f"Phase 1 report - {len(rows)} chunks, {len({r['sample_id'] for r in rows})} samples\n")
    r_all, p_all = rho(rows)
    lo, hi = boot_ci(rows)
    say(f"Overall Spearman(surprisal, margin) = {r_all:+.3f}  (p = {p_all:.2g}, 95% CI {lo:+.3f} to {hi:+.3f})")
    ok = [r for r in rows if r["ok"]]
    say(f"Excluding chunks that fail to rebuild even without noise ({len(rows) - len(ok)} chunks): {rho(ok)[0]:+.3f}")
    gate = "PASS" if hi < -0.2 else ("BORDERLINE" if r_all < -0.2 else "FAIL")
    say(f"Gate (clearly stronger than -0.2): {gate}\n")

    say("Other measures of spare room vs surprisal (Spearman; the idea predicts that")
    say("easy text has MORE room, i.e. a negative rho for every measure):")
    say(f"{'measure':<13} {'all':>7} {'wiki':>7} {'news':>7} {'code':>7}")
    for meas in MEASURES:
        vals = []
        for src in (None, "wiki", "news", "code"):
            rs = [r for r in rows if src is None or r["source"] == src]
            vals.append(spearmanr([r["s"] for r in rs], [float(r[meas]) for r in rs])[0])
        say(f"{meas:<13} " + " ".join(f"{v:>+7.3f}" for v in vals))
    say()

    def table(key, title):
        say(f"{title:<12} {'chunks':>6} {'rho':>7} {'avg surprisal':>14} {'avg margin':>11} {'recon':>7}")
        groups = {}
        for r in rows:
            groups.setdefault(r[key], []).append(r)
        for g, rs in sorted(groups.items(), key=lambda kv: -len(kv[1])):
            say(f"{g:<12} {len(rs):>6} {rho(rs)[0]:>+7.3f} {np.mean([r['s'] for r in rs]):>14.2f} "
                f"{np.mean([r['m'] for r in rs]):>11.3f} {np.mean([r['ok'] for r in rs]):>7.1%}")
        say()
        return groups

    table("source", "source")
    types = table("type", "type")

    # The surprise: hard to predict but easy to store?
    hard = np.percentile([r["s"] for r in rows], 75)
    say(f"Hard-to-predict chunks (surprisal above {hard:.2f} bits, top quarter):")
    say(f"{'type':<12} {'chunks':>6} {'avg margin':>11}")
    for g, rs in sorted(types.items()):
        h = [r for r in rs if r["s"] > hard]
        if len(h) >= 10:
            say(f"{g:<12} {len(h):>6} {np.mean([r['m'] for r in h]):>11.3f}")
    say("If number/id keep a higher margin than name/prose here, storage difficulty and\n"
        "prediction difficulty really are different.")

    open(REPORT_FILE, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    plot(rows, types)
    print(f"\nWrote {REPORT_FILE} and {FIGURE_FILE}")


def plot(rows, types):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from scipy.stats import spearmanr

    ink, ink2, grid, hi, bg = "#1f1f1f", "#6b6b6b", "#e6e6e6", "#257de0", "#d0d0d0"
    order = [t for t in ["prose", "name", "number", "id", "code", "boilerplate"] if t in types]
    rng = np.random.default_rng(0)
    xs = np.array([r["s"] for r in rows])
    ys = np.array([r["m"] for r in rows]) + rng.uniform(-0.018, 0.018, len(rows))
    tys = np.array([r["type"] for r in rows])
    xmax = np.percentile(xs, 99.5)

    fig, axes = plt.subplots(2, 3, figsize=(13, 7.6), sharex=True, sharey=True)
    for ax, t in zip(axes.flat, order):
        sel = tys == t
        ax.scatter(xs[~sel], ys[~sel], s=6, c=bg, linewidths=0, rasterized=True)
        ax.scatter(xs[sel], ys[sel], s=10, c=hi, alpha=0.55, linewidths=0, rasterized=True)
        r = spearmanr(xs[sel], ys[sel])[0] if sel.sum() >= 10 else float("nan")
        ax.set_title(f"{t}  (n = {sel.sum()}, rho = {r:+.2f})", fontsize=11, color=ink, loc="left")
        ax.set_xlim(0, xmax)
        ax.grid(True, color=grid, linewidth=0.8)
        ax.set_axisbelow(True)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.tick_params(colors=ink2, labelsize=9, length=0)
    for ax in axes.flat[len(order):]:
        ax.set_visible(False)
    for ax in axes[1]:
        ax.set_xlabel("Surprisal under Llama 3.2 1B (bits per token)", color=ink2, fontsize=10)
    for ax in axes[:, 0]:
        ax.set_ylabel("Noise margin (spare room in vector)", color=ink2, fontsize=10)
    r_all = spearmanr(xs, [r["m"] for r in rows])[0]
    fig.suptitle(f"Spare room in the CALM vector vs. how hard the text is to predict  (all {len(rows)} chunks: rho = {r_all:+.2f})",
                 x=0.06, ha="left", fontsize=13, color=ink)
    fig.text(0.06, 0.925, "Each panel highlights one chunk type in blue over all other chunks in gray. "
             "Margins are jittered slightly so overlapping points show.", fontsize=9.5, color=ink2)
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    fig.savefig(FIGURE_FILE, dpi=150, facecolor="white")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--calm-repo", default="calm")
    p.add_argument("--ae", default="cccczshao/CALM-Autoencoder")
    p.add_argument("--lm", default="unsloth/Llama-3.2-1B")
    p.add_argument("--trials", type=int, default=16)
    p.add_argument("--pass-rate", type=float, default=0.9)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit", type=int, help="only measure this many random samples (for a quick test)")
    p.add_argument("--analyze-only", action="store_true")
    args = p.parse_args()
    if not args.analyze_only:
        measure(args)
    analyze()


if __name__ == "__main__":
    main()
