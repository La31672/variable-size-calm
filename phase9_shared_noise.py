"""Phase 9: a lossless check for the Phase 8/8B lookahead heads (rules: PREREGISTRATION_PHASE9.md).

Phase 8B showed the lookahead guesses are decent (always keeping them keeps most of CALM-M's quality) but the
decoder-confidence check could not tell good guesses from bad ones. Phase 9 replaces that check with an exact one.

CALM-M's head turns a hidden state and a noise vector into the next chunk's latent; with the noise fixed it is
deterministic. So we fix the noise of every future chunk in advance, and the lookahead heads guess chunk c with
the same noise[c] that CALM-M will use for chunk c. In the next backbone pass the guessed chunks are appended to
the input, CALM-M computes its own chunk at each guessed position, and a guess is kept only if its 4 tokens equal
CALM-M's. The first mismatch is replaced by CALM-M's own chunk, which that pass computes for free. So the output
is exactly CALM-M's own sample, and a pass writes 1 to 4 chunks (4 to 16 tokens).

No training: this reuses look.pt from Phase 8 or 8B. The context is not truncated (the prefix plus the written
chunks), so verification passes see exactly what step-by-step generation sees.

  python phase9_shared_noise.py --calm-repo ../calm --data /tmp/fineweb_tokens.bin --ckpt look.pt --out phase9_out
Needs transformers < 4.50 (CALM's code), like Phases 3, 7 and 8.
"""
import argparse
import json
import os
import time

import numpy as np
import torch

from phase6_generator import Windows
from phase7_heads import load_calm
from phase8_lookahead import Lookahead, LOOK, chunk_embed, calm_decode, load_tuned


def backbone_full(m, ids):
    """ids [B, T] -> hidden [B, T/4, H] (float32). Same as phase7_heads.backbone."""
    b, t = ids.shape
    e = m.transformer.embed_tokens(ids).reshape(b, t // 4, -1)
    return m.transformer(inputs_embeds=m.embed_proj(e))[0].float()


def head_sample(head, h, noise):
    """CALM's MLPGenerator.sample, with the noise (uniform in [-0.5, 0.5)) given instead of drawn inside."""
    with torch.autocast(h.device.type, enabled=False):
        ne = head.norm_noise(head.noise_embd(noise.float()))
        hs = head.norm_hidden(head.hidden_embd(h.float()))
        for blk in head.mlp_blocks:
            ne = blk(ne, hs)
        return head.final_layer(ne).float()


def load_heads(path, dev):
    """look.pt -> (lookahead state, tuned CALM-M state). Phase 8 saved the bare state dict; 8B saved a dict."""
    st = torch.load(path, map_location=dev)
    return (st["look"], st.get("calm") or {}) if "look" in st else (st, {})


def draw_noise(gen, shape, dev):
    return (torch.rand(shape, generator=gen) - 0.5).to(dev)


@torch.no_grad()
def trajectory(m, prefix, noise):
    """CALM-M alone, one chunk per pass. prefix [B, T], noise [B, n, S] -> hidden H [B, n, d], tokens [B, n, 4].
    H[:, c] is the hidden state that writes chunk c."""
    ctx, H, T = prefix, [], []
    for c in range(noise.shape[1]):
        h = backbone_full(m, ctx)[:, -1]
        tok, _ = calm_decode(m, head_sample(m.generative_head, h, noise[:, c]))
        H.append(h); T.append(tok)
        ctx = torch.cat([ctx, tok], 1)
    return torch.stack(H, 1), torch.stack(T, 1)


@torch.no_grad()
def leads(m, look, H, T, noise):
    """For every step j: guess chunks j+1 .. j+LOOK from H[:, j] and the chunks so far, with the given noise.
    Returns match [B, n, LOOK] (guess r equals CALM-M's chunk j+1+r; False where past the end) and
    lead [B, n] = number of leading matches (what a pass would accept)."""
    b, n, _ = T.shape
    E = chunk_embed(m, T.reshape(-1, 4)).view(b, n, -1).float()
    match = torch.zeros(b, n, LOOK, dtype=torch.bool, device=T.device)
    for j in range(n - 1):
        rmax = min(LOOK, n - 1 - j)
        o = look.cond(H[:, j], E[:, j:j + rmax])        # output r reads chunks j..j+r and predicts chunk j+1+r
        for r in range(rmax):
            g, _ = calm_decode(m, head_sample(look.head, o[:, r], noise[:, j + 1 + r]))
            match[:, j, r] = (g == T[:, j + 1 + r]).all(-1)
    lead = match.long().cumprod(-1).sum(-1)
    return match, lead


def schedule(lead_row, n):
    """Backbone passes to write n chunks: the first pass writes chunk 0 (nothing to check yet); a pass after
    step j accepts lead[j] guesses plus CALM-M's own next chunk."""
    passes, j = 1, 0
    while j < n - 1:
        j = min(j + int(lead_row[j]) + 1, n - 1)
        passes += 1
    return passes


@torch.no_grad()
def real_loop(m, look, prefix, noise):
    """The actual draft-and-verify generation for one prefix [T] with noise [n, S].
    Returns tokens [n, 4] and the number of backbone passes."""
    n = noise.shape[0]
    out, guesses, passes = [], [], 0
    while len(out) < n:
        x = torch.cat([prefix] + out + guesses)[None]
        hs = backbone_full(m, x)[0]
        base = (len(prefix) + 4 * len(out)) // 4 - 1          # hidden state that writes the next chunk
        k = 0
        while True:
            h = hs[base + k][None]
            tok = calm_decode(m, head_sample(m.generative_head, h, noise[len(out)][None]))[0][0]
            out.append(tok)
            if len(out) >= n or not (k < len(guesses) and torch.equal(tok, guesses[k])):
                break
            k += 1
        passes += 1
        guesses, embs = [], [chunk_embed(m, out[-1][None]).float()]
        for r in range(min(LOOK, n - len(out))):
            o = look.cond(h, torch.stack(embs, 1))[:, -1]
            g = calm_decode(m, head_sample(look.head, o, noise[len(out) + r][None]))[0]
            guesses.append(g[0])
            embs.append(chunk_embed(m, g).float())
    return torch.stack(out), passes


def boot_tpp(passes, n, reps=2000, seed=0):
    """tokens per pass = 4 n N / sum(passes); 95% bootstrap CI over positions."""
    p = np.asarray(passes, float)
    rng = np.random.default_rng(seed)
    bs = [4 * n / p[rng.integers(0, len(p), len(p))].mean() for _ in range(reps)]
    return 4 * n / p.mean(), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def accept_rates(match, lead):
    """P(guess r matches | guesses before it matched), r = 1..LOOK."""
    out = []
    for r in range(match.shape[-1]):
        reach = lead >= r                       # all earlier guesses matched
        valid = torch.zeros_like(reach)
        valid[:, : match.shape[1] - 1 - r] = True  # guess r exists at this step
        sel = reach & valid
        out.append(match[..., r][sel].float().mean().item() if sel.any() else float("nan"))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--calm-repo", default="calm")
    ap.add_argument("--data", required=True)
    ap.add_argument("--ckpt", required=True, help="look.pt from Phase 8 or 8B")
    ap.add_argument("--out", default="phase9_out")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--context", type=int, default=512)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--chunks", type=int, default=16, help="chunks written per prefix (16 = 64 tokens)")
    ap.add_argument("--eval-n", type=int, default=4000)
    ap.add_argument("--eval-batch", type=int, default=32)
    ap.add_argument("--check-n", type=int, default=200, help="positions run through the real loop (lossless check)")
    ap.add_argument("--seed", type=int, default=9)
    args = ap.parse_args()
    dev, n = args.device, args.chunks
    torch.manual_seed(args.seed)

    m = load_calm(args.calm_repo, dev, torch.float32)
    look = Lookahead(m, layers=args.layers).to(dev)
    look_st, calm_st = load_heads(args.ckpt, dev)
    look.load_state_dict(look_st); load_tuned(m, calm_st)
    for q in list(m.parameters()) + list(look.parameters()):
        q.requires_grad_(False)
    look0 = Lookahead(m, layers=args.layers).to(dev)            # untrained: o = h, a copy of the reference head
    m.eval(); look.eval(); look0.eval()
    ref = "CALM-M with 8B's tuned top layers" if calm_st else "released CALM-M"
    print(f"reference model: {ref}; device: {dev}", flush=True)

    data = Windows(args.data, args.context + 16, 1, 0)
    starts = data.val_starts(args.eval_n, args.context)        # seed 1234: the Phase 7/8 test positions
    S = m.generative_head.noise_size
    gen = torch.Generator().manual_seed(args.seed)
    rows = {"shared": [], "independent": [], "untrained": []}
    accs = {k: [] for k in rows}
    leads_all = {k: [] for k in rows}
    noises, tokens = [], []
    t0 = time.time()
    for i in range(0, len(starts), args.eval_batch):
        s = starts[i:i + args.eval_batch]
        pre = torch.from_numpy(data.data[s[:, None] + np.arange(args.context)[None]].astype(np.int64)).to(dev)
        noise = draw_noise(gen, (len(s), n, S), dev)
        other = draw_noise(gen, (len(s), n, S), dev)
        H, T = trajectory(m, pre, noise)
        for name, lk, nz in [("shared", look, noise), ("independent", look, other), ("untrained", look0, noise)]:
            match, lead = leads(m, lk, H, T, nz)
            rows[name] += [schedule(r, n) for r in lead.tolist()]
            accs[name].append(match.cpu()); leads_all[name].append(lead.cpu())
        if i < args.check_n:
            noises.append(noise.cpu()); tokens.append(T.cpu())
        if (i // args.eval_batch) % 10 == 0:
            print(f"{i + len(s)}/{len(starts)} positions  {time.time() - t0:.0f}s  "
                  f"tokens/pass so far {4 * n / np.mean(rows['shared']):.2f}", flush=True)

    res = {"args": vars(args), "reference": ref, "variants": {}}
    for name in rows:
        match, lead = torch.cat(accs[name]), torch.cat(leads_all[name])
        tpp, lo, hi = boot_tpp(rows[name], n)
        res["variants"][name] = {"tokens_per_pass": tpp, "ci": [lo, hi], "accept_rate_r": accept_rates(match, lead),
                                 "mean_lead": lead[:, : n - 1].float().mean().item(), "per_position_passes": rows[name]}
        print("EVAL", name, json.dumps({k: v for k, v in res["variants"][name].items() if k != "per_position_passes"}), flush=True)

    # Lossless check: the real draft-and-verify loop must write exactly CALM-M's tokens.
    noises, tokens = torch.cat(noises)[: args.check_n], torch.cat(tokens)[: args.check_n]
    same, pass_ok, t_spec, t_calm = 0, 0, 0.0, 0.0
    sync = (lambda: torch.cuda.synchronize()) if dev.startswith("cuda") else (lambda: None)
    for k in range(len(tokens)):
        s = starts[k]
        pre = torch.from_numpy(data.data[s: s + args.context].astype(np.int64)).to(dev)
        nz = noises[k].to(dev)
        sync(); a = time.time()
        out, passes = real_loop(m, look, pre, nz)
        sync(); b = time.time()
        trajectory(m, pre[None], nz[None])
        sync(); c = time.time()
        t_spec += b - a; t_calm += c - b
        same += int(torch.equal(out.cpu(), tokens[k]))
        pass_ok += int(passes == res["variants"]["shared"]["per_position_passes"][k])
    res["lossless"] = {"checked": len(tokens), "identical": same, "passes_match_simulation": pass_ok,
                       "seconds_per_position_draft_verify": t_spec / max(len(tokens), 1),
                       "seconds_per_position_calm": t_calm / max(len(tokens), 1)}
    print("LOSSLESS", json.dumps(res["lossless"]), flush=True)

    os.makedirs(args.out, exist_ok=True)
    json.dump(res, open(os.path.join(args.out, "metrics_phase9.json"), "w"))
    report = make_report(res, n)
    open(os.path.join(args.out, "phase9_report.txt"), "w").write(report)
    print(report)


def make_report(res, n):
    v, L = res["variants"], res["lossless"]
    lines = ["Phase 9 report (rules: PREREGISTRATION_PHASE9.md)", f"reference model: {res['reference']}",
             f"{len(v['shared']['per_position_passes'])} test positions, {n} chunks ({4 * n} tokens) each", "",
             f"  {'guesses':40s}{'tokens/pass':>12s}  {'95% CI':>15s}  {'accept r=1':>10s}{'r=2':>7s}{'r=3':>7s}",
             f"  {'CALM-M alone':40s}{4.0:12.2f}"]
    names = {"shared": "trained heads, shared noise", "independent": "trained heads, other noise (control)",
             "untrained": "untrained heads, shared noise (control)"}
    for k, label in names.items():
        a = v[k]["accept_rate_r"]
        lines.append(f"  {label:40s}{v[k]['tokens_per_pass']:12.2f}  {v[k]['ci'][0]:6.2f} to {v[k]['ci'][1]:5.2f}  "
                     f"{a[0]:10.1%}{a[1]:7.1%}{a[2]:7.1%}")
    s = v["shared"]
    h1 = s["tokens_per_pass"] >= 6.0 and s["ci"][0] > 4.0
    h2 = L["identical"] >= 0.99 * L["checked"]
    lines += ["", "PRE-REGISTERED TESTS",
              f"  H1  {s['tokens_per_pass']:.2f} tokens/pass, CI {s['ci'][0]:.2f} to {s['ci'][1]:.2f}   need >= 6.0 and CI bottom > 4.0  ->  {'PASS' if h1 else 'FAIL'}",
              f"  H2  real loop identical to CALM-M on {L['identical']}/{L['checked']} positions   need >= 99%  ->  {'PASS' if h2 else 'FAIL'}",
              "", "NOT DECIDING",
              f"  pass counts of the real loop equal the simulation on {L['passes_match_simulation']}/{L['checked']} positions",
              f"  wall clock, batch 1: draft-and-verify {L['seconds_per_position_draft_verify']:.2f}s vs CALM-M {L['seconds_per_position_calm']:.2f}s per {4 * n} tokens"]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
