import sys, numpy as np, torch
sys.path.insert(0, "/home/claude/phase3"); sys.path.insert(0, "/home/claude/phase4")
from phase3 import load_calm
from phase6_generator import energy_score
torch.set_grad_enabled(False); torch.manual_seed(0)
m = load_calm("/home/claude/ext/calm", "cpu")
d = np.memmap("/home/claude/phase4/t_tokens.bin", dtype=np.uint32, mode="r")
rng = np.random.default_rng(0)
res = []
for w in range(6):
    s = int(rng.integers(0, len(d) - 520))
    ids = torch.from_numpy(d[s:s + 512].astype(np.int64))[None]
    n = 128
    emb = m.transformer.embed_tokens(ids).reshape(1, n, -1)
    h = m.transformer(inputs_embeds=m.embed_proj(emb))[0][0, :-1]           # predicts chunks 1..n-1
    lat = m.ae_model.encoder(input_ids=ids.view(n, 4)[1:])                    # [n-1, 1?, 2L]
    lat = lat.reshape(n - 1, -1)
    mean, log_std = lat.chunk(2, -1)
    z = mean + log_std.exp() * torch.randn_like(mean)
    samp = m.generative_head.sample(h.unsqueeze(0).repeat(8, 1, 1)).permute(1, 0, 2)   # [n-1, 8, L]
    es = energy_score(samp, z).item()
    flat = z
    guess = flat[torch.randint(0, len(flat), (len(flat), 8))]
    eg = energy_score(guess, z).item()
    res.append((es, eg)); print(w, es, eg, 1 - es / eg, flush=True)
es, eg = np.mean(res, 0); print("CALM-M skill4:", 1 - es / eg, "latent rms", z.pow(2).mean().sqrt().item())
