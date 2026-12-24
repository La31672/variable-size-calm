"""Per-token Llama 3.2 1B surprisal for every Phase 4 span (same setup as phase4_eval.py --difficulty)."""
import sys, numpy as np, pandas as pd, torch
from transformers import AutoModelForCausalLM
d = pd.read_csv(sys.argv[1])
lm = AutoModelForCausalLM.from_pretrained("unsloth/Llama-3.2-1B", torch_dtype=torch.float32).eval()
torch.set_num_threads(2)
out = {}
for k, (doc, g) in enumerate(d.sort_values(["doc", "span_index"]).groupby("doc", sort=False)):
    ids = [int(t) for s in g.token_ids for t in s.split()]
    x = torch.tensor([[128000] + ids])
    with torch.no_grad():
        logp = torch.log_softmax(lm(x).logits.float(), -1)[0, :-1]
    out[doc] = (-logp.gather(-1, x[0, 1:, None]).squeeze(1) / np.log(2)).numpy().astype(np.float32)
    if k % 20 == 0: print(k, doc, flush=True)
np.savez_compressed(sys.argv[2], **out)
print("done")
