"""Check that phase4_train_ae.py's Autoencoder is exactly CALM's architecture:
load the released CALM-Autoencoder weights into it and measure exact reconstruction
(result on 2026-12-23: 0.9997 on WikiText-103 validation text)."""
import re
import sys

import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

from phase4_train_ae import Autoencoder

path = None
for f in ("model.safetensors", "pytorch_model.bin"):
    try:
        path = hf_hub_download("cccczshao/CALM-Autoencoder", f)
        break
    except Exception:
        pass
if path.endswith("safetensors"):
    from safetensors.torch import load_file
    sd = load_file(path)
else:
    sd = torch.load(path, map_location="cpu", weights_only=False)

m, new = Autoencoder(4), {}
for k, v in sd.items():
    k2 = k.replace("encoder.embed_tokens", "embed").replace("decoder.lm_head_weight", "embed.weight")
    mm = re.match(r"(encoder|decoder)\.(encoder|decoder)_layers\.(\d)\.(.*)", k2)
    if mm:
        side, _, i, rest = mm.groups()
        blk = {"encoder": ["enc1.0", "enc2.0"], "decoder": ["dec1.0", "dec2.0"]}[side][int(i)]
        rest = rest.replace("mlp.gate_proj", "gate").replace("mlp.up_proj", "up").replace("mlp.down_proj", "down").replace("layernorm", "norm")
        k2 = f"{blk}.{rest}"
    k2 = (k2.replace("encoder.squeeze_layer", "squeeze").replace("encoder.norm", "enc_norm").replace("encoder.hidden_to_latent", "to_latent")
            .replace("decoder.latent_to_hidden", "from_latent").replace("decoder.expand_layer", "expand").replace("decoder.norm", "dec_norm"))
    new[k2] = v
missing, unexpected = m.load_state_dict(new, strict=False)
print("missing", missing, "unexpected", unexpected)

tok = AutoTokenizer.from_pretrained("cccczshao/CALM-Autoencoder")
src = sys.argv[1] if len(sys.argv) > 1 else "wikitext103_val.parquet"
text = " ".join(r for r in pq.read_table(src).column("text").to_pylist()[:200] if r.strip())
ids = tok(text, add_special_tokens=False).input_ids
n = len(ids) // 4
ch = torch.tensor(ids[:n * 4]).view(n, 4)
m.eval()
ok = torch.cat([m.exact_recon(ch[i:i + 256]) for i in range(0, n, 256)])
print(f"{n} chunks, exact reconstruction with the released weights in this code: {ok.float().mean():.4f}")
