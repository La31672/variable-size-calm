# Variable-size CALM

Research on whether a CALM-style model ([Shao et al., 2025](https://arxiv.org/abs/2510.27688)) should choose how many tokens to pack into each step, instead of always using a fixed chunk of 4.

## Probe: do easy chunks have spare room?

`probe_calm.py` runs the released CALM autoencoder (4 tokens -> 128 numbers). For every chunk it measures how much random noise the vector survives before decoding breaks (the margin), and compares that with how hard Llama 3.2 1B finds the same text (surprisal).

### Setup

```
git clone https://github.com/shaochenze/calm
python -m venv .venv
.venv\Scripts\python -m pip install torch "transformers>=4.43,<4.50" safetensors scipy
.venv\Scripts\python probe_calm.py --lm unsloth/Llama-3.2-1B
```

### First result (2026-12-23, 84 chunks, built-in samples, seed 0, CPU)

| | Chunks | Spearman(surprisal, margin) | p |
|---|---|---|---|
| All samples | 84 | -0.465 | 8.4e-06 |
| English only | 65 | -0.386 | 0.0015 |

Easier text has more spare room in its vector. 84 chunks is too few to rely on; Phase 1 repeats this on 5,000+ chunks.

Per-chunk scores are in `calm_probe_results.csv` and the full output is in `probe_out.txt`.
