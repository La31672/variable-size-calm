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

## Phase 1: the effect at scale (2026-12-23, 5,532 chunks)

`phase1.py` builds 5,532 English chunks (WikiText-103 test 2,636, AG News 1,307, Python stdlib code 1,382, boilerplate 207), labels each by type, and measures three versions of "spare room" against Llama 3.2 1B surprisal. Report: `phase1_report.txt`; figure: `phase1_scatter.png`; data: `phase1_results.csv`.

| Spare-room measure | All | Wiki + news (prose) | Code |
|---|---|---|---|
| Noise margin (the original probe's measure) | +0.04 | about 0 | +0.06 |
| Autoencoder posterior std | -0.22 (CI -0.24 to -0.19) | -0.32 (CI -0.35 to -0.29) | -0.04 |
| Decoder logit gap | -0.18 (CI -0.21 to -0.16) | -0.23 (CI -0.26 to -0.20) | -0.02 |

What this means:

- **The original -0.46 does not hold up.** On real text the noise margin shows no correlation. `diag_scale.py` shows this is not caused by how the noise is scaled: the 84-chunk result came from five very different hand-picked samples and also shifts with model precision and seed (-0.37 when rerun in float32).
- **The noise margin is a poor instrument.** 90% of chunks land on one of four values (0.70 to 0.85), probably because CALM's autoencoder is trained to make every vector robust to noise.
- **Two finer measures do show the effect on prose**, but not on code. They were chosen after the noise margin failed, so they must be confirmed on fresh data before they count.
- **The "numbers are hard to predict but easy to store" surprise is not confirmed** at this scale.

## Phase 1b: pre-registered confirmation (2026-12-23, 5,075 fresh chunks)

Rules in `PREREGISTRATION.md`, committed before the run. Data: WikiText-103 validation (2,503 chunks) and CNN news (2,572 chunks). Script `confirm.py`, report `confirm_report.txt`.

| Test | Result | Needed | Outcome |
|---|---|---|---|
| H1: Spearman(surprisal, posterior std) | -0.256 (CI -0.290 to -0.222) | <= -0.20, CI top < -0.10 | **PASS** |
| H2: same, controlling for token frequency and position | -0.039 (CI -0.069 to -0.008) | <= -0.10, CI top < 0 | **FAIL** |

**Conclusion: the prose signal is real but is almost all word frequency.** The autoencoder's posterior std tracks how common a chunk's tokens are (Spearman -0.86 with unigram surprisal). Once that is controlled for, almost nothing is left. That fits how CALM's autoencoder works: it sees each chunk alone, so the only "difficulty" it can know about is token rarity, not whether the context makes the chunk predictable. Per the pre-registered decision, rethink what "spare room" adds before Phase 3.

## Phase 2: the context-blind gap (2026-12-23)

`phase2.py`, report `phase2_report.txt`. CALM's autoencoder gives identical 4-token chunks identical vectors (checked), so it spends the same room on a name the second time as the first. Llama, which sees the context, does not:

| Repeated item (60 controlled texts) | 1st appearance | 2nd appearance | Drop | Easier 2nd time |
|---|---|---|---|---|
| Made-up names | 12.1 bits/token | 1.1 | 91% | 20 of 20 |
| Numbers | 9.2 | 0.4 | 96% | 20 of 20 |
| IDs | 11.5 | 1.3 | 88% | 20 of 20 |
| **All** | **10.9** | **0.9** | **92%** | **60 of 60** |

In natural text (WikiText validation + CNN), only 23 of 5,075 chunks repeat an earlier chunk on the same 4-token boundaries; those got 59% easier. That count misses repeats that fall on different boundaries.

**Conclusion:** gate passed. A repeated name carries about 92% less information the second time, but a context-blind autoencoder stores it at full cost. Together with Phase 1b (the autoencoder's "difficulty" is just token rarity), this is the evidence that a context-aware autoencoder is what variable-size chunks need.

## Phase 3: what predicts CALM's errors? (2026-12-23, Kaggle T4, 5,046 chunks)

Rules in `PREREGISTRATION_PHASE3.md`, committed before the run. Script `phase3.py`, notebooks `phase3_kaggle.ipynb` / `phase3_colab.ipynb`, report `phase3_report.txt`.

CALM-M reads the true text so far and samples each next chunk 64 times. At temperature 1 it gets a whole chunk exactly right only 0.5% of the time (consistent with the authors' Brier-4 of about 0.02), so the error measure is the share of each chunk's tokens it gets wrong.

| Signal | Spearman with CALM's errors (95% CI) |
|---|---|
| Word rarity (unigram surprisal) | +0.41 (+0.38 to +0.44) |
| Llama 3.2 1B surprisal (sees context) | +0.38 (+0.36 to +0.41) |
| Autoencoder uncertainty | +0.34 (+0.31 to +0.37) |
| Decoder logit gap | +0.11 (+0.09 to +0.15) |

| Pre-registered test | Result | Outcome |
|---|---|---|
| H1: best signal >= +0.30 | word rarity, +0.41 (CI +0.38 to +0.44) | **PASS** |
| H2: surprisal still predicts errors after controlling word frequency and position | +0.31 (CI +0.28 to +0.34) | **PASS** |

**Conclusion:** CALM's errors are predictable, and context matters beyond word frequency: surprisal keeps a +0.31 partial correlation once rarity is controlled. Per the pre-registered decision, a context-driven router is viable; go to Phase 4.

Exploratory (not pre-registered):
- The result holds in each source: partial correlation +0.34 on WikiText, +0.27 on CNN.
- Word rarity also predicts errors once surprisal is controlled (+0.35), so the two carry different information. The autoencoder's uncertainty adds nothing once both are known (-0.06).
- Sampling at temperature 1, CALM-M almost never has long confident stretches: only 2.2% of chunks get at least half their tokens right, and 0.2% sit in runs of 2 or more. A router based on CALM-M's own sampled confidence would rarely choose bigger chunks, so the bigger-chunk case rests on Phase 4's own autoencoders.
