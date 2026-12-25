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

## Phase 4: does easy text pack into bigger chunks? (2026-12-24)

Rules in `PREREGISTRATION_PHASE4.md`, committed before measuring. Training: `phase4_train_ae.py` (CALM architecture, verified by `phase4_check_arch.py`: the released weights rebuild 99.97% of chunks in this code), 200M FineWeb-Edu tokens per K on Kaggle T4s. Analysis: `phase4_eval.py`, report `phase4_eval_report.txt`, data `phase4_eval_results.csv`.

Training (held-out FineWeb-Edu, exact chunk reconstruction, all 200M tokens): K=2 **99.1%**, K=4 **99.0%**, K=8 **98.0%**, K=16 **85.0%** (`metrics_k*.json`). The first K=4 run crashed on its first step with a CUDA index error on GPU 0; K=2 and K=4 were rerun with token-id checks (`phase4b_kaggle.ipynb`, 220 and 226 min). Our own K=2 and K=4 were added to the table below on 2026-12-24.

Evaluation on 4,618 unseen 16-token spans (a span survives if all its pieces rebuild exactly):

| Model | WikiText | CNN | Python code | Prose, easiest 25% | Prose, hardest 25% |
|---|---|---|---|---|---|
| Released CALM K=4 (reference, ~75x more data) | 100.0% | 99.9% | 95.3% | 99.8% | 100.0% |
| Ours, K=2 | 99.0% | 99.4% | 16.1% | 99.1% | 99.1% |
| Ours, K=4 | 95.6% | 97.6% | 3.3% | 97.4% | 95.2% |
| Ours, K=8 | 93.7% | 95.6% | 3.3% | 96.2% | 92.7% |
| Ours, K=16 | 74.5% | 78.8% | 2.2% | 79.7% | 67.9% |

| Pre-registered test (K=16, prose) | Result | Outcome |
|---|---|---|
| H1: easiest minus hardest quarter >= +10 points | +11.8 (CI +7.0 to +16.3) | **PASS** |
| H2: surprisal vs failure after controlling rarity, inside (-0.10, +0.10) | +0.008 (CI -0.033 to +0.046) | **SUPPORTED** |

**Conclusion:** easy prose survives 16-token packing more often than hard prose, so the gate passes. As predicted, the difference is all word rarity, not context: a context-free autoencoder cannot use context. Per the decision rule, go to Phase 5.

Caveats and secondary results:
- **Code fails almost completely** at K=8 and 16 (2-3% of spans), and also for our own K=4 (3.3%) and largely for K=2 (16%), while the released K=4 handles it (95%). Since even our K=4 fails, the cause is the training data (FineWeb-Edu has very little code), not chunk size. Retraining with code in the mix is needed before saying anything about code.
- **On prose, K=8 costs little against our own K=4** (93.7/95.6% vs 95.6/97.6% on WikiText/CNN, about 2 points); the big drop comes at K=16. Note that our own K=4 already loses 2-4% of prose spans, so the 'spans lost' numbers in Phase 5 are best compared with fixed K=8 or our own K=4, not with the released K=4.
- The H1 margin is modest: +11.8 points against a +10 threshold, with a CI lower bound of +7.0 (the rule only required it to be above 0).
- Oracle variable chunking (largest K in 16/8/4 that survives; an upper bound that uses the answer) averages **12.0 tokens per vector on prose**, 3x fewer vectors than fixed K=4. On code it is 4.1, because almost nothing packs.
- A simple rarity router (K=16 when rarity is low, else K=8) barely beats fixed K=8: 8.3-8.6 tokens per vector with about the same loss. The gap between that and the oracle's 12.0 is the router problem Phase 5 has to solve.
- Disclosure: a smoke test of `phase4_eval.py` was run on 12 CNN/DailyMail test articles with random difficulty values before the real run. Survival rates on those articles were seen; no difficulty relationship was.

## Phase 4c: more data, with code (2026-12-25)

`phase4c_kaggle.ipynb`: K=16 and K=8 retrained on 500M tokens of a 600M-token mix (FineWeb-Edu plus 15% Python from codeparrot-clean-valid), about 8.7 h each. Held-out exact chunk reconstruction: K=16 **91.2%** (was 85.0%), K=8 **99.25%** (was 98.0%) (`metrics_k16c.json`, `metrics_k8c.json`). Same 4,618 spans as Phase 4 (`phase4_eval_results.csv`, columns `survive_k16c`, `survive_k8c`):

| Model | WikiText | CNN | Python code | Prose, easiest 25% | Prose, hardest 25% |
|---|---|---|---|---|---|
| K=16, Phase 4 (200M tokens) | 74.5% | 78.8% | 2.2% | 79.7% | 67.9% |
| **K=16, Phase 4c (500M, with code)** | **80.8%** | **85.0%** | **74.4%** | 86.6% | 75.1% |
| K=8, Phase 4 | 93.7% | 95.6% | 3.3% | 96.2% | 92.7% |
| **K=8, Phase 4c** | **96.2%** | **98.3%** | **89.4%** | 97.8% | 96.3% |

- Code was a data problem, as Phase 4 suspected: it now packs at K=16 for 74% of spans (was 2%).
- The Phase 4 effect holds with the new K=16: easiest minus hardest prose quarter = +11.5 points (CI +8.0 to +14.7).
- Oracle variable chunking (16 / 8 / released 4) rises to 12.6 tokens per vector on WikiText (was 11.6), 13.5 on CNN (12.3) and 10.9 on code (4.1).
- Not pre-registered: a follow-up measurement, not a new test.
- Draft-and-check rerun with the Phase 4c autoencoders (same scripts and threshold rules; follow-up, not a new pre-registration; `phase5b_report_4c.txt`, `phase5c_report_4c.txt`). On CNN: whole-draft check (5b) **10.2 tokens/step at 2.7% spans lost** (AUROC 0.958); per-half fallback (5c) **11.5 tokens/step at 2.3% lost** (CI 11.1 to 11.9), against 10.6 at 4.7% with the Phase 4 autoencoders and 1.7% for fixed K=8 (8 tokens/step). With better autoencoders the whole-draft check improves too, so the per-half gain over it shrinks to +0.26 (CI +0.02 to +0.49), below 5c's +0.5 bar.

## Phase 5a: can a router pick the chunk size? (2026-12-24)

Rules in `PREREGISTRATION_PHASE5A.md`, committed before the CNN test spans were scored. Script `phase5a_router.py` (per-token surprisal from `token_feats.py`), report `phase5a_report.txt`. Routers choose K=16 or K=8 for each 16-token prose span, with the threshold set on WikiText so spans lost stay within fixed K=8's loss + 1 point, then frozen and applied to CNN.

| Router (CNN test) | Sees | Tokens per vector | Spans lost | AUROC (K=16 survives) |
|---|---|---|---|---|
| Fixed K=8 | nothing | 8.0 | 4.4% | - |
| R0 rarity rule (Phase 4) | the span | 8.3 | 4.5% | 0.68 |
| R1 logistic, 9 text features | the span | 8.6 | 4.8% | 0.77 |
| R2 logistic, previous span + document so far | only earlier text | 8.0 | 4.4% | 0.64 |
| R3 exact round-trip check (= oracle) | the span, encoded and decoded | 13.2 | 4.4% | - |

| Pre-registered test | Result | Outcome |
|---|---|---|
| H1: R1 beats R0 by >= +1.0 tokens/vector | +0.39 (CI +0.32 to +0.47) | **FAIL** |
| H2: R2 beats fixed K=8 by >= +0.5 tokens/vector | +0.02 (CI +0.01 to +0.03) | **FAIL** |

**Conclusion:** cheap predictors can't choose the chunk size. Text features rank spans reasonably (AUROC 0.77), but not precisely enough: to keep losses at K=8's level, they can only send 15% of spans to K=16, while 79% would actually survive. Earlier text says almost nothing about whether the next 16 tokens will pack (AUROC 0.64; whether the previous span survived matches the next one only 71% of the time, below the 79% base rate).

What this means, per the pre-registered decision rule:
- **Training-data segmentation:** use the exact round-trip check (encode at K=16, decode, compare; fall back to 8, then 4). It is the oracle, and it is cheap because the autoencoder is tiny next to the language model.
- **Generation:** the chunk size can't be decided reliably ahead of time from context. The generator should either predict the length jointly with the vector (trained on round-trip labels) or propose a long chunk and fall back when the decoder is unsure (draft-and-check).
- The strongest single feature is the rarest token in the span (weight -0.90): one rare word is enough to break a 16-token chunk.

Caveats: logistic regression and default gradient boosting only; a strict loss budget (K=8 + 1 point); features from one 1B language model; prose only.

## Phase 5b: draft-and-check, and flexible boundaries (2026-12-24)

Rules in `PREREGISTRATION_PHASE5B.md`, committed before running. Script `phase5b.py`, report `phase5b_report.txt`, data `phase5b_draft.csv`, `phase5b_flexible.csv`. The generator always drafts a 16-token vector; if the decoder's lowest token probability is below a threshold (0.41, set on WikiText), the draft is thrown away and two 8-token vectors are used. The wasted draft counts as a step.

| CNN test | Result |
|---|---|
| Decoder confidence spots broken K=16 chunks (AUROC) | **0.955** (CI 0.944 to 0.965) |
| Draft-and-check | **9.0 tokens per step**, 5.1% spans lost (fixed K=8: 8.0 and 4.4%) |
| Perfect detection (upper bound for this policy) | 11.2 tokens per step |

| Pre-registered test | Result | Outcome |
|---|---|---|
| H1: AUROC >= 0.85, CI bottom >= 0.80 | 0.955 (CI 0.944 to 0.965) | **PASS** |
| H2: >= 10.0 tokens per step, CI bottom > 8.0 | 9.0 (CI 8.6 to 9.4) | **FAIL** |

**Conclusion:** the decoder knows when it is wrong, much better than any router could guess ahead of time (0.955 vs 0.64-0.77 in Phase 5a). But with the strict loss budget, enough good drafts are thrown away, and each rejected draft costs an extra step, that the gain over fixed K=8 is only about 1 token per step. Per the decision rule: detection works, the fallback cost eats the gain; next try cheaper fallbacks (e.g. K=12, or re-encoding only the broken half) or predicting the length jointly. The 9.0 is still 2.25x fewer steps than CALM's fixed K=4 on these spans, but quality of generated text has not been measured.

Secondary: adding Gaussian noise of 1-4x the encoder's own posterior std barely changes anything (the posterior std is small), so it is not a good stand-in for real generator errors; that needs a trained generator.

Exploratory (not pre-registered): letting 16/8/4-token chunks start at any multiple of 4 instead of aligned positions raises the oracle from 12.1 to 12.7 tokens per vector on WikiText and 12.7 to 13.4 on CNN, with the same losses. A useful but modest gain (about 5%).

## Phase 5c: redo only the broken half (2026-12-24)

Rules in `PREREGISTRATION_PHASE5C.md`, committed before running. Script `phase5c.py`, report `phase5c_report.txt`. Same as 5b, but confidence is checked per 8-token half: a confident half is kept from the 16-token draft and only an unsure half is redone with one K=8 vector (2 steps instead of 3).

| CNN test | Tokens per step | Spans lost |
|---|---|---|
| Fixed K=8 | 8.0 | 4.4% |
| Whole-draft fallback (5b) | 9.0 | 5.1% |
| **Per-half fallback (5c)** | **10.6** (CI 10.2 to 11.0) | 4.7% |
| Per-half, perfect detection | 13.0 | - |

| Pre-registered test | Result | Outcome |
|---|---|---|
| H1: >= 10.0 tokens per step, CI bottom > 8.0, loss <= K=8 + 2 points | 10.6, CI 10.2 to 11.0, 4.7% lost | **PASS** |
| H2: beats whole-draft fallback by >= +0.5 | +1.62 (CI +1.51 to +1.70) | **PASS** |

**Conclusion:** errors are local: 91% of broken drafts have exactly one broken half. Drafting 16 tokens and redoing only the half the decoder is unsure about reaches 10.6 tokens per step, 2.65x fewer steps than CALM's fixed K=4, while losing only 0.3 points more spans than fixed K=8. This is the design for the prototype generator. Still unmeasured: whether a trained generator's 16-token vectors are good enough for this to hold, and text quality (BrierLM).

## Phase 6: small generator pilot (stopped) (2026-12-24)

`phase6_generator.py` trains a CALM-style generator from scratch in two modes, fixed4 and draft16 (`PREREGISTRATION_PHASE6.md`). CPU smoke tests on repeated text confirmed the pipeline learns and that drafting, checking and fallback work end to end. On Kaggle, the full run was stopped after about 400M tokens because its losses were barely below the level of a model that ignores context.

Short tuning runs (`run_phase6_tune.py`, training data only, about 170M tokens each) measured **skill** = 1 - energy score / energy score of guessing a typical vector (0 = no context used, 1 = perfect):

| Run | Skill, 8-token head | Skill, 16-token head |
|---|---|---|
| Pilot recipe | 0.016 | 0.010 |
| CALM input layer, normalized latents, lr 3e-4 | 0.016 | 0.010 |
| Released CALM-M, own head (reference, `calm_skill.py`) | 0.049 (4-token) | - |

Even the fully trained CALM-M scores only 0.049, so in this latent space a model is only a little better than guessing, and small models trained for hours from scratch would give near-zero BrierLM for both fixed4 and draft16. The pre-registered Phase 6 tests were therefore not run; the design moved to Phase 7. (The token-LM sanity check ran out of GPU memory and was dropped, since the CALM-M reference answers the same question.)

## Phase 7: draft heads on a frozen CALM-M (2026-12-25): FAIL

`phase7_heads.py`: CALM-M's transformer stays frozen; two new heads (16-token draft with our K=16 autoencoder, 8-token fallback with our K=8, 15M parameters) were trained on its hidden states for 8 hours (451M tokens). Baseline = CALM-M itself. Rules: `PREREGISTRATION_PHASE7.md`. Results: `phase7_report.txt`, `phase7_curve.png`, `metrics_phase7.json` (1,000 held-out positions, two 16-token continuations each).

| Model | Tokens/pass | BrierLM | Brier-1 | Token acc. |
|---|---|---|---|---|
| CALM-M (fixed K=4) | 4.0 | 0.82 | 0.030 | 3.4% |
| draft16, t = 0.5 (pre-registered) | 8.0 | 0.00 | 0.012 | 0.9% |
| draft16, t = 0 (keep all 16) | 16.0 | 0.00 | 0.007 | 0.7% |
| 8-token head only | 8.0 | 0.00 | 0.011 | 0.7% |

| Pre-registered test (t = 0.5) | Result | Outcome |
|---|---|---|
| H1: >= 10 tokens per pass | 8.0 (CI 8.0 to 8.0) | **FAIL** |
| H2: BrierLM >= 90% of CALM-M's | 0.000 | **FAIL** |

**Reading:** the decoder was confident about almost no generated 16-token vector, so the check fell back every time; and even the 8-token head reached only a third of CALM-M's Brier-1 and almost never got two tokens in a row right. Training skill went flat (8-token 0.027 at step 28k, 0.028 at the end, against 0.049 for CALM-M's own head on its own vectors), so more training would not fix it. Our explanation: CALM-M's frozen hidden states were trained for its own K=4 vector space; our autoencoders define a different space, and a small head on frozen states cannot bridge it. The packing and checking results (Phases 4-5c) do not depend on this. BrierLM here scores 16 freely generated tokens, which is much harsher than CALM's paper setting, so absolute values are not comparable with the paper.

## Phase 8: lookahead heads in CALM's own vector space (running)

`phase8_lookahead.py`: stays in CALM's own space. Each backbone pass, CALM-M's own head writes the next 4 tokens (always kept); a small causal lookahead trunk (3 layers) and a warm-started copy of CALM-M's head guess the next 1-3 chunks as released K=4 vectors; a guessed chunk is kept only if the released decoder is confident about all its tokens. A pass writes 4 to 16 tokens, and the worst case is plain CALM-M. A fresh head trained on the next chunk checks the training recipe against CALM-M's own head. Rules: `PREREGISTRATION_PHASE8.md` (threshold picked on a 2,000-position tuning set; test on 4,000 positions; H1: >= 6 tokens per pass; H2: BrierLM >= 90% of CALM-M's). Notebook `phase8_kaggle.ipynb`, scoring `phase8_score.py`. Results pending.
