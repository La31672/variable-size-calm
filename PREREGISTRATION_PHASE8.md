# Pre-registration: Phase 8, lookahead heads in CALM's own vector space

Written and committed before the run. Code: `phase8_lookahead.py`, scoring: `phase8_score.py`.

## Why

Phase 7 failed (8.0 tokens/pass, BrierLM about 0). A small head on a frozen CALM-M could not predict vectors of
*our* K=8 and K=16 autoencoders: even the 8-token head reached only a third of CALM-M's Brier-1, and its training
skill went flat at about 0.028. Our reading: the frozen hidden states were trained for CALM's own K=4 vectors, and
a new vector space is too far from them. Phase 8 removes that mismatch. Every vector is a released K=4 latent,
decoded by the released decoder (which rebuilds 100% of WikiText and 99.9% of CNN spans in Phase 4).

## Design (fixed)

- CALM-M (released, frozen, float32) and its released K=4 autoencoder.
- One backbone pass at position i writes chunk i+1 with CALM-M's own head (always kept, so the first 4 tokens of
  every pass are exactly CALM-M's).
- A lookahead trunk (3 causal transformer layers, d = 1024, 16 heads) reads [h_i, emb(chunk i+1), emb(chunk i+2)]
  (embeddings from CALM-M's own input layers) and a trainable copy of CALM-M's head (warm start) turns its
  outputs into guesses for chunks i+2, i+3, i+4. Training uses the true chunks as input (teacher forcing).
- Draft-and-check: a guessed chunk is kept only if the decoder's lowest token probability in it is >= t; the
  first unsure chunk and all after it are dropped. A pass writes 4 to 16 tokens. t = 1.01 is exactly CALM-M.
- Training: FineWeb-Edu tokens (as Phase 7), context 512, batch 16, AdamW lr 3e-4, cosine, energy score with
  8 samples, about 8 hours on a Kaggle T4.
- Sanity head (not used for generation): a fresh energy head trained on h_i -> chunk i+1, compared with CALM-M's
  own head on the same batches.

## Evaluation (fixed)

- Metric: as Phase 7. Each prefix (512 tokens) gets two independent 16-token continuations; BrierLM over n = 1..4
  against the true next 16 tokens; tokens per backbone pass = 16 / mean passes.
- Tuning set: 2000 positions from the held-out FineWeb tail (seed 4321). Grid t in {0.5, 0.6, 0.7, 0.8, 0.9,
  0.95, 0.99}. Chosen t = the smallest t whose BrierLM is >= 0.95 x CALM-M's on the tuning set (0.99 if none).
- Test set: 4000 held-out positions (seed 1234; the first 1000 are Phase 7's positions), run once with CALM-M,
  the chosen t, t = 1.01 (control: must match CALM-M) and t = 0 (keep everything, 16 tokens/pass).
- 95% CIs: 2000 bootstrap resamples of test positions, paired between models.

## Hypotheses (test set, chosen t)

- **H1 (speed):** tokens per backbone pass >= 6.0 (1.5x CALM-M) and the CI bottom > 4.0.
- **H2 (quality):** BrierLM ratio lookahead / CALM-M >= 0.90 (point estimate; CI reported). Brier-1 ratio is
  reported as a secondary, less noisy check.
- Phase 8 succeeds only if both pass.

## Sanity and reporting (not deciding)

- Sanity S1: our fresh head's skill on chunk i+1 should be within 0.01 of CALM-M's own head. If it is far below,
  our training recipe is the weak part, and the lookahead result is reported with that caveat.
- Reported regardless of outcome: lookahead skills for chunks +2, +3, +4, the tuning curve, and the t = 0 and
  t = 1.01 rows.
- Cost note: tokens per pass counts backbone passes. The lookahead trunk (3 small layers over at most 3 inputs) is
  extra work per pass and is reported, not hidden.
