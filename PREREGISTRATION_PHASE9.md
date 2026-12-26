# Pre-registration: Phase 9, a lossless shared-noise check

Written and committed before the run. Code: `phase9_shared_noise.py`.

## Why

Phase 8B (CALM-M's top 2 layers tuned) failed on speed (4.08 tokens/pass) but showed that its lookahead
guesses are usable: keeping every guess (16 tokens/pass) gave BrierLM 0.39 against CALM-M's 0.64. Phase 7's
equivalent row scored 0.00. What failed was the accept rule: the decoder's confidence rejected almost every guess
and did not follow guess quality.

Phase 9 replaces that rule with an exact check.

## Method

- The noise for every future chunk is drawn in advance. CALM-M's head is deterministic given the noise.
- The lookahead heads guess chunk c with the same noise CALM-M will use for chunk c.
- The next backbone pass appends the guessed chunks to its input. CALM-M computes its own chunk at each guessed
  position. A guess is kept only if its 4 tokens equal CALM-M's. The first mismatch is replaced by CALM-M's own
  chunk, which that pass computes anyway.
- The output is therefore exactly CALM-M's own sample. A pass writes 1 to 4 chunks.
- No training. The heads are `look.pt` from Phase 8 (frozen backbone), so the reference model is the released,
  unchanged CALM-M and the output must equal its own sample. If time allows, the same script runs on Phase 8B's
  `look.pt` (reference: CALM-M with 8B's tuned layers) as a second, separately reported run under the same rules.
- The context is not truncated, so verification passes see exactly what step-by-step generation sees.

## Data

The 4000 held-out test positions of Phases 7 and 8 (`val_starts`, seed 1234). 512-token prefix, 64 tokens
(16 chunks) written per position. Noise seed 9. The first pass of each position can't check anything, so the
best possible score is 64 tokens in 5 passes = 12.8 tokens/pass.

## Tests (decided on the trained heads with shared noise)

- **H1 (speed):** tokens per backbone pass ≥ 6.0, and the bottom of the 95% bootstrap CI (over positions) > 4.0.
- **H2 (lossless):** on the first 200 positions, the real draft-and-verify loop writes exactly CALM-M's
  64 tokens on ≥ 99% of them. Any mismatch can only come from float rounding (different matrix sizes); each one
  is reported.

## Reported, not deciding

- The same guesses with independent noise (shows how much the shared noise matters).
- Untrained heads with shared noise (o = h, a copy of CALM-M's head). Shows what the training added.
- Acceptance rate for each guess position r = 1, 2, 3, given that the earlier guesses matched.
- Whether the real loop's pass counts equal the simulation's.
- Wall-clock time per 64 tokens at batch 1, draft-and-verify against CALM-M alone. This implementation recomputes
  the full context every pass (no KV cache) and is not tuned for speed.

## What would change the plan

- **H1 PASS:** the lossless variable-size result. It becomes the paper's main result. Next: wall-clock with a KV
  cache and more heads/training.
- **H1 FAIL but trained-heads acceptance clearly above both controls:** the idea works but the heads are too weak.
  Next: train the heads with this exact acceptance in mind (self-distillation on CALM-M's own samples with shared
  noise).
- **H1 FAIL and no gap to the controls:** exact token matching is too strict for these heads. Reported as a
  negative result.
