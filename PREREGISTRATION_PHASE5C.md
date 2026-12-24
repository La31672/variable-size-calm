# Pre-registration: Phase 5c, cheaper fallback (redo only the broken half)

Written and committed before any per-half numbers are computed.

## Question

In Phase 5b, a rejected 16-token draft was thrown away whole and replaced by two 8-token
vectors (3 steps). Often only one half is wrong. If the decoder's confidence can say which
half, only that half needs redoing (2 steps), and the other half of the draft is kept.

## Data and models

As Phase 5b: Phase 4 prose spans, WikiText (2,000) for development, CNN (2,016) test used
once; own K = 16 and K = 8 autoencoders.

## Policy

Decode the K = 16 draft. For each 8-token half, confidence = the lowest chosen-token
probability in that half. A half with confidence ≥ t is kept from the draft; a half below
t is redone with one K = 8 vector. Steps per span = 1 + number of halves redone (1 to 3).
A span is lost if any kept half is wrong or any redone half fails at K = 8.
t: the lowest value on a 0.00–1.00 grid (step 0.01) at which WikiText spans lost ≤ fixed
K = 8's loss + 1 point (same budget as 5a and 5b).

## Hypotheses (CNN; 95% CIs from 2,000 bootstraps over CNN documents, t fixed)

- **H1:** ≥ 10.0 tokens per step (CI lower bound > 8.0), spans lost ≤ fixed K = 8 + 2 points.
- **H2:** beats Phase 5b's whole-draft fallback (its frozen threshold 0.41) by ≥ +0.5 tokens
  per step, paired over the same bootstrap samples, CI lower bound > 0.

Not deciding: the upper bound with perfect per-half detection; code spans.

## What each outcome means

- Both pass: use per-half fallback in the prototype generator.
- H2 pass, H1 fail: an improvement, but more is needed (finer fallback, or a better K = 16
  autoencoder so fewer drafts break).
- H2 fail: errors are not local to one half often enough; keep whole-draft fallback.
