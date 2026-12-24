# Pre-registration: Phase 5b, draft-and-check

Written and committed before the decoder-confidence numbers are computed on any span.

## Question

Phase 5a showed cheap routers can't pick the chunk size ahead of time. The alternative:
always write a 16-token vector, and fall back to two 8-token vectors when the decoder is
unsure. Does the decoder's own confidence tell us when a 16-token chunk is broken?

## Data and models

The Phase 4 prose spans (`phase4_eval_results.csv`): WikiText validation (2,000) for
development, CNN (2,016) as the test set, used once with the threshold frozen. Own
autoencoders K = 16 and K = 8 (`ae_k16.pt`, `ae_k8.pt`). Code spans: exploratory only.

## Measure

Encode each span with K = 16, decode its mean vector. Confidence = the lowest, over the 16
positions, of the decoder's softmax probability for its chosen token. A span "fails" if any
decoded token is wrong (as in Phase 4).

## Policy

Draft at K = 16. If confidence ≥ t, keep it (counted as lost if it is wrong). Otherwise
discard the draft and use K = 8 (lost if K = 8 fails). Steps per span: 1 if kept, 3 if
rejected (the wasted draft counts). Tokens per step = 16 / mean(steps).
t: the lowest value on a grid of 0.00–1.00 in steps of 0.01 at which WikiText spans lost
≤ fixed K = 8's loss + 1 point (same budget as Phase 5a).

## Hypotheses (CNN; 95% CIs from 2,000 bootstraps over CNN documents, t fixed)

- **H1:** confidence separates failed from surviving K = 16 spans with AUROC ≥ 0.85
  (CI lower bound ≥ 0.80).
- **H2:** draft-and-check reaches ≥ 10.0 tokens per step (CI lower bound > 8.0), with spans
  lost ≤ fixed K = 8's loss + 2 points.

For reference, perfect detection would give about 11.3 tokens per step at CNN's 79% K = 16
survival rate (0.79 × 1 + 0.21 × 3 steps).

Not deciding: the same with Gaussian noise added to the mean vector (1, 2 and 4 times the
encoder's own posterior standard deviation) as a rough stand-in for generator error; an
alternative confidence (smallest gap between the top two logits); code spans.

## What each outcome means

- Both pass: draft-and-check is a viable design; build it into the prototype generator.
- H1 pass, H2 fail: detection works but the fallback cost eats the gain; try fallback to
  K = 12 or predicting the length jointly.
- H1 fail: the decoder can't tell when it is wrong; draft-and-check needs a separate
  verifier, and length must be predicted jointly with the vector.
