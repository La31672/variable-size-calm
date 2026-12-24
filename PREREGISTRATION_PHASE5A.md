# Pre-registration: Phase 5a, a better chunk-size router

Written and committed before any new router is scored on the CNN test spans.

## Question

Phase 4 found that an oracle could pack prose at 12.0 tokens per vector (K = 16, 8 or 4),
but a one-feature rarity rule reached only 8.3–8.6, barely above a fixed K = 8.
Can a router with more information close part of that gap?

Two kinds of router matter, and they are kept apart:

- **Content router (R1):** sees the 16-token span itself. This is what segmenting the
  *training data* needs. Note: at that stage an exact round-trip check (encode, decode,
  compare) is also possible and equals the oracle, so R1 is only interesting if it is much
  cheaper than that check. R1 measures how much of the oracle's choice is predictable from
  simple text features.
- **Causal router (R2):** sees only the text *before* the span. This is what a generator
  needs if it has to commit to a chunk size before writing the chunk. This is the harder,
  more important case.

## Data

`phase4_eval_results.csv` from Phase 4: 16-token prose spans with survival at K = 16, 8
(own autoencoders) and 4 (released autoencoder). Code spans are excluded (the K = 8/16
autoencoders saw almost no code; reported only as exploratory).

- **Development:** WikiText validation spans (2,000). All fitting, feature choices and
  thresholds use only these.
- **Test:** CNN spans (2,016). Used once, with models and thresholds frozen.

## Features

Per span (for R1), from its own 16 tokens: mean word rarity (unigram bits), max token
rarity, number of tokens rarer than 16 bits, mean and max Llama 3.2 1B surprisal, share of
tokens containing a digit, share containing an uppercase letter, share with no letter or
digit, log(1 + position in document).

R2 uses the same features computed on the *previous* span, plus whether the previous span
survived at K = 16 and at K = 8, the share of earlier spans in the document that survived
at K = 16, and log(1 + position). The first span of a document gets the development-set
means plus a "first span" indicator. (Using the previous span's survival is legitimate: by
then those tokens are known.)

## Models

- R0: the Phase 4 rarity rule (unchanged).
- R1, R2: logistic regression on standardized features (C = 1.0), predicting survival at
  K = 16. Secondary (not deciding): sklearn HistGradientBoostingClassifier, default settings.
- R3: exact round-trip check (= oracle), for reference.

## Policy and threshold

K = 16 if the router's probability ≥ t, else K = 8 (same two-level policy as R0).
t is set on WikiText out-of-fold predictions (5 folds grouped by document): the lowest
probability threshold at which spans lost ≤ fixed K = 8's loss + 1 point (grid in steps
of 0.01). The model is then refit on all WikiText and applied to CNN with that t.

Tokens per vector = 16 / mean(vectors per span), vectors = 1 for K = 16, 2 for K = 8.

## Hypotheses (CNN test set; 95% CIs from 2,000 bootstraps over CNN documents, models and t fixed)

- **H1 (content):** R1 beats R0 by ≥ +1.0 tokens per vector, with the CI lower bound > 0,
  and R1 loses at most fixed K = 8's loss + 2 points.
- **H2 (causal):** R2 beats fixed K = 8 by ≥ +0.5 tokens per vector, with the CI lower bound
  > 0, and loses at most fixed K = 8's loss + 2 points.

Also reported, not deciding: AUROC for survival at K = 16 of every router on CNN; a
three-level policy (16/8/4) using a second model for survival at K = 8; the gradient-boosting
variants; code spans.

## What each outcome means

- H1 pass, H2 pass: context before a chunk tells a generator usefully how big to make it;
  build R2 into the prototype.
- H1 pass, H2 fail: chunk size is predictable from the chunk but not ahead of time; the
  generator should propose a long chunk and fall back (draft-and-check), or the length must
  be predicted jointly with the vector.
- H1 fail: simple features don't capture what the autoencoder finds hard; for training-data
  segmentation use the exact round-trip check.
