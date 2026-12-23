# Pre-registration: Phase 3, what predicts CALM's errors?

Written and committed **before** the full `phase3.py` run on Kaggle. The git commit time is the record.

## Question

When CALM-M writes text, which kind of difficulty predicts the chunks it gets wrong? This decides what a variable-chunk router should listen to.

## Setup

- Model: released CALM-M (`cccczshao/CALM-M`) with its own autoencoder, teacher forcing (it always sees the true text so far).
- For every chunk, 64 samples from CALM-M's generator head at temperature 1, each decoded to 4 tokens.
- **Error measure:** 1 - token accuracy (the share of the chunk's 4 tokens that the samples get wrong).
  Exact whole-chunk accuracy was rejected before this run because it is almost always zero: CALM-M at temperature 1 writes a chunk exactly right only about 1-2% of the time (checked against the authors' own BrierLM evaluation, Brier-4 about 0.02).
- Data: WikiText-103 validation and CNN news, about 2,500 chunks each, at most 512 tokens per document, starting from the 3rd document of each source.
- Signals: Llama 3.2 1B surprisal (uses context), unigram surprisal (word frequency, no context), autoencoder posterior std, decoder logit gap.

## Smoke test disclosure

To check the code, the script was run once on CPU on the first 2 documents of each source (325 chunks, 32 samples). Those results were seen. They are excluded from this test (`--skip-docs 2`).

## Tests

95% confidence intervals from a bootstrap over whole documents.

- **H1 (some signal predicts errors).** The best single signal has Spearman correlation with the error measure >= +0.30, with CI lower bound >= +0.25.
- **H2 (context matters beyond word frequency).** Partial Spearman of surprisal and the error measure, controlling for unigram surprisal and log position, >= +0.10, with CI lower bound > 0.
- Secondary, not deciding: AUROC for the harder half of chunks, per signal and combined (logistic regression, 5-fold cross-validation by document).

## Decision

- H1 and H2 pass: errors are predictable and context adds to word frequency. A context-driven router is viable; go to Phase 4.
- H1 passes, H2 fails: a router could use word frequency; the context-aware case is weaker.
- H1 fails: no signal clearly predicts errors; rethink before Phase 4.

No changes to these rules after the run. Any extra analysis is labelled exploratory.
