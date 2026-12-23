# Pre-registration: confirming the prose signal (Phase 1b)

Written and committed **before** `confirm.py` measures any of the data below. The git commit time is the record.

## Why

In Phase 1 (`phase1_report.txt`) the original noise-margin measure showed no effect on real text. Two other measures of spare room, chosen *after* seeing that, showed the effect on prose:
autoencoder posterior std (`vae_std`, rho = -0.32) and decoder logit gap (`logit_gap`, rho = -0.23). Measures picked after looking at the data can look good by luck, so they must be confirmed on new data with the rules fixed in advance.

## Data (none of it used before)

- WikiText-103 **validation** set (Phase 1 used the test set): about 2,500 chunks
- CNN/DailyMail **test** set, CNN articles only (Phase 1 used AG News): about 2,500 chunks
- Token frequencies for the control: WikiText-103 **train** set

Same models and settings as Phase 1: CALM autoencoder, Llama 3.2 1B in float32 on CPU, 4-token chunks, at most 512 tokens per sample, seed 0.

## Tests

Confidence intervals are 95%, from a bootstrap that resamples whole documents (chunks from one document are not independent).

- **H1 (replication).** Spearman(surprisal, `vae_std`) <= -0.20, and the CI upper bound < -0.10.
- **H2 (not just token frequency).** Partial Spearman of surprisal and `vae_std`, controlling for the chunk's unigram surprisal (how common its tokens are) and its log position in the document, <= -0.10, and the CI upper bound < 0.
- **Secondary, reported but not deciding:** the same two tests for `logit_gap`; each source on its own.

## Decision

- H1 and H2 pass: the signal is real and goes beyond word frequency. Go to Phase 3 using `vae_std`.
- H1 passes, H2 fails: the signal is mostly word frequency. A router could use frequency directly; rethink what "spare room" adds before Phase 3.
- H1 fails: the prose signal does not replicate. Rethink the core idea before Phase 4, as the plan says.

No changes to these rules after the run. Any extra analysis will be labelled exploratory.
