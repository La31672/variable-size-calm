# Pre-registration: Phase 4, does easy text pack into bigger chunks?

Written and committed **before** `phase4_eval.py` measures anything. The git commit time is the record.

At the time of writing, the K=8 and K=16 autoencoders have been trained (`metrics_k8.json`, `metrics_k16.json`: overall held-out exact reconstruction only). No per-text-type or per-difficulty result has been looked at. K=2 and K=4 are being retrained after a crash.

## Question

The plan's Phase 4 gate: easy text survives 8-16 tokens per vector while hard text needs 1-4.

## Setup

- **Models:** our own autoencoders with K = 8 and 16 tokens per 128-number vector (200M training tokens each, CALM architecture). Our own K = 2 and 4 are added when they finish. Until then, the released CALM K=4 autoencoder is a reference only; it was trained on about 75x more data, so it does not count for the tests.
- **Text:** none of it seen in autoencoder training (FineWeb-Edu). WikiText-103 validation and CNN news (prose, about 2,000 spans each) and Python standard-library code (about 600 spans). Each document is cut into 16-token spans from its start.
- **Survives at K:** every K-token piece of the span rebuilds exactly from its mean vector.
- **Difficulty:** mean Llama 3.2 1B surprisal over the span's tokens, given the document so far. **Rarity:** mean unigram surprisal (word frequency, from WikiText-103 train).

## Tests (on prose: WikiText + CNN)

95% confidence intervals from a bootstrap over whole documents.

- **H1 (main gate).** At K=16, the survival rate of the easiest quarter of spans (lowest surprisal) minus that of the hardest quarter is >= +10 percentage points, with CI lower bound > 0.
- **H2 (a context-free autoencoder cannot use context).** Partial Spearman of surprisal and K=16 failure, controlling for rarity and log position. Predicted to be near zero: supported if the whole CI lies between -0.10 and +0.10.

## Secondary (reported, not deciding)

- The same numbers for K=8, and for each source including code.
- **Oracle variable chunking:** for each span, the largest K in {16, 8, 4} at which it survives; average tokens per vector compared with fixed K=4. This is an upper bound, since it uses the answer.
- **A simple rarity router:** use K=16 when a span's rarity is below a threshold chosen on WikiText, evaluated on CNN.

## Decision

- H1 passes: easy text packs further, as the idea needs. Go to Phase 5 (a variable-chunk autoencoder and router).
- H1 fails: packability is not tied to difficulty; rethink before Phase 5.
- H2 is read alongside H1: if it is supported, what makes text packable for this autoencoder is word rarity, not context, which is the case for a context-aware autoencoder.

No changes to these rules after measuring. Any extra analysis is labelled exploratory.
