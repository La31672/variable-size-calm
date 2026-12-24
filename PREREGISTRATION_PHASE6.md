# Pre-registration: Phase 6 pilot, a small draft-and-check generator vs fixed K=4

Written and committed before any generator is trained on real data. This is a pilot on free
Kaggle GPUs; if it works, the same rules are reused for a larger rented-GPU run.

## Setup

`phase6_generator.py`, launched by `run_phase6.py` on Kaggle (2x T4), both models trained in
parallel for the same wall-clock time (`--hours 9`), same backbone (512-dim, 8 layers),
same data (the Phase 4 FineWeb-Edu token file), same context (512 tokens).

- **fixed4:** CALM baseline, one 4-token latent per step. Uses our *own* K=4 autoencoder
  (99.0% validation reconstruction), trained on the same 200M tokens as our K=8 and K=16,
  so all autoencoders have the same training budget. (Amended before the run: the first
  version of this file used CALM's released K=4 autoencoder; the notebook falls back to it
  only if our own `ae_k4.pt` is not attached.)
- **draft16:** backbone over 8-token chunks with a 16-token head (draft) and an 8-token head
  (fallback), using our own K=16 and K=8 autoencoders. Each 8-token half of a draft whose
  lowest token probability is below t is not used (first half: replaced by the 8-token head
  from the same pass; second half: the next pass starts there).

## Evaluation

2,000 positions from the held-out end of the token file (the same tokens the Phase 4
autoencoders never saw). From the true 512-token prefix, each model writes the next 16
tokens twice with its own procedure. Quality = BrierLM (CALM's metric: 100 x geometric
mean of Brier-1..4 over the 16 tokens, two-sample estimate). Speed = 16 / mean backbone
passes per 16 tokens. 95% CIs: 2,000 bootstraps over positions.

## Hypotheses (t = 0.50, fixed now; close to Phase 5c's 0.49)

- **H1 (speed):** draft16 reaches >= 10.0 tokens per pass.
- **H2 (quality):** BrierLM of draft16 >= 0.90 x BrierLM of fixed4, judged on the point
  estimate of the ratio with its CI reported.

Not deciding: the full threshold curve (t = 0, 0.3, 0.5, 0.7, 0.9, and > 1, which makes
the same model a fixed K=8 generator); token accuracy; training losses.

## Caveats known in advance

Small models (about 30M trainable parameters) and short training, so absolute BrierLM will
be far below CALM-M's. The pilot tests
whether draft-and-check keeps its speed and quality relative to fixed K=4 when the vectors
come from a generator, not whether it beats published numbers.

## What each outcome means

- Both pass: scale up the same comparison on a rented GPU.
- H1 pass, H2 fail: generated 16-token vectors lose quality; try a higher t, a bigger
  head, or train longer before scaling.
- H1 fail: generated drafts are rarely confident; the decoder-confidence check does not
  transfer from clean to generated vectors as-is.
