# Pre-registration: Phase 7, draft heads on a frozen CALM-M

Written and committed before any head is trained on real data. Replaces the Phase 6 pilot design:
the Phase 6 tuning runs showed that small generators trained from scratch learn too slowly on free
GPUs to give a usable quality comparison (skill about 0.016 after 35 minutes; the released CALM-M
itself scores only about 0.049 on the same measure).

## Setup

`phase7_heads.py` on Kaggle (one T4), `--hours 8`. CALM-M's transformer is frozen. Two new
energy-score heads (about 15M parameters) read its hidden state at each 4-token position:
a 16-token head with our K=16 autoencoder and an 8-token head with our K=8 autoencoder.
Training data: the Phase 4 FineWeb-Edu token file, held-out end excluded.

- **Baseline:** CALM-M unchanged (its own head, released K=4 autoencoder), 4 tokens per pass.
- **draft16:** one backbone pass drafts 16 tokens; an 8-token half whose lowest token probability
  is below t is not used (first half: replaced by the 8-token head's output from the same pass;
  second half: the next pass starts there). Every pass yields 8 or 16 tokens.

## Evaluation

1,000 positions from the held-out end of the token file. From the true 512-token prefix, each
method writes the next 16 tokens twice. Quality = BrierLM (100 x geometric mean of Brier-1..4,
two-sample estimate); speed = 16 / mean backbone passes. 95% CIs: 2,000 bootstraps over positions.

## Hypotheses (t = 0.50)

- **H1 (speed):** draft16 reaches >= 10.0 tokens per pass.
- **H2 (quality):** BrierLM of draft16 >= 0.90 x BrierLM of CALM-M (point estimate of the ratio,
  CI reported).

Not deciding: the threshold curve (t = 0, 0.3, 0.5, 0.7, 0.9, and > 1 = always the 8-token head);
Brier-1 (token level); training skill of the heads compared with CALM-M's own head (about 0.049).

## Known in advance

The new heads train for hours; CALM-M's own head trained jointly with the backbone on far more
data. The comparison therefore favours the baseline. The backbone was trained to predict 4-token
chunks, not 16, which may also limit the draft head.

## What each outcome means

- Both pass: drafting longer chunks with confidence-based fallback keeps CALM-M's quality with
  fewer passes; worth a scaled run (backbone fine-tuned, not frozen).
- H1 pass, H2 fail: drafts are fast but lose quality; check the threshold curve for a point that
  keeps quality, and try longer head training.
- H1 fail: generated 16-token drafts are rarely confident; confidence checking does not transfer
  from clean to generated vectors at this scale.
