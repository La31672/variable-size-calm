# Pre-registration: Phase 8B, lookahead heads with CALM-M's top layers unfrozen

Written and committed before the run, alongside Phase 8. Everything follows `PREREGISTRATION_PHASE8.md`
(same trunk, heads, check, tuning rule, test set, H1 and H2), except:

- CALM-M's top 2 transformer layers, its final norm and its own head also train (learning rate 0.1 x the heads'),
  started from the released weights (`--unfreeze 2`).
- An extra loss keeps CALM-M's own next-chunk prediction good while those layers change (its training skill is
  logged as `skill1_calm`).
- The baseline row is the **released, unchanged** CALM-M, so any speedup is measured against the original model.
  The t = 1.01 row shows the tuned model alone, for transparency.
- Training budget: 4 hours (one Kaggle account had 6 GPU hours left), so 8B trains on about half Phase 8's tokens.
- Phase 8 and 8B are two pre-registered attempts; both are reported whatever they show.
