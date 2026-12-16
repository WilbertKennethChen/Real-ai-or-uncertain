# Member 5 · Aggregation and calibration

The [packaged policy](../../models/screen/policy.json) uses the maximum valid global or local logit z. The calibrated image score is `sigmoid(0.8251292572401094 × z − 0.2285866288848729)`. The binary cutoff is 0.50. The detector also shows uncalibrated view responses, each computed with the ordinary sigmoid.

| Grouped validation over four conditions | Brier score ↓ |
| --- | ---: |
| Raw maximum | 0.10560 |
| Out-of-fold prevalence | 0.24734 |
| Out-of-fold Platt | 0.10481 |

The small improvement supported Platt calibration for this artifact. The [original-condition holdouts](../../reports/evaluation.json) had Brier scores of 0.01498 internally and 0.45078 externally. A high score can be wrong on an unfamiliar source. The comparison does not isolate the effect of patch count.

**Handoff.** Use [score_image](../../src/calibrate.py) with the artifact-specific calibration loaded by [Predictor](../../src/inference.py). In JSONL, `score_calibrated` is numeric. In the prediction API that field is a boolean and `manipulation_score` holds the score. Refit on development data after changing the model or aggregation. The old recommendation to keep raw scores applies only to the earlier paired baseline.

[Model card](../MODEL_CARD.md) · [Team guidebook](../TEAM_GUIDEBOOK.md) · [Archived member experiment](BASELINE.md)
