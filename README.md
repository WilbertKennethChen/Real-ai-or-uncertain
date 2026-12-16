# Real, AI, or Uncertain

[Group 9 strategy and member assignments](strategy.md) · [Reproduce the decision policy results](docs/member6/README.md)

## FrameCheck · Live detector and review queue

Run `python -m http.server 8000 --bind 127.0.0.1 --directory demo` and open
[the detector](http://127.0.0.1:8000/). Use HTTP or HTTPS. A file URL cannot load
the model worker. All inference runs locally, using the Detail mixed ONNX model from
[main b966c58](https://github.com/WilbertKennethChen/Real-ai-or-uncertain/tree/b966c586a56a4d0931d24d0600540b323bf6c460).
See [setup, limitations and verification](docs/DETAIL_SITE.md).

## Historical FrameCheck V3 experiments

The previous website is archived at commit `6011cfc`. Its reports compare four methods
across six review budgets on 116 separate validation images. The
[cost analysis](docs/member6/COSTS.md) explains how the preferred method changes with the weights.
See the [presentation and reproduction guide](docs/member6/DEMO.md) for controls, credits and setup.

**Benchmark Lab** adds threshold exploration, ROC and calibration plots, paired uncertainty and
a [cost-aware policy experiment](docs/member6/BENCHMARK.md). Python fits thresholds without using
the group being evaluated. Import an aggregate report to compare new methods offline. All bundled
results use validation or the separate demonstration photos. Real holdout performance remains unknown.

CS4602 final project. Given an image, a binary classifier produces an AI score. A decision policy uses that score to return **Real**, **AI**, or **Uncertain**. The experiment measures how many false AI accusations the policy prevents, how many images it leaves unresolved, and how its behavior changes on generators held out from development.

## Decision policy for `scores.jsonl`

For the matched review experiment, start with [Member 6 reproduction instructions](docs/member6/README.md).
The first `--review-budget` is the primary validation target. Supply more targets to freeze
a workload sweep in the same policy. Omitting this option keeps the conservative selector below.
The evaluator now includes a seeded random control at the same realized review count.
To evaluate just one available holdout, pass `--split test` or `--split external`.

Run from the repo root with Python 3.10 or later. Both commands use the standard library. The second command can also take a separate JSONL file containing only the holdout rows.

```bash
python -m src.evaluate select outputs/scores.jsonl --policy outputs/policy.json
python -m src.evaluate evaluate outputs/scores.jsonl --policy outputs/policy.json --report reports/evaluation.json --decisions outputs/decisions.jsonl
```

Without `--review-budget`, `select` uses only `val` to rank pairs on a 0.05 grid with `0 <= t_pass < 0.50 <= t_flag <= 1`. It minimizes false AI accusations first, maximizes the number of AI images flagged, minimizes the number of AI images passed, and then minimizes review workload. Remaining ties favor a lower pass threshold and a higher flag threshold. The saved policy records the selected thresholds, validation metrics, and score provenance. Use a new policy filename for each selection run.

`evaluate` applies those thresholds to `test` and `external` and compares them with the forced-choice policy at 0.50. False AI accusation rate uses all genuine images. AI recall uses all AI images, including those sent for review. Review workload uses all images, and `review_reasons` shows what sent them to review. The optional decisions file preserves the original holdout fields and adds `policy_version`, `decision`, and `reason`.

The saved policy stores the validation group IDs so evaluation can reject a `group_id` shared between any pair of `val`, `test`, and `external`, even when the holdout scores are in a separate file. The report lists the splits checked. For an older policy file without validation group IDs, only `test` and `external` can be checked.

The evaluator reads Member 5's `score_calibrated` with its `calibration_status` when present. On base-only rows it uses the sigmoid of the maximum global or local logit. Use the same model version and score calibration across splits. The evaluator also accepts positive integer `width` and `height` on score rows or from `--manifest data/manifest.csv`, joined by `image_id`. Supply the manifest to both commands when dimensions come from it. A short side below 128 pixels or a score row marked `known_out_of_scope: true` forces review. At the thresholds themselves, `score <= t_pass` passes and `score >= t_flag` flags.

### Synthetic CPU smoke test

```bash
python -m unittest discover -s tests -p test_member6_policy.py
python -m src.evaluate select tests/fixtures/member6_scores.jsonl --policy outputs/smoke_policy.json
python -m src.evaluate evaluate tests/fixtures/member6_scores.jsonl --policy outputs/smoke_policy.json --report outputs/smoke_evaluation.json --decisions outputs/smoke_decisions.jsonl
```

## Run the CSV starter

The evaluator uses the Python 3.10+ standard library. Export a CSV with one row per image and these columns:

| Column | Values |
| --- | --- |
| `image_id` | A unique ID across the CSV |
| `split` | `validation_seen`, `test_seen`, or `test_unseen` |
| `label` | `real` or `ai` |
| `generator` | The generator ID for AI images. Leave blank for real images. |
| `ai_score` | The model's AI score between 0 and 1 |

```bash
python evaluate.py scores.csv --real-threshold 0.20 --ai-threshold 0.80
```

The numbers in this command are examples. With these settings, a score at or below 0.20 gives **Real**, a score at or above 0.80 gives **AI**, and scores between the two give **Uncertain**. Omit both thresholds to see a forced-choice baseline and an abstention sweep on validation only. Pass both thresholds to compare the frozen policy against a baseline that predicts AI at scores of 0.50 or higher and Real otherwise. The thresholds must satisfy `0 <= real < 0.50 <= AI <= 1` so abstention only changes which verdicts are withheld.

## Evaluation protocol

1. Choose which generators to hold out before training. Keep their images out of training, calibration, and threshold selection. Keep images derived from the same original in one split, and check for duplicate or near-duplicate images.
2. Train a binary classifier to produce one AI score per image. If you fit a calibrator, use separate development data and treat the numbers as approximate probabilities whose calibration may change on unseen generators.
3. Use validation results to select the thresholds. Record the trade-off between false AI accusations and unresolved images. Freeze the model and thresholds before opening either test split.
4. Compare the same two policies on seen and unseen test splits. Include real images in each split and try to match their source and content across splits. Report the unseen AI results by generator so a weak generator cannot disappear in the aggregate.

Coverage is the fraction of images given a Real or AI verdict. The false AI accusation rate uses **all real images** as its denominator. AI recall uses **all AI images**, so unresolved AI images still count against it. Error among verdicts uses only images with a Real or AI output. The Brier score measures the mean squared difference between the AI score and the binary label. Compare it on splits with similar class balance and inspect the reliability bins alongside it. Bins with few samples give weak evidence.

The root CSV script is the legacy starter. Use `python -m src.evaluate` for the team's JSONL results.
