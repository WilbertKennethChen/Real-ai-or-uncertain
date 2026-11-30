# Real, AI, or Uncertain

CS4602 final project. Given an image, a binary classifier produces an AI score. A decision policy uses that score to return **Real**, **AI**, or **Uncertain**. The experiment measures how many false AI accusations the policy prevents, how many images it leaves unresolved, and how its behavior changes on generators held out from development.

See [Datasets](DATASETS.md) for download links and the proposed generator split.

For the offline subject-level physical-versus-depicted classifier, see [Human Depiction](human_depiction/README.md).

## Run the evaluator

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

This starter consumes model scores. Dataset selection, model training, and experiment results are still pending.
