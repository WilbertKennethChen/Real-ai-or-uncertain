# Member 5 · Can we trust a high score when there are more patches?

> **Archive only.** The commands, recommendations and results below refer to the earlier experiment. See the [current member handoff](README.md) for Screen v2.

**Keep the maximum and raw sigmoid as the team's reference. Mark the score `uncalibrated` and keep decisions advisory.** In 36 of 58 validation pairs, the original and edit gave exactly the same maximum. In every one of those pairs the winning crop was pixel-identical and the edit lay outside it. A single increasing calibration function must give identical inputs the same output.

![Genuine false positives as local patches are added, reliability bins and Brier scores](results/validation.png)

## Raw versus calibrated scores

The primary experiment uses Member 3's published logits from Member 1's partially fine-tuned MobileNetV3-Small. The 116 validation images comprise 21 photo pairs and 37 document pairs. Each pair contains one genuine original and one local edit. These results describe development data used by the team for model and policy selection. They provide no test or unseen-generator estimate.

For each image take `x = max([global_logit, *local_logits])`. For example, global −1 and patches [−2, 2] give 2. With no patches the result is −1. Compare the raw sigmoid of x with the sigmoid of a × x + b, where a is positive. Brier score is the mean squared error against the binary label. Lower is better.

| Method on the same 116 images | Brier | Genuine ≥ 0.50 / 58 | Edits ≥ 0.50 / 58 | Balanced accuracy | Tied pairs / 58 |
|---|---:|---:|---:|---:|---:|
| Raw maximum | 0.254949 | 56 | 56 | 50.00% | 36 |
| Maximum with out-of-fold Platt scaling | 0.250012 | 25 | 26 | 50.86% | 36 |
| Fit-fold edit frequency, always 0.50 | 0.250000 | 58 | 58 | 50.00% | 58 |
| Whole image only | 0.253374 | 44 | 43 | 49.14% | 0 |
| Mean of the three largest logits, raw | 0.252857 | 54 | 55 | 50.86% | 10 |

**Trade-off.** At the binary cutoff, scaling removed 31 genuine false positives while losing 30 edit detections. The candidate compressed scores from 0.499–0.674 to 0.480–0.541. Its Brier improvement over raw scores came with essentially the same loss as predicting the class frequency for every image. There is little evidence of useful confidence here. The 0.000012 difference from the constant baseline is too small to claim a meaningful difference.

**Fitting and selection.** Sort the groups by subtype composition and then SHA-256 of `42:<group_id>`. Assign groups round-robin to five folds. Each prediction uses coefficients estimated by logistic maximum likelihood on the other 46 or 47 groups. Each pair stays together. Pool all 116 held-out predictions for the table. The fitted slopes ranged from 0.1221 to 0.3332. The diagnostic fit on all 58 groups gave a = 0.198673 and b = −0.051786. Those coefficients were never used to evaluate the same groups.

For this analysis, adopt a fit only with at least five groups, a supported positive slope on every fold and the full fit, and lower held-out Brier than both raw and fit-fold prevalence. Otherwise pass through raw scores with a = 1 and b = 0. This is a conservative development choice. The fitted candidate failed the prevalence comparison.

Because the maximum gave 50% balanced accuracy against a 90% planning target, we also tested a fixed top-three mean across global and local views. It reduced ties but gained only one correct binary decision. Its out-of-fold Brier was 0.250036. Member 4's grid and mixture runs were checked separately on matching IDs. Grid had a nonpositive slope in one fold. Mixture scored 0.253610 raw and 0.250228 after scaling. Neither supports switching. See the [full comparison](results/comparison.csv) and [fold coefficients](results/folds.csv).

### Reliability

| Method | Score interval | Images | Mean score | Observed edit fraction |
|---|---|---:|---:|---:|
| Raw | [0.4, 0.5) | 4 | 0.4988 | 2/4 = 50.0% |
| Raw | [0.5, 0.6) | 92 | 0.5540 | 47/92 = 51.1% |
| Raw | [0.6, 0.7) | 20 | 0.6251 | 9/20 = 45.0% |
| Platt, out of fold | [0.4, 0.5) | 65 | 0.4950 | 32/65 = 49.2% |
| Platt, out of fold | [0.5, 0.6) | 51 | 0.5089 | 26/51 = 51.0% |

The highest occupied raw bin overestimated the observed edit frequency by 17.5 percentage points. No scores reached 0.70, so there is no evidence about reliability near 0.90. The [ten equal-width bins](results/reliability.csv) include empty bins with undefined means. The last bin includes 1.

## How patch count affects genuine images

The 0.50 cutoff gives a binary prediction. The demo uses pass ≤ 0.20 and flag ≥ 0.90. The final column applies Member 6's exploratory 20% review policy to raw scores, with flag ≥ 0.5316115814633465. Applying those thresholds to a different score scale would change the workload.

| Genuine subtype | Natural patches | Images | Mean raw → Platt | Raw ≥ 0.50 | Platt ≥ 0.50 | Raw M6 flags |
|---|---:|---:|---:|---:|---:|---:|
| Photo | 9 | 21 | 0.5761 → 0.5040 | 20/21 (95.2%) | 12/21 (57.1%) | 16/21 (76.2%) |
| Scan | 3 | 1 | 0.5079 → 0.4905 | 1/1 (100%) | 0/1 (0%) | 0/1 (0%) |
| Scan | 9 | 36 | 0.5582 → 0.4996 | 35/36 (97.2%) | 13/36 (36.1%) | 30/36 (83.3%) |

With the demo thresholds both methods reviewed **all 116 images**. Zero genuine flags on 21 photos and 37 scans give one-sided 95% binomial upper bounds of 13.3% and 7.8% respectively, using 1 − 0.05^(1/n). This cannot establish a 1% false-flag rate. At the M6 operating point, descriptive 95% Wilson intervals for genuine flags are 54.9–89.4% for photos and 65.8–90.5% for scans. The thresholds were selected on this validation set.

**Control for image shape.** The only three-patch genuine scan is a narrow 238 × 670 CORD receipt. All TGIF2 photos have nine patches. The document cohort uses AIForge-Doc with 8 CORD and 29 XFUND pairs. The team's scan label includes photographed receipts. Source and aspect ratio limit direct comparisons across the [natural counts](results/genuine_patches.csv).

We therefore held the same 57 nine-patch originals fixed. For each k from 0 to 9 we enumerated every k-subset of each grid, always included its global view, and averaged within image before averaging across images. As k increased from 0 to 9, the binary false-positive rate rose from 61.9% to 95.2% on photos and from 83.3% to 97.2% on scans. Adding views can only maintain or increase the maximum. These are [repeated measurements on 57 images](results/patch_sensitivity.csv), with no assumption of independent crops. Zero patches here uses the global logit in the same batch. The separate whole-image benchmark uses Member 3's `global_only_logit`.

## Failure inspection

Patch indices start at 1 in row-major order. These examples come from the published validation file and local inspection of the corresponding pairs.

| Genuine image ID | Global logit | Strongest local logit | Raw score | Observation |
|---|---:|---:|---:|---|
| `tgif2_flux_263969_original` | −0.2765 | #1 +0.5625 | 0.6370 | The top-left patch turned a correct global verdict into a false positive. The changed tie and lapel are farther right. Both versions share the winning crop. |
| `aiforge_v2_train_000000281_original` | +0.5348 | #3 +0.6564 | 0.6584 | The subtotal changed below the winning patch. Its lower edge is at y ≈ 946, while the changed pixels start at y = 1681. Both versions have the same maximum. |
| `tgif2_flux_280891_original` | +0.7266 | #4 +0.4609 | 0.6741 | The highest-scoring genuine image was already positive globally. Its precise visual trigger remains unclear. |

For all 12 tied photo pairs and 24 tied document pairs, we compared the actual 224 × 224 RGB bytes of the winning crops. They matched exactly. The original-resolution difference image had zero changed pixels inside each winning box, including edges rounded outward. A high-scoring crop cannot be treated as an edit location. The check used images only after scoring and no masks in inference.

## Handoff to Member 6

Use the [checkpoint metadata](results/calibration.json) with `best_model.pth` or the [FP32 metadata](results/calibration_fp32.json) with `model_fp32.onnx`. Each file contains the exact model hash, model version, validation manifest and run, aggregation rule, parameters and calibration status. Compute the artifact hash once when loading the model.

```python
import hashlib
import json
from pathlib import Path
from src.calibrate import Calibration, score_image

meta = json.loads(Path("docs/member5/results/calibration.json").read_text(encoding="utf-8"))
digest = hashlib.sha256(Path("models/best_model.pth").read_bytes()).hexdigest()
calibration = Calibration.from_metadata(meta, digest)
result = score_image(-1.0, [-2.0, 2.0], calibration)
policy_score = result["score_calibrated"]  # 0.880797, status uncalibrated
```

The shared [score schema](../../src/scores.py) is byte-identical to Members 1 and 6. [The scorer](../../src/calibrate.py) preserves the raw sigmoid in `manipulation_score`. It also returns raw per-view sigmoids. The policy always reads `score_calibrated`. With the selected identity transform the two image scores agree. Keep the status visible and avoid interpreting the number as a probability of fraud.

**Integration check.** Member 6's actual evaluator read the handoff, selected the same thresholds and reproduced 23 reviews, 46 genuine flags, 47 edits flagged, zero edits passed and 46 errors among 93 automatic decisions. Matched random review averaged 46.585 errors over 1,000 draws with seed 42. All 93 automatic decisions were flags. The original replay supplied no dimensions override. The verified validation files all had a short side of at least 238 px. See [replay checks and hashes](results/checks.json).

### Export check

The [export comparison](results/export_check.json) covers the same 116 images and 1,148 views per artifact on Windows ML CPU. Both exports were reassessed on validation groups. The fixed band below is a sensitivity check using the original policy unchanged.

| Artifact | Raw Brier | Platt Brier | Binary changes vs. checkpoint | Reviews | Genuine flags / 58 | Edit passes / 58 |
|---|---:|---:|---:|---:|---:|---:|
| Checkpoint | 0.254949 | 0.250012 | 0 | 23 | 46 | 0 |
| FP32 ONNX | 0.254948 | 0.250012 | 0 | 23 | 46 | 0 |
| INT8 QDQ ONNX | 0.251744 | Unsupported fold | 4 | 6 | 55 | 0 |

FP32 preserved all three-way decisions. The largest image score gap was 0.00000371, although 46 view logits exceeded an absolute gap of 0.00001 against the cached run (maximum 0.00001885). This end-to-end comparison includes preprocessing and runtime differences. It does not isolate exporter error. An earlier Pillow 12.3.0 run showed a larger maximum image score gap of 0.002666 on the narrow scan. The recorded run uses Pillow 13.0.0.

**Keep FP32 for the offline reference.** INT8 fits the 3 MB size goal, but it changed 25 three-way decisions and called every image AI at 0.50. Balanced accuracy stayed at 50%. Member 1 describes this export as a scaffold using 64 dummy quantization views. Repeat quantization with representative data, then reassess score calibration and thresholds for the exact artifact. Neither model meets the operational targets. Keep the test and external splits locked until the joint freeze.

## Reproduce from the repository root

The main run needs Git and Python 3.10+ with the standard library. It reads pinned Git objects without switching branches. A full clone with the five teammates' commits works offline. If commits are missing, first run `git fetch origin member-1-training member-2-data member-3-views member-4-masks member-6-policy`.

```bash
python -m unittest discover -s tests -p test_member5_calibration.py -v
python -m scripts.reproduce_member5
```

The [replay script](../../scripts/reproduce_member5.py) pins M1 `bd93eed`, M2 `bc173a4`, M3 `a7575c2`, M4 `2a5ae8b` and M6 `30b6016`. The [primary logits](https://github.com/WilbertKennethChen/Real-ai-or-uncertain/blob/a7575c2b7ca126854b80087f06142dd6338e8ecc/docs/member3/results/scores.jsonl) have SHA-256 `40e53a855b3eb7b86fed62fdada5c2e8bbcc5cdec6b70b69f876cd189bcc8677`. M4's subset manifest differs, so the script checks IDs, groups, labels, subtypes and patch counts and never pools the runs.

| Local output under `outputs/member5/` | Purpose |
|---|---|
| `scores.jsonl` | Member 6 handoff. All 116 IDs, raw views, boxes, selected scores and metadata |
| `cross_validation.jsonl` | Same IDs, labels, groups, folds, raw and held-out candidate predictions |
| `report.json`, `calibration.json` | Development evidence and selected parameters |
| `pair_audit.csv`, `decisions.jsonl` | Per-pair checks and policy decisions |
| `results/` | Aggregate tables for the report |

For the figure run `python -m scripts.plot_member5` with Matplotlib installed. For a new validation file run `python -m src.calibrate fit path/to/val.jsonl --out outputs/new_fit`. Supply `--model path/to/artifact` if the model version is symbolic. To replay a frozen scorer, use `python -m src.calibrate apply outputs/member5/reference.jsonl --split val --metadata docs/member5/results/calibration.json --out outputs/replay`. The fit and apply commands require fresh output directories. Only fit on validation. Use the same scoring metadata on both sides of Member 6's group-overlap and policy checks.

### Private data checks

The following commands require authorized local access to Member 2's private inventory, Pillow and NumPy. The recorded environment used Python 3.12.14, Pillow 13.0.0 and NumPy 2.3.5. The [export script](../../scripts/check_member5_export.py) uses [Windows ML](../../scripts/member5_winml.ps1) on Windows or the optional Python `onnxruntime` package elsewhere. Both checks use M3 geometry at `da204a1`. Omitting the archive from the export command runs five synthetic fixtures only.

```bash
python -m scripts.audit_member5 --archive ../Member2_Full_Dataset_8533_CANDIDATES_PRIVATE.zip
python -m scripts.check_member5_export --archive ../Member2_Full_Dataset_8533_CANDIDATES_PRIVATE.zip --out outputs/member5/export_final
```

The ZIP is a candidate inventory. Only the 116 published validation IDs were used for model replay. Their proposed split, image hashes, groups, labels, subtypes and view geometry were checked. The inventory digest and the frozen validation manifest digest are distinct. No detector training, edits to the source archive or holdout image access took place.

**Member 5 audit.** The [audit summary](results/audit_summary.json) covers 50 assigned records in 33 groups. All 45 development images passed SHA-256 and size checks. AI-assisted visual screening examined 16 changed pairs and 13 single images. Five proposed test records received metadata checks only. There were no assigned generated photos, 33 missing source revisions and 17 mask paths absent from this ZIP. Keep human review, source rights and ambiguous edits pending. The [audit script](../../scripts/audit_member5.py) reproduces the technical checks. Private images, audit notes, image-level predictions and weights stay outside this contribution.
