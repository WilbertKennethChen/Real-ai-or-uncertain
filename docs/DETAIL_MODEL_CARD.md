> Archived experiment. See the [Screen v2 model card](MODEL_CARD.md) for the packaged predictor.

# Model card · Native color consistency

**Finding.** A small classifier can recognize a color-processing difference between originals and edits in this dataset. Recompressing the same images removes that difference. The mixed model is a compact research artifact for paired edits in their original encoding. It should never automatically clear or reject a submission.

## What was measured

The primary paired baseline has 389 groups. The local experiment used 275 training pairs and 58 validation pairs, including 37 document and 21 photograph pairs in validation. Each pair contributes one original and one localized edit. Member 4's development inventory supplied membership. The private candidate archive supplied files verified against its own SHA-256 values. Validation IDs, labels, groups and subtypes match the published scores. No validation mask, matching original, filename, EXIF field or generator label is a model input.

The archive's 8,533 entries are proposals. The published aggregate counts cannot uniquely recover the 56 locked internal test pairs. The independent RAISE/GALIP set is described in the data report and was unavailable here. Neither set contributed results. Fully generated images are absent from the paired study.

## How the models differ

1. **RGB reference.** MobileNetV3-Small scores one global view and up to nine overlapping crops. Taking the maximum produced ties for 36 of 58 pairs. The binary verdict was identical within all 58 pairs. Calling 56 of 58 edits AI came with 56 false flags.
2. **Paired ranking experiment.** A new head trained for five epochs on frozen RGB features. Its loss combined image-level binary cross-entropy with a ranking term on the most changed aligned feature vector. Only training uses partners. Epoch two was the earliest best checkpoint at 50.86% balanced accuracy. It made 47 errors after 23 reviews, versus 46 for the reference.
3. **Native detail experiment.** For every unclipped RGB pixel, test whether its red–green and blue–green differences can arise from a common integer YCbCr-to-RGB decoder. Count inconsistent pixels in 16 × 16 blocks, subtract the image median, clip negative values and scale by 510 into an 8-bit map. Border blocks use the full block area as denominator. Replicate the map across channels, resize, pad and normalize for one 224 × 224 MobileNet view. A one-feature logistic model using only peak excess density already scored 84.48%. That control shows how much predictive information the processing trace carries.
4. **Transfer and compression.** Reuse the frozen ImageNet feature extractor and 1,024-dimensional projection from the head-only model. Fit an L2 logistic output layer on the 550 training images using LBFGS and unit regularization. Quantize with 512 views from 256 complete training pairs sampled with seed 42. Direct QDQ lost 5.17 percentage points. Refitting the final float32 layer on features produced by the frozen quantized backbone recovered the aggregate accuracy. Eight binary outputs changed versus the floating-point model despite identical overall accuracy.

## Original-file validation

| Model | TN | FP | FN | TP | Balanced accuracy | Macro F1 | AUROC | Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RGB FP32 | 2 | 56 | 2 | 56 | 50.00% | 0.362 | 0.515 | 0.2549 |
| Detail FP32 | 54 | 4 | 3 | 55 | 93.97% | 0.940 | 0.949 | 0.0574 |
| Detail INT8 | 46 | 12 | 1 | 57 | 88.79% | 0.887 | 0.900 | 0.1523 |
| Detail mixed | 54 | 4 | 3 | 55 | 93.97% | 0.940 | 0.989 | 0.0439 |

The positive class is edited. The mixed model correctly classified 21/21 genuine photos, 21/21 edited photos, 33/37 genuine scans and 34/37 edited documents. Its scan recall of 89.19% falls short of the 95% target. The sample is too small to certify a 1% false-flag rate. Subgroup Wilson intervals in [the report](../reports/detail_validation.json) are descriptive and assume independent trials. The matched observations within each pair are correlated.

Five-fold calibration kept groups intact. The mixed model's out-of-fold Platt Brier score was 0.0452, worse than the raw score's 0.0439. Raw scores remain uncalibrated. All variants in the comparison use raw sigmoids for consistency.

## What review changed

The 20% target withheld the 23 lowest-margin validation cases under the mixed model. The review band ran from 0.025021 to 0.974979 with inclusive automatic cutoffs. The wide band reflects the distribution of raw scores.

| Actual class | Pass | Review | Flag |
| --- | ---: | ---: | ---: |
| Genuine | 49 | 8 | 1 |
| Edited | 0 | 15 | 43 |

One of 93 automatic answers was wrong. Matched random review averaged 5.628 errors across 1,000 draws with seed 42. The central 95% of draws spanned 3 to 7 errors. This range describes randomized selection on the same validation records. It does not measure performance on future submissions. One genuine flag out of 58 is 1.72%, above the project's 1% target. Reviews have no assumed outcome.

## Where it fails

- **JPEG quality 75.** Every map became flat. The mixed model classified all 116 images as genuine at 0.50. Under the frozen review band it automatically passed 53 of 58 edits. A flat response cannot support a claim of authenticity.
- **Half resolution.** Bilinear downsampling followed by lossless PNG encoding reduced mixed balanced accuracy to 49.14%. FP32 reached 50.86%. Interpolation changes color statistics across the whole image.
- **Source shift.** A separate, unreviewed candidate check used 221 Semi-Truths original–OpenJourney pairs with no exact image, group or hash overlap with development. Every original was JPEG and every edit was PNG. The mixed model flagged 125 edits and zero originals at 0.50, for 78.28% balanced accuracy. Class and format are perfectly confounded. The [candidate results](../reports/candidate_shift.json) cannot establish unseen-generator accuracy.

The model family was explored using validation feedback. No claim of independent accuracy follows from these numbers. A stronger experiment needs an untouched, format-matched population with benign re-encoding and editing controls, grouped by source image.

## Reproducibility and runtime

The fitting replay used the same cached feature maps. All 244 checkpoint state tensors, all 116 validation logits and all three ONNX files matched. Serialized PyTorch checkpoint hashes differ because the output directory is stored in the training configuration. The packaged mixed ONNX file also replayed all 116 scores exactly from the raw images.

On an AMD Ryzen 7 7445HS using ONNX Runtime 1.32.0, four CPU threads, 20 warmups and 116 individual file predictions, the 1,903,875-byte mixed graph measured 190.2 ms median and 288.3 ms p95. Peak process working set was 206.3 MB. These measurements include file decoding, map construction and scoring. They exclude session creation. The FP32 detail model measured 189.9 ms median and 296.2 ms p95. The smaller graph mainly saves disk space.

## Provenance

| Local source reference | Contribution |
| --- | --- |
| member-1-training · bd93eed | Model, training, original checkpoints and exports |
| member-2-data · bc173a4 | Dataset, sampling and source audits |
| member-3-views · da204a1 | Global and local transforms, scores and comparisons |
| member-4-masks · 2a5ae8b | Development pairs, area annotations and crop ablations |
| member-5-calibration · 6ebfc5e | Grouped calibration and export checks |
| member-6-policy · 30b6016 | Matched random review and frozen evaluation |

The [artifact metadata](../models/detail/metadata.json) records digests and input conventions. See the [root instructions](../README.md) to reproduce training and verification.
