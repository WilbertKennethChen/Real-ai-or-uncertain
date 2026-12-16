> Earlier 778-image cohort only. See the [Screen v2 data report](FINAL_DATA_REPORT.md).

# Member 2 — Final Data Report

## 1. Primary dataset

- 778 images in 389 original-edited pairs.
- Training: 550 images.
- Validation: 116 images.
- Locked internal test: 112 images.
- Sources: AIForge-Doc-v2 and TGIF2.
- Recorded generators: GPT-Image-2 and FLUX.1-dev.
- Zero registered group leakage.
- Zero recorded exact SHA-256 duplicates.

The original proposal planned 5,000–10,000
DRCT-2M images. The implemented baseline instead
uses paired originals and localized edits.
The team must confirm the actual reason for
the dataset change in the final report.

## 2. Data integrity investigation

Audited 666 development images and 333 pairs.

- Zero file hash mismatches detected.
- Zero label-subtype conflicts detected.
- Zero identical decoded original-edited pairs.
- All 116 validation prediction IDs matched.
- Zero prediction label, group, subtype, split,
  or manifest version mismatches.
- Zero cross-group and cross-split candidates
  under the dHash screening threshold of 4.
- Eight sampled pairs received a provisional
  visual pass from Member 2.

The visual review is limited and does not
establish semantic correctness of all labels.
The duplicate screen does not exclude every
possible near duplicate.

## 3. Actual preprocessing investigation

Preprocessing revision:
a7575c2b7ca126854b80087f06142dd6338e8ecc

All 333 development pairs were inspected.

Validation median changed pixel fractions:

| Subtype | Global | Most changed local patch |
|---|---:|---:|
| Edited document | 0.015944% | 0.135523% |
| Edited photo | 1.281489% | 8.177216% |

A changed pixel has an absolute difference
greater than 8 in at least one RGB channel.

- Identical global tensors: 0.
- Identical corresponding local patches: 1950/2991.
- Identical local patch rate: approximately 65.2%.
- Unaligned local grids: 0.

Localized document changes may become difficult
to detect after downsampling.

This is a diagnostic finding, not proof of
the cause of the detector's poor accuracy.
Pixel differences are not necessarily AI artifacts.

## 4. Mask availability

- 275 training masks.
- 58 validation masks.
- 333 existing development mask files.
- 220 recorded region-level technical passes.
- 59 segmentation masks.
- 54 bounding-box masks.
- Zero masks currently approved for supervision.

Member 4 must verify mask alignment and reliability
before approving mask-guided training.

Bounding boxes must not be treated as exact
pixel-level segmentation masks.

## 5. External evaluation

A separate external holdout contains:

- 180 genuine RAISE photographs.
- 180 GALIP-generated images.
- 360 images in total.
- Zero recorded image ID, SHA-256 and group ID
  overlap with the primary baseline.
- Zero recorded generator ID overlap with
  the baseline detector training generators.

GALIP is recorded as a GAN-based generator.

The unseen designation is relative to the
documented detector training population.
Reconfirm it against the final training,
calibration and model selection populations.

RAISE and GALIP are reference-source aligned,
not verified individual matched pairs.

Domain and source confounding remain possible.

External images must not be used for training,
calibration or threshold selection.

## 6. Data access and permissions

Private archives are intentionally excluded
from Git.

Source terms, attribution and access restrictions
must be respected. Individual asset rights and
public redistribution are not independently cleared.

Internal transfer and evaluation remain subject
to applicable source permissions.

No public dataset release is authorized here.
No mask supervision approval is implied.

## 7. Reproduction and integration

Primary manifest SHA-256:
94692e00120ac24f75bf49c112f36c2f1462662918b01d4514a1acc44c3bd5c3

Pinned Member 3 validation scores:

git show a7575c2b7ca126854b80087f06142dd6338e8ecc:docs/member3/results/scores.jsonl

Diagnostics were executed locally using Python,
pandas, NumPy, Pillow and the pinned preprocessing
implementation.

The aggregate results are included in this folder.
The original inline diagnostic scripts have not
been committed as standalone reproduction tools.

Private per-image diagnostics remain local.

## 8. Final recommendation

Retain the primary baseline.

Investigate training and preprocessing before
changing the dataset.

Consider verified edit-centered patch supervision.

Freeze the final pipeline before holdout evaluation.

No locked test images were opened during the
development diagnostic audits.
