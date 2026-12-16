# Member 1 · Training and export

The packaged classifier is [Screen v2 FP32](../../models/screen/USAGE.md). The [training script](../../scripts/train_screen.py) fits a linear RGB head on cached MobileNetV3-Small embeddings and a nonlinear branch on 147 native features. Both branches contribute to each view logit. The maximum valid logit enters the image-level loss. This lets the model learn from an edited image without labeling all its crops as edited.

Training used 5,153 images and grouped validation used 1,042. Seed 42 selected epoch 16. The selection objective gives equal weight to original balanced accuracy and mean balanced accuracy over all four conditions.

| Validation condition | Balanced accuracy |
| --- | ---: |
| Original | 98.94% |
| JPEG quality 75 | 71.49% |
| Half size | 86.29% |
| WebP quality 85 | 78.30% |

Keep the shipped FP32 artifact for reproduction. It exceeds the 3 MB size target. Recompression remains a failure mode. The earlier head-only and partial fine-tuning models both scored 50% on the old 116-image validation comparison. The cohorts and training changed, so that comparison cannot isolate the gain from the new head.

**Handoff.** Follow the [training and export commands](../../models/screen/USAGE.md). Keep the matching ONNX and policy together. Verify the model hash, feature version and calibration before using new scores.

[Model card](../MODEL_CARD.md) · [Team guidebook](../TEAM_GUIDEBOOK.md) · [Archived member experiment](BASELINE.md)
