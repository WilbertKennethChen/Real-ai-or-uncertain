# Member 1 — Training Findings & Baseline Comparison

> **Archive only.** The commands, recommendations and results below refer to the earlier experiment. See the [current member handoff](README.md) for Screen v2.

**Question:** *Does partial fine-tuning improve the MobileNetV3-Small authenticity detector over head-only training?*

**Dataset:** `Member2_Final_Paired_Baseline_PRIVATE` (`manifest_version`: `94692e00120ac24f75bf49c112f36c2f1462662918b01d4514a1acc44c3bd5c3`)
- **Train:** 550 images (183 `edited_document`, 183 `genuine_scan`, 92 `edited_photo`, 92 `genuine_photo`) — global-only views (`include_local=False`, no pixel masks yet)
- **Validation:** 116 images (37 `edited_document`, 37 `genuine_scan`, 21 `edited_photo`, 21 `genuine_photo`) — evaluated with v1.0 max aggregation `max([global_logit, *local_logits])`
- **Test:** 112 images (locked, untouched)
- **Coverage gap:** `generated_photo` and `generated_document` are not present in this paired-edit baseline (0 validation images).

---

## 1. Prediction Files, Artifacts & Regeneration Command

- **Head-only checkpoint:** `models/head_only.pth` (`sha256`: `2cd1abca01278292150cb24b4c0480965dd516f27a6f021c2fead957ad1502ad`)
- **Partial fine-tuned checkpoint:** `models/best_model.pth` (`sha256`: `095f4fdc3e1fc427c2523544dc08c22ebd9d5dd71acb40d397e3ea15f8dc86c6`)
- **Validation score files:** `outputs/head_only_val_scores.jsonl`, `outputs/best_model_val_scores.jsonl`
- **FP32 ONNX (`opset=17`):** `models/model_fp32.onnx` (`6.0893 MB`, `sha256`: `7869a33876f02735d8de7c85d4f839342e24d988aaa59d5cc2de164f7f195e45`, PyTorch vs. ORT worst max abs diff `4.32e-7 <= 1e-5`)
- **INT8 QDQ ONNX (scaffold, 64 dummy calibration views):** `models/model_int8_qdq.onnx` (`1.8699 MB` decimal, within the `<= 3.0 MB` target)

### Exact Regeneration Command
```bash
.venv/bin/python -m src.train \
  --manifest <DATA_ROOT>/reports/member2_final/final_paired_baseline/manifest.csv \
  --data-root <DATA_ROOT> \
  --num-workers 4 \
  --output-dir models \
  --head-scores-out outputs/head_only_val_scores.jsonl \
  --scores-out outputs/best_model_val_scores.jsonl
```

---

## 2. Comparison Table (Identical 116 Validation Images, `seed = 42`)

### Overall Training & Validation Metrics

| Metric | Stage 1 (`head_only.pth`) | Stage 2 (`best_model.pth`) |
| --- | --- | --- |
| Trainable parameters | `1,025` (`classifier[3]`) | `1,236,513` (`features[-3:]` + `classifier`) |
| Optimizer / LR / WD | `AdamW`, `1e-3`, `1e-4` | `AdamW`, `1e-4`, `1e-4` |
| Epochs trained | `5 / 5` | `6 / 20` (early stopped, patience 5, best epoch 1) |
| GPU wall-clock runtime (RTX 3050) | `111.9 s` | `138.1 s` (additional) |
| Final training BCE loss | `0.6991` | `0.7097` (best epoch 1: `0.7227`) |
| **Image-level val balanced accuracy (`max` agg, threshold `0.0`)** | **`0.5000`** | **`0.5000`** |
| Global-only val balanced accuracy (threshold `0.0`) | `0.4914` (`TP=39/58`, `TN=18/58`) | `0.4914` (`TP=43/58`, `TN=14/58`) |
| Fraction predicted AI (`image_logit >= 0.0`) | `112 / 116` (`96.6%`) | `112 / 116` (`96.6%`) |
| `image_logit` min / mean / max | `-0.0286 / +0.2475 / +0.6933` | `-0.0050 / +0.2603 / +0.7243` |

### Per-Subtype Validation Recall (at raw logit threshold `0.0`)

*Reminder: Subtype recall is the fraction of images in that subtype that the model classified **correctly** (i.e., predicted `1`/AI for edited subtypes, and predicted `0`/genuine for genuine subtypes).*

| Subtype | True Label | Count (`n`) | Stage 1 Recall | Stage 2 Recall | Interpretation |
| --- | --- | --- | --- | --- | --- |
| `edited_document` | `1` (AI) | 37 | `36/37` (`97.3%`) | `36/37` (`97.3%`) | Correctly predicted AI on 36/37 |
| `edited_photo` | `1` (AI) | 21 | `20/21` (`95.2%`) | `20/21` (`95.2%`) | Correctly predicted AI on 20/21 |
| `genuine_photo` | `0` (Genuine) | 21 | `1/21` (`4.8%`) | `1/21` (`4.8%`) | **Wrongly flagged 20/21 genuine photos as AI** |
| `genuine_scan` | `0` (Genuine) | 37 | `1/37` (`2.7%`) | `1/37` (`2.7%`) | **Wrongly flagged 36/37 genuine scans as AI** |
| `generated_photo` | `1` (AI) | 0 | N/A | N/A | Not present in paired baseline |
| `generated_document` | `1` (AI) | 0 | N/A | N/A | Not present in paired baseline |

---

## 3. Failure Inspection (Concrete Validation Examples)

There were **0 image-level decision disagreements** between Stage 1 and Stage 2 at raw logit `0.0` (both predicted AI on the same 112/116 images). Concrete examples from `best_model.pth`:

1. **False AI flag on genuine document scan — `aiforge_v2_train_000000127_original`** (`group_id`: `aiforge_000000160`, `label=0`, `subtype=genuine_scan`)
   - `global_logit = +0.2326`, `local_logits = [-0.0251, 0.1926, -0.0045, 0.1470, 0.2571, 0.1246, 0.3814, 0.4259, 0.1853]` → `image_logit = +0.4259` (predicted AI).
   - **Evidence:** Even though two local patches were slightly negative (`-0.0251`, `-0.0045`), taking the max across 10 views amplified noise into a strongly positive logit (`+0.4259`).
2. **False AI flag on genuine photo — `tgif2_flux_104666_original`** (`group_id`: `coco_104666`, `label=0`, `subtype=genuine_photo`)
   - `global_logit = +0.4408`, `local_logits = [0.0737, 0.2840, -0.0155, 0.2300, 0.1355, 0.2721, 0.0117, 0.2529, 0.3592]` → `image_logit = +0.4408` (predicted AI).
3. **Missed edited document — `aiforge_v2_train_000002361`** (`group_id`: `aiforge_000003947`, `label=1`, `subtype=edited_document`)
   - `global_logit = -0.0340`, `local_logits = [-0.0050, -0.1373, -0.1222, -0.0291, -0.1204, -0.1538, -0.2180, -0.1658, -0.1223]` → `image_logit = -0.0050` (barely below `0.0`, predicted genuine).
4. **Missed edited photo — `tgif2_flux_184791`** (`group_id`: `coco_184791`, `label=1`, `subtype=edited_photo`)
   - `global_logit = -0.3234`, `local_logits = [-0.5848, -0.1355, -0.0046, -0.3056, -0.8452, -0.0125, -0.4144, -0.6033, -0.1010]` → `image_logit = -0.0046` (barely below `0.0`, predicted genuine).

### Root-Cause Diagnosis
1. **Global-only training cannot see tiny localized edits:** In a matched original–edited pair where only `<1%`–`5%` of pixels changed (e.g., a single receipt field), resizing the whole image to `224 × 224` erases the edit signal. Both Stage 1 and Stage 2 remain stuck near random-guess BCE loss (`~0.699 ≈ ln 2`).
2. **Un-calibrated max-pooling over 10 views shifts scores upward:** Taking `max([global_logit, *local_logits])` across 10 near-zero logits pushes `96.6%` of images above `0.0`, collapsing genuine recall to `2.7%–4.8%`.

---

## 4. Recommendation

**Current data cannot distinguish Stage 1 (`head_only.pth`) from Stage 2 (`best_model.pth`)** on the global-only paired-edit baseline — both achieve `0.5000` validation balanced accuracy, and Stage 2 spent an extra `138.1 s` without improving validation balanced accuracy over Epoch 1.

- **Keep `head_only.pth` as the cheaper reference** until local supervision is added, while sharing `models/best_model.pth` with Member 3/5/6 to unblock downstream benchmarking, calibration, and policy evaluation.
- **Re-run the Head-Only vs. Partial Fine-Tuning comparison once:**
  1. **Member 4's mask-guided edit-centered patch labels** are integrated into training (so the model actually sees localized edits at native resolution), and/or
  2. **Fully generated subtypes** (`generated_photo`, `generated_document`) are approved and added to the manifest.
