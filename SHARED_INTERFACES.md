# Shared interfaces · Screen v2

Use this section for the packaged predictor. The original RGB contract below remains available for historical experiments.

| Boundary | Contract |
| --- | --- |
| Model | [screen.onnx](models/screen/screen.onnx) and adjacent [policy.json](models/screen/policy.json). Predictor checks the policy version, model hash and preprocessing. |
| ONNX inputs | Float32 `views` of shape [N, 3, 224, 224], N = 1–10, plus `native` of shape [1, 147] from [context](src/forensics.py). One oriented image per batch. |
| ONNX output | `logits` of shape [N, 1]. Global first, then local crops in row order. Take the maximum, then apply the packaged Platt fit. |
| [Python API](src/inference.py) | `predict_image(path_or_bytes, known_out_of_scope=False)`. Inspect `status` before using `decision`, `reason` or `manipulation_score`. That score may be null. `score_calibrated` is a boolean. |
| [Research decisions](src/decision_policy.py) | The predictor loads 0.07 and 0.96 from the artifact policy. The bare Thresholds class defaults belong to the older baseline. Pass and flag cutoffs are inclusive. The binary threshold is 0.50. |
| [Demo API](src/demo.py) | Local POST /predict accepts image bytes with X-Local-Screen set to 1 and optional X-Excluded set to 1. The demo uses 0.15 and 0.80 with a separate policy suffix. Scored results include `crops` with original-coordinate boxes and raw sigmoid scores. `best_box` and `local_wins` are present only with local crops. |

### Score exchange

[check_screen](scripts/check_screen.py) writes one JSONL and one aggregate JSON per condition. Keep runs and conditions separate. Each row includes the [required fields](src/scores.py) plus dimensions, condition, model and policy versions, aggregation, calibration parameters, numeric `score_calibrated`, decision and reason. Local logits can be empty. The fresh run uses `--split fresh` and records `split=external` in the rows. The runner stops if a cohort item lacks a score. The interactive API can return a review without a score.

[Current results](docs/MODEL_CARD.md) · [Reproduction](models/screen/USAGE.md)

---

# Archived RGB interfaces (v1.0)

This document defines the canonical variable names, file schemas, constants, and module interfaces shared across all six members so branches merge cleanly without naming conflicts.

> This contract describes the RGB baseline. The chroma experiment uses one global residual map and an empty local logit list. Its dedicated preprocessing and frozen policy are documented in [the model card](docs/DETAIL_MODEL_CARD.md).

---

## 1. Global Constants & Baseline Configuration

| Parameter | Canonical Name | Value | Owner |
| --- | --- | --- | --- |
| Random seed | `SEED` / `seed` | `42` | All |
| Grouped split ratios | `SPLIT_RATIOS` | `70 / 15 / 15` (`train` / `val` / `test`) | Member 2 |
| View spatial size | `VIEW_SIZE` | `224` (`224 × 224`) | Member 3 |
| Local view max working side | `MAX_LOCAL_SIDE` | `560` | Member 3 |
| Padding fill color | `NEUTRAL_RGB` | `(128, 128, 128)` | Member 3 |
| Supported image formats | `SUPPORTED_FORMATS` | `("JPEG", "PNG", "WEBP")` | Member 3 |
| Input size limits | `MAX_BYTES`, `MAX_PIXELS` | `20_000_000` (20 MB), `25_000_000` (25 MP) | Member 3 / 6 |
| Low-resolution review rule | `MIN_SHORT_SIDE` | `128` px | Member 6 |
| ImageNet normalization | `IMAGENET_MEAN`, `IMAGENET_STD` | `[0.485, 0.456, 0.406]`, `[0.229, 0.224, 0.225]` | Member 3 |
| Patch edit-area positive cutoff | `MIN_EDIT_FRACTION` | `0.005` (`0.5%` of valid unpadded pixels) | Member 4 |

---

## 2. Canonical Labels, Subtypes & Split Names

### Binary Label (`label`)
- `0` — Genuine (`genuine_photo`, `genuine_scan`)
- `1` — AI-generated or materially AI-edited (`generated_photo`, `edited_photo`, `generated_document`, `edited_document`)

### Six Subtypes (`SUBTYPES` in `src/scores.py`)
Use these **exact** snake_case strings everywhere (manifest, `scores.jsonl`, reports):

| `subtype` | `label` | Domain | v1.0 Planning Quota |
| --- | --- | --- | --- |
| `genuine_photo` | `0` | Photo | 3,000 |
| `generated_photo` | `1` | Photo | 1,500 |
| `edited_photo` | `1` | Photo | 1,500 |
| `genuine_scan` | `0` | Document | 1,000 |
| `generated_document` | `1` | Document | 500 |
| `edited_document` | `1` | Document | 500 |

### Split Names (`split`)
- `train` — Grouped training split (70%)
- `val` — Grouped validation/development split (15%, includes reserved pilot groups)
- `test` — Locked internal test split (15%)
- `external` — Independent external test split (unseen generators & paired genuine sources)

*(Note: When exporting a CSV for the starter `evaluate.py` script, map `val` → `validation_seen`, `test` → `test_seen`, `external` → `test_unseen`, and `label` `0`/`1` → `real`/`ai`.)*

---

## 3. Shared Prediction Exchange File (`scores.jsonl`)

One JSON object per line, one row per image per run. Implemented and validated in `src/scores.py` (`ScoreRecord`, `write_scores_jsonl`, `read_scores_jsonl`).

### Base Fields (Written by Member 1 & Member 3)
| Field | Type | Constraints / Notes |
| --- | --- | --- |
| `run_id` | `str` | Non-empty run identifier (e.g., `"smoke_test_v1"`, `"stage2_partial_ft"`) |
| `model_version` | `str` | Model/checkpoint identifier (e.g., `"mobilenetv3_small_v1"`) |
| `manifest_version` | `str` | Manifest revision (e.g., `"manifest_v1.0"`) |
| `image_id` | `str` | Unique image ID matching `data/manifest.csv` |
| `group_id` | `str` | Original/variant group ID matching `data/manifest.csv` |
| `split` | `str` | `"train"`, `"val"`, `"test"`, or `"external"` |
| `label` | `int` | `0` (genuine) or `1` (AI) |
| `subtype` | `str` | One of the 6 strings in `SUBTYPES` |
| `global_logit` | `float` | Finite raw logit from the global view |
| `local_logits` | `list[float]` | Finite raw logits in top-to-bottom, left-to-right order (`[]` if 0 local views) |

### Columns Added Downstream
| Stage / Owner | Field | Type | Notes |
| --- | --- | --- | --- |
| **Member 5** (Aggregation & Calibration) | `image_logit` | `float` | `max([global_logit, *local_logits])` |
| **Member 5** | `manipulation_score` | `float` | Raw `sigmoid(image_logit)` in `[0, 1]` |
| **Member 5** | `score_calibrated` | `float` | `sigmoid(a * image_logit + b)` (or raw sigmoid if uncalibrated) |
| **Member 5** | `calibration_status` | `str` | `"calibrated"` or `"uncalibrated"` |
| **Member 6** (Decision Policy) | `policy_version` | `str` | Frozen policy identifier (e.g., `"policy_v1.0"`) |
| **Member 6** | `decision` | `str` | One of `"pass"`, `"review"`, `"flag"`, `"error"` |
| **Member 6** | `reason` | `str` | Human-readable reason code (e.g., `"below_t_pass"`, `"above_t_flag"`, `"in_review_band"`, `"low_resolution"`, `"known_out_of_scope"`, `"invalid_image"`) |

### Example `scores.jsonl` Row (Base)
```json
{"run_id": "smoke_test_v1", "model_version": "mobilenetv3_small_v1", "manifest_version": "manifest_v1.0", "image_id": "img_0001", "group_id": "grp_0001", "split": "val", "label": 1, "subtype": "edited_document", "global_logit": -0.42, "local_logits": [-0.81, 1.94, -0.30]}
```

---

## 4. Module Interfaces by Member

### Member 1 — Model, Training & Export (`src/model.py`, `src/train.py`, `src/export.py`, `src/scores.py`)
- **`src/model.py`**:
  - `AuthenticityDetector(pretrained: bool = True)` — MobileNetV3-Small (`IMAGENET1K_V1`), `classifier[3] = nn.Linear(1024, 1)`, returns `(batch_size, 1)` raw logits.
  - `build_model(pretrained: bool = True, stage: Literal["head_only", "partial_finetune"] = "head_only")`
  - `model.freeze_for_head_only()` → 1,025 trainable params (`classifier[3]`).
  - `model.unfreeze_for_partial_finetune()` → `features[-3:]` + `classifier` trainable.
  - `model.lock_frozen_batchnorm()` (called automatically inside `model.train(True)`).
- **`src/train.py`**:
  - Expects a PyTorch `Dataset` yielding `(view_tensor, float_label)` where `view_tensor` is `torch.float32` of shape `(3, 224, 224)` and `float_label` is `0.0` or `1.0`.
  - Expects image-level validation samples as `ImageViewsSample(image_id, group_id, split, label, subtype, global_view, local_views)`.
  - `TrainConfig` defaults: `seed=42`, `batch_size=32`, `stage1_lr=1e-3`, `stage1_weight_decay=1e-4`, `stage1_max_epochs=5`, `stage2_lr=1e-4`, `stage2_weight_decay=1e-4`, `stage2_max_epochs=20`, `stage2_patience=5`.
  - Checkpoints saved to `models/head_only.pth` and `models/best_model.pth`, each paired with `<name>.pth.sha256` and `<name>_metadata.json`.
- **`src/export.py`**:
  - ONNX tensor names: `INPUT_NAME = "views"` (shape `[batch_size, 3, 224, 224]`, float32), `OUTPUT_NAME = "logits"` (shape `[batch_size, 1]`, float32), `DEFAULT_OPSET_VERSION = 17`.
  - `export_fp32_onnx(model, output_path, opset_version=17)`
  - `verify_onnx_parity(model, onnx_path, batch_sizes=(1, 4), atol=1e-5)`
  - `quantize_static_int8_qdq(fp32_onnx_path, int8_onnx_path, calibration_views, max_views=512)` (target: `<= 3.0 MB` decimal).

### Member 2 — Manifest & Dataset (`data/manifest.csv`, `src/dataset.py`)
- **Required `data/manifest.csv` columns**:
  - `image_id`, `relative_path`, `width`, `height`, `label`, `subtype`, `source`, `source_revision`, `group_id`, `sha256`, `provenance`, `license`, `split`, `audit_status` (`accepted` / `excluded` / `needs_review`).
- **Optional metadata columns** (empty string when unknown):
  - `generator_family`, `device`, `template`, `mask_path`, `edit_operation`, `original_image_id`, `edited_area_fraction`.
- **`src/dataset.py`**:
  - Should provide a view-level PyTorch `Dataset` yielding `(view_tensor, float_label)` for `src/train.py`, and a helper returning `list[ImageViewsSample]` for validation/test evaluation.

### Member 3 — Preprocessing & Patch Extraction (`src/preprocessing.py`, `src/patch_extraction.py`) *(Already Implemented)*
- **`src/preprocessing.py`**:
  - `decode_image(source: str | Path | bytes, *, max_bytes=MAX_BYTES, max_pixels=MAX_PIXELS) -> PIL.Image.Image` (raises `InvalidImage`).
  - `build_global_view(image: PIL.Image.Image) -> ImageView`
  - `normalize_view(view: ImageView) -> np.ndarray` (contiguous `float32` CHW `(3, 224, 224)`).
  - `ImageView(image, working_box, original_size, resized_size, padding)` with property `.original_box`.
- **`src/patch_extraction.py`**:
  - `build_local_views(image: PIL.Image.Image) -> list[ImageView]` (0 to 9 unique views, top-to-bottom, left-to-right; returns `[]` if identical to global view).

### Member 4 — Mask Alignment & Patch Labels
- **Patch label function**:
  - Inputs: `ImageView` (from Member 3) + original binary mask (transformed with `Image.Resampling.NEAREST`).
  - Returns `0` (genuine or verified untouched), `1` (fully generated or altered fraction `>= 0.005` of valid unpadded crop pixels), or `None` (omit crop when `0 < fraction < 0.005` or mask unreliable).
- **Edited-area reporting buckets** (exact strings for subgroup tables):
  - `"<1%"`, `"1-<5%"`, `"5-<20%"`, `"20-<50%"`, `">=50%"`, `"unknown"`.

### Member 5 — Aggregation & Calibration (`src/calibrate.py`)
- **Aggregation**: `image_logit = max([global_logit, *local_logits])` (matches `src.scores.aggregate_image_logit`).
- **Calibration**: Platt scaling `sigmoid(a * image_logit + b)` with `a > 0`, fitted on held-out `val` predictions.
- **Metadata fields to hand off to Member 6**:
  - `model_sha256`, `aggregation_rule` (`"max"`), `calibrator_a`, `calibrator_b`, `calibration_status` (`"calibrated"` / `"uncalibrated"`), `validation_manifest_version`.

### Member 6 — Decision Policy & Inference CLI (`src/evaluate.py`, `src/inference.py`)
- **Thresholds**: `t_pass < t_flag` (demo defaults: `t_pass = 0.20`, `t_flag = 0.90`).
  - `score <= t_pass` → `"pass"`
  - `score >= t_flag` → `"flag"`
  - `t_pass < score < t_flag` → `"review"`
  - Invalid input / runtime error → `"error"` with `score = None`
  - `known_out_of_scope=True` (valid image) → `"review"`
- **Public inference function**:
  - `predict_image(path_or_bytes: str | Path | bytes, *, known_out_of_scope: bool = False) -> dict`

---

## 5. Artifact paths

| Directory | Role |
| --- | --- |
| `models/` | Original checkpoints, ONNX exports, policy and digests |
| `models/detail/` | Experimental weights, mixed-model review policy and preprocessing metadata |
| `data/development/` | Local development manifest and private images, ignored |
| `outputs/` | Local training, validation and benchmark runs, ignored |
| `reports/` | Aggregate results without input images |
| `docs/member*/` | Original branch reports and published research artifacts |
