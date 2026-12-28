# Lightweight Visual Submission Authenticity Filter

**Implementation specification — v1.0 (prototype)**  
**Date:** 2026-11-30  
**Status:** Ready to implement the prototype pipeline; dataset access, licensing, model performance and production readiness remain to be validated.

This specification supersedes the earlier physical-person-versus-depicted-person classifier. It describes a practical software project, not a research paper. Requirements marked **Required** are project constraints. Values marked **Initial** are implementation defaults to be validated. **Targets** are acceptance goals, not measured results.

## 1. Purpose, motivation and goals

Build a reusable, lightweight, offline image screening component for submission systems that require genuine photographic or scanned visual evidence. The component should identify likely fully AI-generated or materially AI-edited images and route suspicious or uncertain submissions for verification while minimizing false flags on genuine submissions.

Potential applications include university activity documentation, attendance evidence, fieldwork, facility reports, receipts and administrative document submissions. The core model is general-purpose and must not depend on a particular institution, object category or application.

### Goals

- Classify camera-captured photographs and physical document scans against fully AI-generated and materially AI-manipulated image content.
- Detect both global synthesis and localized modifications, including edits to individual document fields where feasible.
- Preserve legitimate submissions that have undergone ordinary content-preserving processing.
- Run locally on a CPU without a cloud inference API or GPU requirement at deployment.
- Use a single compact CNN and simple software components; reuse existing models and datasets rather than inventing an architecture.
- Provide actionable `pass`, `review`, and `flag` outputs, not just a binary label.
- Reduce manual screening effort without treating a model prediction as proof of misconduct.

### Problem-solving novelty

The intended differentiation is the integration of full-generation and localized-manipulation screening for photographs **and** document scans into a lightweight, offline, policy-aware submission workflow. Existing AI-image detectors are not inherently novel; the value must come from better handling of a concrete submission process, including genuine-image protection, review routing, and compatibility with realistic uploads. Validate that value against the chosen application's existing process before claiming novelty or operational improvement.

### Non-goals

- Research novelty, training from scratch, or maximizing benchmark scores irrespective of deployment cost.
- Detecting physically present humans versus posters, or using Wake Vision.
- General-purpose screenshot or digital-art classification.
- Proving who took a photo, when it was taken, whether an event occurred, whether a document was legitimately issued, or whether its contents are factually correct.
- Detecting every kind of conventional (non-AI) forgery, copy-paste edit, document fraud or replay attack.
- Providing automatic disciplinary decisions or pixel-accurate forgery segmentation.

## 2. Classification scope and policy

### 2.1 Binary model labels

| Label | Meaning | Dataset subtypes |
|---|---|---|
| `0` | Genuine-origin photograph or physical scan, with permitted content-preserving processing | `real_photo`, `real_scan` |
| `1` | Fully AI-generated or materially AI-manipulated visual content | `generated_photo`, `edited_photo`, `generated_document`, `edited_document` |

`Uncertain` is an inference decision, not a third training class. Subtypes are retained for auditing and evaluation but are not separate neural-network outputs.

The labels describe the origin and editing history of the image content; they do not certify the truth of the depicted scene or document. Do not infer a ground-truth label merely from visual realism or a file extension.

### 2.2 Included and excluded inputs

| Input | Treatment |
|---|---|
| Original smartphone, digital-camera or webcam photograph | Label 0 |
| Genuine flatbed or sheet-fed scan of a physical document | Label 0 |
| Camera photograph of a physical document; mobile scanning app output | Label 0, subtype `real_scan` if document is the primary subject |
| Ordinary crop, compression, resize, exposure or color adjustment | Label 0, if underlying content is preserved |
| Fully AI-generated photographic image | Label 1 |
| AI-generated scan-like document image, including receipts and forms | Label 1 |
| Materially AI-edited photograph or scan | Label 1 |
| Screenshot (including screen-captured document or AI output) | Excluded from all training, validation and test datasets |
| Human-drawn digital artwork, traditional CGI/3D renders, digital-native document exports | Outside v1 scope; do not assign an AI label simply because they are not photos |
| Photograph of a screen displaying another image, or physical print/scan of fabricated content | Recapture/replay outside guaranteed capability; route for verification when independently identified |
| Video, animated images, RAW files, PDFs or multipage files | Not supported as direct v1 inputs; a host may separately rasterize eligible scanned pages, preserving provenance |

A scanned PDF may contain legitimate captured pages or digital-native pages. Rasterization alone does not establish which. A binary CNN cannot reliably reject excluded content types without separate evidence; no screenshot detector is included in v1. Do not claim automatic screenshot detection or an out-of-distribution rejection guarantee.

### 2.3 Definition of partially AI-edited

A partially AI-edited image originates from a genuine camera photograph or physical document scan and has undergone generative AI processing that adds, removes, replaces, extends or reconstructs visual content in a way that materially changes what the original depicts.

**Material change** means a change to the visual evidence itself, not merely presentation quality. There is no minimum edited-area threshold for the policy: a single altered digit may be significant.

| Operation | Label / treatment |
|---|---|
| AI insertion or removal of a person or object | 1 |
| AI background replacement or replacement of a scene element | 1 |
| Generative fill/inpainting that changes depicted content | 1 |
| Outpainting that invents additional scene content | 1 |
| Generative face replacement | 1 |
| AI replacement of text, numbers, dates, signatures, stamps or other document fields | 1 |
| Cropping, resizing, JPEG compression | 0 if content-preserving; not proof that the crop is truthful |
| Exposure, white balance, color correction, contrast | 0 if content-preserving |
| Perspective correction, deskew, document whitening | 0 if information is preserved |
| Non-generative denoising or sharpening | 0 if content-preserving |
| AI denoising, deblurring, super-resolution or enhancement | 0 only if verified content-preserving; uncertain cases are policy review |
| AI restoration or text enhancement that reconstructs missing evidence | 1 if materially changed; otherwise review if unverifiable |
| Beauty filters | 1 if generative editing materially alters the depicted appearance; review if uncertain |

For ambiguous training examples, exclude from supervised labels until the original, edit process and intended content can be verified. At runtime, the model sees only the final image; it cannot reliably determine whether an edit was material without the original. This is a policy definition for labeling and decision-making, not a guaranteed inference capability.

Conventional fraud is out of scope even if the submission policy also prohibits it. Do not label non-AI alterations as AI-generated solely because they are prohibited. A separate policy or provenance check may still flag them.

### 2.4 Edited-area evaluation bands

Use the actual binary manipulation mask where available to compute `edited_fraction = edited_pixels / image_pixels`. Report results for `<1%`, `1–<5%`, `5–<20%`, `20–<50%`, and `>=50%` of the image. These bands are evaluation categories, not acceptable-edit cutoffs. Record unknown area separately; do not invent masks or percentages.

## 3. Functional and non-functional requirements

| ID | Requirement | Priority |
|---|---|---|
| F01 | Accept valid single-frame JPEG, PNG, WebP images | Required |
| F02 | Return image-level AI-manipulation score and screening decision | Required |
| F03 | Screen photographs and scanned documents; include full and partial generation | Required |
| F04 | Analyze global image plus local patches with one shared model | Required |
| F05 | Handle low confidence and malformed input explicitly | Required |
| F06 | Preserve subtype, source, edit size and generator metadata for evaluation | Required |
| F07 | Provide a callable Python API and a CLI | Required |
| F08 | Exclude screenshots and human artwork from the supervised dataset | Required |
| N01 | Offline CPU inference; no network calls in prediction | Required |
| N02 | One lightweight CNN; no object detector, OCR model or transformer in v1 | Required |
| N03 | Reproducible training, deterministic evaluation and versioned artifacts | Required |
| N04 | Safe handling of untrusted uploads and minimal retention | Required |
| N05 | INT8 export if performance and compatibility gates pass | Target |
| N06 | <=3 MB quantized model; <=500 ms end-to-end p95 on reference CPU | Target |
| N07 | Low false-flag rate and meaningful automatic clearance rate | Target |

## 4. Model architecture

### 4.1 Selected base model

- **Architecture:** torchvision MobileNetV3-Small, width multiplier 1.0, ImageNet pretrained weights (`MobileNet_V3_Small_Weights.IMAGENET1K_V1`).
- **Framework:** PyTorch / torchvision for training; ONNX Runtime CPU for deployment.
- **Input:** RGB tensor `[N, 3, 224, 224]`, FP32 normalized during training.
- **Output:** one raw logit per view; positive = AI-generated/manipulated.
- **Classifier:** retain the pretrained feature extractor and existing 576-to-1024 classifier projection, activation and dropout; replace the last 1024-to-1000 layer with `Linear(1024, 1)`.
- **Parameter count:** approximately 1.52M after replacing the head (1,518,881 for the standard torchvision architecture); verify programmatically.
- **Training:** supervised transfer learning, followed by partial fine-tuning.
- **Why:** compact model with ready-made weights and deployment tooling; suitable initial balance of development effort and compute. ImageNet weights are not forensic-specific and their effectiveness is not yet established for this task.

```python
import torch.nn as nn
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights

model = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1)
for param in model.parameters():
    param.requires_grad = False
model.classifier[-1] = nn.Linear(1024, 1)
```

Do not put a sigmoid inside the training model; `BCEWithLogitsLoss` operates directly on logits. Apply sigmoid for inference or calibration. The new last layer has 1,025 trainable parameters before unfreezing other layers.

### 4.2 Complete pipeline

```mermaid
flowchart TD
    A[Submitted image] --> B[Validate and decode RGB]
    B --> G[Global 224 x 224 view]
    B --> P[Up to nine overlapping local views]
    G --> M[Shared MobileNetV3-Small]
    P --> M
    M --> S[Aggregate logits and calibrate]
    S --> D{Decision thresholds}
    D --> PASS[Pass AI screening]
    D --> REV[Manual review]
    D --> FLAG[Flag for verification]
```

One set of network weights is reused for all views. Batch the views in one inference call where memory and runtime permit. Global + local inference costs up to ten forward passes' worth of computation; model file size alone does not establish system latency.

## 5. Data acquisition and dataset plan

### 5.1 Initial dataset allocation

**Target:** 8,000 distinct source images, excluding augmented variants and generated training patches. The following counts are planning quotas, not verified availability.

| Subtype | Binary label | Target | Preferred source |
|---|---:|---:|---|
| `real_photo` | 0 | 3,000 | Community Forensics-Small; verified TGIF2 original photos where allowed |
| `generated_photo` | 1 | 1,500 | Community Forensics-Small; OpenFake if needed |
| `edited_photo` | 1 | 1,500 | TGIF2 |
| `real_scan` | 0 | 1,000 | Verified physical scans; eligible AIForge-Doc originals where capture provenance and licensing can be confirmed |
| `generated_document` | 1 | 500 | Curated AI-generated scan-like still images; suitable OpenFake examples only if verified |
| `edited_document` | 1 | 500 | AIForge-Doc v1/v2 |
| **Total** | | **8,000** | **4,000 per binary class** |

Keep source and generator diversity within each subtype. Do not fill missing document quotas with screenshots, digital-native renders, or unverifiable samples. If quotas cannot be met, report the shortfall and reduce prototype scope explicitly or collect suitable images.

### 5.2 Sources and status

| Source | Intended use | Verified from public documentation / unresolved |
|---|---|---|
| [Community Forensics-Small](https://huggingface.co/datasets/OwensLab/CommunityForensics-Small) | Real and fully generated photos | Dataset card describes paired real and generated images; the small release is CC BY-NC-SA 4.0. Audit individual sources and permitted use; research-only/non-commercial restrictions require clearance for intended deployment. |
| [TGIF2](https://media.idlab.ugent.be/tgif2-dataset), [repository](https://github.com/IDLabMedia/tgif-dataset) | Partially edited photos with masks | Inpainting examples and mask resources documented. Verify downloads, original-image pairing, mask alignment and all applicable licenses. |
| [AIForge-Doc v1](https://huggingface.co/datasets/Scam-AI/AIForge-Doc-v1) | Edited documents, masks and originals where available | Forgery masks and metadata documented. Review non-commercial restrictions and original document licenses. |
| [AIForge-Doc v2](https://huggingface.co/datasets/Scam-AI/AIForge-Doc-v2) | Edited documents from newer generator(s) | Paired source images and masks described; public repository may not include all originals. Verify access to full package; v1 and v2 reuse underlying forgery specifications, so keep corresponding variants in the same split. |
| [OpenFake](https://huggingface.co/datasets/ComplexDataLab/OpenFake) | External test of modern generators; optional supplements | Core and supplementary edited-image sets documented. Filter for eligible image types, provenance, licenses and generator overlap. Do not assume it contains enough genuine physical scans or generated scan-like documents. |
| Controlled collection | Verified physical scans, fully generated scan-like images and independent validation | Use consenting contributors, fictitious/redacted documents and a record of capture or generation. Do not use real sensitive credentials or confidential submissions. |

Public documentation was checked, but no data has been downloaded or audited for this specification. Before bulk download: pin dataset revisions, check access and file integrity, check training and deployment rights, and inspect at least 50 candidate images per subtype (more for heterogeneous sources). Do not deploy weights trained on restricted data without a documented permitted-use determination. If necessary, replace restricted data with appropriately licensed or self-collected data.

### 5.3 Sampling rules

- Cover people, buildings, interiors, nature, everyday objects, food and activities in both photo classes. Match natural and synthetic subject distributions where feasible.
- For documents, cover receipts, forms, printed text pages and other submission-relevant documents across scanner and mobile-camera devices, layouts, lighting and languages appropriate to the application. Avoid real sensitive identity and financial records.
- Include several independent generator families and multiple editing tools. Keep a generator-family holdout for external evaluation; never infer the family from an unverified filename alone.
- Include natural camera/scan artifacts, ordinary enhancement and compression in label 0 examples. Include comparable compression/resizing in label 1.
- Retain valid examples with tiny edits even when they are difficult; do not silently bias the dataset toward conspicuous manipulations.
- Exclude screenshots, human-made artwork, invalid files, unknown provenance, and ambiguous edits from all supervised splits.
- For synthetic scan-like documents, match the layout, document type and processing style of real scans. Avoid using obvious generator watermarks or exclusively pristine, digitally rendered negatives as the distinguishing signal.
- A photograph/scan of a fabricated printout may look physically captured; do not mix these replay cases into the genuine class by default. Treat as a separate future challenge, not a solved capability.

### 5.4 Manifest schema

Use one CSV or Parquet row per original image. Patches and augmentation variants inherit the same group and split. Store paths relative to the dataset root.

```json
{
  "image_id": "img_000001",
  "image_path": "images/img_000001.jpg",
  "label": 1,
  "subtype": "edited_photo",
  "source_dataset": "TGIF2",
  "source_revision": "verified_revision",
  "source_asset_id": "source_001",
  "generator": "verified_generator_name",
  "generator_family": "verified_family",
  "edit_operation": "object_replacement",
  "original_image_id": "orig_000001",
  "group_id": "group_000001",
  "document_template_id": null,
  "capture_device_id": null,
  "mask_path": "masks/img_000001.png",
  "edited_fraction": 0.035,
  "width": 1920,
  "height": 1080,
  "sha256": "computed_sha256",
  "license_ref": "recorded_source_license",
  "provenance_verified": true,
  "split": "train"
}
```

The example is illustrative. Unknown optional fields use `null`; missing provenance or missing required class labels are grounds for exclusion. Track allowed-use status and source revisions in a separate license manifest. Do not store private prompts or personal identity data unnecessarily.

### 5.5 Splitting and leakage prevention

- Initial internal split: 70% train (5,600), 15% validation (1,200), 15% test (1,200), approximately stratified by subtype.
- Split original images **before** cropping, augmentation or generating patch records. All originals, their edits, near-duplicates, repeated prompts/variants and related document templates must remain in the same group/split where identifiable.
- Deduplicate using SHA-256, perceptual hashing and manual inspection of uncertain near matches. Check overlaps across datasets, particularly reused COCO images and AIForge v1/v2.
- Use a grouped split; exact sample counts may vary. Record actual counts and the split seed.
- Reserve an independent external set of at least 400–600 images as an initial goal, covering unseen generators and independent camera/scan sources. Include realistic documents and tiny edits, not only fully synthetic photos. Keep sources used for external validation out of training.
- Hold test sets immutable. Tune model, aggregation and thresholds only on training/validation (or a separate calibration subset of validation). Do not use final test errors to tune a release without creating a new untouched test set.

## 6. Preprocessing and local patches

### 6.1 Decode and normalize

1. Verify file format using decoder, not extension alone. Reject corrupt/unsupported or animated input; apply configurable resource limits.
2. Apply EXIF orientation; convert decoded pixels to RGB. Composite transparent pixels over a consistent neutral background; audit that this does not become a class shortcut.
3. Keep the decoded image at its original working resolution. No EXIF metadata, file format, generator name or file path is fed into the CNN.
4. Convert each view to float `[0,1]` then normalize with ImageNet mean `[0.485, 0.456, 0.406]` and std `[0.229, 0.224, 0.225]`.
5. Preserve aspect ratio and use a neutral constant padding color (initial RGB 128,128,128). Apply the same view construction across both classes and at deployment.

### 6.2 Global view

Resize the full image so its longest dimension is 224 pixels, preserving aspect ratio, then pad to `224 x 224`. This retains the entire composition, rather than center-cropping document fields. Use the same interpolation in training and inference (initial: bilinear with antialiasing when downsampling).

### 6.3 Local views: concrete bounded implementation

**Initial configuration:** patch size 224; grid up to 3 x 3; max local working longest side 560; max 9 patches; full-image coverage of the **working resized image**, not guaranteed native-resolution coverage.

- Resize original image down only if its longest side exceeds 560, preserving aspect ratio. Do not unnecessarily upscale smaller images for local processing.
- If a dimension is shorter than 224, symmetrically pad that dimension to 224. Use the same neutral padding.
- For each axis of working length `L >= 224`, choose `n = min(3, ceil(L/224) + 1)` when `L > 224`, else `n=1`. Generate starts by rounding evenly spaced values from `0` to `L-224`; remove duplicate starts.
- Take Cartesian product of x and y starts. Extract each `224 x 224` region. Record its coordinates, scale and original-image mapping. Skip an exactly redundant local view if it matches the global view.
- With working length <=560 this provides overlap and no uncovered strips. However, downsampling can erase tiny edits and scanner texture. A 3x3 grid of native-resolution 224 crops cannot fully cover arbitrary high-resolution images.
- Apply identical resizing/padding to masks (nearest-neighbor interpolation for masks). Keep mask area statistics in original-image coordinates for evaluation.

**Escalation:** if validation shows tiny text edits are missed, evaluate higher working resolution with a larger grid or an optional high-detail mode on selected submissions. Document increased latency and false flags before enabling it. Do not introduce OCR, a second CNN or a segmentation network until the simple pipeline is proven inadequate.

### 6.4 Mask-guided training labels

| View | Training label |
|---|---|
| Global view of genuine photo/scan | 0 |
| Global view of fully generated image | 1 |
| Global view of materially edited image | 1 (weak label; downsampling can obscure the evidence) |
| Local patch of genuine image | 0 |
| Local patch of fully generated image | 1, excluding padding-only crops |
| Local patch of partially edited image, no edited pixels | 0 only if preserved pixels are verified; otherwise omit |
| Local patch of partially edited image, edited area >=0.5% of valid patch pixels | 1 (initial training sampling threshold) |
| Local patch containing >0 but <0.5% edited pixels | Ambiguous for patch supervision; initially omit or sample an edit-centered native crop if available |
| Local patch without reliable mask on a partially edited image | No patch label; use the global example only |

The 0.5% threshold is a provisional label-quality choice, **not** a minimum prohibited edit size. Retain tiny edits in image-level evaluation. Masks label altered regions, not necessarily every artifact; verify mask semantics against each dataset.

During training, use a mixture of grid views and edit-centered crops from native resolution (mask-guided only for training). Include clean patches from edited originals where reliable, and keep sampling balanced by image, subtype and label so one image with many patches does not dominate. Never use ground-truth masks for inference or held-out image-level scoring.

### 6.5 Augmentation and shortcut controls

- Mild horizontal flipping for natural photos only (not text documents), small rotation where appropriate, exposure/contrast changes, moderate JPEG/WebP compression and resize variations. Apply transformations consistently to masks when used.
- Avoid strong blur, artificial sensor noise, arbitrary image destruction, aggressive crops and random erasing by default; they can destroy or introduce forensic signals.
- Match format, compression, resolution, border, subject, text layout and processing distributions across classes as practical.
- Check for source-specific watermarks, repeated templates, generator labels, thumbnails and metadata shortcuts. Exclude or balance such confounds; do not remove real evidence from only one class.
- Augmentation is training-only. Any fixed compression/resizing test variants inherit the source image group and are reported separately.

## 7. Training and model selection

| Setting | Initial value |
|---|---|
| Framework | PyTorch + torchvision |
| Seed | 42 (Python, NumPy, PyTorch and split generator) |
| Input shape | 224 x 224 x 3 per view |
| Batch size | 32 views; reduce if GPU memory is insufficient |
| Optimizer | AdamW |
| Loss | `BCEWithLogitsLoss` |
| Weight decay | 1e-4 |
| Head learning rate | 1e-3 |
| Backbone fine-tuning learning rate | 1e-4 |
| Fine-tuning head learning rate | 1e-4 initially |
| Max epochs | 25 total |
| Early stopping | patience 5, based on validation image-level balanced accuracy |
| Environment | Local GPU or Colab; CPU fallback for smoke testing |

### Procedure

1. Implement a tiny smoke-test dataset and verify labels, masks, shapes, patch coordinates and finite loss before real training.
2. Freeze backbone and pretrained classifier projection; train the new output layer for up to 5 epochs. Keep frozen batch normalization modules in evaluation mode so their running statistics do not drift.
3. Unfreeze the final feature blocks (initial: last three `model.features` entries) and classifier; train for up to 20 additional epochs at reduced learning rate. Keep earlier blocks frozen. Use only validation results to decide whether unfreezing additional blocks is warranted.
4. Sample balanced global and local views (initial 50/50; rebalance if available labels differ). Store image ID, view type and label for training diagnostics. Use no more than a modest number of patches per image per epoch to manage compute.
5. Select checkpoints on full-image validation predictions, not merely patch accuracy. Report subtype recall to prevent the pooled metric from hiding poor document results.
6. Calibrate scores and select thresholds using validation data. Export the best passing checkpoint and preserve the FP32 original.
7. Compare FP32 and INT8 on the same frozen evaluation set. If the quantized version degrades materially, use FP32 until a better export is available.

A conventional ML baseline, custom CNN, ensemble and extensive ablation study are not required for this implementation project. A minimal global-only check versus global+local is useful to verify that the added patch computation provides practical benefit.

## 8. Prediction aggregation and screening policy

### 8.1 Aggregation

For global logit `z_g` and local patch logits `z_1 ... z_n`, start with:

```text
z_local = max(z_1, ..., z_n)      # absent when no local view is used
z_image = max(z_g, z_local)      # use z_g if no local views
score = sigmoid(a * z_image + b)
```

Fit `a > 0` and `b` on held-out image-level validation predictions (monotonic Platt/logistic calibration). If calibration is unstable or data are insufficient, retain the raw sigmoid score and mark it uncalibrated; do not present it as a probability of misconduct. Recalibrate for the exported quantized model if scores shift.

Maximum aggregation helps a small edited region remain visible in the final score, but it can amplify false positives as the number of patches increases. Calibrate on the exact deployment preprocessing and patch count, evaluate separately on photos/scans and check score behavior by number of views. Compare a simple top-k or separately calibrated global/local rule only if the initial rule fails.

### 8.2 Decisions

```text
if valid_input is false: return error
if known_out_of_scope: return review with reason
if score >= T_flag: return flag
if score <= T_pass: return pass
return review
```

Initial demo thresholds only: `T_pass=0.20`, `T_flag=0.90`. They are not production thresholds or guaranteed probability values. Choose `T_flag` on validation data to minimize false flags on genuine photos/scans while retaining useful detection. Choose `T_pass < T_flag` to balance missed manipulation and review workload. Record thresholds, calibration parameters, calibration dataset and model version.

- `pass`: no strong AI-manipulation signal found; not a guarantee of authenticity or policy compliance.
- `review`: insufficient evidence, ambiguous result or known out-of-scope input; request original evidence if appropriate.
- `flag`: strong model signal; route for verification, not automatic rejection or accusation.
- `error`: invalid/unsupported input or inference failure; never silently pass.

If validation cannot support acceptable false-pass/false-flag rates, keep the system in advisory/manual-review mode. A host that requires enforcement must have human verification, appeal or resubmission handling, and independent provenance where appropriate.

## 9. Evaluation and acceptance criteria

### 9.1 Required metrics

Report on unique images, not patches:

- Binary balanced accuracy, macro F1, AUROC and confusion matrix at a fixed validation-selected binary threshold (default 0.5 only for development). Report subtype recall separately.
- Three-way screening results: genuine-pass rate, genuine-flag rate, AI-pass rate, AI-flag rate, review rate overall and by subtype. Show denominators. Review is neither correct classification nor automatically successful detection.
- Performance by edited-area band, generator family, device/source, document/photo and compression/resolution condition.
- Calibration reliability (e.g. Brier score, reliability plot), plus uncertainty on rates using confidence intervals.
- FP32 vs INT8 size, per-image latency, peak memory and model/version details.

### 9.2 Initial targets (not measured)

| Metric | Goal |
|---|---:|
| Balanced accuracy (binary) | >=90% |
| Macro F1 (binary) | >=90% |
| Genuine photo recall (binary) | >=95% |
| Genuine scan recall (binary) | >=95% |
| Fully generated photo recall (binary) | >=90% |
| Partially edited photo recall (binary) | >=80% |
| Fully generated document recall (binary) | >=85% |
| Partially edited document recall (binary) | >=80% |
| Unseen-generator balanced accuracy on a suitable paired external set | >=80% |
| Genuine submissions incorrectly flagged (three-way policy) | <=1%, report separately for photo and scan |
| Genuine submissions automatically passed | >=70% initial utility goal |
| AI submissions automatically passed | <=10% initial safety goal; report by subtype |
| Quantized artifact size | <=3 MB (decimal) |
| End-to-end CPU latency | <=500 ms p95 at batch size one image, on reference device |
| Offline inference | Required |

These engineering targets may be ambitious, especially for tiny edits and unseen generators. A model that fails them is not production-ready. Do not lower targets silently or count abstentions as correct to claim success. The host application must confirm its actual acceptable review rate and error trade-offs before production.

At least 300 independent genuine examples with zero false flags are needed for an approximate one-sided 95% upper bound near 1%; use exact confidence intervals and more examples per domain when needed. The initial test split may be insufficient to certify that rate separately for scans. Obtain additional untouched genuine cases before making that claim.

### 9.3 Required validation cases

| Category | Test |
|---|---|
| Genuine photographs | Diverse cameras, low light, blur, color correction, crop, compression and permitted enhancement |
| Fully generated photographs | Photorealistic scenes; known and held-out generators |
| Edited photographs | Object addition/removal, background change, inpainting; multiple edit sizes |
| Genuine scans | Flatbed and mobile-camera documents, perspective correction, deskew, whitening, varying scan quality |
| Generated document images | Realistic scan-like outputs, diverse layouts and text styles |
| Edited documents | Modified individual fields, small text and multiple edit-area bands |
| Real upload pipeline | Actual supported encoding and resize behavior, without screenshotted examples |
| Edge cases | Corrupt/unsupported input, low resolution, extreme aspect ratios, transparent PNG, empty/invalid bytes |

Excluded screenshots and artwork are not part of the supervised or evaluation dataset. The binary model has no certified behavior on them. The API's known-out-of-scope pathway can be tested with synthetic metadata/host signals without adding screenshot imagery to the dataset.

## 10. Inference interface and deployment

### 10.1 API

Implement `predict_image(path_or_bytes, *, known_out_of_scope=False) -> dict` and CLI:

```bash
python -m src.inference --image submission.jpg --model models/model_int8.onnx
```

Example response (illustrative values):

```json
{
  "status": "ok",
  "decision": "review",
  "manipulation_score": 0.78,
  "score_calibrated": true,
  "global_score_raw": 0.32,
  "local_max_score_raw": 0.81,
  "patches_analyzed": 9,
  "reason": "score_between_thresholds",
  "model_version": "1.0.0",
  "policy_version": "1.0.0",
  "thresholds": {"pass": 0.20, "flag": 0.90},
  "elapsed_ms": 120
}
```

Global/local raw scores are uncalibrated sigmoids of their logits; the final score may differ due to calibration. On error use `status=error`, `decision=error`, `manipulation_score=null` and a machine-readable reason (e.g. `invalid_image`, `unsupported_format`, `size_limit`, `inference_failure`). For known out-of-scope inputs use review with null score when skipping inference. Do not produce a confident score for a failed inference.

Optional debug mode may report patch coordinates and individual scores. They are not segmentation masks or proof of manipulation. Do not expose patch heatmaps as verified evidence.

### 10.2 Export and quantization

- Save FP32 checkpoint and export ONNX with dynamic batch dimension, fixed spatial dimensions 224 x 224, and one output logit per view. Use a supported ONNX opset (initial 17); verify numerical parity with PyTorch.
- Start with ONNX Runtime static INT8 quantization (QDQ format) using representative global and local views drawn from training or a dedicated calibration set. Initial calibration: ~512 views balanced by subtype and view type; adjust if required. Test CPU execution provider compatibility.
- Re-run calibration and acceptance tests after export. Initial allowable drop: <=2 percentage points in balanced accuracy, with no breach of false-flag/false-pass gates. Otherwise retain FP32 or revise quantization.
- Store preprocessing, aggregation, score calibration, thresholds, label schema, model hash and version alongside the ONNX file. Do not rely on hardcoded settings in the host.
- Use ONNX Runtime CPU for initial deployment; mobile integration may follow once benchmarked. Offline inference means local model files and no network requests; downloading training data/weights is a separate setup step.

### 10.3 Benchmark protocol

Reference device is not yet selected by the user. Initial reference: ordinary x86-64 laptop CPU (record exact model, core count, OS, runtime version and thread settings; start with 4 intra-op threads). Report FP32 and INT8 separately. Warm up 20 images, measure at least 100 varied submissions, batch views within each image, report p50/p95 including decode, preprocessing, inference, aggregation and decision. Record peak process memory and model file size. A different device or grid budget requires a new benchmark. Do not claim smartphone latency based on desktop measurements.

### 10.4 Upload handling and privacy

Initial configurable limits: 20 MB encoded image, 25 million decoded pixels, single frame, CPU execution time budget appropriate to host. Enforce bounds before expensive processing and guard against decompression bombs. Reject or review low-resolution inputs according to validation-derived criteria; initial review rule: shortest original dimension below 128 pixels. These values are implementation defaults, not user-imposed limits.

Process files locally, avoid retaining uploaded images by default, avoid logging image pixels or sensitive document contents, and use non-identifying request IDs. If the host stores submissions for review, apply its consent/access/retention policy separately. Signed provenance (e.g. C2PA) may be an optional future complementary signal; absence of metadata is not evidence of AI generation.

## 11. Configuration and repository

```yaml
# config.yaml — initial defaults; thresholds are not production-approved
seed: 42
model:
  architecture: mobilenet_v3_small
  pretrained: IMAGENET1K_V1
  input_size: 224
  output_logits: 1
preprocessing:
  local_max_side: 560
  max_grid_per_axis: 3
  max_patches: 9
  pad_rgb: [128, 128, 128]
  mean: [0.485, 0.456, 0.406]
  std: [0.229, 0.224, 0.225]
  min_short_side_for_pass: 128
training:
  batch_size: 32
  max_epochs: 25
  head_only_epochs: 5
  head_lr: 0.001
  finetune_lr: 0.0001
  weight_decay: 0.0001
  patience: 5
  patch_positive_fraction: 0.005
  split_ratios: [0.70, 0.15, 0.15]
inference:
  aggregation: max_logit
  calibration: platt
  pass_threshold: 0.20
  flag_threshold: 0.90
  max_encoded_mb: 20
  max_decoded_pixels: 25000000
  advisory_only: true
export:
  format: onnx
  opset: 17
  quantization: static_int8_qdq
```

```text
submission-authenticity-filter/
├── README.md
├── MODEL_SPEC.md
├── config.yaml
├── requirements.txt
├── data/
│   ├── raw/                 # ignored by version control
│   ├── processed/
│   ├── masks/
│   ├── manifest.csv
│   └── licenses.csv
├── scripts/
│   ├── download_datasets.py
│   ├── prepare_dataset.py
│   └── validate_dataset.py
├── src/
│   ├── __init__.py
│   ├── dataset.py
│   ├── preprocessing.py
│   ├── patch_extraction.py
│   ├── model.py
│   ├── train.py
│   ├── evaluate.py
│   ├── calibrate.py
│   ├── export.py
│   └── inference.py
├── models/
│   ├── best_model.pth
│   ├── model_fp32.onnx
│   ├── model_int8.onnx
│   └── model_metadata.json
├── reports/
│   ├── dataset_audit.json
│   ├── evaluation.json
│   └── benchmark.json
└── tests/
    ├── test_preprocessing.py
    ├── test_patches.py
    ├── test_dataset.py
    ├── test_model.py
    ├── test_inference.py
    └── test_export.py
```

Dependencies: Python 3.11 (initial), PyTorch, torchvision, Pillow, NumPy, pandas, scikit-learn, PyYAML, ONNX, ONNX Runtime, Hugging Face `datasets`/`huggingface_hub` for supported sources, and pytest. OpenCV is optional for image-processing utilities. Use a compatible environment, pin exact resolved versions after smoke tests, and record CUDA version for GPU training. Inference-only installation should not require PyTorch, Hugging Face or training dependencies.

### Essential automated checks

- Input validation, resource bounds, orientation, RGB conversion, normalization and deterministic view shapes.
- Patch coverage of working image, no out-of-bounds coordinates, correct mask alignment and no duplicated views.
- Valid subtype/label mapping, no excluded content in manifest, valid image/mask paths, no cross-split group or hash leakage.
- Model output shape, finite gradients, trainable parameter count, frozen-layer behavior.
- PyTorch/ONNX prediction parity, INT8 model loads, thresholds and calibration are versioned.
- Correct pass/review/flag/error behavior, including threshold boundaries and failed/known-unsupported input.
- Offline prediction smoke test and reference CPU benchmark.

## 12. Implementation roadmap and release gates

| Step | Deliverable | Completion gate |
|---|---|---|
| 1. Audit data | Source access and license ledger, per-subtype sample audit, availability report | Provenance and permitted use established; document quotas feasible or scope explicitly revised |
| 2. Build data pipeline | Manifest, deduplication, grouped splits and mask-aware patch loader | Data validation tests pass; frozen test manifest |
| 3. Build prototype | MobileNetV3-Small training and global/local inference | Reproducible smoke test; trainable model and valid outputs |
| 4. Train and validate | Checkpoint, subtype metrics, external evaluation and calibration | Compare against agreed targets; diagnose actual failure cases |
| 5. Export and benchmark | FP32/INT8 ONNX, metadata, latency/memory report | Export parity and acceptable accuracy/latency; choose passing artifact |
| 6. Integrate | Python API/CLI and minimal submission workflow | Host handles review, flag, resubmission and errors without automatic accusations |
| 7. Pilot and release | Independent test report, license sign-off and application policy | Deployment device and error tolerances confirmed; sufficient real-world validation |

Do not add architecture complexity without an observed failure and a concrete benefit. If MobileNetV3-Small proves insufficient after data and preprocessing improvements, evaluate a suitable existing forensic detector or specialized document model as a deliberate fallback. Keep the current design as the minimum implementation rather than assuming it will meet every target.

### Maintenance

Version datasets, weights and policy separately. Monitor real-world review rate, confirmed false flags and false passes using consented review outcomes; do not retrain automatically from unverified labels. Periodically test against new generator families, new capture devices and changes to upload compression. Revalidate and recalibrate before deploying an updated model.

## 13. Operational boundaries and outstanding decisions

- **RGB ambiguity:** a visually indistinguishable synthetic output, tiny edit or high-quality print-and-scan replay cannot always be detected from pixels. A genuine-looking score cannot prove origin or factual authenticity.
- **Localization:** nine patches cover a reduced working image, not all native-resolution pixels. Very small text edits are a specific high-risk case.
- **Domain shift:** documents and natural photos differ; performance must be reported separately. Unseen generators, phone processing and scanner artifacts may cause errors.
- **Out-of-scope inputs:** screenshots, artwork and digital-native documents are intentionally excluded. The model cannot reliably identify them as unsupported without host evidence or a separate mechanism.
- **Dataset rights and completeness:** public dataset cards are available but actual samples, mask quality, full access and deployment permissions have not yet been verified. Genuine physical scans and fully generated scan-like images are the biggest data gaps.
- **Policy ambiguity:** permitted content-preserving AI enhancement is the initial policy. Without an original image, the model cannot establish whether a change was material; the host must handle uncertainty.
- **Reference hardware and acceptance thresholds:** proposed defaults only. Finalize on the intended device and application; all performance metrics are targets, not experimental findings.
- **Production status:** no dataset has been downloaded, no model has been trained or tested, and no deployment claim has been established by this specification.

## 14. Final setup at a glance

| Component | Decision |
|---|---|
| Objective | General-purpose visual submission screening |
| Classes | Genuine camera photo/physical scan vs fully AI-generated/materially AI-edited image |
| Included | Photos and document scans; full and partial AI manipulation |
| Excluded | Screenshots and human-drawn digital art; other out-of-scope inputs listed in section 2 |
| Model | One ImageNet-pretrained MobileNetV3-Small, ~1.52M parameters |
| Input strategy | Global 224 x 224 + up to nine overlapping local 224 x 224 patches |
| Data | 8,000-image starting target, masks for partial edits, grouped splits |
| Learning | Supervised transfer learning and partial fine-tuning |
| Decision | Calibrated image score; pass/review/flag, never automatic misconduct determination |
| Deployment | Offline ONNX Runtime CPU, INT8 if validated |
| Guiding principle | Simple, practical, lightweight, measured and adaptable |

## 15. Official references

Public documentation used to check candidate sources and model availability (checked 2026-11-30):

1. [Torchvision MobileNetV3-Small](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v3_small.html) and [implementation](https://github.com/pytorch/vision/blob/main/torchvision/models/mobilenetv3.py).
2. [Community Forensics-Small dataset card](https://huggingface.co/datasets/OwensLab/CommunityForensics-Small) and [licensing discussion](https://huggingface.co/datasets/OwensLab/CommunityForensics/discussions/3).
3. [TGIF2 official dataset](https://media.idlab.ugent.be/tgif2-dataset) and [dataset repository](https://github.com/IDLabMedia/tgif-dataset).
4. [AIForge-Doc v1](https://huggingface.co/datasets/Scam-AI/AIForge-Doc-v1) and [v2](https://huggingface.co/datasets/Scam-AI/AIForge-Doc-v2).
5. [OpenFake dataset card](https://huggingface.co/datasets/ComplexDataLab/OpenFake).
6. [ONNX Runtime model quantization documentation](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html).

---

**Implementation instruction:** Build the smallest working pipeline in this document first. Verify data before training, measure real submission performance before expanding scope, and never equate a classification score with verified authenticity.
