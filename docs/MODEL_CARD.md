# Screen v2 model card

**Intended use.** Private academic screening of photos and physical document scans for possible AI generation or material AI editing. A flag requests independent human verification. A pass cannot establish authenticity. The high false flag rate on unfamiliar genuine photos rules out using this system to accuse people or automatically reject submissions.

## Artifact and inference

The default [CPU predictor](../src/inference.py) loads [screen.onnx](../models/screen/screen.onnx) and [policy.json](../models/screen/policy.json) together. Policy `screen-v2-a272124c3f40aa1d` identifies the FP32 artifact, development hashes, preprocessing and calibration. Model SHA-256 is `64f1f81fc29d10142b41e85a3cd5bb22493e0b2524245cdbc70ae7e55f4bf602`.

1. Decode one JPEG, PNG or WebP up to 20,000,000 bytes and 25 million pixels. Apply EXIF orientation and neutral alpha compositing.
2. Build a normalized 224 × 224 global RGB view and up to nine local crops. Compute 147 native color, texture and edge features from the oriented image.
3. Combine each MobileNetV3-Small embedding with shared image context, take the highest logit and apply [Platt calibration](member5/README.md). A crop can score highly because of image-wide processing. The overlay cannot identify edited pixels.
4. Apply the selected [decision policy](member6/README.md). Known exclusions and uniform images go to review without a score. Low resolution also requires review. Invalid inputs and inference failures return errors.

[Data report](member2/FINAL_DATA_REPORT.md) · [Training and validation](member1/README.md) · [Run instructions](../models/screen/USAGE.md)

## Original-file holdouts

The binary classifier calls a score ≥50% AI. The separate research policy passes scores ≤7%, flags scores ≥96% and refers the middle to review. Reviews are counted as workload and never credited as correct predictions.

| Binary metric | Internal test | Fresh external |
| --- | ---: | ---: |
| Images | 1,041 | 400 |
| Accuracy | 98.46% | 45.75% |
| Balanced accuracy | 98.54% | 45.75% |
| Macro F1 | 98.45% | 40.29% |
| AUROC | 0.9995 | 0.5911 |
| Brier score | 0.0150 | 0.4508 |
| TN / FP / FN / TP | 558 / 13 / 3 / 467 | 31 / 169 / 48 / 152 |

| Frozen screening | Pass | Review | Flag | Input errors |
| --- | ---: | ---: | ---: | ---: |
| Internal genuine | 377 | 193 | 1 | 0 |
| Internal AI | 0 | 18 | 452 | 0 |
| Fresh genuine | 11 | 70 | 119 | 0 |
| Fresh AI | 0 | 85 | 115 | 0 |

Internal workload was 20.27%. Only 377/571 genuine images passed automatically (66.02%), below the 70% goal. The genuine photo false flag rate was 1/438 (95% Wilson interval 0.04–1.28%). Genuine scans had 0/133 (0–2.81%). Both upper bounds exceed 1%.

Fresh external workload was 38.75%. The classifier missed the 80% external balanced accuracy goal. Under the frozen policy 119/200 genuine photos were flagged and only 115/200 generated photos were flagged. The external set has no scans or local edits. The collapse is consistent with sensitivity to source and processing differences. These comparisons cannot isolate the cause.

[Aggregate results and subtype intervals](../reports/evaluation.json) include a separate replay of the demo thresholds (≤15% pass, ≥80% flag). Those thresholds were chosen for presentation. Keep the two policies separate in claims and figures. Both holdouts have been examined. Future changes need fresh evaluation.

## Runtime and limits

The packaged FP32 model occupies 6,205,342 bytes, above the 3 MB compact-model target. [CPU benchmark](../reports/benchmark.json), entry `screen_v2_fp32`, used an Intel Core Ultra 7 155H on Windows 11 with ONNX Runtime 1.32.0 and four threads. After 20 warmups, 120 individual validation predictions measured 52.37 ms median, 206.03 ms p95 and 313,393,152 bytes peak process working set. Timing includes decode through decision and excludes browser transport. It meets the 500 ms latency target on this machine.

Validation balanced accuracy fell from 98.94% on originals to 71.49% after JPEG quality 75. Small edits, resampling and unfamiliar sources remain risks. Screenshots, artwork and recaptures should be marked out of scope by the user. AI-assisted curation leaves rights and human review outstanding.

[Archived detail model card](DETAIL_MODEL_CARD.md) · [Team guidebook](TEAM_GUIDEBOOK.md)
