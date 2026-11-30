# Human depiction baseline evaluation

## Status

The project can run the official Wake Vision model offline, evaluate subject crops, and report abstention and errors. This report contains **exploratory development measurements** on public Open Images data. The independent capture pilot and locked external acceptance set still need to be collected.

## Model provenance and compute

The pinned Wake Vision MobileNetV2 0.25 model uses INT8 operations with UINT8 input and output tensors. LiteRT confirmed input shape `[1, 224, 224, 3]` with scale 1 and zero point 0, and softmax output shape `[1, 2]` with scale 1/256 and zero point 0. Wake Vision's published reference is 36.45 million MACs per crop and 84.7% accuracy on its original image-level task. [Wake Vision model zoo](https://wakevision.ai/) · [Model and upstream license](https://github.com/harvard-edge/Wake_Vision)

The Quickstart's `example_wake_vision_mobilenetv2.keras` loaded with TensorFlow 2.20.0 and Keras 3.15.1. A forward pass confirmed its 224 × 224 × 3 RGB input, 2-way output, and 251,330 parameters. This checkpoint supplies pretrained features for optional adaptation. Its equivalence to the exact model-zoo weights was unverified. [Wake Vision Quickstart](https://github.com/harvard-edge/Wake_Vision_Quickstart)

## Open Images candidate audit

The official V7 download page links to the original validation bounding-box CSV and V7 boxable class descriptions. The audit resolved Person, Man, Woman, Boy and Girl and filtered out group rows and near-duplicate or conflicting annotations. Candidate counts represent annotation flags and require image review. [Open Images V7 downloads](https://storage.googleapis.com/openimages/web/download_v7.html)

| Audit item | Count |
| --- | ---: |
| Human-class rows | 34,730 |
| Group or unknown group rows removed | 3,106 |
| Near-overlap label conflict rows removed | 215 |
| Near-duplicate rows removed | 1,902 |
| Candidate physical boxes | 27,129 |
| Candidate depiction boxes | 2,378 |
| Images with retained candidates | 10,405 |

The audit drew a seeded sample of 100 candidates per flag and inspected 100 depiction candidates and 98 physical candidates. The sample contained several dolls, statues, artwork with ambiguous media, and some physical flags on depicted targets or unrelated objects. The review retained 116 in-scope targets and added one verified physical box for each of seven paired mixed scenes. The resulting [public review manifest](../data/open_images_review.csv) contains 73 physical and 50 depicted subjects across 108 images. Depiction subtypes are 17 prints, 5 screens, 25 artworks and 3 other two-dimensional depictions. No clear flat cutout was confirmed in this sample.

Open Images contributes to Wake Vision's source data. The small number of screen examples and the review filtering also limit what can be inferred from these results. Keep the public review for development and measure each important subtype in the new capture pilot.

## Crop-level results

Both runs used 1.5× expansion and default thresholds of 0.30 for physical and 0.90 for depicted. All 123 subjects produced scores.

| Metric | Context-preserving letterbox | Quickstart-style center crop | Provisional target |
| --- | ---: | ---: | ---: |
| Forced-binary balanced accuracy | 67.8% | 62.9% | ≥90% |
| Forced-binary macro F1 | 68.2% | 62.9% | ≥90% |
| Definitive physical recall | 56/73 (76.7%) | 48/73 (65.8%) | ≥95% |
| Definitive realistic depiction recall | 1/22 (4.5%) | 7/22 (31.8%) | ≥80% |
| Physical subjects labeled depicted | 2/73 (2.7%) | 9/73 (12.3%) | ≤5% |
| Coverage | 78/123 (63.4%) | 86/123 (69.9%) | Report |
| Uncertain | 45/123 (36.6%) | 37/123 (30.1%) | Report |

Letterbox three-way counts:

| Actual class | Predicted physical | Predicted depicted | Uncertain |
| --- | ---: | ---: | ---: |
| Physical | 56 | 2 | 15 |
| Depicted | 15 | 5 | 30 |

Both crop policies returned zero definitive depiction predictions across the five screen examples. Neither crop policy classified both targets correctly in any of the seven mixed scenes. The center crop gave one physical target in those scenes a definitive depicted verdict. The letterbox unsafe-exemption estimate had a subject-level 95% Wilson interval of approximately 0.8%–9.5%. Subjects within one scene can be correlated.

Lowering the depiction threshold from 0.90 to 0.70 at the same physical threshold increased letterbox coverage from 63.4% to 70.7%, depiction recall from 10.0% to 26.0%, and unsafe exemptions from 2/73 to 3/73. These development results support testing subject-crop adaptation and collecting more screen examples before selecting operational thresholds.

## CPU benchmark

Model size was **420,400 bytes (410.55 KiB)**. The benchmark used Linux, an AMD EPYC 9V45 CPU, Python 3.12.14, LiteRT 2.4.1, one CPU thread, batch size 1, 200 warm iterations and a 640 × 480 RGB input. Timings include crop and preprocessing. The image was already loaded. Detector and mobile latency remain unmeasured.

| Measurement | Latency |
| --- | ---: |
| Interpreter setup | 9.18 ms |
| First crop | 10.87 ms |
| Warm median | 3.12 ms |
| Warm p95 | 5.01 ms |

A synthetic smoke run exercised frozen-head training, partial fine-tuning, INT8 export, reloading and evaluation. Real-data training and quantization quality are open milestones.

## Acceptance still pending

- Measure the baseline on a newly captured, permissioned diagnostic pilot and expand realistic print, screen and mixed-scene coverage.
- Use verified training and validation groups to evaluate subject-crop fine-tuning and quantization. The included training/export commands are ready for that experiment.
- Freeze the model, crop policy and thresholds before evaluating a separate, locked newly captured set. Record target-device CPU latency and memory.
- Validate a detector and application workflow when the project chooses an integration. The results above are for supplied bounding boxes.
