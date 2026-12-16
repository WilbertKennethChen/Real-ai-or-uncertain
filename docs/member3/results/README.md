> **Historical RGB experiment on 116 validation images.** The scores, timings and policy here belong to that experiment. See the [current view pipeline](../README.md) for Screen v2.

# Member 3 validation results

On the same 116 validation images, adding patches caught 13 more edited images and wrongly classified 12 more genuine images as AI at a raw logit cutoff of zero. Balanced accuracy moved from 49.14% to 50.00%, and median CPU latency increased by 58.42 ms.

![Validation detection and CPU latency for whole image only and whole image plus patches](Member3_Validation_Benchmark.png)

## Run and inputs

| Item | Value |
| --- | --- |
| Run ID | `2026-12-10T06:36:17.777917+00:00` |
| Validation split | 116 images from 58 original–edit pairs |
| Checkpoint | [Member 1's `best_model.pth`](../../../models/best_model.pth) |
| Checkpoint SHA-256 | `095f4fdc3e1fc427c2523544dc08c22ebd9d5dd71acb40d397e3ea15f8dc86c6` |
| Manifest SHA-256 | `94692e00120ac24f75bf49c112f36c2f1462662918b01d4514a1acc44c3bd5c3` |
| Per-image predictions and timings | [`scores.jsonl`](scores.jsonl) |

The same checkpoint and images were used in both modes. Whole-image mode uses `global_only_logit`. Patch mode uses the maximum of `global_logit` and `local_logits`, stored in `image_logit`. The validation set contains edited photos and documents and their genuine originals. Fully generated images are outside this comparison. The score file does not record the laptop's power mode.

## Comparison at raw logit ≥ 0

| Metric | Whole image only | Whole image + patches |
| --- | ---: | ---: |
| Edited photos caught | 12/21 (57.1%) | 20/21 (95.2%) |
| Edited documents caught | 31/37 (83.8%) | 36/37 (97.3%) |
| All edits caught | 43/58 (74.1%) | 56/58 (96.6%) |
| Genuine photos flagged as AI | 13/21 (61.9%) | 20/21 (95.2%) |
| Genuine scans flagged as AI | 31/37 (83.8%) | 36/37 (97.3%) |
| All genuine images flagged as AI | 44/58 (75.9%) | 56/58 (96.6%) |
| Balanced accuracy | 49.14% | 50.00% |
| Median CPU latency | 90.98 ms | 149.40 ms |
| p95 CPU latency | 151.02 ms | 218.54 ms |

The table uses a binary diagnostic cutoff. With the historical demo pass/review/flag thresholds of 0.20 and 0.90 applied to sigmoid scores, both modes send all 116 images to review.

## Matched-pair failure

In 12 of the 13 newly caught edits, the matching genuine original also switched to AI. The first patch received exactly the same score for both images in group `coco_263969`.

| Image ID | Ground truth | Whole-image logit | Whole image + patches logit |
| --- | --- | ---: | ---: |
| `tgif2_flux_263969` | Edited | -0.280 | +0.563 |
| `tgif2_flux_263969_original` | Genuine | -0.277 | +0.563 |

## Comparison at a shared false-positive allowance

Each scoring rule was evaluated at its best observed validation cutoff with at most five of the 58 genuine images classified as AI. The cutoff was selected on this same split, so these counts are exploratory.

| Scoring rule | Edited images caught | Genuine images flagged as AI |
| --- | ---: | ---: |
| Whole image only | 4/58 | 5/58 |
| Highest logit | 6/58 | 5/58 |
| Top three logits averaged | 6/58 | 5/58 |
| Average of whole-image and highest patch logits | 6/58 | 5/58 |

Keep whole-image scoring as the faster reference for this checkpoint. Retrain with verified patch labels and repeat the paired comparison at the same genuine false-positive rate to test whether the added crops improve detection.
