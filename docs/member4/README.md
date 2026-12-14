# Member 4 | Can native crops expose small edits?

Native crops recovered an eligible training region for 119 document pairs where every resized grid view fell below the 0.5% threshold. The controlled experiment below measures whether that extra coverage improved image-level decisions.

## Finding from the controlled run

**Native crops exposed more small edits during training, but the detector did not distinguish small edits from originals more accurately.** At the fixed zero-logit cutoff, both models had 50% balanced accuracy on the 38 pairs with less than 1% region coverage. In that group neither model correctly classified both members of even one pair. The mixture changed how often the detector said AI.

| Five-epoch result | Grid | Grid and native |
|---|---:|---:|
| Total training views | 5,500 | 5,500 |
| Eligible positive local views presented | 565 | 922 |
| Edited images flagged | 55/58 | 43/58 |
| Genuine images falsely flagged | 55/58 | 42/58 |
| Balanced accuracy | 50.00% | 50.86% |
| ROC AUC | 0.501 | 0.509 |
| Pairs with identical maximum scores | 35/58 | 29/58 |
| Pairs with both decisions correct | 0/58 | 1/58 |

The grid detected 34 of 37 document edits and flagged 34 corresponding originals. The mixture detected 22 and flagged 22. All 21 photo edits were detected by both arms, with 21 versus 20 false flags. That single photo accounts for the net gain. The checkpoints differ by only one correct decision, and both AUCs are near 0.5 across thresholds. This single seed and 58 validation pairs give little evidence for switching models. No locked test images were used.

### Recall by original-image area

The table includes document field area as a proxy. All 37 validation documents fall in the first row. Using segmentation alone leaves only one case under 1%, so these data cannot establish a general effect for tiny photo edits. Box areas remain unknown.

| Band | Grid hits | Mixture hits | Grid / mixture false flags on paired originals |
|---|---:|---:|---:|
| Under 1% | 35/38 | 23/38 | 35 / 23 |
| 1 to under 5% | 7/7 | 7/7 | 7 / 7 |
| 5 to under 20% | 2/2 | 2/2 | 2 / 2 |
| 20 to under 50% | No cases | No cases | — |
| At least 50% | No cases | No cases | — |
| Unknown | 11/11 | 11/11 | 11 / 10 |

A native crop can preserve an edited digit during training while the fixed inference grid still reduces the document to a 560-pixel longest side. The maximum may also come from an unchanged patch. The many exact ties are consistent with this explanation. They do not identify the cause. A useful follow-up would compare an image-only higher-resolution grid at a fixed view budget before changing the classifier. Keep the present run as a negative result and avoid selecting a new threshold on the same validation set.

[Epoch logs](results/fit_epochs.csv) contain observed counts and loss. [Metrics](results/fit_metrics.csv) separate the primary maximum score from the whole-image diagnostic and include both area definitions. [Pair scores](results/fit_pairs.csv) link each decision to its original and edit. Member 6 can load [grid predictions](results/grid.jsonl) or [mixture predictions](results/mixture.jsonl) directly. Join each file to [validation areas](results/validation_areas.csv) by image_id. Both files passed the policy loader with 116 records each. Keep their run IDs separate from the earlier M3 reference.

## Technical decision

The private handoff contains 333 paired originals and edits. The audit verified file hashes, group and split membership within pairs, EXIF-oriented dimensions and mask polarity. All 333 pairs had RGB changes inside nonzero mask support and zero changed pixels outside it. This is a containment check. A large rectangle can pass even when it covers untouched content.

| Source and mask | Train | Validation | Permitted interpretation in this analysis |
|---|---:|---:|---|
| AIForge CORD and XFUND | 183 | 37 | Edited document field. Region area is a proxy for the size of a change. |
| TGIF2 segmentation | 49 | 10 | Object-shaped edit support for photo area grouping. |
| TGIF2 box | 43 | 11 | Coarse location only. Exclude from pixel labels and area bands. |

[Decision ledger](results/mask_decisions.csv) records each ID and its source flag. The original mask release flags remain false. The local coursework run used a separate explicit authorization after technical review. Only 183 document regions and 49 segmentation masks contributed to training crop selection. All 43 training boxes used the global fallback. Validation masks were used solely for post-score grouping. This run establishes no permission to redistribute the source data or deploy a model. The [technical audit](results/mask_checks.csv) reports original-resolution mask support, including boxes for geometry checks only.

### Visual review

Within each split and each of CORD, XFUND, TGIF2 segmentation and TGIF2 boxes, sort edited IDs by SHA-256 of the UTF-8 string m4-v1/ followed by the ID. Review the first three pairs per stratum. The [48-image sample](results/audit_sample.csv) contains 12 examples each of genuine scans, edited documents, genuine photos and edited photos. Both generated subtypes are absent. The review compared original, edit, overlay and absolute difference on the same crop. It is AI-assisted visual screening. Human review and individual rights remain outstanding.

- In aiforge_v2_train_000000247, a receipt amount changes from 17,000 to 24,803. The field covers 0.291% of the image. It matters even below 0.5% because the threshold governs a training crop, not the materiality of an entire document.
- In tgif2_flux_562243, the tie changes from red to gray. The segmentation covers 4.34%. The maximum logit increases from 0.125 to 0.276. Both exceed zero, so the original also triggers a false flag.
- In tgif2_flux_463618, the box around the changed cushion includes the couch. It cannot supply a precise pixel label.

## Implementation and experiment

Member 3 resizes the working image to at most 560 pixels on its longest side. The grid covers that image but resizing can shrink a small field. Member 4 maps masks with nearest-neighbor interpolation to the same view and counts only valid unpadded pixels. A 224-square crop needs at least 251 marked pixels. An untouched edited-image crop requires verified preservation for a negative label. Smaller nonzero edits are skipped. Missing or unreliable masks fall back to whole-image supervision. Genuine and generated valid patches receive 0 and 1 respectively.

The paired experiment keeps original and edited coordinates identical, reducing the opportunity to learn crop position as a class cue. It chooses a marked pixel on the median occupied scanline and shifts the native window inward at edges. Both arms use every training pair once per epoch with two global views and two matched extra views. When a pair lacks an eligible crop both extra views repeat the globals. The mixture tries native views in epochs 1, 3 and 5 and otherwise uses the grid. This is a five-epoch head-only comparison with seed 42, batch 32, AdamW learning rate 0.001 and weight decay 0.0001. Both arms use the same image-only validation grid.

[Projected counts](results/projected_views.csv) were computed before fitting from all non-box candidates, including document regions. Of 183 document edits, 64 have an eligible grid patch and 183 have an eligible native crop. All 49 training segmentations qualify both ways. Across 5,500 views per arm this yields 565 versus 922 eligible local positive presentations. The difference comes entirely from document regions. With segmentation alone this coverage advantage disappears. These projections do not measure recall or training gains.

## Earlier Member 3 baseline for context

Member 3's 116 published scores were grouped after prediction. At logit zero, whole-image scoring identified 43/58 edits and falsely flagged 44/58 originals. Maximum scoring identified 56/58 and falsely flagged 56/58. In 36/58 pairs the maximum logits were exactly equal. High recall here gives little evidence of edit discrimination.

| Original image area | Segmentation only, whole | Segmentation only, maximum | Including document regions, maximum |
|---|---:|---:|---:|
| Under 1% | 1/1 | 1/1 | 37/38 |
| 1 to under 5% | 2/7 | 6/7 | 6/7 |
| 5 to under 20% | 1/2 | 2/2 | 2/2 |
| 20 to under 50% | No cases | No cases | No cases |
| At least 50% | No cases | No cases | No cases |
| Unknown | 39/48 | 47/48 | 11/11 |

Member 6 should join [validation_areas.csv](results/validation_areas.csv) by image_id after scoring. It supersedes the preliminary all-unknown areas.csv. Use area_bucket for the primary analysis and region_inclusive_bucket for sensitivity. [Recall and paired false flags](results/recall.csv) show that the maximum rule also flags 37/38 corresponding originals in the region-inclusive smallest band. Keep test and external images out of these development results.

## Branch integration

| Branch tip | Finding and next dependency |
|---|---|
| M1 bd93eed | Global-only baseline. ViewDataset accepts a local label callback, but the training CLI does not pass one. Use the paired adapter in member4/crops.py for the native arm. |
| M2 bc173a4 | The final report and handoff agree on 275 training pairs and 58 validation pairs. Source review remains open. Keep the private ZIP and overlays local. |
| M3 a7575c2 | Checkpoint and geometry match M1. Keep view selection mask-free. Use the pinned score file for both grouping analyses. |
| M4 c7c598e | Remote still at starter. Local audit and experiment code depend on M1 and M3 modules. |
| M5 c7c598e | No fitted calibrator visible on this branch. Report raw logits separately from probabilities. |
| M6 30b6016 | At 23 reviews, confidence left 46 errors among 93 decisions versus 46.585 on average for random review. This is exploratory validation evidence. Freeze the policy before any holdout evaluation. |

## Reproduction from repository root in PowerShell

Use Python with Pillow, NumPy and compatible CPU torch and torchvision packages. Use ordinary Python execution with assertions enabled. Keep outputs/m4 private. The commands read the pinned Git objects without switching branches.

~~~powershell
New-Item -ItemType Directory -Force outputs/m4 | Out-Null
git archive --format=zip -o outputs/m4/views.zip a7575c2 src models
Expand-Archive outputs/m4/views.zip outputs/m4 -Force
git archive --format=zip -o outputs/m4/training.zip bd93eed src
Expand-Archive outputs/m4/training.zip outputs/m4/training -Force
$env:PYTHONPATH="outputs/m4"
$zip="Member2_M4_Development_Masks_PRIVATE.zip"
python member4/test_crops.py
python member4/diagnose.py docs/member4/results
python member4/audit.py $zip
python member4/decisions.py $zip
python member4/report.py
python member4/experiment.py
python member4/replay.py $zip
$env:PYTHONPATH="outputs/m4/training"
python member4/smoke.py
~~~

The smoke test uses a synthetic pair and random initialization to check integration. The training command below reproduces the local study on the same verified archive. Run in a fresh output directory. The script refuses to overwrite outputs/m4/fit. Keep the fitted weights private. The flag selects the local study scope without editing the handoff. It does not authorize use of new source material.

~~~powershell
python member4/experiment.py --fit $zip --local-coursework
python member4/compare.py
$env:PYTHONPATH="outputs/m4"
python member4/verify_fit.py $zip
~~~

## Verification record

The [CPU replay](results/replay.json) used the pinned checkpoint with only image bytes as predictor inputs. All 116 maximum-logit decisions matched. Maximum absolute logit drift was 6.86e-7 or less. Both synthetic arms completed one optimization step and scored ten views per fixture. The local run passed 4 crop tests, 13 dataset and sampler tests, 9 geometry and benchmark tests, and 13 policy tests. These tests cover the interfaces and reference predictor. The independent fitted-model replay is recorded separately.
The [independent replay](results/fit_replay.json) reloaded both saved models with Member 3 scoring code and matched all 232 decisions over 1,148 views per arm. The largest absolute view-logit difference was below 0.000001. The local manifest digest covers the 666-image subset, whereas the earlier M3 metadata identifies the parent manifest. Validation IDs and groups were checked directly.
