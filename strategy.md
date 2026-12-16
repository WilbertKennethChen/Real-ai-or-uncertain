# Real, AI, or Uncertain? · Group 9 action plan

**NTHU CS4602 · Regular Track · Dec 13, 2026 · Proposed plan for team review**

**Presentation** · Thursday, Dec 17, 10:45–10:52 Taipei time. The talk has a strict **six-minute** limit.

[Each member’s tasks](#assignments) · [Measured results](#validation-evidence) · [Freeze checklist](#before-opening-holdouts) · [Demo and talk](#demo-and-talk) · [Reproduction](#reproduce-the-results)

## Decision for today

**Investigate why the detector scores originals and edits almost alike.** Keep the current model and 20% review policy as a reproducible reference. Across five scoring methods, validation AUROC is 0.4994–0.5161. Changing the cutoff alone cannot improve that ranking. Our next experiment should test whether better training evidence helps.

Our main question remains **when human review is limited, does confidence find more mistakes than random selection?** The [TA feedback, Group 9 row 61](https://docs.google.com/spreadsheets/d/1Cyy0mkFDbkZduMpYkNoNh3ww0MydfspG/edit) asks us to measure the cost of unresolved images and check reliability on unfamiliar generators. We have a validation answer to the first question. The second still needs approved external evidence.

### Proposed schedule and handoffs

| Taipei date | Priority | What the team needs by the end of the day |
| --- | --- | --- |
| Dec 13 | Audit in parallel | M1 checks the training loop, M2 verifies pairs, M3 checks preprocessing, M4 checks masks, M5 reproduces the score comparison, M6 shares the policy and demo for review. |
| Dec 14 | Choose one pipeline | Review the audits. Run at most one focused training change if justified. Decide on the checkpoint, scoring rule, calibration and review protocol using development data. Record the freeze before requesting holdout scores. |
| Dec 15 | Evaluate and integrate | M1/M3 export authorized scores, M2 supplies metadata, M5 applies the fixed scorer, M6 evaluates. Integrate code and draft the results slide. If scores are unavailable, prepare the validation-only version. |
| Dec 16 | Verify and rehearse | Another member reproduces the table from a clean checkout. Check each number against its report. Test the offline demo, save screenshots and rehearse to 5:45. |
| Dec 17 | Present | Use the rehearsed version. Keep the backup slides available. |

Choose an integration owner and a report editor today. Each person should leave a review comment with their **commit, input version, command, measured result, limitation and next handoff**. Keep private images, per-image exports and credentials out of comments.

## Assignments

These are proposed work packages. Branch tips below were checked on Dec 13. A starter branch tells us what was published, so please also report any local work. Use the [shared interface](https://github.com/WilbertKennethChen/Real-ai-or-uncertain/blob/bd93eed3d8795cd4e7fb660af8e867f08827dc79/SHARED_INTERFACES.md) and preserve canonical `scores.jsonl` fields.

### Member 1 · Training and export

`member-1-training` · `bd93eed` · [Training findings](https://github.com/WilbertKennethChen/Real-ai-or-uncertain/blob/member-1-training/docs/member1/README.md)

Both head-only and partial fine-tuning reached 50% validation balanced accuracy with maximum aggregation at the default cutoff. Training used global views. Local crops are a possible source of mismatch.

- [ ] **First** verify label direction, loss inputs, trainable parameters, gradient updates, normalization, evaluation mode and checkpoint reload. On a disposable copy, try to overfit a small balanced train-only subset with augmentation off. Log loss and predictions before and after. If this fails, debug before a larger run.
- [ ] **Next** compare both checkpoints on the same validation IDs using global-only and maximum scores. Record AUROC, balanced accuracy, class counts and training time. Check whether training performance also stays near chance.
- [ ] **If M4 has trustworthy labels** run one controlled change, such as adding verified edited crops during training. Keep the split, seed, architecture and inference grid fixed. Without reliable masks, retain the global-only training reference and document that limitation.
- [ ] **Hand off to M3/M5/M6** the chosen weights, SHA-256, training configuration, manifest version, model stage and score-export command. Verify PyTorch/FP32 ONNX agreement on the same inputs. The dummy-calibrated INT8 export is a prototype.

### Member 2 · Data integrity and permissions

`member-2-data` · `08fbd0f` · [Data notes](https://github.com/WilbertKennethChen/Real-ai-or-uncertain/blob/member-2-data/docs/member2/README.md)

- [ ] **First** audit original/edited ordering and `image_id` joins on representative train/validation photos and documents. Check label 0 genuine, label 1 edited, correct paths, distinct files and one shared `group_id` per source family. Investigate near duplicates, source shortcuts and conflicting labels. Use split metadata for leakage checks.
- [ ] **Next** confirm the approved population, counts, licensing, exclusions and actual reason for moving away from DRCT-2M. Provide widths and heights, source, subtype, generator family, mask status and edited area where available.
- [ ] **External evaluation** verify proposed generators against train, calibration and selection data. The 437 candidate external images and five proposed generator IDs remain provisional. Identify a genuine reference pool with comparable content and sources. List missing or unverified families separately.
- [ ] **Hand off to M1/M3/M4/M6** a versioned manifest, audit summary, approved use restrictions and private access instructions. State exactly what can appear in class and what may be redistributed. Keep the private archive out of Git.

### Member 3 · Preprocessing, views and robustness

`member-3-views` · `a7575c2` · [View benchmark](https://github.com/WilbertKennethChen/Real-ai-or-uncertain/blob/member-3-views/docs/member3/results/README.md)

- [ ] **First** compare the same train/validation image through training and scoring transforms. Check EXIF orientation, RGB conversion, padding, ImageNet normalization, 224×224 tensors, crop order and mapping to original coordinates. Verify the model sees the edit after resizing.
- [ ] **Next** inspect the 36 tied pairs with M4. Record whether the winning view was global or local, whether the patch index matched, and whether a verified edit overlaps it. Check for reused inputs or cached predictions before interpreting identical scores.
- [ ] **Prepare an explicit split exporter** with M1. The published benchmark reads validation only. Dry-run on synthetic data, preserve IDs, use one run per condition and retain global and local logits. Score real holdouts only after the freeze.
- [ ] **Hand off to M5/M6** raw scores, view counts, crop boxes, checkpoint and manifest hashes, CPU setup and timing. If time allows, add predeclared JPEG and resize runs on the same image IDs in separate files. Keep the original and derivatives together.

### Member 4 · Mask quality and evidence localization

`member-4-masks` · `c7c598e` · Published tip matches the starter.

- [ ] **First** ask M2 which masks are approved and reliable. Verify alignment on visible edits using M3’s coordinates, nearest-neighbor mask resizing and valid unpadded pixels. Test edge edits, padded crops, small overlaps and missing masks.
- [ ] **If approved** assign a positive crop label at ≥0.5% changed valid pixels. Use zero for verified untouched crops. Omit unreliable masks and nonzero overlaps below 0.5%. Never assign every crop the edited image’s positive label.
- [ ] **Next** measure verified edit overlap for the highest-scoring local crop. Report the numerator, eligible mask count, exclusion count and global winners separately. Compare with a random crop from the same grid if possible. A high crop score alone does not establish localization.
- [ ] **Hand off to M1/M3/M6** tested patch labels, an overlap summary and a cleared example if available. **Without masks**, deliver synthetic alignment tests and a tied-pair inspection with M3. Explicitly mark localization accuracy as unmeasured.

### Member 5 · Aggregation and calibration

`member-5-calibration` · `c7c598e` · Published tip matches the starter.

- [ ] **First** independently reproduce the five rows in [validation evidence](#validation-evidence). Plot score distributions for genuine and edited images by domain. Check whether more views raise genuine scores. The present file has just two images with three local views and 114 with nine, so patch-count comparisons are descriptive.
- [ ] **Next** compare raw and positive-slope Platt-scaled scores. Fit on development groups only. For a fair development estimate use grouped out-of-fold predictions or a separate calibration subset. Report Brier score, reliability bins with counts and any effect on the 0.50 cutoff.
- [ ] **Interpretation** an increasing calibration map preserves score order and exact ties. It may change the decisions and apparent confidence. It cannot repair weak ranking. Keep maximum pooling as the shared baseline. Label experimental alternatives separately and agree on any interface change before switching.
- [ ] **Hand off to M6** canonical scores and explicit model checksum, aggregation rule, calibration status, fitted coefficients when applicable and validation manifest version. If calibration is unstable or unavailable, use the documented uncalibrated baseline. Never fit to holdout outcomes.

### Member 6 · Decision policy, results and demonstration

`member-6-policy` · `30b6016` contains the matched-review evaluator. FrameCheck is present in the local workspace and awaits a separate review and push.

- [ ] **First** have another member reproduce the pinned validation results. Confirm ties stay together and random review matches the realized workload. Check that the model, aggregation and calibration match the intended run. Use `src/evaluate.py` for JSONL. The root `evaluate.py` is the legacy CSV starter.
- [ ] **Next** rerun selection on `val` for each new development candidate in a fresh folder. Do not reuse the raw maximum policy on calibrated or differently aggregated scores. Keep the 20% primary target and report the full sweep. If estimates remain weak, report the failure.
- [ ] **After freeze** evaluate authorized splits with unchanged thresholds. Join M2’s verified generator metadata for per-generator recall and review rates. State the genuine reference population. Produce a table, workload figure, group-overlap report and summary of why cases went to review.
- [x] **FrameCheck V3** replays nine measured crops per photo. The cyan rectangle follows the selected crop. The yellow circle marks the known edit by hand. The full image won in both cases. Four validation methods share the [cost simulator](docs/member6/COSTS.md). Benchmark Lab can open local aggregate reports. The browser does not run the detector.
- [x] **Member 6 experiment** implemented [cost-aware threshold selection](src/policy_optimizer.py), [grouped statistics](src/statistical_analysis.py) and a [reusable benchmark](src/benchmark.py). In five-fold validation with 5× false-flag cost, M3 patches reduced false flags from 45 to 26 but passed 19 edits and recall fell to 50%. [Read the exact protocol and 40-second explanation](docs/member6/BENCHMARK.md).
- [ ] **Hand off to the team** the frozen policy version, reproduction commands, aggregate report, figure, limitations, offline bundle and backup slides. Keep per-image data local. The current demo exporter is pinned to the baseline and must be reviewed before changing the displayed run.

## Validation evidence

The [submitted proposal](https://drive.google.com/file/d/1C_xMGPVVh1ZXv84sjL45NNr2McqC0Eqw/view) planned frozen MobileNetV3-Small features, a logistic head and 5,000–10,000 DRCT-2M images. Partial edits were initially excluded. Around 1:48 the video presents forced choice, confidence abstention and repeated random abstention at matched coverage. The 80/100 example was illustrative.

The actual baseline contains **778 images in 389 matched original–edit pairs** across photos and documents. The splits contain 550 training, 116 validation and 112 locked internal test images. The following diagnostics use only M3’s 58 validation pairs (21 photos and 37 documents), scored with the partially fine-tuned checkpoint. Fully generated subtypes are absent. These are exploratory results.

### Why both images can be flagged

A sigmoid score ≥0.50 means a forced flag. A max over views can push both images above that cutoff even if just one shared region scores highly. At 0.50, max pooling flags both images in 56 pairs and passes both in two pairs. The 96.6% edit recall comes with 96.6% false flags and 50% balanced accuracy.

| Scoring method | AUROC | Genuine flagged / 58 | Edits flagged / 58 | Edit higher | Equal | Original higher |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Whole image only | 0.4994 | 44 | 43 | 28 | 0 | 30 |
| Maximum, shared baseline | 0.5152 | 56 | 56 | 12 | 36 | 10 |
| Mean | 0.5056 | 39 | 40 | 33 | 0 | 25 |
| Median | 0.5161 | 36 | 38 | 24 | 18 | 16 |
| Mean of top three | 0.5068 | 54 | 55 | 27 | 10 | 21 |

Whole image uses `global_only_logit`. The other rows pool the global and all local **logits** before applying sigmoid. A zero logit is the 0.50 cutoff. AUROC compares each edit with every genuine image (3,364 comparisons with half credit for ties). The final three columns compare only matched pairs. Small differences here give no convincing winner. The same validation data has already informed development.

### Does review help at the same workload?

| Method | Genuine flagged / 58 | Edits flagged / 58 | Edits passed / 58 | Reviewed / 116 | Errors / answered |
| --- | ---: | ---: | ---: | ---: | ---: |
| Forced choice | 56 | 56 | 2 | 0 | 58 / 116 |
| Random review, 1,000 draws | 45.002 | 44.805 | 1.583 | 23 | 46.585 / 93 |
| Confidence review | 46 | 47 | 0 | 23 | 46 / 93 |

At the 20% target, pass at or below **0.4684**, flag at or above **0.5316** and review the middle (rounded for display). Versus forced choice, 23 reviews avoided 10 false flags and cost 9 detections. **Every automatic answer was a flag.** The 49.46% error among answers falls inside the random draws’ 45.16%–54.84% range. This describes variation in random selection on these records. It gives little evidence of improved error targeting. The original conservative selector reviewed all 116 and left selective error undefined.

![Validation workload, false flags, AI recall and error among automatic answers](docs/member6/validation.png)

## Before opening holdouts

- [ ] M2 verifies accepted records, disjoint source groups, near duplicates, access rights and unseen generator definitions. Confirm which genuine images provide each false-flag denominator.
- [ ] M1–M5 record the model SHA-256, manifest and view versions, preprocessing, pooling, calibration status and parameters, dimension source and any mandatory overrides. The current validation export lacks dimensions. If adding them, repeat selection with the same input rules used for evaluation.
- [ ] M6 records the policy version, exact thresholds, selection command and seed. Keep the primary 20% workload and secondary 0%, 5%, 10%, 30% and 50% targets. Keep tied margins together. Use 1,000 random samples without replacement per operating point with seed 42.
- [ ] Agree on one primary pipeline and document why. Keep the original baseline available. For each comparison use the same images, checkpoint, scoring method and binary verdicts across methods. Only the set of withheld answers changes.
- [ ] Apply frozen cutoffs unchanged. Match random review to the **observed** review count on each split. Hold mandatory reviews fixed across review methods. Evaluate both splits together for the cross-holdout group check when available. Never tune on `test` or `external`.

Report false flags / all genuine, edits flagged / all edits, edits passed / all edits, reviews / all images, and (false flags + edits passed) / automatic answers. Reviewed edits count against recall. With zero answers, selective error is undefined. Use counts beside rates. A generator-only AI subset has no genuine false-flag denominator.

If only internal scores arrive, report internal results and mark unfamiliar-generator reliability open. If neither arrives, present the validation diagnosis with its limitations. Keep synthetic runs separate. Prioritize the promised clean, JPEG and resize comparisons before trying JPEG score change as an extra uncertainty signal. That extension needs scores on the same images before and after recompression and its own matched-workload control.

## Demo and talk

[FrameCheck](demo/index.html) · [Offline rehearsal guide](docs/member6/DEMO.md) · [Schedule](https://docs.google.com/spreadsheets/d/16XJVxhyoXnPvOE-XsoJdjgj_na75g3z5jUDP_07JFoA/edit#gid=1118919347) · [Course requirements](https://nthu-cs-hmilab.github.io/I2ML-2026/project/)

Use the [public-domain Moraine Lake photograph](https://commons.wikimedia.org/wiki/File:Moraine_Lake_17092005.jpg) and the AI edit made for the demo. Neither is in the validation table. The site replays measured CPU predictions. The original scored **0.5344** and the edit **0.5123**. Forced choice flagged both. The primary policy flagged the original and reviewed the edit. At the 30% target both go to review.

**The yellow circle was placed by hand to identify the added canoe.** The full image beat all nine crops for both files. The model did not locate the canoe. File format, resolution and other details also differ. We cannot attribute the score change to the canoe alone. Use a verified mask and a separate label for any future localization comparison.

| Time | What to show |
| --- | --- |
| 0:00–0:35 | Ask the audience which photo was edited and why false accusations matter. |
| 0:35–1:10 | Explain the change since the proposal and both TA questions. |
| 1:10–2:00 | Show the paired data, model, scoring rule and decision thresholds. |
| 2:00–2:50 | Explain the 36 equal scores and why changing a threshold has limits. |
| 2:50–4:15 | Compare review policies fairly. Present holdout results only where available. |
| 4:15–5:00 | Reveal the canoe, compare crop 3 with the full image, then show Benchmark → Policy optimizer. Explain the 19 fewer false flags and 19 additional missed edits. |
| 5:00–5:45 | Name each contribution and conclude with one supported finding and one limitation. |
| 5:45–6:00 | Buffer. |

### Integration and grading evidence

The inspected `main` tip is still the starter `c7c598e`. Reconcile overlapping M1/M2/M3 code before integrating M4/M5/M6. Run tests on the integrated branch and verify access from a teammate’s account. Keep private data and large checkpoints outside the demo. Link the final repository and reproducible revision from the report.

The following weights come from earlier team notes. Verify them against the eeclass handout before treating them as official.

| Area | Evidence for the grader | Owner |
| --- | --- | --- |
| Scope · 17% | Pipeline diagram, real split counts and completed evaluation conditions | M1–M3, M6 |
| Novelty · 15% | Team integration of multi-view scoring, constrained cutoffs and a shuffled-decision control. Avoid claiming a new ML architecture. | M3–M6 |
| Implementation · 15% | Show [threshold search](src/policy_optimizer.py), [tests](tests/test_benchmark.py), scoring and replay | M1, M3–M6 |
| Repository · 15% | Clean rerun from README, versions, data access and checksums | Integration owner |
| Writing · 15% | Legible chart, denominators, limitations and sources | Report editor + all |
| Individual contribution · 10% | One named deliverable, commit and finding per member | Each member |
| Proposal · 10% | Changes since the video and both TA responses | Presenter + M6 |
| Teamwork · 3% | Shared contract, handoff records and independent rerun | All six |

## Reproduce the results

From the repository root, use Python 3.10+ and the [Member 6 instructions](docs/member6/README.md#reproduce-on-cpu) to obtain the pinned validation file and reproduce the table and figure. Start with the offline synthetic checks.

```bash
python -m unittest discover -s tests -p test_member6_policy.py -v
```

Run `python -m unittest discover -s tests -v` to check 29 tests, including the static bundle and optimizer. Verify 23 reviews, 46 genuine flags, 47 edits flagged and 93 automatic decisions at the original primary point. Use the [V3 rebuild commands](docs/member6/BENCHMARK.md#rebuild-from-powershell) for the separate grouped experiment. Rehearse in a fresh browser with Wi-Fi off. Keep screenshots as a backup.

<details>
<summary>Reproduce the five scoring rows with standard-library Python</summary>

Run this Python snippet from the repository root after obtaining M3’s [pinned validation scores](https://github.com/WilbertKennethChen/Real-ai-or-uncertain/blob/a7575c2b7ca126854b80087f06142dd6338e8ecc/docs/member3/results/scores.jsonl). Each printed row follows the column order in the scoring table.

```python
import json
from pathlib import Path
from statistics import mean, median

rows = [json.loads(line) for line in Path("outputs/member3_val_scores.jsonl").read_text().splitlines()]
assert len(rows) == 116 and all(r["split"] == "val" for r in rows)
for name, pool in [("whole", None), ("max", max), ("mean", mean),
                   ("median", median), ("top3", lambda v: mean(sorted(v)[-3:]))]:
    scores = [{}, {}]
    for r in rows:
        views = [r["global_logit"], *r["local_logits"]]
        scores[r["label"]][r["group_id"]] = pool(views) if pool else r["global_only_logit"]
    g, e = scores
    assert g.keys() == e.keys() and len(g) == 58
    auc = mean((x > y) + 0.5 * (x == y) for x in e.values() for y in g.values())
    print(name, round(auc, 4), sum(v >= 0 for v in g.values()), sum(v >= 0 for v in e.values()),
          sum(e[k] > g[k] for k in g), sum(e[k] == g[k] for k in g), sum(e[k] < g[k] for k in g))
```

</details>
