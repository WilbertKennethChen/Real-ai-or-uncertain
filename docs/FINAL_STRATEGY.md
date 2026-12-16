# Real, AI, or Uncertain? · Group 9 final strategy

> **Archived proposal.** Use the [current team guidebook](TEAM_GUIDEBOOK.md) for roles, [Screen v2 model card](MODEL_CARD.md) for measured results and [member handoffs](../README.md#source-records) for implementation evidence.

**NTHU CS4602 · Regular Track · Draft for team review · Dec 13, 2026**

[Presentation schedule](https://docs.google.com/spreadsheets/d/16XJVxhyoXnPvOE-XsoJdjgj_na75g3z5jUDP_07JFoA/edit#gid=1118919347) · [Proposal video](https://drive.google.com/file/d/1C_xMGPVVh1ZXv84sjL45NNr2McqC0Eqw/view) · [TA feedback, row 61](https://docs.google.com/spreadsheets/d/1Cyy0mkFDbkZduMpYkNoNh3ww0MydfspG/edit) · [Course requirements](https://nthu-cs-hmilab.github.io/I2ML-2026/project/)

**With a fixed number of human reviews, does confidence catch more detector mistakes than random selection?** Does that advantage persist for unfamiliar generators?

## Decisions for this review

Please comment on the relevant section in the branch review. Include the commit you tested, what you observed and any change you recommend. The assignments below are proposed.

- [ ] M1 and M3 confirm the checkpoint, preprocessing, scoring rule and who can export holdout scores.
- [ ] M2 confirms which external sources are approved, which generators are genuinely unseen, and whether a demonstration pair can be displayed.
- [ ] M4 confirms whether any edit locations can be verified. M5 confirms whether a fitted calibrator and its provenance are ready.
- [ ] M6 and one independent reviewer reproduce the validation table below. Agree on the primary 20% review target and the comparison before opening holdouts.
- [ ] Choose one integration owner to assemble the six branches, resolve overlapping files and verify the final report links to the integrated code.

## What changed after the proposal

At about 1:48 the video promises forced choice, confidence review and repeated random review at matched coverage. The 80/100 example was illustrative. We propose using 20% review as the primary workload scenario. No operational capacity has been established.

| Proposal | Current evidence | Consequence |
| --- | --- | --- |
| 5,000–10,000 DRCT-2M images, initially excluding partial edits | 778 images in 389 paired originals and localized edits across photos and documents. 550 train, 116 validation, 112 locked test | State why the dataset changed. Limit claims to the populations actually evaluated. |
| Frozen MobileNetV3-Small features and logistic head | Head-only and partially fine-tuned checkpoints. M3 scored the latter with whole-image and local views | Identify the exact checkpoint and aggregation on every figure. |
| Clean, JPEG, resize and held-out generator evaluation | Clean validation comparison available here. Other conditions unverified in this review | Publish only measured results and explicitly name missing conditions. |

The TA asked us to quantify unresolved cases and examine reliability on unseen generators. The first question has a validation experiment below. The second stays open until we have approved external scores.

## What we measured on validation

[Reproduce the experiment](member6/README.md) · [Training findings](https://github.com/WilbertKennethChen/Real-ai-or-uncertain/blob/member-1-training/docs/member1/README.md) · [Dataset scope](https://github.com/WilbertKennethChen/Real-ai-or-uncertain/blob/member-2-data/docs/member2/README.md) · [View benchmark](https://github.com/WilbertKennethChen/Real-ai-or-uncertain/blob/member-3-views/docs/member3/results/README.md)

**Exploratory only.** The same 116 validation records were used to select thresholds and describe results. All methods use the same uncalibrated maximum-over-views score and a 0.50 binary cutoff.

| Method | Genuine flagged / 58 | Edits flagged / 58 | Edits passed / 58 | Reviews / 116 | Errors / answers |
| --- | ---: | ---: | ---: | ---: | ---: |
| Always answer | 56 | 56 | 2 | 0 | 58 / 116 |
| Random review, mean of 1,000 draws | 45.002 | 44.805 | 1.583 | 23 | 46.585 / 93 |
| Confidence review | 46 | 47 | 0 | 23 | 46 / 93 |

![Validation comparison of genuine flags, AI recall and selective error at six review budgets](member6/validation.png)

Confidence review prevented 10 false flags relative to always answering, while 9 fewer edits were caught automatically. It flagged **all 93 images it answered**. Its 49.46% selective error lies inside the random-review range of 45.16%–54.84%. This range describes the random draws on these images. We have little evidence of better error selection.

In 36 of 58 pairs the maximum scores were exactly equal. All 58 pairs received the same forced verdict within each pair. No threshold can separate two identical scores. The next useful diagnostic is to compare whole-image and maximum scores on the same pairs. Check whether a high-scoring crop is shared by both versions and, where annotations allow, whether it overlaps the edit.

## How to review and test

From the repository root with Python 3.10 or newer, run the following offline check. It uses a synthetic fixture, requires no model or private data and covers both simulated holdouts.

```bash
python -m unittest discover -s tests -p test_member6_policy.py -v
```

Expect 13 tests and `OK` on this branch. Then follow the [validation commands](member6/README.md#reproduce-on-cpu) from a clean checkout. That separate check uses M3's published scores and needs Matplotlib only for the figure.

- [ ] Confirm 116 unique validation rows in 58 pairs and 36 equal scores.
- [ ] Check 23 reviews for both methods at the primary point, 46 genuine flags, 47 edits flagged, 0 edits passed and 93 automatic answers for confidence.
- [ ] Check the CSV contains one forced row and six matched pairs of confidence and random rows. Confirm the chart uses actual workload. Compare numeric values across environments.
- [ ] Record Python version, commit, command, observed counts and any mismatch in the review. Keep the image-level JSONL and private files out of comments.

## Work in dependency order

| When | Owner | Deliverable and exit check |
| --- | --- | --- |
| Dec 13 | M6 + reviewer | Share the tested branch for review. Reproduce the figure from the pinned validation scores. |
| Dec 13–14 | M1, M3, M4, M5 | Diagnose tied scores using paired inputs. Compare a whole-image reference against max pooling on validation. Check calibration separately if available. Each policy comparison keeps its own scoring pipeline fixed. |
| Dec 14 | M2 + integration owner | Confirm grouped splits, duplicate checks, permission to use each source, unseen generator list and genuine reference pool. Reconcile shared files using the [interface contract](https://github.com/WilbertKennethChen/Real-ai-or-uncertain/blob/member-1-training/SHARED_INTERFACES.md). |
| After freeze | M1/M3 export, M6 evaluates | Score authorized holdouts with the fixed pipeline. Report real counts, rates, observed workload and missing conditions. Keep validation and holdout tables separate. |
| Dec 15 | M6 + demo owner | Build a one-screen offline demonstration from exported decisions. Integrate the code, results and setup instructions. |
| Dec 16 | All six | Independent clean-checkout rerun, slide and report review, offline rehearsal and screenshot fallback. |

### Freeze before holdout evaluation

1. Record the checkpoint checksum, manifest versions, preprocessing, aggregation, calibration parameters/status, dimensions source, score version, review budgets, seed 42 and 1,000 repetitions. Select thresholds on `val` only. Document any change from this exploratory run.
2. Check class labels, original/derivative grouping and source separation. Confirm mandatory review flags and dimensions are supplied consistently. The current validation file lacks dimensions.
3. Apply the frozen thresholds unchanged to each authorized split. Match random review to the realized count, keeping mandatory reviews fixed. Preserve every underlying binary verdict. Evaluate both splits together for the cross-holdout group check when available.
4. Use all genuine images for false flags and all AI images for recall, including reviewed AI images. Report AI passes, reviews, and errors among answers with denominators. Zero answers gives undefined selective error.
5. For unseen sources, join verified generator metadata by image ID. Show AI recall and review counts by generator and identify the genuine pool used for false flags. An AI-only subset cannot estimate false accusations. Clearly identify any source or content differences.
6. If a holdout is unavailable, mark it pending. A validation-only presentation can explain the paired failure and the cost of review. It cannot establish performance on new data.

### What to add if time allows

Prioritize the promised JPEG and resize robustness checks on matched variants with frozen thresholds. A separate optional experiment can rank images by the absolute score change after JPEG recompression and test whether that improves review selection at equal workload. Keep the original binary verdict fixed. Defer live uploads, browser inference and public hosting until the core results reproduce.

## Demo and six-minute talk

Use one cleared original–edit pair. Invite a guess, reveal ground truth, then show the model score, forced verdict, policy decision and reason on each image. Label the screen as a replay of exported decisions. Only reveal an edit location with a verified annotation or a documented team-created example. A highest-scoring patch is a separate model observation.

Bundle all assets locally. Test in a fresh browser with Wi-Fi off, check each displayed value against the export and keep a screenshot slide. GitHub Pages is optional and requires cleared assets. Use a slide if no approved pair is available.

| Time | Content |
| --- | --- |
| 0:00–0:35 | Audience guess and the cost of falsely flagging a genuine image |
| 0:35–1:10 | Proposal changes and the two TA questions |
| 1:10–2:00 | Data, detector, views and decision rule |
| 2:00–2:50 | Paired failure and what the tied scores establish |
| 2:50–4:15 | Matched review chart, holdout evidence and remaining limitations |
| 4:15–5:00 | Offline replay of the pair and policy |
| 5:00–5:45 | Six named contributions and a conclusion supported by results |
| 5:45–6:00 | Timing buffer |

Group 9 is scheduled for Dec 17, 10:45–10:52 Taipei time. Rehearse to the six-minute course limit.

## Submission checklist

The weights below are working notes from our earlier discussion. Verify them against the eeclass handout before treating them as official.

| Area | What a grader should be able to inspect | Owner |
| --- | --- | --- |
| Scope · 17% | Pipeline diagram, split counts and evaluated conditions | M1–M3, M6 |
| Novelty · 15% | Paired failure analysis and controlled comparison at equal review cost | M3–M6 |
| Implementation · 15% | Tested scoring, policy and reproducible exports | M1, M3, M5, M6 |
| Repository · 15% | Integrated branch, setup, data access, checkpoint provenance and reproduction commands | Integration owner |
| Writing · 15% | Figure, denominators, limitations and consistent terminology | Report owner + all |
| Individual contribution · 10% | Named experiment, commit and finding for each member | Each member |
| Proposal · 10% | Explicit changes since the video and answers to both TA questions | Presentation owner + M6 |
| Teamwork · 3% | Shared contract, teammate review and independent rerun | All six |
