# FrameCheck V3 · Member 6 benchmark and policy selection

**Question.** When reviews are limited, how much can choosing two different decision thresholds reduce false accusations, and what do we give up?

**Finding.** Changing the policy changed the mix of mistakes. It did little for equal-cost errors. Across all four methods the grouped AUROC intervals include 0.50. No result here establishes reliable detection on new data.

## What to show in 40 seconds

Open **Benchmark → Detection** and select **M3 patches**. Point to the ROC curve. Its AUROC is 0.515, with an interval of 0.494–0.542. Switch to **Policy optimizer → 5× false flag**.

> We kept originals and edits together and chose thresholds on other pairs. When a false accusation cost five times a missed edit, our patch policy cut false flags from 45 to 26. It also passed 19 edits it previously caught or deferred. The total cost fell from 231 to 154.25. Shuffling the same decisions costs 162.75 on average. Most of the savings came from changing how often we flagged images. We still need a detector that separates the two classes better.

Switch to **Equal errors** to show the smaller 51 to 50 change. The contrast explains why the weights should come from the application. These hypothetical prices are not evidence of actual social costs.

## Validation evidence

The four runs share 116 images, 58 original–edit pairs, 21 photo pairs and 37 document pairs. M3 whole and M3 patches use one checkpoint. M4 grid and grid + native vary training crop selection. See [source revisions](DEMO.md#rebuild-and-verify). Different training and scoring choices prevent causal attribution across members.

| Method | AUROC | 95% grouped interval | Confidence cost | Optimized cost | Shuffled cost |
|---|---:|---:|---:|---:|---:|
| M3 whole | .499 | .474–.529 | 201.75 | 165.25 | 167.75 |
| M3 patches | .515 | .494–.542 | 231.00 | 154.25 | 162.75 |
| M4 grid | .501 | .485–.518 | 231.75 | 168.25 | 168.75 |
| M4 grid + native | .509 | .488–.537 | 203.75 | 163.00 | 166.00 |

Cost here is 5 × genuine flags + 1 × edits passed + 0.25 × reviews. Human outcomes are unknown. The optimizer uses a 20% review cap, 50% minimum automatic AI recall and no additional false-positive-rate constraint by default. These are illustrative design choices. Constraints apply while fitting. Realized rates can differ on other groups.

**Different questions produce different counts.** Policy Lab reproduces the original thresholds fitted and displayed on all validation images. M3 patches reviews 23, flags 46 genuine images and passes zero edits there. Benchmark Lab instead fits thresholds in five training folds and pools decisions on excluded groups. The symmetric confidence baseline then reviews 24, flags 45 genuine images and passes zero edits. The optimized rule reviews 21, flags 26 genuine images and passes 19 edits. Recall falls from 47/58 to 29/58. These workloads are priced separately. For a workload-matched random review comparison use Policy Lab.

**Controls.** Always passing costs just 58 units in this example but detects no edits, violating the recall constraint. Always flagging costs 290. Shuffled cost is the expected loss under random reassignment of the optimized pass, review and flag counts among eligible images. Mandatory reviews stay fixed. The 8.5 unit difference from shuffling on M3 patches is descriptive. The displayed cost interval compares optimized with confidence, not with shuffling.

## Method and limitations

- Use an inclusive pass cutoff and an inclusive flag cutoff with review between them. Mandatory review overrides remain in force. The reference band uses the nearest achievable workload around 0.50.
- Sort distinct eligible scores. Prefix counts permit exact evaluation of every contiguous pass/review/flag partition under the shared decision rule in quadratic worst-case time. Keep tied scores together. Minimize weighted cost, breaking ties by fewer reviews, fewer false flags, fewer missed edits, then lower cutoffs. Infeasible settings are reported. No constraints are silently relaxed.
- Group folds by source ID, using the same assignments for all methods. The cross-validation step fits thresholds only. Upstream models and any calibration are fixed inputs. For Member 5, use independent or group-excluded calibration predictions and disclose how they were obtained. A calibrator fitted on the same rows could bias these numbers.
- Bootstrap complete groups 1,000 times with seed 42. Compute percentile intervals for AUROC and the paired cost difference per image, with predictions fixed. These exploratory intervals exclude model and policy refitting variability and multiple-comparison adjustments. The four runs are not independent replications.
- AUROC counts tied scores as half. AP is stepwise average precision. Calibration uses the Brier score and ten equal-width ECE bins. Risk is the error fraction among answers, ordered by distance from 0.50. Display undefined values as a dash. Domain filters describe the binary detector. Threshold selection uses the full fitting cohort.
- The validation cutoff slider changes binary predictions only. All cost and policy comparisons use their own fitted rules. The [original cost simulator](COSTS.md) prices fixed decisions, while the optimizer learns thresholds under each scenario.

## Rebuild from PowerShell

Run in the repo root with Python 3.10+ and Git. The Python benchmark uses only the standard library. Choose a new output folder per run. Skip fetch when the pinned Git objects are present.

```powershell
git fetch origin member-3-views member-4-masks
python -m src.benchmark --output outputs/benchmark
python -m scripts.export_demo --benchmark outputs/benchmark/website_data.json
python -m unittest discover -s tests -v
Start-Process .\demo\index.html
```

The report contains a leaderboard, comparisons, the fixed-policy sweep and costs CSV, a private frozen policy file, and the aggregate website report. The browser opens the prebuilt report offline. Use **Open report** for another local website_data.json. The other tabs remain pinned to the original study. Use **Export CSV** for the selected view. Keep frozen.json, per-image data and checkpoints outside demo.

### New teammate scores

Supply canonical scores.jsonl from the same validation cohort. Repeat --scores with distinct method names. Omit --include-team for independent cohorts. Each split must have consistent run metadata and comparable image identities, labels, groups and review overrides.

```powershell
python -m src.benchmark --include-team --scores M5=outputs/m5_val.jsonl --output outputs/with-m5
python -m src.benchmark --scores M5=outputs/m5_val.jsonl --budget 0.20 --min-recall 0.60 --max-fpr 0.70 --weights 3 1 0.25 --output outputs/m5-only
python -m src.cost_analysis --study outputs/m5-only/sweep.json --weights 3 1 0.25 --output outputs/m5-cost.csv
```

Weights are in false flag, passed edit, review order. The optimizer's three presets charge 0.25 per review. The independent cost sweep retains the original simulator presets. Adjustments are development experiments. Predeclare the final method, calibration, weights and constraints before requesting holdouts.

### Safe synthetic rehearsal

```powershell
python -m src.benchmark --scores toy=tests/fixtures/member6_scores.jsonl --output outputs/toy
python -m src.benchmark --scores toy=tests/fixtures/member6_scores.jsonl --split test --frozen outputs/toy/frozen.json --output outputs/toy-test
python -m src.benchmark --scores toy=tests/fixtures/member6_scores.jsonl --split external --frozen outputs/toy/frozen.json --output outputs/toy-external
```

For an authorized holdout, supply the same method names and scoring configuration. Holdout mode reuses frozen settings and checks validation overlap. It evaluates one split per call. Use the [original evaluator](README.md) on both holdouts together to check overlap between test and external too. Verify the export configuration, especially whole-image versus patch scoring. Never treat fixture outputs as project performance.
