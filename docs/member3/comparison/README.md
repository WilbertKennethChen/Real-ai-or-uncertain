> **Historical RGB experiment on 116 validation images.** The scores, timings and policy here belong to that experiment. See the [current view pipeline](../README.md) for Screen v2.

# Does confidence help us choose which images to review?

## Suggested 30-second explanation

“We tested 58 genuine images alongside their edited versions. Adding patches caught 13 more edits, but it also falsely flagged 12 more originals. We then gave each model the same review budget of 23 images. Our patch model made 46 mistakes in the 93 decisions it kept. Random review averaged about 47. Both of Member 4’s models also made 46 mistakes. On this validation set, confidence gave us little help deciding which cases needed human review.”

## Figures

![Detection tradeoff on validation](Detection_tradeoff.png)

![Confidence versus matched random review](Confidence_vs_random.png)

## Talking points

- Use Detection_tradeoff.png to explain the difference between recall and accuracy. Patches caught 56 of 58 edits and flagged 56 of 58 genuine images at the binary cutoff. Calling this “96.6% accuracy” would be wrong. Balanced accuracy was 50%.
- In 36 of the 58 pairs the patch model produced exactly the same maximum logit for both images. The same threshold must assign identical scores the same verdict. A winning patch alone cannot establish where an edit occurred.
- M3 compared whole-image inference with maximum-over-views on one checkpoint. Median CPU time increased by 58.42 ms. M4 compared two five-epoch head-only training strategies with identical image-only validation grids. M4 used the edit masks to pick training crops. A direct M3–M4 difference cannot isolate the effect of one change.
- Use Confidence_vs_random.png for the review question. At the 20% target the workload was 23/116 (19.83%), leaving 93 automatic decisions. The deferred cases have no assumed human outcome. Each model's result fell inside its own central 95% random-draw range.
- The M3 patch policy flagged every image it answered. The M4 mixture reduced false flags from 46 to 38 but passed eight edits instead of zero. The best choice depends on the cost of each error. The validation result alone gives little reason to switch.
- On the 38 pairs with region coverage below 1%, M4 grid training caught 35 edits and flagged 35 originals. Mixed training caught 23 and flagged 23 originals. This band includes 37 document fields as area proxies and one photo with a segmentation mask. Only one photo has a measured edited area below 1%.
- The sample has 37 document pairs and 21 photo pairs. These results cannot establish performance on fully generated images, unseen generators or new test data.

## Primary validation results

| Method | Binary hits / 58 | Binary false flags / 58 | Errors after confidence review / 93 | Random errors, mean / 93 | False flags + passed edits after confidence review |
|---|---:|---:|---:|---:|---:|
| M3 whole | 43 | 44 | 47 | 47.429 | 36 + 11 |
| M3 patches | 56 | 56 | 46 | 46.585 | 46 + 0 |
| M4 grid | 55 | 55 | 46 | 46.566 | 45 + 1 |
| M4 grid + native | 43 | 42 | 46 | 45.809 | 38 + 8 |

## Reproduce the comparison

From this branch's repository root in Git Bash, use Python 3.10+ with Matplotlib installed for charts. If the virtual environment is active, use python instead of the explicit Windows interpreter path. Results are regenerated under the ignored outputs directory. Fetch the three branches if their commits are missing. The scripts read pinned Git objects and run in temporary folders. They do not switch branches, use source images or open holdout scores.

```bash
git fetch origin member-3-views member-4-masks member-6-policy
./.venv/Scripts/python.exe scripts/reproduce_member3.py
./.venv/Scripts/python.exe scripts/plot_member3.py
```

- primary.csv contains the raw binary results, timing medians where recorded and review results. Rates are fractions. The random bounds describe the 2.5th and 97.5th percentiles of 1,000 draws on the same images.
- review_budgets.csv contains all 24 operating points. Tied scores stay together, so use actual counts when comparing workloads. The primary target is 20%. Scores use sigmoid of the maximum raw logit, except for the isolated whole-image reference, which uses global_only_logit with an empty local list. Member 6 sets the review band separately per method on validation. Scores are uncalibrated. No image dimensions were supplied for mandatory low-resolution review. Each control uses seed 42 and the same actual review count as its corresponding confidence method.
- area_breakdown.csv joins M4 area labels by image ID after scoring. Each row counts pairs. area_bucket uses segmentation only. region_inclusive_bucket also uses document fields. Unknown areas include coarse boxes. A zero denominator means no evidence.
- The saved CSV files were reproduced twice under Python 3.12.16. Both runs used verified GitHub file contents via the prepared-input option. All 116 image IDs, group IDs, labels, subtypes, split values and patch counts matched between runs. The parent and subset manifest hashes differ. M4's replay hashes match after restoring Windows line endings.

## Held-out benchmark preparation

The benchmark now accepts --split test or --split external. Validation remains the default. It checks the accepted row count if specified, prevents cross-split ID and group overlap within the supplied manifest, and writes each holdout run to a separate directory.

All 14 view tests and 13 policy tests passed. The five new export tests used synthetic inputs and a fixture scorer. Real checkpoint inference for this update remains untested in this environment. Once the team agrees on the model, scoring, calibration, dimensions, thresholds and approved data, follow the [Member 3 README](../README.md#optional-holdout-export-after-the-team-freezes-the-pipeline). Keep test and external metrics separate from these validation results.

## Pinned sources

- [M3 results](https://github.com/WilbertKennethChen/Real-ai-or-uncertain/tree/a7575c2b7ca126854b80087f06142dd6338e8ecc/docs/member3/results)
- [M4 experiment](https://github.com/WilbertKennethChen/Real-ai-or-uncertain/tree/2a5ae8bd17affac96619ccfb7f59b06b3a56a390/docs/member4)
- [M6 policy](https://github.com/WilbertKennethChen/Real-ai-or-uncertain/tree/30b6016ba9f9db63ed0f5d3022def78e16c35c4b/src)
