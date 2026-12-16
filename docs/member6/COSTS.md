# When do the four methods change rank?

On the 116 validation images, three methods make 46 automatic mistakes at a 20% review target.
They make different kinds of mistakes. Use **Cost simulator** in [FrameCheck](../../demo/index.html)
to explore their consequences without fitting another threshold.

## What we count

A false flag is a genuine image automatically flagged as edited. A miss is an edited image
automatically passed. A review incurs work regardless of the true label. We have no human
outcome data. The analysis measures automatic harm plus the price assigned to that work.

```text
total cost = false flags × flag weight
           + passed edits × miss weight
           + images sent to review × review weight
```

Weights are illustrative units, chosen to test sensitivity. The 58 genuine and 58 edited images
come in 58 pairs. A different class mix can change the ordering. These are exploratory results
on the same data used to set the thresholds. No test or external results are implied.

## Confidence review at a 20% target

All four methods reviewed 23 of 116 images (19.83%) and answered 93. Recall counts edits
flagged out of all 58 edits, including deferred edits in the denominator. The last three
columns give total costs with review weight zero.

| Method | False flags | Edits flagged | Passed edits | Errors / 93 | Equal | Flag ×5 | Miss ×5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| M3 whole | 36 | 37 | 11 | 47 | 47 | **191** | 91 |
| M3 patches | 46 | 47 | 0 | 46 | **46** | 230 | **46** |
| M4 grid | 45 | 46 | 1 | 46 | **46** | 226 | 50 |
| M4 grid + native | 38 | 39 | 8 | 46 | **46** | 198 | 78 |

For example, M3 whole has 36 × 5 + 11 = 191 units when false flags cost five times as much.
Charging 0.5 per review adds 11.5 to every row here. At the 50% target, M3 patches reviews
57 and the others review 58. Use actual counts when comparing budgets.

Set a miss to 1 and call the false flag cost **r**. The four totals before review are
36r + 11, 46r, 45r + 1 and 38r + 8. Their minimum changes at **1** and **1.5**.

| Relative cost of a false flag | Lowest cost among these four runs |
|---|---|
| 0 ≤ r < 1 | M3 patches |
| r = 1 | M3 patches, M4 grid and M4 grid + native tie |
| 1 < r < 1.5 | M4 grid + native |
| r = 1.5 | M3 whole and M4 grid + native tie |
| r > 1.5 | M3 whole |

**Interpret the lowest cost cautiously.** M3 patches passed zero edits because it flagged
all 93 automatic answers. For context, randomly deferring 23 images and always passing the
remaining 93 would miss 46.5 edits in expectation on this balanced set. At weights (5, 1, 0)
that trivial strategy would cost 46.5, below even 191. It would detect zero edits. A real use
case needs an acceptable recall and false accusation rate as well as a price for review.

## What the matched controls show

At equal mistake weights and free review, matched random review averages 47.429, 46.585,
46.566 and 45.809 errors respectively. Each observed confidence error rate falls inside
its own 2.5th–97.5th percentile range from 1,000 random draws (seed 42). This describes
random selection on these 116 images. It gives little evidence that confidence prioritizes
errors well. It does not measure uncertainty on new data.

M3 whole and patches use one checkpoint with different inference views. The two M4 runs
use different training crops and the same image-only validation grid. Comparing M3 directly
with M4 changes multiple factors. A single run per method cannot isolate why the numbers differ.

## Reproduce locally

Run from the repository root with Python 3.10+. The CSV commands use the bundled aggregate
study and need no network, model, or private images.

```bash
python -m src.cost_analysis --output outputs/v2/validation_costs.csv
python -m src.cost_analysis --weights 1.25 1 0.5 --output outputs/v2/custom.csv
```

Each of six target budgets (0, 5, 10, 20, 30 and 50 percent) has four methods and three
policies. The default export includes four weight settings, giving 288 rows. The forced
control is repeated for comparison at each target and always has zero reviews. Random
rows give mean counts and mean cost at the corresponding confidence workload. The
custom weights are in flag, miss, review order. See the [rebuild guide](DEMO.md) for
the original score files and checks against the published comparison.
