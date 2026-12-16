# Member 6 · Decision policy

> **Archive only.** The commands, recommendations and results below refer to the earlier experiment. See the [current member handoff](README.md) for Screen v2.

Does confidence identify more mistakes than random review at the same workload?
These results are **exploratory validation**. No real holdout scores were used.

## Reproduce on CPU

Run from the repository root with Python 3.10+. Evaluation and unit tests use the standard library.
Plotting uses Matplotlib (tested with 3.11.2 on Python 3.14). Install it in your environment
with `python -m pip install matplotlib` if needed.

Use the [Member 3 validation file at a7575c2](https://github.com/WilbertKennethChen/Real-ai-or-uncertain/blob/a7575c2b7ca126854b80087f06142dd6338e8ecc/docs/member3/results/scores.jsonl).
With repository access, fetch the views branch and extract the pinned validation scores
under ignored `outputs/`. No private images are required. Skip these two commands if
you already have the pinned score file.

```bash
git fetch origin member-3-views
python -c "from pathlib import Path; import subprocess; data=subprocess.check_output(['git','show','a7575c2b7ca126854b80087f06142dd6338e8ecc:docs/member3/results/scores.jsonl']); p=Path('outputs/member3_val_scores.jsonl'); p.parent.mkdir(exist_ok=True); p.open('xb').write(data)"
```

Use a fresh output directory for each selection run. If `policy.json` already exists,
replace `member6_validation` in both commands below with a new directory name.
The first target (0.20) is primary. Only its per-image decisions are exported.

```bash
python -m unittest discover -s tests -p test_member6_policy.py
python -m src.evaluate select outputs/member3_val_scores.jsonl --review-budget 0.20 0 0.05 0.10 0.30 0.50 --seed 42 --random-repeats 1000 --policy outputs/member6_validation/policy.json --report outputs/member6_validation/report.json --decisions outputs/member6_validation/decisions.jsonl
python -m src.plot_policy outputs/member6_validation/report.json --output-dir outputs/member6_validation
```

Check `val.csv` and `val.png` against the JSON. The rows cover 58 original–edit pairs
(21 photo and 37 document pairs). Raw score = sigmoid of the largest global or local logit.
No width/height or separate dimensions manifest was supplied for this run, so the short-side
override was unavailable. Provenance from the published score records:

- Checkpoint SHA-256 `095f4fdc3e1fc427c2523544dc08c22ebd9d5dd71acb40d397e3ea15f8dc86c6`
- Manifest version `94692e00120ac24f75bf49c112f36c2f1462662918b01d4514a1acc44c3bd5c3`
- Score Git blob `b5682e8f9d5570e7e2d3373aa88150f60d5644f6`

## Protocol

- Keep the 0.50 binary cutoff fixed. For each target, find the closest achievable
  validation review count using a symmetric band around 0.50. Keep equal margins
  together (15 decimal places), prefer fewer reviews on ties and place boundaries
  midway between neighboring margins. Inclusive pass/flag boundaries leave exact
  0 and 1 eligible for automatic answers. A zero-width operating point uses
  the float immediately below 0.50 for pass and 0.50 for flag.
- The target includes mandatory reviews. Low resolution and known out-of-scope
  reviews are fixed for both review methods. Uniformly sample the remaining
  discretionary count without replacement from eligible images sorted by image ID.
  Each operating point restarts the same seeded generator. The forced baseline
  answers every scored image, including those the overrides would defer.
- The CSV reports random means and empirical nearest-rank 2.5th and 97.5th percentiles.
  These describe random selection on this split. They do not quantify sampling
  uncertainty on new images. Review effectiveness counts baseline mistakes among
  discretionary reviews. Undefined rates are null in JSON and blank in CSV.
- Pair diagnostics require a two-image group with one genuine and one edited record.
  Equal model scores alone do not locate the edit.

## Validation check

At the 20% target, pass at or below 0.46838842 and flag at or above 0.53161158
(rounded here, full precision in the policy). Review the open interval.

| Method | Genuine flagged / 58 | Edits flagged / 58 | Edits passed / 58 | Reviews / 116 | Errors / answered |
| --- | ---: | ---: | ---: | ---: | ---: |
| Forced choice | 56 | 56 | 2 | 0 | 58 / 116 |
| Confidence | 46 | 47 | 0 | 23 | 46 / 93 |
| Random mean, 1,000 draws | 45.002 | 44.805 | 1.583 | 23 | 46.585 / 93 |

Confidence deferred 12 baseline mistakes in 23 reviews. Its 49.46% selective error
falls within the random range (45.16%–54.84%). All 93 automatic decisions were flags.
All 58 pairs received the same binary verdict within each pair, and 36 had identical scores.
This run gives little evidence that confidence reliably separates errors from correct decisions.

## Applying the policy later

After the team freezes the checkpoint, preprocessing, calibration and thresholds, supply
authorized canonical holdout scores. For example, with internal scores alone:

```bash
python -m src.evaluate evaluate outputs/test_scores.jsonl --split test --policy outputs/member6_validation/policy.json --report outputs/test_report.json --decisions outputs/test_decisions.jsonl
python -m src.plot_policy outputs/test_report.json --output-dir outputs/member6_test
```

Use the actual review count on that split for the random control. Never retune on holdouts.
The evaluator checks model version, calibration status and any supplied aggregation rule
and calibration coefficients. Preserve those settings across exports. If dimensions come
from a manifest, pass `--manifest` at both steps and repeat selection on validation before
opening holdouts. Omit `--split` and supply both holdouts together for the final overlap
check between test and external groups. Individual runs only check the supplied split
against stored validation groups. Keep raw images and per-image reports private.
