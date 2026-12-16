# Team guidebook · Screen v2

NTHU CS4602 · Group 9 · Regular Track · main-v2

This working edition updates the November 30 planning guide for the model introduced in `7961380` and FrameCheck in `88de9b3`. Roles below identify technical responsibilities. Git history and actual experiment records establish individual contributions.

## The question for the presentation

Can one offline model screen photos and scans for AI generation or editing while limiting false accusations and human workload? On the internal test the frozen policy flagged one genuine image out of 571 and referred 20.27% of all submissions. On fresh external photos it flagged 119 genuine images out of 200. This result limits use to academic evaluation.

## Six handoffs

| Owner | Evidence to present | Important limitation |
| --- | --- | --- |
| [1 · Training](member1/README.md) | FP32 export, epoch 16 and four validation conditions | A different cohort prevents attributing the full gain to training alone. |
| [2 · Data](member2/README.md) | [Split counts](member2/FINAL_DATA_REPORT.md), provenance, weighting and exclusions | A complete six-person human audit and asset clearance remain unverified. |
| [3 · Views](member3/README.md) | Oriented crop coordinates, max aggregation and CPU timing | The earlier paired patch comparison used a different model. |
| [4 · Small edits](member4/README.md) | Native texture features, old crop experiment and missing masks | Image-level supervision cannot establish edit localization. |
| [5 · Calibration](member5/README.md) | Grouped validation Brier comparison and score interpretation | Calibration does not transfer reliably to the fresh set. |
| [6 · Decisions](member6/README.md) | Both screening tables, false flags, AI recall and review workload | Presentation thresholds have no independent validation. |

Each member should identify the run and config, provide a comparison with sample counts, inspect failures on development examples and justify a recommendation. Keep private example IDs in approved local records. Each member page links to earlier evidence. A historical experiment cannot stand in for a controlled comparison on the current cohort.

## Reproduce and demonstrate

1. Start with the [root README](../README.md). Use the [packaged model instructions](../models/screen/USAGE.md) for installation, CLI scoring, development preparation and evaluation.
2. Run `python -m src.demo`. Upload a known genuine photo, a documented edit and a fully generated example with permission. Keep the original files for comparison. Show the original, top crop and heatmap when local views exist. Open the queue to inspect borderline cases. Reloading clears this session.
3. Present the [model card](MODEL_CARD.md) and [evaluation report](../reports/evaluation.json). Keep binary metrics at 50%, frozen decisions at 7%/96% and demo decisions at 15%/80% in distinct tables. Explain one false flag and the cost of lowering review workload.
4. Cite the [CPU measurement](../reports/benchmark.json) for Screen v2 only. State the 6.21 MB FP32 size and 206 ms p95 with the reference hardware. An earlier compact model has different preprocessing and performance.

## Remaining evidence gaps

- The internal binary accuracy, balanced accuracy and macro F1 clear 90%. The internal genuine automatic pass rate misses 70%. The external balanced accuracy misses 80%. See [quality checks](../src/acceptance.py) for the exact implementation.
- The official comparison covers original holdout files. Compression and resizing results in the training handoff are validation results. External documents, small edits and masked localization still lack coverage.
- Keep private data and score files out of Git. Record source permissions, unresolved cases and any additional human review separately. Future improvements need development-only selection and a new untouched evaluation set.

The [historical plan](FINAL_STRATEGY.md) and [older detail experiment](DETAIL_MODEL_CARD.md) preserve the project history.
