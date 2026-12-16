# Member 3 · Views, coordinates and runtime

[Preprocessing](../../src/preprocessing.py) decodes a single JPEG, PNG or WebP, applies EXIF orientation and composites transparency over neutral gray. The global RGB view is resized and padded to 224 × 224. The [local grid](../../src/patch_extraction.py) caps the working long side at 560 pixels and produces up to nine 224 × 224 crops. A 224-pixel longest side needs no duplicate crop.

[Inference](../../src/inference.py) feeds all views with a shared native feature vector. The largest logit drives calibration. Debug boxes map back to the oriented original without padding. FrameCheck outlines the top local crop even when the global view wins. Its heatmap averages raw sigmoid responses over overlapping crops. Neither display establishes edit location.

**Measured cost.** The [Screen v2 benchmark](../../reports/benchmark.json) measured 52.37 ms median and 206.03 ms p95 for the complete pipeline on an Intel Core Ultra 7 155H with four threads. Run `python -m scripts.check_screen --benchmark` with the prepared private validation inventory. This timing includes all views and native features.

The [earlier view comparison](results/README.md) found 13 more edits and 12 more false positives with patches. It used another classifier and cohort. A matched global-only ablation is still needed to attribute Screen v2 performance to patches.

[Model card](../MODEL_CARD.md) · [Team guidebook](../TEAM_GUIDEBOOK.md) · [Archived member experiment](BASELINE.md)
