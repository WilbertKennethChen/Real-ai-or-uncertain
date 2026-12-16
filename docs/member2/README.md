# Member 2 · Data and sampling

Use the [current data report](FINAL_DATA_REPORT.md) for split sizes and coverage. The [curation script](../../scripts/curate_private.py) applies a pinned AI-assisted scope review and checks inventory status. The [feature pipeline](../../scripts/screen_features.py) verifies development manifests and adds mobile and camera controls. Keep source files, manifests and score rows local.

**Sampling question.** The earlier source-balanced sampler was an experimental option. The current [training loop](../../scripts/train_screen.py) shuffles training rows and weights each subtype by the square root of the largest training subtype count divided by that subtype's count. With four conditions, the original receives three times the weight of each transformed copy. Each image contributes one loss per condition regardless of crop count.

This reduces the influence of frequent subtypes. It does not establish source balance. The fresh external set produced 119 false flags among 200 genuine photos under the research policy. No matched Screen v2 sampler comparison establishes why.

**Handoff.** Preserve grouped relatives, manifest hashes and exclusions. Keep provenance and rights review open. Check the [preparation sequence](../../models/screen/USAGE.md) before regenerating caches.

[Model card](../MODEL_CARD.md) · [Team guidebook](../TEAM_GUIDEBOOK.md) · [Archived member experiment](BASELINE.md)
