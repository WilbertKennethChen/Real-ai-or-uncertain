# Screen v2 data report

The table counts source images once per split. JPEG, half-size and WebP variants are validation conditions on the same images. The planning quotas in the original team guidebook were targets. The private archive filename describes candidates, not the size of a supervised split.

| Subtype | Train | Validation | Internal test | Fresh external | Internal binary recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Genuine photo | 2,155 | 439 | 438 | 200 | 97.49% |
| Genuine scan | 641 | 136 | 133 | 0 | 98.50% |
| Generated photo | 953 | 198 | 115 | 200 | 100.00% |
| Generated document | 372 | 73 | 76 | 0 | 100.00% |
| Edited photo | 684 | 123 | 207 | 0 | 99.52% |
| Edited document | 348 | 73 | 72 | 0 | 97.22% |
| **Total** | **5,153** | **1,042** | **1,041** | **400** | |

## Selection and verification

- [Private inventory selection](../../scripts/curate_private.py) uses a pinned [scope review](../../scripts/scope_review.json). AI-assisted acceptance for an experiment does not establish licensing, human verification or permission to redistribute.
- The [development loader](../../scripts/screen_features.py) combines the supervised manifest with mobile and camera controls. The [policy](../../models/screen/policy.json) records three development hashes and two quarantined camera groups. [Training checks](../../scripts/train_screen.py) validate subtype labels and group separation.
- The [holdout runner](../../scripts/check_screen.py) uses `data/supervised/test.csv` for the internal test. The external inventories pair Synthbuster generations with RAISE photographs. An earlier inventory informed development. The fresh protocol checks for overlapping prompts, then excludes 45 of 245 pairs under the pinned review. Report only the remaining 200 pairs as fresh. In the exported JSONL, their split is `external`.
- The development, internal and fresh records used in this report had disjoint group IDs. This check cannot exclude every near-duplicate or guarantee independent acquisition pipelines. The fresh set measures genuine versus generated photographs only.

## Evidence and access

Use [preparation commands](../../models/screen/USAGE.md) with approved local assets. Reproduce development counts by grouping `reviewed_development(meta)[0]` by split and subtype, using the packaged artifact metadata. See [evaluation counts and intervals](../../reports/evaluation.json). Rights clearance, a complete shared human audit and external coverage of edits and documents remain open. Keep per-image manifests and submissions private.

[Earlier 778-image audit](PAIRED_DATA_REPORT.md) · [Member 2 handoff](README.md)
