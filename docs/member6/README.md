# Member 6 · Decision policy and FrameCheck

[Training](../../scripts/train_screen.py) selected cutoffs on grouped validation across original, JPEG, half-size and WebP inputs. The search limits genuine flags to 1% and AI passes to 10% per relevant subtype and condition on validation. [Inference](../../src/inference.py) uses the frozen policy. [FrameCheck](../../src/demo.py) uses a separate presentation policy on the same scores.

| Policy | Pass | Review | Flag for verification |
| --- | --- | --- | --- |
| Research CLI | ≤7% | (7%, 96%) | ≥96% |
| Demo | ≤15% | (15%, 80%) | ≥80% |

The 50% binary label is separate. Known exclusions, uniform images and a short side under 128 pixels require review. Invalid inputs return errors. A flag requests verification. The demo queue lists pending review decisions only.

| Original files | Genuine flagged | AI flagged | AI passed | All reviewed |
| --- | ---: | ---: | ---: | ---: |
| Internal research | 1/571 | 452/470 | 0/470 | 211/1,041 |
| Internal demo replay | 2/571 | 464/470 | 0/470 | 112/1,041 |
| Fresh external research | 119/200 | 115/200 | 0/200 | 155/400 |
| Fresh external demo replay | 149/200 | 127/200 | 7/200 | 102/400 |

On external photos, the demo saves 53 reviews but adds 30 false flags and 7 AI passes. Keep research results primary. The presentation thresholds have no independent validation. The [earlier random-review comparison](BASELINE.md) used 116 validation images and a different policy.

**Handoff.** Run `python -m src.demo` and open [FrameCheck](http://127.0.0.1:8765/). For frozen evaluation use [check_screen](../../scripts/check_screen.py) with `--split test` and `--split fresh` in separate new output directories. See the [aggregate evaluation](../../reports/evaluation.json) and [CPU benchmark](../../reports/benchmark.json).

[Model card](../MODEL_CARD.md) · [Team guidebook](../TEAM_GUIDEBOOK.md) · [Archived member experiment](BASELINE.md)
