# Member 3 — Whole-image and patch benchmark

Member 3 checks whether local image patches help the same MobileNetV3-Small checkpoint detect small edits, and how much CPU time they add. Each run scores the same validation images in two modes: whole-image only, and whole image plus up to nine overlapping patches. Both modes use 224 × 224 model inputs. The second mode uses the highest raw logit across all views.

## Results available on this branch

The Windows smoke test timed five generated images after warming up on two. It used a simple fixture scorer.

| Mode | Median latency | p95 latency |
| --- | ---: | ---: |
| Whole image only | 2.64 ms | 7.29 ms |
| Whole image plus patches | 8.06 ms | 16.82 ms |

These timings verify the benchmark pipeline on the Windows laptop. Trained-model accuracy and latency are pending the validation run.

## Run the benchmark

From the repository folder, switch to this branch and pull the latest commit.

```sh
git fetch origin
git switch member-3-views
git pull --ff-only
```

Use the project Python environment with PyTorch, TorchVision, Pillow, and NumPy installed. On Windows, use `.\.venv\Scripts\python.exe` in place of `python` if the environment is inactive.

For a smoke test or a crop preview, use:

```sh
python -m unittest discover -s tests -v
python -m src.benchmark_views --smoke
python -m src.preview_views
```

The preview image is written to `outputs/member3/patch-preview.png`.

For the validation run, get these files from the team:

- **Member 1** provides the MobileNetV3-Small checkpoint from training on the agreed training split.
- **Member 2** provides the manifest and accepted `val` images, with the directory layout from `relative_path` preserved. The complete paired baseline includes 116 validation images.

This command assumes `relative_path` is relative to `data` and the checkpoint is at `models/best_model.pth`. Set the arguments to the corresponding paths on your machine.

```sh
python -m src.benchmark_views --manifest data/manifest.csv --data-root data --checkpoint models/best_model.pth
```

The default settings use one PyTorch CPU thread and warm up both modes on up to 20 images before timing the full validation set.

## Find and share the results

| Output | Contents |
| --- | --- |
| `outputs/member3/validation/benchmark.json` | Image count, CPU and runtime details, and p50/p95 latency for each mode |
| `outputs/member3/validation/scores.jsonl` | One paired record per image, with the whole-image-only logit, per-patch logits, combined logit, patch coordinates, and timings |

Use `global_only_logit` for whole-image-only scoring and `image_logit` for whole-image-plus-patches scoring. The output also records the manifest and checkpoint hashes to identify the exact inputs. After applying the team's agreed decision policy, compare edited-photo recall, edited-document recall, genuine false flags, and latency.

Git ignores `outputs/`. Share the two validation output files in the team's shared folder when the run is ready. Keep the private dataset and model files in team storage.
