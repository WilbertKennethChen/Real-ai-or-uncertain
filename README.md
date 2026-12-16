# Real, AI, or Uncertain?

NTHU CS4602 · Group 9 · Offline image classification

## FrameCheck · Screen v2 demo

Switch between the original, the highest-scoring crop and a heatmap. The heatmap averages raw model responses across crops covering each area. The calibrated image score uses the maximum logit across all views, including the whole image. If there are no local views, only the original appears. Use the review inbox to compare pending scores, inspect individual files and mark them reviewed.

From the repository root on Windows, run the following commands once the Python environment is available.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-inference.txt
.\.venv\Scripts\python.exe -m src.demo
```

Open [the local detector](http://127.0.0.1:8765/). The Python server processes uploads in memory using [Screen v2](models/screen/USAGE.md). Reloading clears the queue. Static hosting alone cannot run this version. The highlighted crop is the highest-scoring local view and shares whole-image features. It cannot establish where an edit occurred.

The demo passes scores ≤15% and flags scores ≥80%. Other scores, uniform images, known exclusions and images with a short side below 128 pixels need review. The CLI retains the frozen 7% and 96% cutoffs. Both use the same calibrated scores. The demo cutoffs were chosen for presentation and have no independent validation.

Replaying the original-condition scores from `outputs/screen/revised/{internal,fresh}/original.jsonl` for policy `screen-v2-a272124c3f40aa1d` gives these demo counts. See [reproduction instructions](models/screen/USAGE.md). Private scores are excluded from Git.

| Set | Genuine flagged | AI flagged | All sent to review |
| --- | ---: | ---: | ---: |
| Internal test | 2/571 | 464/470 | 112/1,041 |
| Fresh external | 149/200 | 127/200 | 102/400 |

The high external false flag rate makes the demo unsuitable for authenticity decisions. Use it only for private academic evaluation.

## Earlier detail model experiment

**Can a lightweight model distinguish a local edit from the original?** On 58 validation pairs the RGB MobileNetV3-Small baseline scored 50.00% balanced accuracy. A 1.90 MB model trained on local color inconsistencies reached **93.97%** on the original files. After JPEG recompression it scored **50.00%**. This result measures sensitivity to a particular processing pipeline. It cannot establish authorship or misconduct.

[Model card and failure analysis](docs/MODEL_CARD.md) · [Detailed metrics](reports/detail_validation.json) · [Training comparisons](reports/comparisons.json) · [CPU benchmarks](reports/benchmark.json)

## Score one image

Run commands from the repository root. The tested setup uses Windows x64 and Python 3.14.6. The inference environment needs NumPy, Pillow and ONNX Runtime. No network access is needed after installation.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-inference.txt
.\.venv\Scripts\python.exe -m src.detail_model --variant mixed --image "path/to/image.png"
```

The experimental model returns an uncalibrated score and a `flat_map` indicator. A flat map contains no local variation in the measured signal. Even a non-flat map can reflect ordinary resampling. Always use the dedicated preprocessing in [detail.py](src/detail.py) with these weights. Feeding a normal RGB tensor into this ONNX graph gives meaningless scores.

| Model | Input | Size | Original balanced accuracy | JPEG 75 | Half size |
| --- | --- | ---: | ---: | ---: | ---: |
| RGB FP32 | Whole image + up to nine patches | 6.09 MB | 50.00% | 50.00% | 50.00% |
| Detail FP32 | One chroma map | 6.09 MB | 93.97% | 50.00% | 50.86% |
| Detail INT8 QDQ | One chroma map | 1.87 MB | 88.79% | 50.00% | 51.72% |
| Detail mixed | INT8 backbone and refitted FP32 head | 1.90 MB | 93.97% | 50.00% | 49.14% |

Each column uses the same 116 validation images at a fixed 0.50 cutoff. The last two columns are matched transformations. **All results are exploratory.** The locked 112 internal test images and 360 external images were unavailable as verified evaluation sets.

## Reproduce the work

With the environment active, run `python -m scripts.validation` to reproduce the four published RGB comparisons from the included scores. It needs only the standard library. The historical root `evaluate.py` accepts the starter CSV format. Current evaluation uses `python -m src.evaluate` and the [JSONL schema](SHARED_INTERFACES.md).

For training, use the CPU wheels below or compatible PyTorch wheels for your device. The following commands assume PowerShell and the private candidate archive at the repository root.

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pytest -q
python -m scripts.prepare_development Member2_Full_Dataset_8533_CANDIDATES_PRIVATE.zip
python -m scripts.detail_features
python -m scripts.train_detail
python -m scripts.quantize_detail
python -m scripts.refit_quantized
python -m scripts.evaluate_detail
python -m scripts.time_detail --variant mixed
```

The preparation script checks group assignments, paired IDs, labels, split membership and image hashes. It materializes only the 550 training and 116 validation images identified by the published development records. The local manifest keeps the original audit status separately. Experiment membership grants no redistribution rights. Private images, archives, cached maps and reruns stay under ignored paths. Training writes to `outputs/detail/` and leaves the packaged checkpoints intact. The timing script uses the packaged export.

### Other experiments

```powershell
python -m scripts.train_paired
python -m scripts.benchmark --robustness
python -m scripts.shift_check Member2_Full_Dataset_8533_CANDIDATES_PRIVATE.zip --variant mixed --out outputs/detail/shift_mixed.json
python -m src.train --manifest data/development/manifest.csv --data-root data/development --output-dir outputs/training --scores-out outputs/training/scores.jsonl
python -m src.export --checkpoint models/best_model.pth --calibration-manifest data/development/manifest.csv --int8-out outputs/export/model_int8_qdq.onnx
```

The original two-stage training command may download ImageNet weights on first use. The detail and paired experiments read the bundled head-only checkpoint and replace its output layer. The optional shift check reads 221 candidate pairs separately and never fits on them.

### Frozen evaluation

Use [score_detail.py](scripts/score_detail.py) for the mixed model. For example, replay the development set with the following command.

```powershell
python -m scripts.score_detail --manifest data/development/manifest.csv --split val --expected 116 --out outputs/replay.jsonl
```

For a verified internal manifest, change the split to `test`, use the actual root and require 112 accepted images. For the independent external manifest use `external` and 360. Keep disjoint groups and files, check source and generator separation, and use fresh output paths. Apply the existing [validation policy](models/detail/mixed_policy.json) unchanged with `python -m src.evaluate evaluate outputs/test.jsonl --split test --policy models/detail/mixed_policy.json --report outputs/test-report.json`. When both score sets are available, supply both in a single JSONL and omit `--split` to check cross-holdout groups. Never select thresholds on these splits.

### Source records

The six member reports document [training](docs/member1/README.md), [data](docs/member2/FINAL_DATA_REPORT.md), [views](docs/member3/comparison/README.md), [masks](docs/member4/README.md), [calibration](docs/member5/README.md) and [review policy](docs/member6/README.md). They preserve the original experiments and may refer to branch-specific paths. Use the commands above for the integrated checkout.
