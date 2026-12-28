# Real, AI, or Uncertain?

NTHU CS4602 · Group 9 · FrameCheck

FrameCheck uses Screen v2 to screen photos and document scans for AI generation or editing. We tested whether sending uncertain cases to a reviewer catches more classification errors than choosing the same number of images at random.

[Model card](docs/MODEL_CARD.md) · [Data and splits](docs/member2/FINAL_DATA_REPORT.md) · [Team guidebook](docs/TEAM_GUIDEBOOK.md) · [Interfaces](SHARED_INTERFACES.md)

## Final report and reproducibility

To check the reported numbers, run this command from the repository root with Python 3.10 or later. It uses only the standard library and the files in this repository.

```sh
python report_supplement/analysis/check_report_numbers.py
```

The last line should read `142 of 142 claims match, covering 568 values.` The [checker](report_supplement/analysis/check_report_numbers.py) compares values recorded from the report with calculations from saved tables, configuration and source code. It does not rerun inference or verify the original image labels.

| To inspect | Open |
| --- | --- |
| Each reported value and its source | [Report sections and tables](report_supplement/NUMBERS.md) |
| Test results and CPU timing | [Evaluation](reports/evaluation.json) · [Benchmark](reports/benchmark.json) (entry `screen_v2_fp32`) |
| Analysis methods, data columns and plots | [Supplement](report_supplement/README.md) · [Evidence dictionary](report_supplement/evidence/README.md) · [Figures](report_supplement/figures/) |
| Model and decision thresholds | [Screen v2 FP32](models/screen/screen.onnx) · [Frozen policy](models/screen/policy.json) · [Training and evaluation instructions](models/screen/USAGE.md) |

The report identifies [commit `1790b9e`](https://github.com/WilbertKennethChen/Real-ai-or-uncertain/tree/1790b9e64c6f6540f836cec22dabc2b46c5767c2). Use `main` for the checker and supplement added afterward. The model, policy and evaluation results are unchanged.

## Results on original files

The binary classifier labels scores of 50% or higher as AI. The research policy adds a review option. It passes scores at or below 7%, flags scores at or above 96% and refers the rest for review.

| Test set | Binary balanced accuracy | Sent to review | Binary errors sent to review | Expected with random review | Genuine images flagged |
| --- | ---: | ---: | ---: | ---: | ---: |
| Internal photos and scans | 98.54% | 211/1,041 | 15/16 | 3.24 | 1/571 |
| External photos | 45.75% | 155/400 | 98/217 | 84.09 | 119/200 |

The external review queue contained all 48 AI photos the binary classifier missed and 50 of the 169 genuine photos it misclassified. That left **119 false flags**, compared with 103.51 expected if we had selected 155 photos at random. We did not measure how often human reviewers would correct the errors sent to them.

[Equal-size review comparison](report_supplement/evidence/review_comparison.csv) · [Breakdown by error type](report_supplement/evidence/review_by_error.csv) · [Decision counts](report_supplement/evidence/decisions.csv)

**Use only for private academic evaluation.** A flag calls for independent verification. The high false flag rate on unfamiliar photos rules out automatic rejection.

## Run Screen v2

The repository includes the model and its policy. To score one local image, start in the repository root and replace `photo.jpg` with your file. These commands use Windows PowerShell and Python 3.12.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-inference.txt
.\.venv\Scripts\python.exe -m src.inference --image "photo.jpg"
```

The JSON output includes `decision`, `reason` and, when available, the calibrated `manipulation_score`. Known exclusions, uniform images and images with a short side below 128 pixels require review. Invalid inputs return an error.

### Local demo

```powershell
.\.venv\Scripts\python.exe -m src.demo
```

Open [FrameCheck](http://127.0.0.1:8765/) in a browser. The server processes uploads in memory. Reloading clears the review queue. The heatmap averages local crop responses. The whole image also contributes to the final score, so the highlighted crop cannot locate an edit.

The demo uses presentation cutoffs of **15% and 80%** on the same scores. These cutoffs have no independent validation. See the [research and demo comparison](docs/member6/README.md) for both sets of counts.

### Training, tests and component comparisons

For the test suite, install the full dependencies in the same environment.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q
```

- **Training and evaluation** require approved local images, manifests and feature caches. Follow the [preparation and training steps](models/screen/USAGE.md) and use new output directories. The [review replay](scripts/compare_screen_review.py) also needs the private per-image scores.
- **Global view versus local crops** uses the trained model with native features in both conditions. The [recorded results](report_supplement/evidence/view_comparison.csv) show how taking the maximum over views changed predictions.
- **Four-way ablation** compares global RGB, RGB with crops, native features alone and the combined model. With the training environment and authorized private inputs, run [`python -m scripts.four_way_ablation`](scripts/four_way_ablation.py). See the [recorded results](report_supplement/evidence/ablation_differences.csv).

## Source records

[Training and export](docs/member1/README.md) · [Data and sampling](docs/member2/README.md) · [Views and runtime](docs/member3/README.md) · [Small edits and native features](docs/member4/README.md) · [Calibration](docs/member5/README.md) · [Decision policy](docs/member6/README.md)

## Earlier detail model experiment

<details>
<summary>Validation on 58 image pairs and reproduction commands</summary>

**Can a lightweight model distinguish a local edit from the original?** On 58 validation pairs the RGB MobileNetV3-Small baseline scored 50.00% balanced accuracy. A 1.90 MB model trained on local color inconsistencies reached **93.97%** on the original files. After JPEG recompression it scored **50.00%**. This result measures sensitivity to a particular processing pipeline. It cannot establish authorship or misconduct.

[Detail model card](docs/DETAIL_MODEL_CARD.md) · [Detailed metrics](reports/detail_validation.json) · [Training comparisons](reports/comparisons.json) · [CPU benchmarks](reports/benchmark.json)

### Score one image with detail mixed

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

### Reproduce the earlier experiments

With the environment active, run `python -m scripts.validation` to reproduce the four published RGB comparisons from the included scores. It needs only the standard library. The historical root `evaluate.py` accepts the starter CSV format. The earlier JSONL evaluator uses `python -m src.evaluate` and the [JSONL schema](SHARED_INTERFACES.md).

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

### Historical detail evaluation

Use [score_detail.py](scripts/score_detail.py) for the mixed model. For example, replay the development set with the following command.

```powershell
python -m scripts.score_detail --manifest data/development/manifest.csv --split val --expected 116 --out outputs/replay.jsonl
```

For a verified internal manifest, change the split to `test`, use the actual root and require 112 accepted images. For the independent external manifest use `external` and 360. Keep disjoint groups and files, check source and generator separation, and use fresh output paths. Apply the existing [validation policy](models/detail/mixed_policy.json) unchanged with `python -m src.evaluate evaluate outputs/test.jsonl --split test --policy models/detail/mixed_policy.json --report outputs/test-report.json`. When both score sets are available, supply both in a single JSONL and omit `--split` to check cross-holdout groups. Never select thresholds on these splits.

</details>
