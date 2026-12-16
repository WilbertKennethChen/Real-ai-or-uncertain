# FrameCheck V3 · Offline presentation

Open `demo/index.html` directly in Chrome or Edge. For another laptop, copy the **whole demo folder**.
Use the fullscreen button, turn off Wi-Fi and refresh the page before rehearsing. The website
uses local assets and precomputed results. No browser inference, file uploads or CDN requests
are required. The optional source credit in Methodology opens an external website.

## A 45-second walkthrough

1. **0–10 s** · Ask the room which version was edited. Click either photo, press A or B,
   or choose “I'm unsure”. Use the magnifier or drag the slider to compare details.
2. **10–22 s** · Reveal the answer and open **Inspect patches**. The original scores
   0.5344, the edit 0.5123. A forced verdict flags both. The full image beats all crops.
   The top crop shows sky and mountains. The yellow circle marks the canoe by hand.
3. **22–32 s** · Close the viewer. Open **Policy lab**. On the separate validation set
   M3 patches makes 46 errors in 93 answers at the 20% target. Random review averages
   46.585 errors for the same 23 reviews. All automatic answers were flags.
4. **32–45 s** · Open **Benchmark → Policy optimizer**. At **5× false flag** on M3 patches,
   false accusations fell from 45 to 26, while 19 edits passed. These are grouped validation
   predictions. Thresholds for each pair came from the other folds. See the
   [benchmark walkthrough](BENCHMARK.md) for the difference from Policy Lab.

For questions, open **Pair analysis** and switch scoring methods. M3 patches ties on
36 of 58 pairs. One threshold cannot separate tied scores. The policy and pair tabs
share a method, and the policy and cost tabs share a review target. The challenge
always uses M3 patches at 20%. Its optional replay in Policy lab uses the selected
budget and only appears for M3 patches. Try 30% to see both photos deferred.

Use “Replay pair” to swap sides or reload to reset. The challenge uses a single illustrative
pair. On validation, the uncertainty rule has yet to show a clear advantage over random review.
No real internal test or external result appears on the site.

## Image and model provenance

- Original photo by Stephan, [Moraine Lake, Canada, 2005](https://commons.wikimedia.org/wiki/File:Moraine_Lake_17092005.jpg),
  released by its author into the public domain. The second file is an OpenAI image edit
  made for this demonstration. Its intended addition is a canoe and paddler. Other pixels,
  compression and dimensions also differ. This is unsuitable for measuring a causal effect of the canoe.
- Both photos were run through the team's [FP32 export and view functions at bd93eed](https://github.com/WilbertKennethChen/Real-ai-or-uncertain/tree/bd93eed3d8795cd4e7fb660af8e867f08827dc79).
  One global and nine local views per photo, max logit, sigmoid, no calibration.
  Both winning views were global. [Recorded logits, boxes and hashes](demo_logits.json)
  cover only the two demo images. The viewer projects the measured crop coordinates
  onto each photo. The previews use the original files. The model saw overlapping
  224 × 224 windows of the 560 × 420 resized photos. Scores are uncalibrated.
- Inter and Manrope are locally bundled via Fontsource with SIL Open Font License files in `demo/assets`.

## Rebuild and verify

To refresh the aggregates, run from the repo root with Python 3.10+. Skip the fetch
if the [M3 comparison](https://github.com/WilbertKennethChen/Real-ai-or-uncertain/tree/da204a1e680f6c9eb5438acde9f66f9f0cf5545a/docs/member3/comparison)
and [M4 scores](https://github.com/WilbertKennethChen/Real-ai-or-uncertain/tree/2a5ae8bd17affac96619ccfb7f59b06b3a56a390/docs/member4/results)
are already in local Git history.

```bash
git fetch origin member-3-views member-4-masks
python -m src.benchmark --output outputs/benchmark
python -m scripts.export_demo --benchmark outputs/benchmark/website_data.json
python -m src.cost_analysis --output outputs/v2/validation_costs.csv
python -m unittest discover -s tests -v
```

The exporter checks that all four runs have the same validation identities and labels,
recomputes each policy, and checks the primary results and all 24 budget rows against M3.
It writes only aggregates and demonstration results to `demo/study.js`. Optionally pass a
[local M3 patches report directory](README.md#reproduce-on-cpu) as the argument to
`scripts.export_demo` to verify your own run. See [cost results and assumptions](COSTS.md).

For the optional automated browser check, first generate the default CSV above. Use
Chrome and Node.js with Playwright Core. In PowerShell, run

```powershell
npm install --prefix outputs/web-tools --no-audit --no-fund playwright-core@1.66.0
$env:NODE_PATH = (Resolve-Path outputs/web-tools/node_modules).Path
node tests/demo_browser.cjs
node tests/benchmark_browser.cjs
```

This opens Chrome headlessly in offline mode, checks the interactions and compares
all 288 costs against Python. It saves screenshots under `outputs/v3/`.

The static package can be served under a subdirectory. For an optional local HTTP preview run
`python -m http.server 8000 --bind 127.0.0.1 --directory demo` and visit http://127.0.0.1:8000/.
Only the contents of `demo/` belong in a static deployment.

### Optional CPU check of the two images

The following development commands need Git access, Python with NumPy and Pillow, and Node.js with npm.
The model stays under ignored `outputs/`. This step is unnecessary for presenting.

```bash
git fetch origin member-1-training
python -c "from pathlib import Path; Path('outputs').mkdir(exist_ok=True)"
git archive --format=zip --output=outputs/demo-training.zip bd93eed3d8795cd4e7fb660af8e867f08827dc79 models/model_fp32.onnx src/preprocessing.py src/patch_extraction.py src/__init__.py
python -m zipfile -e outputs/demo-training.zip outputs/demo-training
npm install --prefix outputs/demo-training --ignore-scripts --no-audit --no-fund onnxruntime-node@1.31.1
python -m scripts.score_demo outputs/demo-training
```

Compare the printed logits and normalized crop boxes to the recorded file. Allow small CPU floating-point differences.
The tested setup used Windows x64 and Node 24. Other platforms may require the ONNX Runtime
native package installation step for their architecture.
