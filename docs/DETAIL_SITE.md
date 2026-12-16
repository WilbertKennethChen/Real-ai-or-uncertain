# FrameCheck · live screening

Serve demo over localhost or HTTPS with a recent Chrome or Edge browser. All the
files needed by the detector are local. No browser plugins, image API or GPU
are required. Do not open index.html through a file URL.

```powershell
python -m http.server 8000 --bind 127.0.0.1 --directory demo
```

Open http://127.0.0.1:8000/. Drop one or more still JPEG, PNG or WebP images
(up to 20 MB and 25 megapixels each). Review items in the same tab using the
Review queue link. Marking a case reviewed acknowledges it. It does not alter
the score. Reopen it on Detector. Removing a result, reloading or closing the
tab discards it. There is no shared case database or upload service.

The only site files for deployment are index.html, screen.css, screen.js,
detail-worker.js and engine/ under demo. Use index.html at the root. The
historical RGB replay assets, benchmark scripts and older tests are unrelated
to the new detector. Public hosting makes the model downloadable.

## Model and decision rule

Source [main b966c58](https://github.com/WilbertKennethChen/Real-ai-or-uncertain/tree/b966c586a56a4d0931d24d0600540b323bf6c460).
The attached model matches models/detail/detail_mixed.onnx. The worker
verifies SHA-256 before loading. It ports src/detail.py, src/preprocessing.py
and src/detail_model.py. One native chroma inconsistency map produces one
logit. The browser uses its raw sigmoid without Platt scaling. The orange
overlay shows the positive median residual in 16-pixel blocks. The ring points
to one block with the largest density. It is not a predicted mask, causal
attribution or evidence of a particular generator.

The requested UI thresholds supersede the experimental review band on main
only for this demo. Below 10% show REAL. Above 80% show AI Generated/Edited.
From 10% through 80% inclusive append Review Needed to the binary prediction
(REAL below 50%, AI Generated/Edited otherwise). Compare before rounding.
These cutoffs have no measured accuracy guarantee. Predictions are advisory.

See [the model card](https://github.com/WilbertKennethChen/Real-ai-or-uncertain/blob/b966c586a56a4d0931d24d0600540b323bf6c460/docs/MODEL_CARD.md).
The 93.97% balanced accuracy is for the original 116 validation images at
the binary cutoff. JPEG quality 75 erased the signal and half-size resizing
reduced performance to 49.14%. The study did not test fully generated images.
A flat map can yield a very low score even for an edit. Check provenance
independently. Use original, unmodified files. Browser decoders, color profiles
and transparency handling can change individual pixels relative to Pillow.

## Verify

With the main commit fetched, use Python with Pillow and NumPy and Node with
Chrome. The checks below use synthetic files and native ONNX Runtime.
Keep the localhost server running in another terminal.

```powershell
npm install --prefix outputs/web-tools --ignore-scripts --no-audit --no-fund playwright-core@1.66.0 onnxruntime-node@1.31.1
$env:NODE_PATH = (Resolve-Path outputs/web-tools/node_modules).Path
python tests/detail_controls.py
node tests/detail_site.cjs http://127.0.0.1:8000/
```

Controls cover software parity, not generalization. Browser runtime assets
are from onnxruntime-web 1.22.0 (MIT, see engine/LICENSE.txt). The standalone
WASM build uses one thread. Its matching SIMD module is served as .js instead
of .mjs to avoid an invalid MIME type on Windows Python servers.
