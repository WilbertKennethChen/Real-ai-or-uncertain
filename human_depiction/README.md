# Lightweight Human Depiction Classifier

An offline CS4602 project component for classifying one caller-supplied human-like subject box. It returns `physical`, `depicted` or `uncertain`. Physical refers to a person who was present when the scene was captured. Depicted covers two-dimensional representations such as printed photos, artwork and people shown on screens.

This implementation uses Wake Vision MobileNetV2 0.25 as an exploratory baseline. Wake Vision scores whether **any** physical person appears in its input. Here, its `no person` output is used as a depiction score for a supplied human-like box. A physical person within the expanded crop can affect a nearby depiction's result. Keep the score and abstention behavior under evaluation before connecting the component to a privacy decision. [Wake Vision model zoo](https://wakevision.ai/) · [Upstream repository and license](https://github.com/harvard-edge/Wake_Vision)

## Get started

From the repository root with Python 3.12 in a virtual environment:

```bash
python -m pip install -r human_depiction/requirements.txt
python -m human_depiction.predict --fetch-model
python -m human_depiction.predict --image photo.jpg --bbox 120 40 265 390
python -m unittest discover -s human_depiction/tests -v
```

The setup command downloads the official INT8 model and verifies its SHA-256. After installation and model setup, inference requires only local files and CPU. Specify `--bbox` more than once to classify multiple targets from a scene. Coordinates are `x1 y1 x2 y2` in pixels **after EXIF orientation is applied**. The right and bottom coordinates are exclusive.

```python
from human_depiction.predict import Classifier, read_rgb

classifier = Classifier(threads=1)
result = classifier.predict(read_rgb("photo.jpg"), [120, 40, 265, 390])
```

The callable also accepts a correctly oriented `uint8` RGB NumPy array. With OpenCV, convert BGR to RGB before calling it. Pass `known_out_of_scope=True` for a candidate already identified as an ambiguous type such as a mirror reflection or mannequin.

An example result with an illustrative score:

```json
{
  "bbox_xyxy": [120.0, 40.0, 265.0, 390.0],
  "label": "depicted",
  "p_depicted": 0.97265625,
  "model_version": "wake-vision-quality-mobilenetv2-025",
  "reason": null
}
```

The output retains the supplied coordinates. A score at or below 0.30 returns `physical`, and a score at or above 0.90 returns `depicted`. Scores in between return `uncertain`. Invalid, rejected and failed predictions return `uncertain` with a null score and a reason code. Treat these scores as uncalibrated. Route `uncertain` and missing candidates for downstream review.

## Preprocessing and model contract

The default policy expands the clipped box by 1.5×, clips it to the image, and letterboxes the resulting crop to 224 × 224 RGB. The model consumes raw RGB bytes and returns two softmax scores. The loader verifies the UINT8 input and output tensors and their quantization parameters from [model metadata](models/metadata.json). The Wake Vision class order is `no person` then `person`. The packaged Keras Quickstart model has floating-point inputs and uses MobileNetV2 normalization. [Wake Vision Quickstart](https://github.com/harvard-edge/Wake_Vision_Quickstart)

To compare with the Quickstart's resize-short-side and center-crop recipe, run the same box with `--resize official-center`. Add `--whole-image --resize official-center` for a scene-level control in place of `--bbox`. Use `--config` to load a saved [policy](config.json), including thresholds and any validated minimum target size. The default minimum size is unset.

## Data and evaluation

1. Copy [the manifest header](data/manifest.csv) to a local manifest. Add 100–200 manually verified diagnostic targets, including scenes with both kinds of subject. Enter one row per target and set `review_status` to `verified` only after checking the crop and surrounding image.
2. Give each target a unique `subject_id`. Share `image_id` for boxes from the same image. Use a common `group_id` across connected images that share a capture session, person, or poster/portrait source. Keep each group in one split. Image paths are relative to the manifest directory unless absolute. Record local permission or source license in `license`.
3. Use `physical` or `depicted` in `label`, and values such as `person`, `print`, `screen`, `art`, or `flat_cutout` in `subtype`. Enter `0`, `1`, or `unknown` for `occluded`, `truncated`, and `mixed_scene`. The realistic-depiction metric uses `print`, `screen`, and `flat_cutout`.
4. Use `pilot` and `validation` for development. Freeze the policy before using the locked, newly captured `acceptance` split. Keep the split manifest private if it references permissioned photos. Check near-duplicates across splits before freezing the data.

```bash
python -m human_depiction.evaluate path/to/manifest.csv --split pilot --resize official-center
python -m human_depiction.evaluate path/to/manifest.csv --split pilot --sweep --output pilot.json
python -m human_depiction.evaluate path/to/manifest.csv --split acceptance --config frozen-policy.json
python -m human_depiction.benchmark --image photo.jpg --bbox 120 40 265 390 --threads 1 --runs 200
```

Evaluation reports the three-way and forced-binary confusion matrices, coverage, definitive recall, unsafe exemptions, per-subtype results, score calibration diagnostics, and unscored reasons. The unsafe-exemption denominator is all verified physical subjects. The forced-binary metrics use scored subjects and report the count of unscored examples separately. Benchmark latency includes crop preparation and inference with an already-loaded image.

## Audit Open Images candidates

Use the original bounding-box CSVs and the official boxable-class descriptions. The script keeps the selected Open Images split and writes normalized coordinates, source class IDs, depiction candidates and a reproducible random review sample. Review flags and convert coordinates to oriented-image pixels before adding verified subjects to an evaluation manifest. Manually verify subtype and image reuse permissions for selected records. [Open Images V7 downloads and annotation format](https://storage.googleapis.com/openimages/web/download_v7.html)

```bash
python -m human_depiction.prepare_data validation-annotations-bbox.csv oidv7-class-descriptions-boxable.csv --open-images-split validation --output oi-candidates.csv --review-sample oi-review.csv
```

See the [implementation and evaluation report](reports/acceptance.md) for measurements and outstanding acceptance checks.

### Reproduce the public exploratory run

The reviewed sample uses Open Images validation photos. It includes 123 targets across 108 images, with seven manually paired mixed scenes. The fetch command uses the official image mirror and saves only the manifest's images under `human_depiction/local/`. [Open Images dataset download instructions](https://github.com/openimages/dataset#download-images)

```bash
python -m human_depiction.fetch_review_images
python -m human_depiction.evaluate human_depiction/data/open_images_review.csv --split pilot --output public-letterbox.json
python -m human_depiction.evaluate human_depiction/data/open_images_review.csv --split pilot --resize official-center --output public-center.json
```

## Adapt and quantize with reviewed training data

The public review exposed missed realistic depictions and mixed-scene failures. Once you have a manifest with verified, independent `train` and `validation` groups, use the Wake Vision Quickstart checkpoint and the same crop policy as inference. Keep the public review and the locked acceptance images outside the training set.

```bash
python -m pip install -r human_depiction/requirements-train.txt
python -m human_depiction.train --fetch-checkpoint
python -m human_depiction.train --manifest path/to/manifest.csv --output human_depiction/local/adapted.keras
python -m human_depiction.export --keras-model human_depiction/local/adapted.keras --manifest path/to/manifest.csv --version depiction-v1-candidate --output human_depiction/local/adapted.tflite
```

Head training freezes the pretrained features. If validation justifies partial fine-tuning, reserve epochs using `--epochs 15 --fine-tune-epochs 5`. The implementation selects the checkpoint with the better validation loss and retains the float model and training record. Quantization uses verified training crops from both classes and compares float and INT8 scores and decisions on validation. Inspect the quantization report before freezing a policy.

To use an exported model, supply both `--model human_depiction/local/adapted.tflite` and `--metadata human_depiction/local/adapted.metadata.json` to prediction, evaluation or benchmarking. Supply the same crop geometry in `--config` as used for training, with thresholds selected on development data.
