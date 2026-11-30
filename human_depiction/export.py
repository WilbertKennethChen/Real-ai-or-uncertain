"""Export the adapted model to INT8 LiteRT and check quantization on validation."""

import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .evaluate import LABELS, build_report, load_manifest
from .model import QuantizedClassifier, tensor_contract
from .predict import CropPolicy
from .train import prepare_subject


def representative_subjects(subjects, seed, per_label):
    by_label = defaultdict(list)
    for subject in subjects:
        by_label[subject.label].append(subject)
    rng = random.Random(seed)
    return [
        subject for label in LABELS
        for subject in rng.sample(by_label[label], min(per_label, len(by_label[label])))
    ]


def metadata_for(content, model_version, filename, provenance, policy):
    from ai_edge_litert.interpreter import Interpreter

    metadata = {
        "model_version": model_version, "filename": filename, "sha256": hashlib.sha256(content).hexdigest(),
        "input_domain": "rgb_0_255", "output_kind": "sigmoid", "training_model_sha256": provenance,
        "crop": {field: getattr(policy, field) for field in ("expansion", "resize", "padding_rgb")},
    }
    interpreter = Interpreter(model_content=content, num_threads=1)
    interpreter.allocate_tensors()
    for direction, getter in (("input", interpreter.get_input_details), ("output", interpreter.get_output_details)):
        detail, = getter()
        shape, dtype, quantization = tensor_contract(detail)
        for field, value in (("shape", shape), ("dtype", dtype), ("quantization", quantization)):
            metadata[f"{direction}_{field}"] = value
    return metadata


def export(args):
    import keras
    import tensorflow as tf

    log = json.loads(args.keras_model.with_suffix(".training.json").read_text(encoding="utf-8"))
    if hashlib.sha256(args.keras_model.read_bytes()).hexdigest() != log["model_sha256"]:
        raise ValueError("Float model does not match its training log")
    policy = CropPolicy(**log["policy"])
    training = load_manifest(args.manifest, "train")
    validation = load_manifest(args.manifest, "validation")
    calibration = representative_subjects(training, log["seed"], args.calibration_per_label)
    model = keras.models.load_model(args.keras_model, compile=False)

    def representative_data():
        for subject in calibration:
            yield [prepare_subject(subject, policy)[None]]

    with TemporaryDirectory() as directory:
        model.export(directory, verbose=False)
        converter = tf.lite.TFLiteConverter.from_saved_model(directory)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        converter.representative_dataset = representative_data
        converter.inference_input_type = tf.uint8
        converter.inference_output_type = tf.uint8
        content = converter.convert()

    metadata = metadata_for(content, args.version, args.output.name, log["model_sha256"], policy)
    with TemporaryDirectory() as directory:
        temporary_model = Path(directory) / "model.tflite"
        temporary_model.write_bytes(content)
        quantized = QuantizedClassifier(temporary_model, 1, metadata)
        float_scores, quantized_scores = [], []
        for subject in validation:
            crop = prepare_subject(subject, policy)
            score = float(model(crop[None], training=False).numpy().item())
            float_scores.append((subject, score, None))
            quantized_scores.append((subject, quantized.depiction_score(crop), None))
    differences = [abs(a[1] - b[1]) for a, b in zip(float_scores, quantized_scores)]
    report = {
        "n_calibration": len(calibration), "n_validation": len(validation),
        "score_mae": float(np.mean(differences)), "score_max_delta": max(differences),
        "decision_disagreements": sum(
            policy.decision(a[1]) != policy.decision(b[1]) for a, b in zip(float_scores, quantized_scores)
        ),
        "float": build_report(float_scores, policy), "int8": build_report(quantized_scores, policy),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(content)
    args.output.with_suffix(".metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    args.output.with_suffix(".quantization.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Float vs. INT8 decision changes on validation: {report['decision_disagreements']}/{len(validation)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--keras-model", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--version", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--calibration-per-label", type=int, default=50)
    args = parser.parse_args()
    if args.output.suffix != ".tflite" or args.calibration_per_label < 1 or not args.version.strip():
        parser.error("Use a .tflite output, a model version and a positive calibration count")
    if any(args.output.with_suffix(ext).exists() for ext in (".tflite", ".metadata.json", ".quantization.json")):
        parser.error("Choose a new output path")
    try:
        export(args)
    except (OSError, ImportError, KeyError, RuntimeError, TypeError, ValueError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
