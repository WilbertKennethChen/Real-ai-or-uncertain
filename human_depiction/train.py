"""Adapt the verified Wake Vision Keras checkpoint with reviewed subject crops."""

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from urllib.request import urlopen

import numpy as np

from .evaluate import load_manifest
from .predict import CONFIG, SIZE, crop_subject, load_policy, read_rgb, resize_crop

CHECKPOINT = Path(__file__).with_name("local") / "example_wake_vision_mobilenetv2.keras"
CHECKPOINT_SHA = "a201e31bd895efec1467fbadddc015a029b03c17bcc0785902d6fe1fb8e10cb7"
CHECKPOINT_URL = (
    "https://raw.githubusercontent.com/harvard-edge/Wake_Vision_Quickstart/"
    "6f2cb695a0dcbed618530e4c13632556b0172d88/example_wake_vision_mobilenetv2.keras"
)


def verified_checkpoint(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != CHECKPOINT_SHA:
        raise ValueError("Wake Vision Keras checkpoint checksum mismatch")
    return path


def fetch_checkpoint(path):
    if path.exists():
        return verified_checkpoint(path)
    with urlopen(CHECKPOINT_URL, timeout=30) as response:
        content = response.read(8 * 1024 * 1024)
    if hashlib.sha256(content).hexdigest() != CHECKPOINT_SHA:
        raise ValueError("Downloaded Keras checkpoint checksum mismatch")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def prepare_subject(subject, policy):
    image = read_rgb(subject.path)
    crop, reason = crop_subject(image, subject.box, policy)
    if reason:
        raise ValueError(f"{subject.subject_id}: {reason}")
    return resize_crop(crop, policy).astype(np.float32)


def training_dataset(tf, subjects, policy, batch_size, seed, training=False):
    rng = np.random.default_rng(seed)

    def examples():
        order = rng.permutation(len(subjects)) if training else range(len(subjects))
        for index in order:
            subject = subjects[index]
            image = prepare_subject(subject, policy)
            if training and rng.random() < 0.5:
                image = image[:, ::-1].copy()
            yield image, np.array([subject.label == "depicted"], dtype=np.float32)

    dataset = tf.data.Dataset.from_generator(examples, output_signature=(
        tf.TensorSpec((SIZE, SIZE, 3), tf.float32), tf.TensorSpec((1,), tf.float32)
    ))
    dataset = dataset.apply(tf.data.experimental.assert_cardinality(len(subjects)))
    options = tf.data.Options()
    options.threading.private_threadpool_size = 1
    return dataset.with_options(options).batch(batch_size).prefetch(1)


def build_model(keras, checkpoint):
    original = keras.models.load_model(checkpoint, compile=False)
    features = original.get_layer("global_average_pooling2d").output
    backbone = keras.Model(original.inputs, features, name="wake_vision_features")
    backbone.trainable = False
    rgb = keras.Input((SIZE, SIZE, 3), name="rgb")
    scaled = keras.layers.Rescaling(1 / 127.5, offset=-1.0)(rgb)
    feature_vector = backbone([scaled], training=False)
    score = keras.layers.Dense(1, activation="sigmoid", name="p_depicted")(feature_vector)
    return keras.Model(rgb, score, name="human_depiction"), backbone


def fit(keras, model, train_data, val_data, epochs, rate):
    model.compile(optimizer=keras.optimizers.AdamW(learning_rate=rate),
                  loss=keras.losses.BinaryCrossentropy(),
                  metrics=[keras.metrics.BinaryAccuracy(name="accuracy")])
    stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)
    history = model.fit(train_data, validation_data=val_data, epochs=epochs, callbacks=[stop], shuffle=False, verbose=2)
    return history.history


def train(args):
    import keras
    import tensorflow as tf

    keras.utils.set_random_seed(args.seed)
    tf.config.experimental.enable_op_determinism()
    checkpoint = verified_checkpoint(args.checkpoint)
    policy = load_policy(args.config)
    training = load_manifest(args.manifest, "train")
    validation = load_manifest(args.manifest, "validation")
    train_data = training_dataset(tf, training, policy, args.batch_size, args.seed, training=True)
    val_data = training_dataset(tf, validation, policy, args.batch_size, args.seed)
    model, backbone = build_model(keras, checkpoint)
    history = {"head": fit(keras, model, train_data, val_data, args.epochs, 1e-3)}
    selected_stage = "head"
    if args.fine_tune_epochs:
        head_weights = model.get_weights()
        backbone.trainable = True
        for layer in backbone.layers:
            layer.trainable = (
                layer.name.startswith(("block_15_", "block_16_", "Conv_1"))
                and not isinstance(layer, keras.layers.BatchNormalization)
            )
        history["fine_tune"] = fit(
            keras, model, train_data, val_data, args.fine_tune_epochs, args.fine_tune_learning_rate
        )
        if min(history["fine_tune"]["val_loss"]) < min(history["head"]["val_loss"]):
            selected_stage = "fine_tune"
        else:
            model.set_weights(head_weights)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    model.save(args.output)
    log = {
        "keras": keras.__version__, "tensorflow": tf.__version__, "numpy": np.__version__,
        "checkpoint_sha256": CHECKPOINT_SHA, "policy": asdict(policy), "seed": args.seed,
        "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        "model_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
        "train_subjects": len(training), "validation_subjects": len(validation),
        "batch_size": args.batch_size, "selected_stage": selected_stage, "history": history,
        "head_learning_rate": 1e-3, "fine_tune_learning_rate": args.fine_tune_learning_rate,
    }
    args.output.with_suffix(".training.json").write_text(json.dumps(log, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch-checkpoint", action="store_true")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--fine-tune-epochs", type=int, default=0)
    parser.add_argument("--fine-tune-learning-rate", type=float, default=3e-5)
    args = parser.parse_args()
    try:
        if args.fetch_checkpoint:
            print(fetch_checkpoint(args.checkpoint))
            if args.manifest is None and args.output is None:
                return
        if args.manifest is None or args.output is None or args.output.suffix != ".keras":
            parser.error("Training requires --manifest and a .keras --output")
        if args.output.exists() or args.output.with_suffix(".training.json").exists():
            parser.error("Choose a new output path")
        if not 1 <= args.epochs <= 20 or not 0 <= args.fine_tune_epochs <= 20 - args.epochs:
            parser.error("Use 1–20 total epochs across head training and fine-tuning")
        if args.batch_size < 1 or not 0 <= args.seed < 2**32 or not 1e-5 <= args.fine_tune_learning_rate <= 1e-4:
            parser.error("Use a positive batch size, 32-bit unsigned seed and fine-tuning LR in [1e-5, 1e-4]")
        train(args)
    except (OSError, ImportError, KeyError, RuntimeError, TypeError, ValueError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
