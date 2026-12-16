"""Two-stage training pipeline (Stage 1 head-only, Stage 2 partial fine-tuning) for Member 1."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import logging
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from src.model import AuthenticityDetector, build_model
from src.scores import (
    SUBTYPES,
    ScoreRecord,
    aggregate_image_logit,
    write_scores_jsonl,
)


logger = logging.getLogger(__name__)


@dataclass
class TrainConfig:
    """Hyperparameters and run metadata for the two-stage training pipeline."""

    seed: int = 42
    batch_size: int = 32
    stage1_lr: float = 1e-3
    stage1_weight_decay: float = 1e-4
    stage1_max_epochs: int = 5
    stage2_lr: float = 1e-4
    stage2_weight_decay: float = 1e-4
    stage2_max_epochs: int = 20
    stage2_patience: int = 5
    num_workers: int = 0
    pretrained: bool = True
    run_id: str = "dry_run_v1"
    model_version: str = "mobilenetv3_small_v1"
    manifest_version: str = "dummy_v0"
    output_dir: str = "models"


@dataclass(frozen=True)
class ImageViewsSample:
    """One image with its global view and 0..9 local views for image-level eval/export."""

    image_id: str
    group_id: str
    split: str
    label: int
    subtype: str
    global_view: torch.Tensor  # shape (3, 224, 224)
    local_views: list[torch.Tensor]  # each shape (3, 224, 224), length 0..9


class SyntheticViewDataset(Dataset):
    """Synthetic view-level PyTorch Dataset yielding ``(view_tensor, float_label)``."""

    def __init__(
        self,
        num_views: int = 64,
        seed: int = 42,
        image_size: int = 224,
    ) -> None:
        super().__init__()
        generator = torch.Generator().manual_seed(seed)
        self.labels = torch.tensor(
            [float(i % 2) for i in range(num_views)], dtype=torch.float32
        )
        # Slight class-conditional offset so synthetic training makes measurable progress
        noise = torch.randn(num_views, 3, image_size, image_size, generator=generator)
        shift = (self.labels * 2.0 - 1.0).view(-1, 1, 1, 1) * 0.25
        self.views = noise + shift

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.views[index], self.labels[index]


def build_synthetic_image_eval_samples(
    num_images: int = 24,
    seed: int = 1042,
    image_size: int = 224,
) -> list[ImageViewsSample]:
    """Create synthetic image-level validation samples covering all 6 subtypes."""
    rng = random.Random(seed)
    generator = torch.Generator().manual_seed(seed)
    samples: list[ImageViewsSample] = []

    for idx in range(num_images):
        subtype = SUBTYPES[idx % len(SUBTYPES)]
        label = 0 if subtype.startswith("genuine_") else 1
        shift = 0.25 if label == 1 else -0.25
        global_view = torch.randn(3, image_size, image_size, generator=generator) + shift
        num_locals = 0 if idx % 4 == 0 else rng.randint(1, 4)
        local_views = [
            torch.randn(3, image_size, image_size, generator=generator) + shift
            for _ in range(num_locals)
        ]
        samples.append(
            ImageViewsSample(
                image_id=f"synth_val_{idx:04d}",
                group_id=f"synth_grp_{idx // 2:04d}",
                split="val",
                label=label,
                subtype=subtype,
                global_view=global_view,
                local_views=local_views,
            )
        )
    return samples


def seed_everything(seed: int) -> None:
    """Set random seeds across Python, NumPy and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_file_sha256(path: Path | str) -> str:
    """Compute hex SHA-256 digest of a file."""
    hasher = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def compute_balanced_accuracy(
    y_true: Sequence[int],
    y_pred: Sequence[int],
) -> float:
    """Compute binary balanced accuracy = 0.5 * (TPR + TNR)."""
    if len(y_true) != len(y_pred) or not y_true:
        raise ValueError("y_true and y_pred must be non-empty sequences of equal length")

    pos_total = sum(1 for y in y_true if y == 1)
    neg_total = sum(1 for y in y_true if y == 0)
    tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 1)
    tn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 0)

    recalls: list[float] = []
    if pos_total > 0:
        recalls.append(tp / pos_total)
    if neg_total > 0:
        recalls.append(tn / neg_total)
    return sum(recalls) / len(recalls)


def compute_subtype_recalls(
    records: Sequence[ScoreRecord],
    threshold_logit: float = 0.0,
) -> dict[str, dict[str, float | int | None]]:
    """Compute per-subtype recall on image-level max-aggregated logits."""
    by_subtype: dict[str, list[tuple[int, int]]] = {}
    for rec in records:
        image_logit = aggregate_image_logit(rec.global_logit, rec.local_logits)
        pred = 1 if image_logit >= threshold_logit else 0
        by_subtype.setdefault(rec.subtype, []).append((rec.label, pred))

    summary: dict[str, dict[str, float | int | None]] = {}
    for subtype, pairs in sorted(by_subtype.items()):
        correct = sum(1 for yt, yp in pairs if yt == yp)
        total = len(pairs)
        summary[subtype] = {
            "count": total,
            "correct": correct,
            "recall": (correct / total) if total else None,
        }
    return summary


@torch.no_grad()
def evaluate_images(
    model: AuthenticityDetector,
    val_samples: Sequence[ImageViewsSample],
    device: torch.device,
    batch_size: int = 32,
    run_id: str = "eval",
    model_version: str = "mobilenetv3_small_v1",
    manifest_version: str = "dummy_v0",
) -> tuple[float, list[ScoreRecord]]:
    """Score image-level validation samples and compute image-level balanced accuracy.

    Image-level logit uses the v1.0 rule: ``max([global_logit, *local_logits])``.
    """
    was_training = model.training
    model.eval()

    # Flatten all views into one batched forward pass while tracking per-image slices
    all_views: list[torch.Tensor] = []
    slices: list[tuple[int, int]] = []
    cursor = 0
    for sample in val_samples:
        all_views.append(sample.global_view)
        all_views.extend(sample.local_views)
        count = 1 + len(sample.local_views)
        slices.append((cursor, cursor + count))
        cursor += count

    logits_chunks: list[torch.Tensor] = []
    for start in range(0, len(all_views), batch_size):
        batch = torch.stack(all_views[start : start + batch_size]).to(device)
        out = model(batch).squeeze(-1).detach().cpu()
        logits_chunks.append(out)

    all_logits = torch.cat(logits_chunks, dim=0).tolist() if logits_chunks else []

    records: list[ScoreRecord] = []
    y_true: list[int] = []
    y_pred: list[int] = []

    for sample, (start, end) in zip(val_samples, slices):
        view_logits = [float(v) for v in all_logits[start:end]]
        global_logit = view_logits[0]
        local_logits = view_logits[1:]
        image_logit = aggregate_image_logit(global_logit, local_logits)
        records.append(
            ScoreRecord(
                run_id=run_id,
                model_version=model_version,
                manifest_version=manifest_version,
                image_id=sample.image_id,
                group_id=sample.group_id,
                split=sample.split,
                label=sample.label,
                subtype=sample.subtype,
                global_logit=global_logit,
                local_logits=local_logits,
            )
        )
        y_true.append(sample.label)
        y_pred.append(1 if image_logit >= 0.0 else 0)

    if was_training:
        model.train(True)

    bal_acc = compute_balanced_accuracy(y_true, y_pred)
    return bal_acc, records


def save_checkpoint(
    model: AuthenticityDetector,
    checkpoint_path: Path | str,
    config: TrainConfig,
    metrics: dict[str, Any],
    stage: str,
) -> dict[str, Any]:
    """Save checkpoint weights + config, and write its SHA-256 hash and metadata JSON."""
    ckpt_path = Path(checkpoint_path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "stage": stage,
        "model_version": config.model_version,
        "config": asdict(config),
        "metrics": metrics,
        "state_dict": model.state_dict(),
    }
    torch.save(payload, ckpt_path)

    sha256 = compute_file_sha256(ckpt_path)
    sha_path = ckpt_path.with_suffix(ckpt_path.suffix + ".sha256")
    sha_path.write_text(f"{sha256}  {ckpt_path.name}\n", encoding="utf-8")

    meta = {
        "checkpoint": str(ckpt_path),
        "sha256": sha256,
        "stage": stage,
        "model_version": config.model_version,
        "config": asdict(config),
        "metrics": metrics,
    }
    meta_path = ckpt_path.with_name(f"{ckpt_path.stem}_metadata.json")
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def load_checkpoint(
    checkpoint_path: Path | str,
    model: AuthenticityDetector | None = None,
    map_location: str | torch.device = "cpu",
    pretrained: bool = False,
) -> tuple[AuthenticityDetector, dict[str, Any]]:
    """Load a saved checkpoint into ``model`` (or construct a fresh one)."""
    ckpt_path = Path(checkpoint_path)
    payload = torch.load(ckpt_path, map_location=map_location, weights_only=True)
    if model is None:
        model = build_model(pretrained=pretrained, stage=payload.get("stage", "head_only"))
    model.load_state_dict(payload["state_dict"])
    return model, payload


def _train_one_epoch(
    model: AuthenticityDetector,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    model.train(True)
    total_loss = 0.0
    total_samples = 0
    for views, labels in loader:
        views = views.to(device)
        labels = labels.to(device).float().view(-1, 1)

        optimizer.zero_grad(set_to_none=True)
        logits = model(views)
        loss = criterion(logits, labels)
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite training loss encountered: {loss.item()}")
        loss.backward()
        optimizer.step()

        batch_n = views.shape[0]
        total_loss += float(loss.item()) * batch_n
        total_samples += batch_n

    return total_loss / max(total_samples, 1)


def train_stage1_head_only(
    model: AuthenticityDetector,
    train_dataset: Dataset,
    val_samples: Sequence[ImageViewsSample],
    config: TrainConfig,
    device: torch.device,
) -> dict[str, Any]:
    """Stage 1: Head-only training (AdamW lr=1e-3, wd=1e-4, batch=32, max 5 epochs)."""
    model.to(device)
    model.freeze_for_head_only()

    trainable_count = model.count_trainable_parameters()
    if trainable_count != 1025:
        raise RuntimeError(
            f"Stage 1 expects exactly 1,025 trainable parameters, got {trainable_count}"
        )

    loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
    )
    optimizer = torch.optim.AdamW(
        model.trainable_parameters(),
        lr=config.stage1_lr,
        weight_decay=config.stage1_weight_decay,
    )
    criterion = nn.BCEWithLogitsLoss()

    history: list[dict[str, float | int]] = []
    start_time = time.perf_counter()

    best_val_bal_acc, best_epoch, best_state = -1., 0, None
    for epoch in range(1, config.stage1_max_epochs + 1):
        train_loss = _train_one_epoch(model, loader, optimizer, criterion, device)
        val_bal_acc, _ = evaluate_images(
            model,
            val_samples,
            device=device,
            batch_size=config.batch_size,
            run_id=f"{config.run_id}_stage1",
            model_version=f"{config.model_version}_head_only",
            manifest_version=config.manifest_version,
        )
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_balanced_accuracy": val_bal_acc,
            }
        )
        if val_bal_acc > best_val_bal_acc:
            best_val_bal_acc, best_epoch = val_bal_acc, epoch
            best_state = copy.deepcopy(model.state_dict())
        logger.info(
            "[Stage 1] Epoch %d/%d | train_loss=%.4f | val_bal_acc=%.4f",
            epoch,
            config.stage1_max_epochs,
            train_loss,
            val_bal_acc,
        )

    if best_state is None:
        raise ValueError("At least one head-only epoch is required")
    model.load_state_dict(best_state)
    wall_clock_seconds = time.perf_counter() - start_time
    metrics = {
        "best_epoch": best_epoch,
        "best_val_balanced_accuracy": best_val_bal_acc,
        "epochs_trained": len(history),
        "wall_clock_seconds": round(wall_clock_seconds, 4),
        "final_train_loss": history[-1]["train_loss"] if history else None,
        "final_val_balanced_accuracy": (
            history[-1]["val_balanced_accuracy"] if history else None
        ),
        "trainable_parameters": trainable_count,
        "history": history,
    }
    head_ckpt_path = Path(config.output_dir) / "head_only.pth"
    meta = save_checkpoint(model, head_ckpt_path, config, metrics, stage="head_only")
    return meta


def train_stage2_partial_finetune(
    head_only_checkpoint: Path | str,
    train_dataset: Dataset,
    val_samples: Sequence[ImageViewsSample],
    config: TrainConfig,
    device: torch.device,
) -> dict[str, Any]:
    """Stage 2: Load head_only checkpoint, unfreeze features[-3:] + classifier, train with early stopping."""
    model, _ = load_checkpoint(
        head_only_checkpoint,
        map_location=device,
        pretrained=False,
    )
    model.to(device)
    model.unfreeze_for_partial_finetune()

    trainable_count = model.count_trainable_parameters()
    loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
    )
    optimizer = torch.optim.AdamW(
        model.trainable_parameters(),
        lr=config.stage2_lr,
        weight_decay=config.stage2_weight_decay,
    )
    criterion = nn.BCEWithLogitsLoss()

    # Stage 2 can degrade the best frozen head. Keep the pre-update model
    # as epoch zero and use exactly the same validation set for both stages.
    best_val_bal_acc, _ = evaluate_images(
        model, val_samples, device=device, batch_size=config.batch_size
    )
    best_epoch = 0
    best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    epochs_without_improvement = 0
    history: list[dict[str, float | int]] = []
    start_time = time.perf_counter()

    for epoch in range(1, config.stage2_max_epochs + 1):
        train_loss = _train_one_epoch(model, loader, optimizer, criterion, device)
        val_bal_acc, _ = evaluate_images(
            model,
            val_samples,
            device=device,
            batch_size=config.batch_size,
            run_id=f"{config.run_id}_stage2",
            model_version=f"{config.model_version}_partial_finetune",
            manifest_version=config.manifest_version,
        )
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_balanced_accuracy": val_bal_acc,
            }
        )

        if val_bal_acc > best_val_bal_acc:
            best_val_bal_acc = val_bal_acc
            best_epoch = epoch
            best_state_dict = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        logger.info(
            "[Stage 2] Epoch %d/%d | train_loss=%.4f | val_bal_acc=%.4f | best=%.4f (patience %d/%d)",
            epoch,
            config.stage2_max_epochs,
            train_loss,
            val_bal_acc,
            best_val_bal_acc,
            epochs_without_improvement,
            config.stage2_patience,
        )

        if epochs_without_improvement >= config.stage2_patience:
            logger.info(
                "[Stage 2] Early stopping triggered at epoch %d (best epoch %d, val_bal_acc=%.4f)",
                epoch,
                best_epoch,
                best_val_bal_acc,
            )
            break

    wall_clock_seconds = time.perf_counter() - start_time
    model.load_state_dict(best_state_dict)
    if best_epoch == 0:
        model.freeze_for_head_only()

    metrics = {
        "epochs_trained": len(history),
        "best_epoch": best_epoch,
        "best_val_balanced_accuracy": best_val_bal_acc,
        "wall_clock_seconds": round(wall_clock_seconds, 4),
        "early_stopped": len(history) < config.stage2_max_epochs,
        "patience": config.stage2_patience,
        "trainable_parameters": trainable_count,
        "source_head_only_checkpoint": str(head_only_checkpoint),
        "history": history,
    }
    best_ckpt_path = Path(config.output_dir) / "best_model.pth"
    meta = save_checkpoint(
        model, best_ckpt_path, config, metrics, stage=model.stage
    )
    return meta


def run_two_stage_training(
    train_dataset: Dataset,
    val_samples: Sequence[ImageViewsSample],
    config: TrainConfig,
    scores_output_path: Path | str | None = None,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Execute Stage 1 (head-only) followed by Stage 2 (partial fine-tuning)."""
    seed_everything(config.seed)
    run_device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = build_model(pretrained=config.pretrained, stage="head_only")
    stage1_meta = train_stage1_head_only(
        model=model,
        train_dataset=train_dataset,
        val_samples=val_samples,
        config=config,
        device=run_device,
    )
    stage2_meta = train_stage2_partial_finetune(
        head_only_checkpoint=stage1_meta["checkpoint"],
        train_dataset=train_dataset,
        val_samples=val_samples,
        config=config,
        device=run_device,
    )

    exported_scores: str | None = None
    if scores_output_path is not None:
        best_model, _ = load_checkpoint(
            stage2_meta["checkpoint"], map_location=run_device, pretrained=False
        )
        best_model.to(run_device)
        _, records = evaluate_images(
            best_model,
            val_samples,
            device=run_device,
            batch_size=config.batch_size,
            run_id=config.run_id,
            model_version=stage2_meta["sha256"],
            manifest_version=config.manifest_version,
        )
        exported_scores = str(write_scores_jsonl(records, scores_output_path))

    return {
        "device": str(run_device),
        "stage1": stage1_meta,
        "stage2": stage2_meta,
        "scores_jsonl": exported_scores,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Member 1 two-stage MobileNetV3-Small training script."
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--dry-run",
        action="store_true",
        help="Run the full Stage 1 + Stage 2 pipeline on synthetic dummy tensors.",
    )
    mode.add_argument(
        "--manifest",
        type=Path,
        help="Path to Member 2's manifest.csv containing train and val splits.",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("."),
        help="Dataset root directory that manifest relative_path entries resolve against.",
    )
    parser.add_argument(
        "--include-local",
        action="store_true",
        help="Include local grid views for non-edited images during training (default: global-only baseline).",
    )
    parser.add_argument(
        "--sampling-mode",
        choices=("none", "reference", "source_balanced"),
        default="none",
        help="Optional Member 2 SampledViewDataset mode ('none' uses ViewDataset directly).",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=None,
        help="Sampling budget per epoch when --sampling-mode is not 'none' (defaults to len(ViewDataset)).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--stage1-epochs", type=int, default=5)
    parser.add_argument("--stage2-epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--num-dummy-views", type=int, default=64)
    parser.add_argument("--num-dummy-val-images", type=int, default=24)
    parser.add_argument("--run-id", type=str, default=None)
    parser.add_argument("--model-version", type=str, default="mobilenetv3_small_v1")
    parser.add_argument("--manifest-version", type=str, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/training"))
    parser.add_argument(
        "--scores-out",
        type=Path,
        default=None,
        help="Optional path to write best_model validation predictions as scores.jsonl.",
    )
    parser.add_argument(
        "--head-scores-out",
        type=Path,
        default=None,
        help="Optional path to write Stage 1 head_only validation predictions as scores.jsonl.",
    )
    parser.add_argument(
        "--no-pretrained",
        action="store_true",
        help="Initialize backbone without downloading IMAGENET1K_V1 weights.",
    )
    parser.add_argument("--cpu", action="store_true", help="Force CPU execution.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s"
    )
    args = parse_args(argv)

    if args.dry_run:
        run_id = args.run_id or "dry_run_v1"
        manifest_version = args.manifest_version or "dummy_v0"
        train_dataset: Dataset = SyntheticViewDataset(
            num_views=args.num_dummy_views, seed=args.seed
        )
        val_samples = build_synthetic_image_eval_samples(
            num_images=args.num_dummy_val_images, seed=args.seed + 1000
        )
    else:
        from src.dataset import ViewDataset, build_eval_samples
        from src.sampler import SampledViewDataset

        run_id = args.run_id or "paired_baseline_v1"
        manifest_version = args.manifest_version or compute_file_sha256(args.manifest)
        base_dataset = ViewDataset(
            manifest_path=args.manifest,
            root=args.data_root,
            include_local=args.include_local,
        )
        if args.sampling_mode == "none":
            train_dataset = base_dataset
        else:
            budget = args.num_samples or len(base_dataset)
            train_dataset = SampledViewDataset(
                base_dataset,
                num_samples=budget,
                mode=args.sampling_mode,
                seed=args.seed,
            )
            logger.info(
                "Using SampledViewDataset(mode=%s, num_samples=%d): %s",
                args.sampling_mode,
                budget,
                train_dataset.exposure_summary(),
            )
        val_samples = build_eval_samples(
            manifest_path=args.manifest,
            root=args.data_root,
            split="val",
        )
        if not val_samples:
            raise SystemExit(
                f"Manifest {args.manifest} contains no accepted 'val' split images."
            )
        logger.info(
            "Loaded %d training views and %d validation images from %s",
            len(train_dataset),
            len(val_samples),
            args.manifest,
        )

    config = TrainConfig(
        seed=args.seed,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        stage1_max_epochs=args.stage1_epochs,
        stage2_max_epochs=args.stage2_epochs,
        stage2_patience=args.patience,
        pretrained=not args.no_pretrained,
        run_id=run_id,
        model_version=args.model_version,
        manifest_version=manifest_version,
        output_dir=str(args.output_dir),
    )
    device = torch.device("cpu") if args.cpu else None
    result = run_two_stage_training(
        train_dataset=train_dataset,
        val_samples=val_samples,
        config=config,
        scores_output_path=args.scores_out,
        device=device,
    )

    if args.head_scores_out is not None:
        eval_device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        head_model, _ = load_checkpoint(
            result["stage1"]["checkpoint"], map_location=eval_device, pretrained=False
        )
        head_model.to(eval_device)
        _, head_records = evaluate_images(
            head_model,
            val_samples,
            device=eval_device,
            batch_size=config.batch_size,
            run_id=f"{config.run_id}_head_only",
            model_version=result["stage1"]["sha256"],
            manifest_version=config.manifest_version,
        )
        result["head_scores_jsonl"] = str(write_scores_jsonl(head_records, args.head_scores_out))
        result["stage1_subtype_recalls"] = compute_subtype_recalls(head_records)

    if args.scores_out is not None:
        from src.scores import read_scores_jsonl

        best_records = read_scores_jsonl(args.scores_out)
        result["stage2_subtype_recalls"] = compute_subtype_recalls(best_records)

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
