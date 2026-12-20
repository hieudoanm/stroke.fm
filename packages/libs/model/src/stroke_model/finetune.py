"""Supervised fine-tuning and participant-disjoint validation for stroke cohorts."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .checkpointing import load_checkpoint
from .config import get_preset
from .evaluation import (
    aggregate_classification,
    aggregate_regression,
    classification_metrics,
    regression_metrics,
)
from .finetune_data import (
    SupervisedWindowDataset,
    classification_labels,
    collate_supervised,
    covariate_normalization,
    load_manifest,
    participant_folds,
    participant_holdout,
    rows_subset,
    stratified_participant_folds,
    stratified_participant_holdout,
    stratified_train_validation_split,
    train_validation_split,
)
from .heads import StrokeOutcomeHead
from .model import StrokeBrainFoundationModel

LOGGER = logging.getLogger(__name__)


class FineTuningModel(nn.Module):
    """Foundation encoder plus a covariate-aware supervised outcome head."""

    def __init__(
        self,
        backbone: StrokeBrainFoundationModel,
        *,
        covariate_dim: int,
        output_dim: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.head = StrokeOutcomeHead(
            backbone.config.embed_dim,
            output_dim,
            covariate_dim=covariate_dim,
            dropout=dropout,
        )

    def forward(self, window: torch.Tensor, covariates: torch.Tensor) -> torch.Tensor:
        tokens = self.backbone.encode(window)
        return self.head(tokens, covariates)


def freeze_backbone(model: FineTuningModel) -> None:
    for parameter in model.backbone.parameters():
        parameter.requires_grad = False
    for parameter in model.head.parameters():
        parameter.requires_grad = True


def synthetic_manifest(output_root: Path, *, task_type: str) -> dict[str, Any]:
    """Write a small synthetic cohort manifest for end-to-end CI validation."""
    root = output_root / "synthetic-cohort"
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(33)
    names = ["age", "sex=F", "baseline", "lesion_volume_ml"]
    rows = []
    for participant in range(12):
        tensor = root / f"sub-{participant:02d}.npz"
        signal = rng.normal(size=(8, 128, 16)).astype(np.float32)
        effect = (participant - 5.5) / 10.0
        signal[:, :32] += effect
        np.savez_compressed(tensor, windows=signal)
        covariates = {
            "age": 45.0 + participant,
            "sex=F": float(participant % 2),
            "baseline": 20.0 + participant,
            "lesion_volume_ml": float(participant * 2.5),
        }
        continuous = effect * 8.0 + float(participant % 2)
        target: float | str = continuous
        if task_type == "classification":
            target = "severe" if continuous > 0 else "mild"
        rows.append(
            {
                "tensor_path": str(tensor),
                "sidecar_path": str(tensor.with_suffix(".json")),
                "dataset_id": "synthetic",
                "participant_id": f"sub-{participant:02d}",
                "session": "pre",
                "task": "rest",
                "run": "1",
                "target": target,
                "covariates": covariates,
            }
        )
    return {
        "format": "stroke-fm-cohort-manifest-v1",
        "dataset_id": "synthetic",
        "experiment": f"synthetic-{task_type}",
        "task_type": task_type,
        "covariate_names": names,
        "rows": rows,
    }


def make_loader(
    rows: list[dict[str, Any]],
    *,
    covariate_names: list[str],
    task_type: str,
    labels: dict[str, int],
    mean: np.ndarray,
    std: np.ndarray,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
) -> DataLoader:
    dataset = SupervisedWindowDataset(
        rows,
        covariate_names=covariate_names,
        task_type=task_type,
        labels=labels,
        covariate_mean=mean,
        covariate_std=std,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_supervised,
    )


def forward_target_loss(
    model: FineTuningModel,
    batch: dict[str, Any],
    *,
    task_type: str,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    window = batch["window"].to(device)
    covariates = batch["covariates"].to(device)
    target = batch["target"].to(device)
    prediction = model(window, covariates)
    if task_type == "classification":
        loss = torch.nn.functional.cross_entropy(prediction, target)
    else:
        loss = torch.nn.functional.mse_loss(prediction.squeeze(-1), target.float())
    return prediction, target, loss


def evaluate(
    model: FineTuningModel,
    loader: DataLoader,
    *,
    task_type: str,
    label_names: list[str],
    device: torch.device,
) -> tuple[dict[str, Any], list[dict[str, Any]], float]:
    model.eval()
    records: list[dict[str, Any]] = []
    losses: list[float] = []
    with torch.no_grad():
        for batch in loader:
            prediction, target, loss = forward_target_loss(
                model, batch, task_type=task_type, device=device
            )
            losses.append(float(loss.detach().cpu()))
            if task_type == "classification":
                probabilities = torch.softmax(prediction, dim=-1).cpu().numpy()
                for index in range(len(batch["target"])):
                    records.append(
                        {
                            "scan_index": int(batch["scan_index"][index]),
                            "participant_id": batch["participant_id"][index],
                            "target": int(target[index].cpu()),
                            "probabilities": probabilities[index],
                        }
                    )
            else:
                values = prediction.squeeze(-1).cpu().numpy()
                for index in range(len(batch["target"])):
                    records.append(
                        {
                            "scan_index": int(batch["scan_index"][index]),
                            "participant_id": batch["participant_id"][index],
                            "target": float(target[index].cpu()),
                            "prediction": float(values[index]),
                        }
                    )
    if task_type == "classification":
        targets, probabilities, rows = aggregate_classification(records)
        metrics = classification_metrics(targets, probabilities, label_names)
    else:
        targets, predictions, rows = aggregate_regression(records)
        metrics = regression_metrics(targets, predictions)
    return metrics, rows, float(np.mean(losses)) if losses else float("nan")


def write_predictions(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    scalar_rows = []
    for row in rows:
        item = dict(row)
        if isinstance(item.get("probability"), list):
            item["probability"] = json.dumps(item["probability"])
        scalar_rows.append(item)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(scalar_rows[0]))
        writer.writeheader()
        writer.writerows(scalar_rows)


def train_supervised(args: argparse.Namespace) -> dict[str, Any]:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    if args.synthetic:
        manifest = synthetic_manifest(output_root, task_type=args.task_type)
    else:
        if not args.manifest:
            raise ValueError("--manifest is required unless --synthetic is used")
        manifest = load_manifest(args.manifest)
    task_type = args.task_type or manifest.get("task_type") or "regression"
    rows = list(manifest.get("rows") or [])
    if len(rows) < 3:
        raise ValueError("at least three scans/participants are required")
    covariate_names = list(manifest.get("covariate_names") or [])
    labels = classification_labels(rows) if task_type == "classification" else {}
    label_names = sorted(labels, key=labels.get) if labels else []
    if args.fold is not None:
        fold_builder = (
            stratified_participant_folds if task_type == "classification" else participant_folds
        )
        folds = fold_builder(rows, folds=args.folds, seed=args.seed)
        split = folds[args.fold]
        val_fraction = args.val_fraction
        # Re-split the training participants into train/validation while keeping the outer test intact.
        train_pool = rows_subset(rows, split["train"])
        validation_splitter = (
            stratified_train_validation_split
            if task_type == "classification"
            else train_validation_split
        )
        nested = validation_splitter(train_pool, val_fraction=val_fraction, seed=args.seed)
        train_rows = rows_subset(train_pool, nested["train"])
        val_rows = rows_subset(train_pool, nested["val"])
        test_rows = rows_subset(rows, split["test"])
    else:
        holdout_builder = (
            stratified_participant_holdout if task_type == "classification" else participant_holdout
        )
        indices = holdout_builder(
            rows,
            val_fraction=args.val_fraction,
            test_fraction=args.test_fraction,
            seed=args.seed,
        )
        train_rows = rows_subset(rows, indices["train"])
        val_rows = rows_subset(rows, indices["val"])
        test_rows = rows_subset(rows, indices["test"])
    mean, std = covariate_normalization(train_rows, covariate_names)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    if args.checkpoint:
        backbone, checkpoint_metadata = load_checkpoint(args.checkpoint, map_location=device)
        backbone = backbone.to(device)
    else:
        backbone = StrokeBrainFoundationModel(get_preset(args.model_config)).to(device)
        checkpoint_metadata = {}
    output_dim = len(labels) if task_type == "classification" else 1
    model = FineTuningModel(
        backbone,
        covariate_dim=len(covariate_names),
        output_dim=output_dim,
        dropout=args.dropout,
    ).to(device)
    if args.freeze_encoder:
        freeze_backbone(model)
    train_loader = make_loader(
        train_rows,
        covariate_names=covariate_names,
        task_type=task_type,
        labels=labels,
        mean=mean,
        std=std,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
    )
    val_loader = make_loader(
        val_rows,
        covariate_names=covariate_names,
        task_type=task_type,
        labels=labels,
        mean=mean,
        std=std,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )
    test_loader = make_loader(
        test_rows,
        covariate_names=covariate_names,
        task_type=task_type,
        labels=labels,
        mean=mean,
        std=std,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )
    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    history = []
    best_metric: float | None = None
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = -1
    stale = 0
    started = time.time()
    higher_is_better = task_type == "classification"
    for epoch in range(args.epochs):
        model.train()
        train_losses = []
        for batch_index, batch in enumerate(train_loader):
            if args.limit_steps and batch_index >= args.limit_steps:
                break
            _, _, loss = forward_target_loss(model, batch, task_type=task_type, device=device)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                (parameter for parameter in model.parameters() if parameter.requires_grad),
                args.gradient_clip,
            )
            optimizer.step()
            train_losses.append(float(loss.detach().cpu()))
        val_metrics, _, val_loss = evaluate(
            model, val_loader, task_type=task_type, label_names=label_names, device=device
        )
        primary = val_metrics.get("macro_f1") if higher_is_better else val_metrics.get("mae")
        primary = float(primary if primary is not None else val_loss)
        improved = best_metric is None or (
            primary > best_metric if higher_is_better else primary < best_metric
        )
        if improved:
            best_metric = primary
            best_epoch = epoch
            best_state = {
                key: value.detach().cpu().clone() for key, value in model.state_dict().items()
            }
            stale = 0
        else:
            stale += 1
        record = {
            "epoch": epoch,
            "train_loss": float(np.mean(train_losses)) if train_losses else float("nan"),
            "val_loss": val_loss,
            "validation": val_metrics,
        }
        history.append(record)
        LOGGER.info("epoch %d: train %.5f val %.5f", epoch, record["train_loss"], val_loss)
        if args.patience and stale >= args.patience:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    test_metrics, test_prediction_rows, test_loss = evaluate(
        model, test_loader, task_type=task_type, label_names=label_names, device=device
    )
    result = {
        "experiment": manifest.get("experiment"),
        "dataset_id": manifest.get("dataset_id"),
        "task_type": task_type,
        "best_epoch": best_epoch,
        "best_validation_metric": best_metric,
        "validation_scheme": "kfold" if args.fold is not None else "holdout",
        "fold": args.fold,
        "folds": args.folds if args.fold is not None else None,
        "seed": args.seed,
        "validation_metric_direction": "max" if higher_is_better else "min",
        "test_loss": test_loss,
        "test": test_metrics,
        "history": history,
        "participants": {
            "train": sorted({row["participant_id"] for row in train_rows}),
            "val": sorted({row["participant_id"] for row in val_rows}),
            "test": sorted({row["participant_id"] for row in test_rows}),
        },
        "split_strategy": "participant-stratified"
        if task_type == "classification"
        else "participant-random",
        "scan_counts": {
            "train": len(train_rows),
            "val": len(val_rows),
            "test": len(test_rows),
        },
        "covariate_names": covariate_names,
        "label_names": label_names,
        "pretrained_checkpoint": str(args.checkpoint) if args.checkpoint else None,
        "elapsed_seconds": round(time.time() - started, 3),
    }
    (output_root / "metrics.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (output_root / "covariate-normalization.json").write_text(
        json.dumps({"mean": mean.tolist(), "std": std.tolist()}, indent=2) + "\n",
        encoding="utf-8",
    )
    write_predictions(output_root / "test-predictions.csv", test_prediction_rows)
    torch.save(
        {
            "format": "stroke-fm-finetuned-checkpoint-v1",
            "model_state": model.state_dict(),
            "backbone_config": backbone.config.to_dict(),
            "covariate_dim": len(covariate_names),
            "output_dim": output_dim,
            "task_type": task_type,
            "label_names": label_names,
            "pretrained_checkpoint": checkpoint_metadata.get("format"),
        },
        output_root / "finetuned.pt",
    )
    print(json.dumps(result["test"], indent=2, sort_keys=True))
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="stroke-fm-finetune")
    parser.add_argument("--manifest", type=Path, help="cohort manifest from stroke_model.cohorts")
    parser.add_argument("--output-root", type=Path, default=Path("runs/finetune"))
    parser.add_argument("--checkpoint", type=Path, help="pretrained foundation checkpoint")
    parser.add_argument(
        "--model-config",
        choices=["smoke", "xtiny", "tiny", "small", "base", "large"],
        default="smoke",
    )
    parser.add_argument(
        "--task-type", choices=["regression", "classification"], help="override manifest task type"
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--gradient-clip", type=float, default=1.0)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument(
        "--fold", type=int, help="zero-based outer fold; omit for holdout validation"
    )
    parser.add_argument("--patience", type=int, default=0)
    parser.add_argument("--freeze-encoder", action="store_true")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--limit-steps", type=int)
    parser.add_argument("--seed", type=int, default=33)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    torch.manual_seed(args.seed)
    train_supervised(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
