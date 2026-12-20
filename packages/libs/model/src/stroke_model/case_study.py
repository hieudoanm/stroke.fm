"""Longitudinal case-study inference for repeated-session stroke datasets."""

from __future__ import annotations

import argparse
import csv
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .checkpointing import load_checkpoint
from .cohorts import bids_entities
from .config import get_preset
from .model import StrokeBrainFoundationModel

LOGGER = logging.getLogger(__name__)


def finite_or_none(value: float) -> float | None:
    return float(value) if np.isfinite(value) else None


def dataset_npz_files(tensor_root: str | Path, dataset_id: str) -> list[Path]:
    files = []
    for path in sorted(Path(tensor_root).rglob("*.npz")):
        if dataset_id in path.parts or dataset_id in str(path):
            files.append(path)
    return files


@torch.no_grad()
def score_scan(
    model: StrokeBrainFoundationModel,
    path: str | Path,
    *,
    device: torch.device,
    batch_size: int = 4,
) -> dict[str, Any]:
    """Compute mean masked-reconstruction loss and a mean embedding for one tensor file."""
    with np.load(path) as archive:
        windows = np.asarray(archive["windows"], dtype=np.float32)
    losses: list[float] = []
    embeddings: list[np.ndarray] = []
    for start in range(0, len(windows), batch_size):
        batch = torch.from_numpy(windows[start : start + batch_size]).to(device)
        output = model(batch)
        losses.append(float(output["loss"].detach().cpu()))
        embeddings.append(model.embed(batch).mean(dim=0).detach().cpu().numpy())
    embedding = np.mean(np.stack(embeddings), axis=0) if embeddings else np.array([])
    return {
        "loss": float(np.mean(losses)) if losses else float("nan"),
        "embedding": embedding,
        "window_count": int(len(windows)),
    }


def run_case_study(args: argparse.Namespace) -> dict[str, Any]:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    if args.checkpoint:
        model, _ = load_checkpoint(args.checkpoint, map_location=device)
        model = model.to(device)
    else:
        model = StrokeBrainFoundationModel(get_preset(args.model_config)).to(device)
    model.eval()
    rows: list[dict[str, Any]] = []
    embeddings: dict[str, np.ndarray] = {}
    for path in dataset_npz_files(args.tensor_root, args.dataset_id):
        entities = bids_entities(str(path))
        key = f"{entities.get('sub', 'unknown')}__{entities.get('ses', 'unknown')}__{path.stem}"
        try:
            result = score_scan(model, path, device=device, batch_size=args.batch_size)
        except Exception as exc:
            LOGGER.warning("skipping %s: %s", path, exc)
            continue
        row = {
            "dataset_id": args.dataset_id,
            "participant_id": entities.get("sub", ""),
            "session": entities.get("ses", ""),
            "task": entities.get("task", ""),
            "run": entities.get("run", ""),
            "tensor_path": str(path),
            "loss": result["loss"],
            "window_count": result["window_count"],
        }
        rows.append(row)
        embeddings[key] = result["embedding"]
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    if rows:
        with (output_root / "scan-metrics.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    np.savez_compressed(output_root / "embeddings.npz", **embeddings)
    summary = {
        "dataset_id": args.dataset_id,
        "scan_count": len(rows),
        "participant_count": len({row["participant_id"] for row in rows}),
        "session_count": len({(row["participant_id"], row["session"]) for row in rows}),
        "mean_reconstruction_loss": finite_or_none(np.mean([row["loss"] for row in rows]))
        if rows
        else None,
        "note": "single-participant longitudinal case study; not participant-independent validation",
    }
    (output_root / "case-study-summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="stroke-fm-case-study")
    parser.add_argument("--dataset-id", default="ds004498")
    parser.add_argument("--tensor-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument(
        "--model-config",
        choices=["smoke", "xtiny", "tiny", "small", "base", "large"],
        default="base",
    )
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--seed", type=int, default=33)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    run_case_study(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
