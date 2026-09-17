from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import rasterio
import torch
from torch import nn

from audit_dataset import sha256
from src import data as data_mod
from src import metrics as metrics_mod
from src import model as model_mod


def load_sample(
    root: Path, records: list[dict], stats: data_mod.NormalizationStats,
    patch_size: int, per_scene: int, seed: int, assume_zero_background: bool,
) -> list[dict]:
    patches = []
    for record in records:
        digest = hashlib.sha256(f"{seed}:{record['scene_id']}".encode()).digest()
        rng = np.random.default_rng(int.from_bytes(digest[:8], "big"))
        height, width = record["shape"]
        grid = [(r, c) for r in data_mod.patch_starts(height, patch_size, patch_size)
                for c in data_mod.patch_starts(width, patch_size, patch_size)]
        indices = rng.choice(len(grid), size=min(per_scene, len(grid)), replace=False)
        coordinates = [grid[int(i)] for i in indices]
        for patch in data_mod.iter_patches(
            root / record["image"], root / record["mask"], patch_size, patch_size,
            stats, assume_zero_background, coordinates,
        ):
            patch["scene_id"] = record["scene_id"]
            patches.append(patch)
    return patches


def stack(batch: list[dict]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    images, labels, valid = (
        torch.from_numpy(np.stack([p[key] for p in batch])[:, None])
        for key in ("image", "label", "valid_mask")
    )
    return images, labels, valid


def masked_loss(logits: torch.Tensor, labels: torch.Tensor, valid: torch.Tensor,
                pos_weight: torch.Tensor | None = None) -> torch.Tensor:
    if logits.shape != labels.shape or labels.shape != valid.shape:
        raise ValueError("Loss tensor shapes must match")
    if valid.sum().item() == 0:
        raise ValueError("Batch has no valid pixels")
    loss = nn.functional.binary_cross_entropy_with_logits(
        logits, labels, reduction="none", pos_weight=pos_weight)
    return (loss * valid).sum() / valid.sum()


def positive_weight(train: list[dict]) -> torch.Tensor:
    positives = sum(float((p["label"] * p["valid_mask"]).sum()) for p in train)
    valid_total = sum(float(p["valid_mask"].sum()) for p in train)
    if positives <= 0 or valid_total <= 0:
        raise ValueError("No positive labels among valid pixels")
    rate = positives / valid_total
    if not np.isfinite(rate) or rate >= 1.0:
        raise ValueError("Degenerate positive rate")
    return torch.tensor([float(np.clip((1.0 - rate) / rate, 1.0, 250.0))])


def evaluate(model: nn.Module, patches: list[dict], batch_size: int,
             pos_weight: torch.Tensor | None = None) -> dict:
    model.eval()
    scene_counts: dict[str, metrics_mod.ConfusionCounts] = {}
    total_loss = 0.0
    total_pixels = 0
    with torch.no_grad():
        for start in range(0, len(patches), batch_size):
            batch = patches[start:start + batch_size]
            images, labels, valid = stack(batch)
            logits = model(images)
            n = int(valid.sum().item())
            total_loss += float(masked_loss(logits, labels, valid, pos_weight).item()) * n
            total_pixels += n
            preds = (torch.sigmoid(logits) >= 0.5).float()
            for index, patch in enumerate(batch):
                scene = patch["scene_id"]
                counts = metrics_mod.compute_confusion(preds[index], labels[index], valid[index])
                scene_counts[scene] = metrics_mod.accumulate(
                    scene_counts.get(scene, metrics_mod.ConfusionCounts(0, 0, 0, 0)), counts)
    overall_counts = metrics_mod.ConfusionCounts(0, 0, 0, 0)
    for counts in scene_counts.values():
        overall_counts = metrics_mod.accumulate(overall_counts, counts)
    if not total_pixels:
        raise ValueError("Evaluation has no valid pixels")
    return {
        "loss": total_loss / total_pixels,
        "counts": asdict(overall_counts),
        "metrics": asdict(metrics_mod.confusion_to_metrics(overall_counts)),
        "per_scene": {scene: {"counts": asdict(c),
                              "metrics": asdict(metrics_mod.confusion_to_metrics(c))}
                      for scene, c in scene_counts.items()},
        "scope": "uniform sampled non-overlapping validation tiles; not full-scene metrics",
    }


def verify_files(root: Path, records: list[dict]) -> None:
    for record in records:
        for kind in ("image", "mask"):
            path = (root / record[kind]).resolve()
            if not path.is_relative_to(root.resolve()):
                raise ValueError("Dataset path must stay inside dataset root")
            if sha256(path) != record[f"{kind}_sha256"]:
                raise ValueError(f"Dataset checksum mismatch: {path}")


def source_hashes() -> dict[str, str]:
    root = Path(__file__).resolve().parent
    files = [root / "train.py", root / "audit_dataset.py", root / "pyproject.toml",
             root / "uv.lock", *sorted((root / "src").glob("*.py"))]
    return {str(p.relative_to(root)): sha256(p) for p in files}


def save_json(path: Path, value: dict) -> None:
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/raw/zenodo-4672426"))
    parser.add_argument("--audit", type=Path, default=Path("data/audit.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--patch-size", type=int, default=128)
    parser.add_argument("--patches-per-scene", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--base-channels", type=int, default=4)
    parser.add_argument("--assume-zero-background", action="store_true")
    args = parser.parse_args()
    if not args.assume_zero_background:
        parser.error("Unverified mask semantics: smoke run requires --assume-zero-background")
    if min(args.epochs, args.batch_size, args.patch_size, args.patches_per_scene,
           args.base_channels) <= 0 or args.patch_size % 8 or args.patch_size < 16:
        parser.error("Require positive sizes and patch size >=16 divisible by 8")
    if not np.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("Learning rate must be finite and positive")
    model_mod.set_seed(args.seed)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    started = time.monotonic()
    audit = json.loads(args.audit.read_text())
    split = data_mod.split_scenes(
        audit["records"], val_groups=["20190908", "20200822"], test_groups=["20181231"])
    if args.output.exists():
        parser.error("Output already exists; choose a new run directory")
    verify_files(args.data, split["train"] + split["val"])
    stats = data_mod.compute_normalization_stats(
        [args.data / r["image"] for r in split["train"]], sample_stride=8)
    train = load_sample(args.data, split["train"], stats, args.patch_size,
                        args.patches_per_scene, args.seed, args.assume_zero_background)
    val = load_sample(args.data, split["val"], stats, args.patch_size,
                      args.patches_per_scene, args.seed, args.assume_zero_background)
    train_positive = sum(float((p["label"] * p["valid_mask"]).sum()) for p in train)
    val_positive = sum(float((p["label"] * p["valid_mask"]).sum()) for p in val)
    if train_positive == 0 or val_positive == 0:
        raise ValueError("Sample contains no positive labels; expand predeclared sampling budget")
    pos_weight = positive_weight(train)
    args.output.mkdir(parents=True, exist_ok=False)
    config = {
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "device": "cpu",
        "python": sys.version,
        "platform": platform.platform(),
        "versions": {"torch": torch.__version__, "numpy": np.__version__,
                     "rasterio": rasterio.__version__, "gdal": rasterio.__gdal_version__},
        "normalization": asdict(stats),
        "splits": {name: [r["scene_id"] for r in rs] for name, rs in split.items()},
        "audit_sha256": hashlib.sha256(args.audit.read_bytes()).hexdigest(),
        "code_sha256": source_hashes(),
        "data_checksums_verified": ["train", "val"],
        "torch_threads": torch.get_num_threads(),
        "sample_coordinates": {name: [{"scene": p["scene_id"], "row": p["row"], "col": p["col"]}
                                      for p in patches] for name, patches in [("train", train),
                                                                             ("val", val)]},
        "positive_pixels": {"train": train_positive, "val": val_positive},
        "pos_weight": float(pos_weight.item()),
        "limitations": [
            "SMOKE ONLY: zero nodata assumed background; creator confirmation outstanding",
            "Date-disjoint is not verified event-disjoint or geographically independent",
            "Uniform tile subset, not full-scene evaluation; no novelty or accuracy claim",
            "No held-out test inference, lookalike labels or external-region evaluation",
            "Single seed, tiny model, unweighted BCE; not tuned or converged",
        ],
    }
    save_json(args.output / "config.json", config)
    model = model_mod.UNet(in_channels=1, base_channels=args.base_channels)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    history = []
    rng = np.random.default_rng(args.seed)
    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        total_pixels = 0
        order = rng.permutation(len(train))
        for start in range(0, len(train), args.batch_size):
            batch = [train[int(i)] for i in order[start:start + args.batch_size]]
            images, labels, valid = stack(batch)
            optimizer.zero_grad()
            loss = masked_loss(model(images), labels, valid, pos_weight)
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss")
            loss.backward()
            optimizer.step()
            n = int(valid.sum().item())
            total_loss += float(loss.item()) * n
            total_pixels += n
        validation = evaluate(model, val, args.batch_size, pos_weight)
        entry = {"epoch": epoch + 1, "train_loss": total_loss / total_pixels,
                 "validation": validation}
        history.append(entry)
        print(json.dumps(entry), flush=True)
    torch.save({"model": model.state_dict(), "normalization": asdict(stats),
                "base_channels": args.base_channels, "pos_weight": float(pos_weight.item())},
               args.output / "model.pt")
    save_json(args.output / "results.json", {
        "history": history,
        "elapsed_seconds": time.monotonic() - started,
        "parameters": sum(p.numel() for p in model.parameters()),
        "test_evaluated": False,
        "all_background_validation": {
            "iou": 0.0, "recall": 0.0,
            "accuracy": 1 - val_positive / sum(float(p["valid_mask"].sum()) for p in val),
        },
        "limitations": config["limitations"],
    })


if __name__ == "__main__":
    main()
