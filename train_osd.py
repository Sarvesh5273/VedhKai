from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from audit_osd import sha256
from src import osd_data, osd_metrics, osd_model


def _pick_train_coordinates(
    raw_mask: np.ndarray,
    patch_size: int,
    per_image: int,
    rng: np.random.Generator,
) -> list[tuple[int, int]]:
    height, width = raw_mask.shape
    grid = [
        (r, c)
        for r in osd_data.patch_starts(height, patch_size, patch_size)
        for c in osd_data.patch_starts(width, patch_size, patch_size)
    ]
    if per_image >= len(grid):
        return list(rng.permutation(len(grid))).copy() and [grid[int(i)] for i in rng.permutation(len(grid))]

    # Separate tiles containing rare foreground classes (Oil=1, Look-alike=2, Ship=3)
    oil_or_rare: list[tuple[int, int]] = []
    other: list[tuple[int, int]] = []
    for r, c in grid:
        tile = raw_mask[r : min(height, r + patch_size), c : min(width, c + patch_size)]
        if np.any((tile == 1) | (tile == 2) | (tile == 3)):
            oil_or_rare.append((r, c))
        else:
            other.append((r, c))

    chosen: list[tuple[int, int]] = []
    n_fg = min(len(oil_or_rare), max(1, per_image - 1)) if oil_or_rare else 0
    if n_fg > 0:
        idx = rng.choice(len(oil_or_rare), size=n_fg, replace=False)
        chosen.extend(oil_or_rare[int(i)] for i in idx)

    need = per_image - len(chosen)
    if need > 0:
        pool = [coord for coord in grid if coord not in set(chosen)]
        idx = rng.choice(len(pool), size=min(need, len(pool)), replace=False)
        chosen.extend(pool[int(i)] for i in idx)
    return chosen


def load_osd_patch_sample(
    root: Path,
    records: list[dict[str, Any]],
    stats: osd_data.OsdNormalizationStats,
    patch_size: int,
    per_image: int,
    seed: int,
    foreground_biased: bool,
) -> list[dict[str, Any]]:
    patches: list[dict[str, Any]] = []
    for record in records:
        digest = hashlib.sha256(f"{seed}:{record['sample_id']}".encode()).digest()
        rng = np.random.default_rng(int.from_bytes(digest[:8], "big"))
        img_path = root / record["image"]
        msk_path = root / record["label_1d"]

        if foreground_biased:
            raw_mask = osd_data.load_osd_mask(msk_path)
            coords = _pick_train_coordinates(raw_mask, patch_size, per_image, rng)
        else:
            height, width = record["shape"]
            grid = [
                (r, c)
                for r in osd_data.patch_starts(height, patch_size, patch_size)
                for c in osd_data.patch_starts(width, patch_size, patch_size)
            ]
            indices = rng.choice(len(grid), size=min(per_image, len(grid)), replace=False)
            coords = [grid[int(i)] for i in indices]

        for patch in osd_data.iter_osd_patches(
            img_path, msk_path, patch_size=patch_size, stride=patch_size, stats=stats, coordinates=coords
        ):
            patch["sample_id"] = record["sample_id"]
            patches.append(patch)
    return patches


def stack_osd_batch(
    batch: list[dict[str, Any]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    images = torch.from_numpy(np.stack([p["image"] for p in batch])[:, None])
    labels = torch.from_numpy(np.stack([p["label"] for p in batch]))
    valid = torch.from_numpy(np.stack([p["valid_mask"] for p in batch]))
    return images, labels, valid


def evaluate_osd_patches(
    model: nn.Module,
    patches: list[dict[str, Any]],
    batch_size: int,
    class_weights: torch.Tensor | None = None,
    loss_name: str = "ce",
) -> dict[str, Any]:
    model.eval()
    cm = np.zeros((osd_data.NUM_OSD_CLASSES, osd_data.NUM_OSD_CLASSES), dtype=np.int64)
    total_loss = 0.0
    total_valid = 0
    with torch.no_grad():
        for start in range(0, len(patches), batch_size):
            batch = patches[start : start + batch_size]
            images, labels, valid = stack_osd_batch(batch)
            logits = model(images)
            n = int(valid.sum().item())
            total_loss += float(
                osd_metrics.compute_osd_loss(loss_name, logits, labels, valid, class_weights).item()
            ) * n
            total_valid += n
            preds = torch.argmax(logits, dim=1)
            cm += osd_metrics.compute_multiclass_confusion(preds, labels, valid)
    if total_valid == 0:
        raise ValueError("Validation batch has no valid pixels")
    summary = osd_metrics.confusion_to_multiclass_metrics(cm)
    return {
        "loss": round(total_loss / total_valid, 6),
        "confusion_matrix": cm.tolist(),
        **summary,
    }


def _augment_batch(
    images: torch.Tensor,
    labels: torch.Tensor,
    valid: torch.Tensor,
    rng: np.random.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if rng.random() < 0.5:
        images = torch.flip(images, dims=[3])
        labels = torch.flip(labels, dims=[2])
        valid = torch.flip(valid, dims=[2])
    if rng.random() < 0.5:
        images = torch.flip(images, dims=[2])
        labels = torch.flip(labels, dims=[1])
        valid = torch.flip(valid, dims=[1])
    return images, labels, valid


def _source_hashes() -> dict[str, str]:
    root = Path(__file__).resolve().parent
    files = [
        root / "train_osd.py",
        root / "eval_osd.py",
        root / "audit_osd.py",
        root / "src" / "osd_data.py",
        root / "src" / "osd_model.py",
        root / "src" / "osd_metrics.py",
    ]
    return {str(p.relative_to(root)).replace("\\", "/"): sha256(p) for p in files if p.exists()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train 5-class U-Net on the OSD dataset")
    parser.add_argument("--data", type=Path, default=Path("data/raw/osd"))
    parser.add_argument("--audit", type=Path, default=Path("data/osd_audit.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--patch-size", type=int, default=128)
    parser.add_argument("--val-patch-size", type=int, default=128)
    parser.add_argument("--train-patches-per-image", type=int, default=3)
    parser.add_argument("--val-patches-per-image", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--base-channels", type=int, default=16)
    parser.add_argument("--loss", choices=["ce", "ce_dice", "focal_dice"], default="ce")
    parser.add_argument(
        "--weight-mode", choices=["sqrt_cap6", "gentle_cap3", "uniform"], default="sqrt_cap6"
    )
    parser.add_argument("--augment", action="store_true")
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--max-train-images", type=int, default=0, help="0 uses all train images")
    parser.add_argument("--max-val-images", type=int, default=0, help="0 uses all val images")
    args = parser.parse_args()

    if args.output.exists():
        parser.error(f"Output directory already exists: {args.output}")
    if args.patch_size < 16 or args.patch_size % 8 != 0:
        parser.error("patch-size must be >= 16 and divisible by 8")

    osd_model.set_seed(args.seed)
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    started = time.monotonic()

    audit = json.loads(args.audit.read_text(encoding="utf-8"))
    channel_info = osd_model.inspect_osd_input_channels(audit["records"])
    in_channels = int(channel_info["effective_in_channels"])

    split = osd_data.split_osd_records(
        audit["records"], val_fraction=args.val_fraction, seed=args.seed
    )
    train_records = (
        split["train"][: args.max_train_images] if args.max_train_images > 0 else split["train"]
    )
    val_records = split["val"][: args.max_val_images] if args.max_val_images > 0 else split["val"]

    stats = osd_data.compute_osd_normalization_stats(
        [args.data / r["image"] for r in train_records], sample_stride=4, standardize=True
    )
    weights_list = osd_metrics.compute_class_weights_by_mode(train_records, mode=args.weight_mode)
    class_weights = torch.tensor(weights_list, dtype=torch.float32)

    train_patches = load_osd_patch_sample(
        args.data,
        train_records,
        stats,
        args.patch_size,
        args.train_patches_per_image,
        args.seed,
        foreground_biased=True,
    )
    val_patches = load_osd_patch_sample(
        args.data,
        val_records,
        stats,
        args.val_patch_size,
        args.val_patches_per_image,
        args.seed + 1000,
        foreground_biased=False,
    )

    args.output.mkdir(parents=True, exist_ok=False)
    config = {
        "pipeline": "osd_5class_unet",
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "device": "cpu",
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "channel_inspection": channel_info,
        "in_channels": in_channels,
        "num_classes": osd_data.NUM_OSD_CLASSES,
        "class_names": {str(k): v for k, v in osd_data.OSD_CLASS_NAMES.items()},
        "normalization": asdict(stats),
        "loss": args.loss,
        "weight_mode": args.weight_mode,
        "augment": args.augment,
        "class_weights": weights_list,
        "splits": {
            "train": [r["sample_id"] for r in train_records],
            "val": [r["sample_id"] for r in val_records],
            "test_excluded": [r["sample_id"] for r in split["test"]],
        },
        "train_patch_count": len(train_patches),
        "val_patch_count": len(val_patches),
        "audit_sha256": sha256(args.audit),
        "code_sha256": _source_hashes(),
    }
    (args.output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    model = osd_model.OsdUNet(
        in_channels=in_channels,
        num_classes=osd_data.NUM_OSD_CLASSES,
        base_channels=args.base_channels,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    history: list[dict[str, Any]] = []
    best_val_miou = -1.0
    best_epoch = 0
    rng = np.random.default_rng(args.seed)

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        total_valid = 0
        order = rng.permutation(len(train_patches))
        for start in range(0, len(train_patches), args.batch_size):
            batch = [train_patches[int(i)] for i in order[start : start + args.batch_size]]
            images, labels, valid = stack_osd_batch(batch)
            if args.augment:
                images, labels, valid = _augment_batch(images, labels, valid, rng)
            optimizer.zero_grad()
            logits = model(images)
            loss = osd_metrics.compute_osd_loss(args.loss, logits, labels, valid, class_weights)
            if not torch.isfinite(loss):
                raise ValueError("Non-finite OSD training loss")
            loss.backward()
            optimizer.step()
            n = int(valid.sum().item())
            total_loss += float(loss.item()) * n
            total_valid += n
        scheduler.step()

        val_eval = evaluate_osd_patches(
            model, val_patches, args.batch_size, class_weights, loss_name=args.loss
        )
        train_loss = round(total_loss / total_valid, 6)
        entry = {"epoch": epoch, "train_loss": train_loss, "validation": val_eval}
        history.append(entry)

        if val_eval["mean_iou"] > best_val_miou:
            best_val_miou = float(val_eval["mean_iou"])
            best_epoch = epoch
            torch.save(
                {
                    "model": model.state_dict(),
                    "in_channels": in_channels,
                    "num_classes": osd_data.NUM_OSD_CLASSES,
                    "base_channels": args.base_channels,
                    "normalization": asdict(stats),
                    "class_weights": weights_list,
                    "best_epoch": best_epoch,
                    "best_val_mean_iou": best_val_miou,
                },
                args.output / "best_model.pt",
            )

        print(
            json.dumps({
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_eval["loss"],
                "val_mean_iou": val_eval["mean_iou"],
                "val_oil_iou": val_eval["per_class"]["1"]["iou"],
                "val_lookalike_iou": val_eval["per_class"]["2"]["iou"],
                "best_epoch": best_epoch,
            }),
            flush=True,
        )

    torch.save(
        {
            "model": model.state_dict(),
            "in_channels": in_channels,
            "num_classes": osd_data.NUM_OSD_CLASSES,
            "base_channels": args.base_channels,
            "normalization": asdict(stats),
            "class_weights": weights_list,
            "epoch": args.epochs,
        },
        args.output / "last_model.pt",
    )

    results = {
        "history": history,
        "best_epoch": best_epoch,
        "best_val_mean_iou": best_val_miou,
        "elapsed_seconds": round(time.monotonic() - started, 2),
        "parameters": sum(p.numel() for p in model.parameters()),
        "test_evaluated": False,
    }
    (args.output / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
