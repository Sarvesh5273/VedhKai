from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

OSD_CLASS_NAMES: dict[int, str] = {
    0: "Sea Surface",
    1: "Oil Spill",
    2: "Look-alike",
    3: "Ship",
    4: "Land",
}
NUM_OSD_CLASSES = 5


@dataclass(frozen=True)
class OsdNormalizationStats:
    mean: float = 0.0
    std: float = 1.0
    standardize: bool = False

    def __post_init__(self) -> None:
        if not np.isfinite([self.mean, self.std]).all() or self.std <= 0.0:
            raise ValueError("OSD normalization requires finite mean and positive std")


def patch_starts(size: int, patch_size: int, stride: int) -> list[int]:
    if min(size, patch_size, stride) <= 0 or stride > patch_size:
        raise ValueError("Require positive dimensions and stride <= patch size")
    if stride == patch_size:
        return list(range(0, size, stride))
    return sorted({min(start, max(0, size - patch_size)) for start in range(0, size, stride)})


def load_osd_image(path: Path) -> np.ndarray:
    """Load an OSD SAR .jpg image as a 2D float32 array in [0, 255]."""
    if not path.exists():
        raise FileNotFoundError(f"OSD image not found: {path}")
    with Image.open(path) as im:
        arr = np.asarray(im)
    if arr.ndim == 2:
        gray = arr.astype(np.float32)
    elif arr.ndim == 3 and arr.shape[2] == 3:
        if np.array_equal(arr[:, :, 0], arr[:, :, 1]) and np.array_equal(
            arr[:, :, 1], arr[:, :, 2]
        ):
            gray = arr[:, :, 0].astype(np.float32)
        else:
            gray = arr.astype(np.float32).mean(axis=2)
    else:
        raise ValueError(f"Expected 1-channel or 3-channel RGB image, got shape {arr.shape}: {path}")
    if gray.size == 0 or not np.isfinite(gray).all():
        raise ValueError(f"Non-finite pixel values in OSD image: {path}")
    return gray


def load_osd_mask(path: Path) -> np.ndarray:
    """Load an OSD 1-D PNG mask and validate class IDs in {0, 1, 2, 3, 4}."""
    if not path.exists():
        raise FileNotFoundError(f"OSD 1-D mask not found: {path}")
    with Image.open(path) as lb:
        arr = np.asarray(lb)
    if arr.ndim != 2:
        raise ValueError(f"Expected single-channel 1-D mask, got shape {arr.shape}: {path}")
    if not np.isin(arr, list(OSD_CLASS_NAMES)).all():
        bad = sorted(int(v) for v in np.unique(arr) if int(v) not in OSD_CLASS_NAMES)
        raise ValueError(f"Invalid OSD class IDs {bad} in {path}; expected 0..4")
    return arr.astype(np.int64)


def normalize_osd_image(
    array: np.ndarray,
    stats: OsdNormalizationStats | None = None,
) -> np.ndarray:
    """Scale [0, 255] OSD JPG intensities to [0, 1] (and standardize if enabled)."""
    arr = np.asarray(array, dtype=np.float32)
    if arr.size == 0 or not np.isfinite(arr).all():
        raise ValueError("Cannot normalize empty or non-finite OSD image array")
    if float(arr.min()) < 0.0 or float(arr.max()) > 255.0:
        raise ValueError(
            f"Expected [0, 255] JPG pixel range, got [{float(arr.min())}, {float(arr.max())}]"
        )
    scaled = arr / np.float32(255.0)
    if stats is not None and stats.standardize:
        return ((scaled - np.float32(stats.mean)) / np.float32(stats.std)).astype(np.float32)
    return np.clip(scaled, 0.0, 1.0).astype(np.float32)


def compute_osd_normalization_stats(
    image_paths: list[Path],
    sample_stride: int = 4,
    standardize: bool = True,
) -> OsdNormalizationStats:
    """Compute [0, 1]-scaled mean and std from training images only."""
    if not image_paths or sample_stride <= 0:
        raise ValueError("Provide training image paths and positive sample_stride")
    samples: list[np.ndarray] = []
    for path in image_paths:
        img = load_osd_image(path)[::sample_stride, ::sample_stride]
        samples.append((img / np.float32(255.0)).ravel())
    pooled = np.concatenate(samples)
    if pooled.size == 0:
        raise ValueError("No pixels found in training images")
    mean = float(pooled.mean())
    std = float(pooled.std())
    if std <= 1e-8:
        raise ValueError("Degenerate zero-variance training images")
    return OsdNormalizationStats(mean=mean, std=std, standardize=standardize)


def load_osd_sample(
    image_path: Path,
    mask_path: Path,
    stats: OsdNormalizationStats | None = None,
) -> dict[str, Any]:
    """Load and validate an aligned (image, 1-D mask) pair."""
    image = load_osd_image(image_path)
    mask = load_osd_mask(mask_path)
    if image.shape != mask.shape:
        raise ValueError(
            f"Image/mask dimension mismatch: {image.shape} ({image_path}) vs {mask.shape} ({mask_path})"
        )
    return {
        "image": normalize_osd_image(image, stats),
        "label": mask,
        "shape": [image.shape[0], image.shape[1]],
        "image_ref": str(image_path),
        "mask_ref": str(mask_path),
    }


def iter_osd_patches(
    image_path: Path,
    mask_path: Path,
    patch_size: int = 128,
    stride: int = 128,
    stats: OsdNormalizationStats | None = None,
    coordinates: list[tuple[int, int]] | None = None,
) -> Iterator[dict[str, Any]]:
    """Extract normalized patch_size x patch_size tiles with valid_mask for edge padding."""
    raw_img = load_osd_image(image_path)
    raw_mask = load_osd_mask(mask_path)
    if raw_img.shape != raw_mask.shape:
        raise ValueError(f"Unaligned OSD pair: {raw_img.shape} vs {raw_mask.shape}")

    height, width = raw_img.shape
    norm_img = normalize_osd_image(raw_img, stats)
    grid = [
        (r, c)
        for r in patch_starts(height, patch_size, stride)
        for c in patch_starts(width, patch_size, stride)
    ]
    selected = grid if coordinates is None else coordinates
    if not set(selected).issubset(set(grid)) or len(set(selected)) != len(selected):
        raise ValueError("Coordinates must be unique members of the patch grid")

    fill_val = 0.0 if (stats is None or stats.standardize) else 0.0
    for row, col in selected:
        h_avail = min(patch_size, height - row)
        w_avail = min(patch_size, width - col)
        patch_img = np.full((patch_size, patch_size), fill_val, dtype=np.float32)
        patch_lbl = np.zeros((patch_size, patch_size), dtype=np.int64)
        valid = np.zeros((patch_size, patch_size), dtype=np.float32)

        patch_img[:h_avail, :w_avail] = norm_img[row : row + h_avail, col : col + w_avail]
        patch_lbl[:h_avail, :w_avail] = raw_mask[row : row + h_avail, col : col + w_avail]
        valid[:h_avail, :w_avail] = 1.0

        yield {
            "image": patch_img,
            "label": patch_lbl,
            "valid_mask": valid,
            "row": row,
            "col": col,
            "image_ref": str(image_path),
            "mask_ref": str(mask_path),
        }


def _rarest_present_class(record: dict[str, Any]) -> int:
    counts = record.get("class_counts", {})
    # Priority order from rarest in OSD to most common: Ship(3), Oil(1), Look-alike(2), Land(4), Sea(0)
    for cid in (3, 1, 2, 4, 0):
        if counts.get(str(cid), 0) > 0:
            return cid
    return 0


def split_osd_records(
    records: list[dict[str, Any]],
    val_fraction: float = 0.15,
    seed: int = 42,
) -> dict[str, list[dict[str, Any]]]:
    """Deterministically split OSD training records into train/val, leaving test untouched."""
    if not (0.0 < val_fraction < 1.0):
        raise ValueError("val_fraction must be strictly between 0 and 1")

    ids = [r["sample_id"] for r in records]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate sample_id values in OSD audit records")

    train_pool = [r for r in records if r["supplied_split"] == "train"]
    test_records = [r for r in records if r["supplied_split"] == "test"]
    if not train_pool or not test_records:
        raise ValueError("OSD records must contain both train and test splits")

    # Group by rarest present class for stratified deterministic selection
    buckets: dict[int, list[dict[str, Any]]] = {cid: [] for cid in OSD_CLASS_NAMES}
    for rec in sorted(train_pool, key=lambda r: r["sample_id"]):
        buckets[_rarest_present_class(rec)].append(rec)

    rng = np.random.default_rng(seed)
    val_ids: set[str] = set()
    target_val = max(1, round(len(train_pool) * val_fraction))

    for cid in sorted(buckets):
        group = buckets[cid]
        if not group:
            continue
        order = rng.permutation(len(group))
        take = max(1, round(len(group) * val_fraction)) if len(group) >= 2 else 0
        for idx in order[:take]:
            val_ids.add(group[int(idx)]["sample_id"])

    # Trim or top up deterministically to match target_val cleanly
    if len(val_ids) > target_val:
        val_sorted = sorted(val_ids)
        drop_order = rng.permutation(len(val_sorted))
        for idx in drop_order[: len(val_ids) - target_val]:
            val_ids.remove(val_sorted[int(idx)])
    elif len(val_ids) < target_val:
        remaining = [r["sample_id"] for r in train_pool if r["sample_id"] not in val_ids]
        add_order = rng.permutation(len(remaining))
        for idx in add_order[: target_val - len(val_ids)]:
            val_ids.add(remaining[int(idx)])

    train_records = [r for r in train_pool if r["sample_id"] not in val_ids]
    val_records = [r for r in train_pool if r["sample_id"] in val_ids]

    if not train_records or not val_records:
        raise ValueError("Train and validation splits must both be non-empty")

    return {
        "train": train_records,
        "val": val_records,
        "test": test_records,
    }


def summarize_osd_split_classes(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    totals = {cid: 0 for cid in OSD_CLASS_NAMES}
    for rec in records:
        for cid in OSD_CLASS_NAMES:
            totals[cid] += int(rec.get("class_counts", {}).get(str(cid), 0))
    total_px = sum(totals.values())
    return {
        str(cid): {
            "name": OSD_CLASS_NAMES[cid],
            "pixels": totals[cid],
            "pct": round((totals[cid] / total_px) * 100.0, 4) if total_px else 0.0,
        }
        for cid in sorted(OSD_CLASS_NAMES)
    }


def compute_osd_class_weights(
    train_records: list[dict[str, Any]],
    max_weight: float = 50.0,
) -> list[float]:
    """Compute balanced class weights from training split class counts (median-frequency)."""
    totals = np.zeros(NUM_OSD_CLASSES, dtype=np.float64)
    for rec in train_records:
        for cid in range(NUM_OSD_CLASSES):
            totals[cid] += float(rec.get("class_counts", {}).get(str(cid), 0))
    if np.any(totals <= 0):
        raise ValueError("Every OSD class must have positive pixels in training split")
    freqs = totals / totals.sum()
    median_freq = float(np.median(freqs))
    weights = np.clip(median_freq / freqs, 0.1, max_weight)
    return [round(float(w), 4) for w in weights]
