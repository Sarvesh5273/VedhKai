from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window


@dataclass(frozen=True)
class NormalizationStats:
    offset: float
    scale: float

    def __post_init__(self) -> None:
        if not np.isfinite([self.offset, self.scale]).all() or self.scale <= 0:
            raise ValueError("Normalization requires finite offset and positive scale")


def write_tif(path: Path, array: np.ndarray) -> None:
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=array.shape[0],
        width=array.shape[1],
        count=1,
        dtype="float32",
        crs="EPSG:32616",
        transform=rasterio.transform.from_origin(300000, 3200000, 10, 10),
    ) as dst:
        dst.write(array.astype(np.float32), 1)


def compute_normalization_stats(files: list[Path], sample_stride: int = 4) -> NormalizationStats:
    if not files or sample_stride <= 0:
        raise ValueError("Provide training files and positive sample stride")
    samples = []
    for path in files:
        with rasterio.open(path) as src:
            band = src.read(1, masked=True)[::sample_stride, ::sample_stride].compressed()
            samples.append(band[np.isfinite(band)])
    pooled = np.concatenate(samples)
    if pooled.size == 0:
        raise ValueError("No finite training pixels")
    lower, upper = np.percentile(pooled, [1.0, 99.0])
    return NormalizationStats(offset=float(lower), scale=float(upper - lower))


def normalize(array: np.ndarray, stats: NormalizationStats) -> np.ndarray:
    scaled = (array - stats.offset) / stats.scale
    return np.clip(scaled, 0.0, 1.0).astype(np.float32)


def patch_starts(size: int, patch_size: int, stride: int) -> list[int]:
    if min(size, patch_size, stride) <= 0 or stride > patch_size:
        raise ValueError("Require positive dimensions and stride <= patch size")
    if stride == patch_size:
        return list(range(0, size, stride))
    return sorted({min(start, max(0, size - patch_size)) for start in range(0, size, stride)})


def iter_patches(
    image_path: Path,
    mask_path: Path,
    patch_size: int,
    stride: int,
    stats: NormalizationStats,
    assume_zero_background: bool = False,
    coordinates: list[tuple[int, int]] | None = None,
) -> Iterator[dict]:
    with rasterio.open(image_path) as src, rasterio.open(mask_path) as msk:
        if src.count != 1 or msk.count != 1:
            raise ValueError("Expected single-band rasters")
        if (src.height, src.width) != (msk.height, msk.width):
            raise ValueError(f"Unaligned pair: {image_path}")
        if (src.crs, src.transform) != (msk.crs, msk.transform):
            raise ValueError(f"Georeferencing mismatch: {image_path}")
        if msk.nodata == 0 and not assume_zero_background:
            raise ValueError("Mask nodata is zero; background semantics need explicit confirmation")
        grid = [(r, c) for r in patch_starts(src.height, patch_size, stride)
                for c in patch_starts(src.width, patch_size, stride)]
        selected = grid if coordinates is None else coordinates
        if not set(selected).issubset(set(grid)) or len(set(selected)) != len(selected):
            raise ValueError("Coordinates must be unique members of the patch grid")
        for row, col in selected:
            window = Window(col, row, patch_size, patch_size)
            image = src.read(1, window=window, boundless=True, fill_value=0).astype(np.float32)
            label = msk.read(1, window=window, boundless=True, fill_value=0).astype(np.float32)
            valid = src.read_masks(1, window=window, boundless=True) > 0
            inside = np.zeros((patch_size, patch_size), dtype=bool)
            inside[:min(patch_size, src.height - row), :min(patch_size, src.width - col)] = True
            valid &= inside & np.isfinite(image) & np.isfinite(label)
            if not (msk.nodata == 0 and assume_zero_background):
                valid &= msk.read_masks(1, window=window, boundless=True) > 0
            if not np.isin(label[valid], [0, 1]).all():
                raise ValueError(f"Unexpected binary label values: {mask_path}")
            image[~valid] = stats.offset
            label[~valid] = 0
            yield {
                "image": normalize(image, stats),
                "label": label,
                "valid_mask": valid.astype(np.float32),
                "row": row,
                "col": col,
                "image_ref": str(image_path),
            }


def extract_patches(
    image_path: Path, mask_path: Path, patch_size: int, stride: int,
    stats: NormalizationStats | None = None,
) -> list[dict]:
    return list(iter_patches(image_path, mask_path, patch_size, stride,
                             stats if stats is not None else NORMALIZATION_STATS))


def split_scenes(records: list[dict], val_groups: list[str], test_groups: list[str]) -> dict:
    val_set, test_set = set(val_groups), set(test_groups)
    known = {r["date_group"] for r in records}
    ids = [r["scene_id"] for r in records]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate scene identifiers")
    if val_set & test_set or not (val_set | test_set).issubset(known):
        raise ValueError("Holdout groups must exist and must not overlap")
    split: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    for record in records:
        group = record["date_group"]
        key = "val" if group in val_set else "test" if group in test_set else "train"
        split[key].append(record)
    if not all(split.values()):
        raise ValueError("Train, validation and test must each contain scenes")
    return split


NORMALIZATION_STATS = NormalizationStats(offset=-31.0, scale=12.0)
