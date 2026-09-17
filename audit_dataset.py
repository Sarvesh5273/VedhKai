import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import rasterio


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def acquisition_date(name: str) -> str:
    digits = re.sub(r"\D", "", name)
    if len(digits) != 8:
        raise ValueError(f"Cannot infer acquisition date from {name}")
    return digits


def inspect_dataset(root: Path) -> dict:
    records = []
    for split in ("train", "test"):
        images = sorted((root / split / "images").glob("*.tif"))
        masks = sorted((root / split / "masks").glob("*.tif"))
        if not images or {p.name for p in images} != {p.name for p in masks}:
            raise ValueError(f"Missing or unmatched image/mask files in {split}")
        for image in images:
            mask = root / split / "masks" / image.name
            with rasterio.open(image) as src, rasterio.open(mask) as target:
                if (src.height, src.width) != (target.height, target.width):
                    raise ValueError(f"Shape mismatch: {image}")
                if src.count != 1 or target.count != 1:
                    raise ValueError(f"Expected single-band rasters: {image}")
                labels = target.read(1, masked=True)
                values, counts = np.unique(labels.compressed(), return_counts=True)
                sampled = src.read(1, out_shape=(min(256, src.height), min(256, src.width)),
                                   masked=True).compressed()
                if sampled.size == 0 or not np.isfinite(sampled).all():
                    raise ValueError(f"Invalid sampled image values: {image}")
                records.append({
                    "scene_id": image.stem,
                    "date_group": acquisition_date(image.stem),
                    "supplied_split": split,
                    "image": str(image.relative_to(root)),
                    "mask": str(mask.relative_to(root)),
                    "image_sha256": sha256(image),
                    "mask_sha256": sha256(mask),
                    "shape": [src.height, src.width],
                    "image_dtype": src.dtypes[0],
                    "mask_dtype": target.dtypes[0],
                    "label_counts": {str(v.item()): int(c) for v, c in zip(values, counts,
                                                                                       strict=True)},
                    "image_nodata": src.nodata,
                    "mask_nodata": target.nodata,
                    "mask_valid_pixels": int(labels.count()),
                    "sample_percentiles": np.percentile(sampled, [0, 1, 50, 99, 100]).tolist(),
                    "crs": str(src.crs) if src.crs else None,
                    "transform": list(src.transform),
                    "mask_crs": str(target.crs) if target.crs else None,
                    "mask_transform": list(target.transform),
                    "georeferencing_matches": src.crs == target.crs
                    and src.transform == target.transform,
                })
    dates = {
        split: {r["date_group"] for r in records if r["supplied_split"] == split}
        for split in ("train", "test")
    }
    return {
        "dataset": "Oil Spill Segmentation",
        "creator": "William Alberto Ramirez",
        "doi": "10.5281/zenodo.4672426",
        "license": "CC-BY-4.0",
        "source": "https://zenodo.org/api/records/4672426",
        "archive_md5": "cff59307844603e86d2b1c641d1b5a37",
        "advertised_scenes": 23,
        "observed_pairs": len(records),
        "shared_dates_in_supplied_split": sorted(dates["train"] & dates["test"]),
        "records": records,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = inspect_dataset(args.data)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(json.dumps({k: v for k, v in report.items() if k != "records"}, indent=2))
    for record in report["records"]:
        print(record["scene_id"], record["shape"], record["label_counts"],
              record["sample_percentiles"], record["crs"], record["georeferencing_matches"])


if __name__ == "__main__":
    main()
