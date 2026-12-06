from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

OSD_CLASSES: dict[int, str] = {
    0: "Sea Surface",
    1: "Oil Spill",
    2: "Look-alike",
    3: "Ship",
    4: "Land",
}
EXPECTED_SPLIT_COUNTS: dict[str, int] = {
    "train": 1002,
    "test": 110,
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inspect_osd_dataset(root: Path, strict_counts: bool = True) -> dict[str, Any]:
    if not root.exists():
        raise FileNotFoundError(f"OSD dataset root not found: {root}")

    records: list[dict[str, Any]] = []
    split_summaries: dict[str, dict[str, Any]] = {}
    overall_class_pixels: dict[int, int] = {cid: 0 for cid in OSD_CLASSES}
    overall_total_pixels = 0

    for split in ("train", "test"):
        img_dir = root / split / "images"
        lbl_1d_dir = root / split / "labels_1D"
        lbl_rgb_dir = root / split / "labels"

        if not img_dir.is_dir() or not lbl_1d_dir.is_dir():
            raise ValueError(f"Missing required OSD folders in {root / split}")

        images = sorted(img_dir.glob("*.jpg"))
        labels_1d = sorted(lbl_1d_dir.glob("*.png"))
        has_rgb = lbl_rgb_dir.is_dir()
        labels_rgb = sorted(lbl_rgb_dir.glob("*.png")) if has_rgb else []

        if not images:
            raise ValueError(f"No .jpg images found in {img_dir}")

        img_stems = {p.stem for p in images}
        lbl_stems = {p.stem for p in labels_1d}
        if img_stems != lbl_stems:
            missing_lbl = sorted(img_stems - lbl_stems)[:5]
            extra_lbl = sorted(lbl_stems - img_stems)[:5]
            raise ValueError(
                f"Image/labels_1D mismatch in {split}: "
                f"missing_labels={missing_lbl}, extra_labels={extra_lbl}"
            )

        if has_rgb:
            rgb_stems = {p.stem for p in labels_rgb}
            if img_stems != rgb_stems:
                raise ValueError(f"Image/RGB-labels mismatch in {split}")

        if strict_counts and len(images) != EXPECTED_SPLIT_COUNTS[split]:
            raise ValueError(
                f"Expected {EXPECTED_SPLIT_COUNTS[split]} images in {split}, found {len(images)}"
            )

        split_class_pixels: dict[int, int] = {cid: 0 for cid in OSD_CLASSES}
        split_class_presence: dict[int, int] = {cid: 0 for cid in OSD_CLASSES}
        split_total_pixels = 0
        shapes_seen: set[tuple[int, int]] = set()
        channels_seen: set[int] = set()

        for img_path in images:
            stem = img_path.stem
            lbl_1d_path = lbl_1d_dir / f"{stem}.png"
            lbl_rgb_path = lbl_rgb_dir / f"{stem}.png" if has_rgb else None

            with Image.open(img_path) as im:
                img_mode = im.mode
                img_bands = len(im.getbands())
                img_w, img_h = im.size
                img_arr = np.asarray(im)

            if img_arr.ndim == 2:
                gray = img_arr
                channels_identical = True
            elif img_arr.ndim == 3 and img_arr.shape[2] == 3:
                channels_identical = bool(
                    np.array_equal(img_arr[:, :, 0], img_arr[:, :, 1])
                    and np.array_equal(img_arr[:, :, 1], img_arr[:, :, 2])
                )
                gray = img_arr[:, :, 0] if channels_identical else img_arr.mean(axis=2)
            else:
                raise ValueError(f"Unexpected image array shape {img_arr.shape} in {img_path}")

            with Image.open(lbl_1d_path) as lb:
                lbl_mode = lb.mode
                lbl_bands = len(lb.getbands())
                lbl_w, lbl_h = lb.size
                if (lbl_w, lbl_h) != (img_w, img_h):
                    raise ValueError(
                        f"Dimension mismatch for {split}/{stem}: "
                        f"image=({img_h}, {img_w}) vs mask=({lbl_h}, {lbl_w})"
                    )
                if lbl_bands != 1:
                    raise ValueError(
                        f"Expected 1-channel labels_1D mask for {lbl_1d_path}, got {lbl_bands}"
                    )
                lbl_arr = np.asarray(lb)

            rgb_info: dict[str, Any] = {}
            if lbl_rgb_path is not None:
                with Image.open(lbl_rgb_path) as rgb_im:
                    if rgb_im.size != (img_w, img_h):
                        raise ValueError(f"RGB mask dimension mismatch: {lbl_rgb_path}")
                    if len(rgb_im.getbands()) != 3:
                        raise ValueError(f"Expected 3-channel RGB mask: {lbl_rgb_path}")
                    rgb_info = {
                        "label_rgb": str(lbl_rgb_path.relative_to(root)).replace("\\", "/"),
                        "label_rgb_sha256": sha256(lbl_rgb_path),
                    }

            values, counts = np.unique(lbl_arr, return_counts=True)
            invalid_ids = [int(v) for v in values if int(v) not in OSD_CLASSES]
            if invalid_ids:
                raise ValueError(f"Invalid class IDs {invalid_ids} in {lbl_1d_path}")

            total_px = img_h * img_w
            class_counts: dict[str, int] = {}
            for v, c in zip(values, counts, strict=True):
                cid = int(v)
                cnt = int(c)
                class_counts[str(cid)] = cnt
                split_class_pixels[cid] += cnt
                split_class_presence[cid] += 1
                overall_class_pixels[cid] += cnt

            split_total_pixels += total_px
            overall_total_pixels += total_px
            shapes_seen.add((img_h, img_w))
            channels_seen.add(img_bands)

            gray_f = gray.astype(np.float32) / 255.0
            percentiles = np.percentile(gray_f, [0, 1, 50, 99, 100]).tolist()

            records.append({
                "sample_id": f"{split}/{stem}",
                "stem": stem,
                "supplied_split": split,
                "image": str(img_path.relative_to(root)).replace("\\", "/"),
                "label_1d": str(lbl_1d_path.relative_to(root)).replace("\\", "/"),
                **rgb_info,
                "image_sha256": sha256(img_path),
                "label_1d_sha256": sha256(lbl_1d_path),
                "shape": [img_h, img_w],
                "image_mode": img_mode,
                "image_channels": img_bands,
                "channels_identical": channels_identical,
                "label_1d_mode": lbl_mode,
                "label_1d_channels": lbl_bands,
                "class_counts": class_counts,
                "intensity_unit_percentiles": [round(float(p), 5) for p in percentiles],
                "intensity_unit_mean": round(float(gray_f.mean()), 5),
                "intensity_unit_std": round(float(gray_f.std()), 5),
            })

        split_summaries[split] = {
            "sample_count": len(images),
            "total_pixels": split_total_pixels,
            "shapes": [list(s) for s in sorted(shapes_seen)],
            "image_channels": sorted(channels_seen),
            "class_distribution": {
                str(cid): {
                    "name": OSD_CLASSES[cid],
                    "pixels": split_class_pixels[cid],
                    "pct": round((split_class_pixels[cid] / split_total_pixels) * 100.0, 4),
                    "images_with_class": split_class_presence[cid],
                }
                for cid in sorted(OSD_CLASSES)
            },
        }

    return {
        "dataset": "Oil Spill Detection Dataset (OSD / Krestenitis M4D)",
        "format": "JPG images (0-255) + PNG 1-D masks (0-4) + PNG RGB masks",
        "georeferenced": False,
        "classes": {str(k): v for k, v in OSD_CLASSES.items()},
        "expected_counts": EXPECTED_SPLIT_COUNTS,
        "observed_counts": {s: split_summaries[s]["sample_count"] for s in ("train", "test")},
        "total_samples": len(records),
        "total_pixels": overall_total_pixels,
        "overall_class_distribution": {
            str(cid): {
                "name": OSD_CLASSES[cid],
                "pixels": overall_class_pixels[cid],
                "pct": round((overall_class_pixels[cid] / overall_total_pixels) * 100.0, 4),
            }
            for cid in sorted(OSD_CLASSES)
        },
        "splits": split_summaries,
        "records": records,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit the OSD (.jpg + .png) oil-spill dataset")
    parser.add_argument("--data", type=Path, default=Path("data/raw/osd"))
    parser.add_argument("--output", type=Path, default=Path("data/osd_audit.json"))
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no-strict-counts", action="store_true")
    args = parser.parse_args()

    report = inspect_osd_dataset(args.data, strict_counts=not args.no_strict_counts)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    mode = "w" if args.overwrite else "x"
    with args.output.open(mode, encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)

    summary = {k: v for k, v in report.items() if k != "records"}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
