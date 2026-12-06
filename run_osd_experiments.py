from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw


EXPERIMENTS: list[dict[str, Any]] = [
    {
        "name": "osd_exp1_ce_dice_gentle",
        "label": "CE+Dice + Gentle(0.4..3) + Aug (ch=8)",
        "args": [
            "--epochs", "8",
            "--batch-size", "16",
            "--patch-size", "128",
            "--val-patch-size", "128",
            "--train-patches-per-image", "2",
            "--val-patches-per-image", "4",
            "--base-channels", "8",
            "--learning-rate", "0.002",
            "--loss", "ce_dice",
            "--weight-mode", "gentle_cap3",
            "--augment",
            "--threads", "8",
        ],
    },
    {
        "name": "osd_exp2_focal_dice_uniform",
        "label": "Focal+Dice + Uniform + Aug (ch=8)",
        "args": [
            "--epochs", "8",
            "--batch-size", "16",
            "--patch-size", "128",
            "--val-patch-size", "128",
            "--train-patches-per-image", "2",
            "--val-patches-per-image", "4",
            "--base-channels", "8",
            "--learning-rate", "0.002",
            "--loss", "focal_dice",
            "--weight-mode", "uniform",
            "--augment",
            "--threads", "8",
        ],
    },
    {
        "name": "osd_exp3_ce_dice_ch12",
        "label": "CE+Dice + Gentle(0.4..3) + Aug (ch=12)",
        "args": [
            "--epochs", "8",
            "--batch-size", "16",
            "--patch-size", "128",
            "--val-patch-size", "128",
            "--train-patches-per-image", "2",
            "--val-patches-per-image", "4",
            "--base-channels", "12",
            "--learning-rate", "0.002",
            "--loss", "ce_dice",
            "--weight-mode", "gentle_cap3",
            "--augment",
            "--threads", "8",
        ],
    },
]


def _read_run_val_summary(run_dir: Path, label: str) -> dict[str, Any]:
    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    res = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))
    best_epoch = int(res["best_epoch"])
    best_entry = next(h for h in res["history"] if int(h["epoch"]) == best_epoch)
    val = best_entry["validation"]
    return {
        "name": run_dir.name,
        "label": label,
        "run_dir": str(run_dir).replace("\\", "/"),
        "loss": cfg.get("loss", "ce"),
        "weight_mode": cfg.get("weight_mode", "sqrt_cap6"),
        "augment": bool(cfg.get("augment", False)),
        "base_channels": cfg["args"]["base_channels"],
        "parameters": res["parameters"],
        "elapsed_seconds": res["elapsed_seconds"],
        "best_epoch": best_epoch,
        "val_mean_iou": val["mean_iou"],
        "val_oil_iou": val["per_class"]["1"]["iou"],
        "val_lookalike_iou": val["per_class"]["2"]["iou"],
        "val_ship_iou": val["per_class"]["3"]["iou"],
        "val_land_iou": val["per_class"]["4"]["iou"],
        "val_sea_iou": val["per_class"]["0"]["iou"],
        "test_evaluated_during_selection": bool(res.get("test_evaluated", False)),
    }


def _save_comparison_chart(rows: list[dict[str, Any]], out_path: Path) -> None:
    w, h = 960, 420
    canvas = Image.new("RGB", (w, h), (7, 18, 34))
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (24, 18),
        "Phase 3 Validation Comparison (Selected Strictly on Val Split; Test Untouched)",
        fill=(34, 211, 238),
    )

    y = 68
    for row in rows:
        is_best = row.get("selected", False)
        title_color = (16, 185, 129) if is_best else (238, 246, 255)
        prefix = "[SELECTED] " if is_best else ""
        draw.text(
            (24, y),
            f"{prefix}{row['label']}  |  mIoU={row['val_mean_iou']:.4f}  Oil={row['val_oil_iou']:.4f}  Look={row['val_lookalike_iou']:.4f}  Ship={row['val_ship_iou']:.4f}",
            fill=title_color,
        )
        # mIoU bar + Oil IoU bar
        draw.rectangle([24, y + 20, 460, y + 36], fill=(15, 34, 61), outline=(45, 90, 130))
        mw = int(436 * min(1.0, float(row["val_mean_iou"])))
        if mw > 0:
            draw.rectangle([24, y + 20, 24 + mw, y + 36], fill=(34, 211, 238))

        draw.rectangle([490, y + 20, 926, y + 36], fill=(15, 34, 61), outline=(45, 90, 130))
        ow = int(436 * min(1.0, float(row["val_oil_iou"])))
        if ow > 0:
            draw.rectangle([490, y + 20, 490 + ow, y + 36], fill=(16, 185, 129))
        y += 80

    draw.text((24, 388), "Left Bar: Validation Mean IoU (5-class)    |    Right Bar: Validation Oil Spill IoU", fill=(155, 180, 208))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 3 OSD train/val experiments and select best model")
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument("--skip-existing", action="store_true", default=True)
    args = parser.parse_args()

    baseline_dir = args.runs_dir / "osd_5class_baseline"
    if not baseline_dir.exists():
        raise FileNotFoundError("Baseline run runs/osd_5class_baseline must exist first")

    summaries = [_read_run_val_summary(baseline_dir, "Baseline: CE + SqrtCap6 (ch=8)")]

    for exp in EXPERIMENTS:
        out_dir = args.runs_dir / exp["name"]
        if not (out_dir / "results.json").exists():
            if out_dir.exists():
                shutil.rmtree(out_dir)
            cmd = [sys.executable, "train_osd.py", "--output", str(out_dir), *exp["args"]]
            print("Running:", " ".join(cmd), flush=True)
            subprocess.run(cmd, check=True)
        summaries.append(_read_run_val_summary(out_dir, exp["label"]))

    best = max(summaries, key=lambda r: (r["val_mean_iou"], r["val_oil_iou"]))
    for s in summaries:
        s["selected"] = s["name"] == best["name"]

    comparison = {
        "selection_criterion": "highest validation mean_iou (tie-break: validation oil_iou); test split untouched",
        "selected_run": best["name"],
        "experiments": summaries,
    }
    comp_path = args.runs_dir / "osd_experiment_comparison.json"
    comp_path.write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    _save_comparison_chart(summaries, args.runs_dir / "osd_experiment_comparison.png")
    print(json.dumps(comparison, indent=2))


if __name__ == "__main__":
    main()
