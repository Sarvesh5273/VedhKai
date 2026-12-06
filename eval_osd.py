from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw

from src import osd_data, osd_metrics, osd_model

# Official OSD RGB color palette from data/raw/osd/README.txt
OSD_RGB_PALETTE: dict[int, tuple[int, int, int]] = {
    0: (0, 0, 0),       # Sea Surface - Black
    1: (0, 255, 255),   # Oil Spill - Cyan
    2: (255, 0, 0),     # Look-alike - Red
    3: (153, 76, 0),    # Ship - Brown
    4: (0, 153, 0),     # Land - Green
}


def mask_to_rgb(mask: np.ndarray) -> np.ndarray:
    rgb = np.zeros((*mask.shape, 3), dtype=np.uint8)
    for cid, color in OSD_RGB_PALETTE.items():
        rgb[mask == cid] = color
    return rgb


def predict_full_image(
    model: torch.nn.Module,
    norm_img: np.ndarray,
) -> np.ndarray:
    """Run deterministic padded full-image inference and crop back to original (H, W)."""
    h, w = norm_img.shape
    pad_h = (8 - (h % 8)) % 8
    pad_w = (8 - (w % 8)) % 8
    tensor = torch.from_numpy(norm_img)[None, None, :, :]
    if pad_h or pad_w:
        tensor = torch.nn.functional.pad(tensor, (0, pad_w, 0, pad_h), mode="reflect")
    with torch.no_grad():
        logits = model(tensor)
        pred = torch.argmax(logits, dim=1)[0, :h, :w].cpu().numpy().astype(np.int64)
    return pred


def save_prediction_panel(
    raw_gray_u8: np.ndarray,
    gt_mask: np.ndarray,
    pred_mask: np.ndarray,
    sample_id: str,
    oil_iou: float,
    mean_iou: float,
    out_path: Path,
) -> None:
    """Save a crisp 3-panel comparison (SAR Input | Ground Truth | U-Net Prediction) + legend."""
    scale = 0.5
    h, w = raw_gray_u8.shape
    pw, ph = max(1, int(w * scale)), max(1, int(h * scale))

    sar_rgb = np.stack([raw_gray_u8, raw_gray_u8, raw_gray_u8], axis=-1)
    im_sar = Image.fromarray(sar_rgb).resize((pw, ph), Image.Resampling.BILINEAR)
    im_gt = Image.fromarray(mask_to_rgb(gt_mask)).resize((pw, ph), Image.Resampling.NEAREST)
    im_pred = Image.fromarray(mask_to_rgb(pred_mask)).resize((pw, ph), Image.Resampling.NEAREST)

    pad = 16
    header_h = 46
    footer_h = 38
    canvas_w = pw * 3 + pad * 4
    canvas_h = header_h + ph + footer_h + pad
    canvas = Image.new("RGB", (canvas_w, canvas_h), (7, 18, 34))
    draw = ImageDraw.Draw(canvas)

    draw.text(
        (pad, 14),
        f"OSD Test Sample: {sample_id}  |  Oil IoU: {oil_iou:.3f}  |  Sample mIoU: {mean_iou:.3f}",
        fill=(238, 246, 255),
    )

    titles = ["Input SAR (.jpg)", "Ground Truth (labels_1D)", "Predicted (5-Class U-Net)"]
    for idx, (title, panel) in enumerate(zip(titles, (im_sar, im_gt, im_pred), strict=True)):
        x = pad + idx * (pw + pad)
        y = header_h
        draw.text((x, y - 16), title, fill=(34, 211, 238))
        canvas.paste(panel, (x, y))

    # Color legend bar at bottom
    lx = pad
    ly = header_h + ph + 12
    for cid, name in osd_data.OSD_CLASS_NAMES.items():
        draw.rectangle([lx, ly, lx + 14, ly + 14], fill=OSD_RGB_PALETTE[cid], outline=(180, 200, 220))
        draw.text((lx + 20, ly + 1), f"{cid}: {name}", fill=(200, 220, 240))
        lx += 145

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def save_confusion_summary_image(
    cm: np.ndarray,
    metrics: dict[str, Any],
    out_path: Path,
) -> None:
    """Render a clean confusion matrix + per-class IoU chart PNG."""
    w, h = 920, 440
    canvas = Image.new("RGB", (w, h), (7, 18, 34))
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (24, 18),
        f"OSD Untouched Test Set (110 Samples)  |  mIoU: {metrics['mean_iou']:.4f}  |  Pixel Acc: {metrics['pixel_accuracy']:.4f}",
        fill=(34, 211, 238),
    )

    # Normalized row confusion matrix heatmap on left
    cell = 58
    ox, oy = 120, 84
    draw.text((ox, 54), "Row-Normalized Confusion Matrix (Rows=True, Cols=Pred)", fill=(238, 246, 255))
    row_sums = cm.sum(axis=1, keepdims=True)
    norm_cm = np.divide(cm, np.maximum(row_sums, 1), dtype=np.float64)
    short_names = ["Sea", "Oil", "Look", "Ship", "Land"]
    for i in range(5):
        draw.text((34, oy + i * cell + 22), short_names[i], fill=(155, 180, 208))
        draw.text((ox + i * cell + 14, oy - 18), short_names[i], fill=(155, 180, 208))
        for j in range(5):
            val = float(norm_cm[i, j])
            x0, y0 = ox + j * cell, oy + i * cell
            fill = (
                int(10 + 24 * val),
                int(24 + 185 * val),
                int(45 + 195 * val),
            )
            draw.rectangle([x0, y0, x0 + cell - 2, y0 + cell - 2], fill=fill, outline=(30, 60, 95))
            txt_color = (4, 11, 20) if val > 0.55 else (230, 240, 250)
            draw.text((x0 + 10, y0 + 22), f"{val * 100:.1f}%", fill=txt_color)

    # Per-class IoU bars on right
    bx, by = 480, 84
    draw.text((bx, 54), "Per-Class IoU & F1-Score", fill=(238, 246, 255))
    bar_w = 240
    for idx in range(5):
        c = metrics["per_class"][str(idx)]
        y = by + idx * 62
        draw.text((bx, y), f"{idx}: {c['name']}  (IoU={c['iou']:.3f}, F1={c['f1']:.3f})", fill=(220, 235, 250))
        draw.rectangle([bx, y + 18, bx + bar_w, y + 36], fill=(15, 34, 61), outline=(45, 90, 130))
        fill_w = int(bar_w * min(1.0, max(0.0, float(c["iou"]))))
        if fill_w > 0:
            draw.rectangle([bx, y + 18, bx + fill_w, y + 36], fill=OSD_RGB_PALETTE[idx])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate 5-class OSD U-Net on untouched 110 test images")
    parser.add_argument("--data", type=Path, default=Path("data/raw/osd"))
    parser.add_argument("--audit", type=Path, default=Path("data/osd_audit.json"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--checkpoint", type=str, default="best_model.pt")
    parser.add_argument("--num-visualizations", type=int, default=6)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    ckpt_path = args.run / args.checkpoint
    config = json.loads((args.run / "config.json").read_text(encoding="utf-8"))
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    stats = osd_data.OsdNormalizationStats(**ckpt["normalization"])

    audit = json.loads(args.audit.read_text(encoding="utf-8"))
    test_records = [r for r in audit["records"] if r["supplied_split"] == "test"]
    used_in_train_val = set(config["splits"]["train"]) | set(config["splits"]["val"])
    leaked = [r["sample_id"] for r in test_records if r["sample_id"] in used_in_train_val]
    if leaked:
        raise ValueError(f"Test leakage detected: {leaked[:5]}")

    model = osd_model.OsdUNet(
        in_channels=int(ckpt["in_channels"]),
        num_classes=int(ckpt["num_classes"]),
        base_channels=int(ckpt["base_channels"]),
    )
    model.load_state_dict(ckpt["model"])
    model.eval()

    total_cm = np.zeros((osd_data.NUM_OSD_CLASSES, osd_data.NUM_OSD_CLASSES), dtype=np.int64)
    per_sample: list[dict[str, Any]] = []
    vis_candidates: list[tuple[float, dict[str, Any], np.ndarray, np.ndarray, np.ndarray]] = []

    for rec in test_records:
        img_raw = osd_data.load_osd_image(args.data / rec["image"])
        gt_mask = osd_data.load_osd_mask(args.data / rec["label_1d"])
        norm_img = osd_data.normalize_osd_image(img_raw, stats)
        pred_mask = predict_full_image(model, norm_img)

        cm = osd_metrics.compute_multiclass_confusion(pred_mask, gt_mask)
        total_cm += cm
        m = osd_metrics.confusion_to_multiclass_metrics(cm)
        oil_iou = float(m["per_class"]["1"]["iou"])
        sample_summary = {
            "sample_id": rec["sample_id"],
            "mean_iou": m["mean_iou"],
            "oil_iou": oil_iou,
            "lookalike_iou": float(m["per_class"]["2"]["iou"]),
            "pixel_accuracy": m["pixel_accuracy"],
        }
        per_sample.append(sample_summary)
        # Keep samples that contain both oil and look-alike/other classes for informative visualization
        has_oil = bool(rec["class_counts"].get("1", 0) > 0)
        has_look = bool(rec["class_counts"].get("2", 0) > 0)
        score = oil_iou + (0.2 if (has_oil and has_look) else 0.0)
        vis_candidates.append((score, sample_summary, img_raw.astype(np.uint8), gt_mask, pred_mask))

    overall_metrics = osd_metrics.confusion_to_multiclass_metrics(total_cm)
    vis_dir = args.run / "visualizations"
    vis_candidates.sort(key=lambda item: item[0], reverse=True)
    # Pick top performing + median + challenging samples
    n_vis = min(args.num_visualizations, len(vis_candidates))
    chosen_indices: list[int] = []
    if n_vis > 0:
        chosen_indices = sorted({int(i) for i in np.linspace(0, len(vis_candidates) - 1, n_vis)})

    saved_vis: list[str] = []
    for idx in chosen_indices:
        _, info, raw_u8, gt_m, pred_m = vis_candidates[idx]
        fname = f"test_{info['sample_id'].replace('/', '_')}.png"
        out_file = vis_dir / fname
        save_prediction_panel(
            raw_u8, gt_m, pred_m, info["sample_id"], info["oil_iou"], info["mean_iou"], out_file
        )
        saved_vis.append(str(out_file).replace("\\", "/"))

    summary_img = vis_dir / "summary_metrics.png"
    save_confusion_summary_image(total_cm, overall_metrics, summary_img)
    saved_vis.append(str(summary_img).replace("\\", "/"))

    report = {
        "run": str(args.run).replace("\\", "/"),
        "checkpoint": args.checkpoint,
        "best_epoch": ckpt.get("best_epoch"),
        "test_samples_evaluated": len(test_records),
        "leakage_verified_clean": True,
        "confusion_matrix": total_cm.tolist(),
        "metrics": overall_metrics,
        "visualizations": saved_vis,
        "per_sample": per_sample,
    }
    (args.run / "test_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "test_samples_evaluated": len(test_records),
                "mean_iou": overall_metrics["mean_iou"],
                "pixel_accuracy": overall_metrics["pixel_accuracy"],
                "per_class": overall_metrics["per_class"],
                "confusion_matrix": total_cm.tolist(),
                "visualizations": saved_vis,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
