from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from src.osd_data import NUM_OSD_CLASSES, OSD_CLASS_NAMES
from src.osd_metrics import confusion_to_multiclass_metrics


def analyze_confusion_matrix(
    cm: np.ndarray,
    class_names: dict[int, str] = OSD_CLASS_NAMES,
) -> dict[str, Any]:
    """Produce detailed 5x5, Oil-vs-Lookalike, Oil FP/FN, and Ship imbalance analysis."""
    if cm.shape != (NUM_OSD_CLASSES, NUM_OSD_CLASSES):
        raise ValueError(f"Expected ({NUM_OSD_CLASSES}, {NUM_OSD_CLASSES}) confusion matrix")

    total = int(cm.sum())
    if total == 0:
        raise ValueError("Confusion matrix has zero total pixels")

    row_sums = cm.sum(axis=1, keepdims=True)
    col_sums = cm.sum(axis=0, keepdims=True)
    row_norm = np.divide(cm, np.maximum(row_sums, 1), dtype=np.float64)
    col_norm = np.divide(cm, np.maximum(col_sums, 1), dtype=np.float64)

    summary = confusion_to_multiclass_metrics(cm, class_names=class_names)

    # 1. Oil (1) vs Look-alike (2) confusion
    oil_support = int(cm[1, :].sum())
    look_support = int(cm[2, :].sum())
    oil_tp = int(cm[1, 1])
    look_tp = int(cm[2, 2])
    oil_as_look = int(cm[1, 2])
    look_as_oil = int(cm[2, 1])

    oil_total_fp = int(cm[:, 1].sum() - oil_tp)
    oil_total_fn = int(oil_support - oil_tp)

    oil_vs_lookalike = {
        "oil_tp": oil_tp,
        "lookalike_tp": look_tp,
        "oil_predicted_as_lookalike": oil_as_look,
        "oil_predicted_as_lookalike_pct_of_oil": round((oil_as_look / oil_support) * 100.0, 3)
        if oil_support
        else 0.0,
        "oil_predicted_as_lookalike_pct_of_oil_fn": round((oil_as_look / oil_total_fn) * 100.0, 3)
        if oil_total_fn
        else 0.0,
        "lookalike_predicted_as_oil": look_as_oil,
        "lookalike_predicted_as_oil_pct_of_lookalike": round((look_as_oil / look_support) * 100.0, 3)
        if look_support
        else 0.0,
        "lookalike_predicted_as_oil_pct_of_oil_fp": round((look_as_oil / oil_total_fp) * 100.0, 3)
        if oil_total_fp
        else 0.0,
        "submatrix_2x2": [
            [oil_tp, oil_as_look],
            [look_as_oil, look_tp],
        ],
    }

    # 2. Oil FP and FN decomposition across all other classes
    oil_fp_sources = {}
    oil_fn_targets = {}
    for cid in range(NUM_OSD_CLASSES):
        if cid == 1:
            continue
        fp_cnt = int(cm[cid, 1])
        fn_cnt = int(cm[1, cid])
        oil_fp_sources[str(cid)] = {
            "name": class_names[cid],
            "pixels": fp_cnt,
            "pct_of_oil_fp": round((fp_cnt / oil_total_fp) * 100.0, 3) if oil_total_fp else 0.0,
            "pct_of_true_class": round((fp_cnt / int(cm[cid, :].sum())) * 100.0, 4)
            if int(cm[cid, :].sum())
            else 0.0,
        }
        oil_fn_targets[str(cid)] = {
            "name": class_names[cid],
            "pixels": fn_cnt,
            "pct_of_oil_fn": round((fn_cnt / oil_total_fn) * 100.0, 3) if oil_total_fn else 0.0,
        }

    # 3. Class imbalance & Ship analysis
    sea_support = int(cm[0, :].sum())
    imbalance_profile = {}
    for cid in range(NUM_OSD_CLASSES):
        sup = int(cm[cid, :].sum())
        imbalance_profile[str(cid)] = {
            "name": class_names[cid],
            "support_pixels": sup,
            "dataset_share_pct": round((sup / total) * 100.0, 4),
            "ratio_vs_sea": round(sea_support / sup, 2) if sup else None,
            "iou": summary["per_class"][str(cid)]["iou"],
            "precision": summary["per_class"][str(cid)]["precision"],
            "recall": summary["per_class"][str(cid)]["recall"],
        }

    ship_support = int(cm[3, :].sum())
    ship_tp = int(cm[3, 3])
    ship_fp = int(cm[:, 3].sum() - ship_tp)
    ship_fn = int(ship_support - ship_tp)
    ship_fp_sources = {
        str(cid): {
            "name": class_names[cid],
            "pixels": int(cm[cid, 3]),
            "pct_of_ship_fp": round((int(cm[cid, 3]) / ship_fp) * 100.0, 3) if ship_fp else 0.0,
        }
        for cid in range(NUM_OSD_CLASSES)
        if cid != 3
    }

    return {
        "total_pixels": total,
        "summary_metrics": summary,
        "row_normalized_pct": [[round(float(v * 100.0), 3) for v in row] for row in row_norm],
        "col_normalized_pct": [[round(float(v * 100.0), 3) for v in row] for row in col_norm],
        "oil_vs_lookalike": oil_vs_lookalike,
        "oil_error_breakdown": {
            "oil_tp": oil_tp,
            "oil_total_fp": oil_total_fp,
            "oil_total_fn": oil_total_fn,
            "fp_sources": oil_fp_sources,
            "fn_targets": oil_fn_targets,
        },
        "ship_analysis": {
            "ship_tp": ship_tp,
            "ship_fp": ship_fp,
            "ship_fn": ship_fn,
            "ship_support": ship_support,
            "dataset_share_pct": round((ship_support / total) * 100.0, 4),
            "imbalance_vs_sea": round(sea_support / ship_support, 2) if ship_support else None,
            "fp_sources": ship_fp_sources,
        },
        "class_imbalance_profile": imbalance_profile,
    }


def build_error_highlight_rgb(
    raw_gray_u8: np.ndarray,
    gt_mask: np.ndarray,
    pred_mask: np.ndarray,
) -> np.ndarray:
    """Create an error highlight map highlighting incorrectly predicted regions.

    Correct pixels are dimmed grayscale so errors pop out clearly:
      - Red (244, 63, 94): Look-alike -> Oil FP
      - Orange (249, 115, 22): Sea/Land/Ship -> Oil FP
      - Magenta (217, 70, 239): Oil -> Look-alike FN
      - Yellow (250, 204, 21): Oil -> Sea/Other FN
      - Blue (59, 130, 246): Other class errors (e.g. Ship/Land/Sea confusion)
    """
    if gt_mask.shape != pred_mask.shape or raw_gray_u8.shape != gt_mask.shape:
        raise ValueError("Input image, ground truth, and prediction shapes must match")

    dim = (raw_gray_u8.astype(np.float32) * 0.35).astype(np.uint8)
    out = np.stack([dim, dim, dim], axis=-1)

    mismatch = gt_mask != pred_mask
    look_to_oil = (gt_mask == 2) & (pred_mask == 1)
    other_to_oil = (gt_mask != 1) & (gt_mask != 2) & (pred_mask == 1)
    oil_to_look = (gt_mask == 1) & (pred_mask == 2)
    oil_to_other = (gt_mask == 1) & (pred_mask != 1) & (pred_mask != 2)
    other_err = mismatch & (gt_mask != 1) & (pred_mask != 1)

    out[other_err] = [59, 130, 246]
    out[other_to_oil] = [249, 115, 22]
    out[look_to_oil] = [244, 63, 94]
    out[oil_to_other] = [250, 204, 21]
    out[oil_to_look] = [217, 70, 239]
    return out


def save_error_panel(
    raw_gray_u8: np.ndarray,
    gt_mask: np.ndarray,
    pred_mask: np.ndarray,
    sample_id: str,
    oil_fp: int,
    oil_fn: int,
    look_as_oil: int,
    out_path: Path,
) -> None:
    from eval_osd import mask_to_rgb

    scale = 0.42
    h, w = raw_gray_u8.shape
    pw, ph = max(1, int(w * scale)), max(1, int(h * scale))

    sar_rgb = np.stack([raw_gray_u8, raw_gray_u8, raw_gray_u8], axis=-1)
    err_rgb = build_error_highlight_rgb(raw_gray_u8, gt_mask, pred_mask)

    panels = [
        ("Input SAR", Image.fromarray(sar_rgb).resize((pw, ph), Image.Resampling.BILINEAR)),
        ("Ground Truth", Image.fromarray(mask_to_rgb(gt_mask)).resize((pw, ph), Image.Resampling.NEAREST)),
        ("Prediction", Image.fromarray(mask_to_rgb(pred_mask)).resize((pw, ph), Image.Resampling.NEAREST)),
        ("Error Highlight", Image.fromarray(err_rgb).resize((pw, ph), Image.Resampling.NEAREST)),
    ]

    pad = 14
    header_h = 46
    footer_h = 40
    canvas = Image.new("RGB", (pw * 4 + pad * 5, header_h + ph + footer_h + pad), (7, 18, 34))
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (pad, 12),
        f"{sample_id}  |  Oil FP: {oil_fp:,} px (Look->Oil: {look_as_oil:,})  |  Oil FN: {oil_fn:,} px",
        fill=(238, 246, 255),
    )

    for idx, (title, im) in enumerate(panels):
        x = pad + idx * (pw + pad)
        draw.text((x, header_h - 16), title, fill=(34, 211, 238))
        canvas.paste(im, (x, header_h))

    legend = [
        ((244, 63, 94), "Look->Oil FP"),
        ((249, 115, 22), "Sea/Land->Oil FP"),
        ((217, 70, 239), "Oil->Look FN"),
        ((250, 204, 21), "Oil->Sea/Other FN"),
        ((59, 130, 246), "Non-Oil Error"),
    ]
    lx = pad
    ly = header_h + ph + 12
    for color, label in legend:
        draw.rectangle([lx, ly, lx + 14, ly + 14], fill=color, outline=(180, 200, 220))
        draw.text((lx + 20, ly + 1), label, fill=(210, 225, 240))
        lx += 165

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def save_error_breakdown_chart(analysis: dict[str, Any], out_path: Path) -> None:
    w, h = 960, 420
    canvas = Image.new("RGB", (w, h), (7, 18, 34))
    draw = ImageDraw.Draw(canvas)

    oil_err = analysis["oil_error_breakdown"]
    ovl = analysis["oil_vs_lookalike"]
    draw.text(
        (24, 18),
        f"OSD Error Analysis  |  Oil FP: {oil_err['oil_total_fp']:,} px  |  Oil FN: {oil_err['oil_total_fn']:,} px  |  Look->Oil: {ovl['lookalike_predicted_as_oil']:,} px",
        fill=(34, 211, 238),
    )

    # Left: Oil FP Sources
    draw.text((24, 56), "Oil False-Positive Sources (% of Oil FPs)", fill=(238, 246, 255))
    fp_colors = {"0": (56, 189, 248), "2": (244, 63, 94), "3": (153, 76, 0), "4": (16, 185, 129)}
    y = 88
    for cid in ("0", "2", "4", "3"):
        item = oil_err["fp_sources"][cid]
        pct = float(item["pct_of_oil_fp"])
        draw.text((24, y), f"{item['name']}: {pct:.1f}% ({item['pixels']:,} px)", fill=(215, 230, 245))
        draw.rectangle([24, y + 18, 420, y + 36], fill=(15, 34, 61), outline=(45, 90, 130))
        fw = int(396 * min(1.0, pct / 100.0))
        if fw > 0:
            draw.rectangle([24, y + 18, 24 + fw, y + 36], fill=fp_colors[cid])
        y += 66

    # Right: Oil FN Targets + Ship Imbalance
    draw.text((490, 56), "Oil False-Negative Targets (% of Missed Oil)", fill=(238, 246, 255))
    y = 88
    for cid in ("2", "0", "4", "3"):
        item = oil_err["fn_targets"][cid]
        pct = float(item["pct_of_oil_fn"])
        draw.text((490, y), f"Missed as {item['name']}: {pct:.1f}% ({item['pixels']:,} px)", fill=(215, 230, 245))
        draw.rectangle([490, y + 18, 920, y + 36], fill=(15, 34, 61), outline=(45, 90, 130))
        fw = int(430 * min(1.0, pct / 100.0))
        if fw > 0:
            draw.rectangle([490, y + 18, 490 + fw, y + 36], fill=(217, 70, 239) if cid == "2" else (250, 204, 21))
        y += 66

    ship = analysis["ship_analysis"]
    draw.text(
        (24, 368),
        f"Ship Imbalance: {ship['dataset_share_pct']}% of pixels (1:{ship['imbalance_vs_sea']} vs Sea)  |  Ship TP: {ship['ship_tp']:,}  FP: {ship['ship_fp']:,}",
        fill=(245, 158, 11),
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
