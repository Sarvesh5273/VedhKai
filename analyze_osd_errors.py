from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from eval_osd import predict_full_image
from src import osd_data, osd_error_analysis, osd_metrics, osd_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Run detailed Phase 3 OSD error analysis & error visualizations")
    parser.add_argument("--data", type=Path, default=Path("data/raw/osd"))
    parser.add_argument("--audit", type=Path, default=Path("data/osd_audit.json"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--checkpoint", type=str, default="best_model.pt")
    parser.add_argument("--num-visualizations", type=int, default=6)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    config = json.loads((args.run / "config.json").read_text(encoding="utf-8"))
    ckpt = torch.load(args.run / args.checkpoint, map_location="cpu", weights_only=True)
    stats = osd_data.OsdNormalizationStats(**ckpt["normalization"])

    audit = json.loads(args.audit.read_text(encoding="utf-8"))
    by_id = {r["sample_id"]: r for r in audit["records"]}
    if args.split == "val":
        records = [by_id[sid] for sid in config["splits"]["val"]]
    else:
        records = [r for r in audit["records"] if r["supplied_split"] == "test"]

    model = osd_model.OsdUNet(
        in_channels=int(ckpt["in_channels"]),
        num_classes=int(ckpt["num_classes"]),
        base_channels=int(ckpt["base_channels"]),
    )
    model.load_state_dict(ckpt["model"])
    model.eval()

    total_cm = np.zeros((osd_data.NUM_OSD_CLASSES, osd_data.NUM_OSD_CLASSES), dtype=np.int64)
    candidates: list[tuple[int, dict[str, Any], np.ndarray, np.ndarray, np.ndarray]] = []

    for rec in records:
        raw_img = osd_data.load_osd_image(args.data / rec["image"])
        gt_mask = osd_data.load_osd_mask(args.data / rec["label_1d"])
        norm_img = osd_data.normalize_osd_image(raw_img, stats)
        pred_mask = predict_full_image(model, norm_img)
        cm = osd_metrics.compute_multiclass_confusion(pred_mask, gt_mask)
        total_cm += cm

        oil_fp = int(cm[:, 1].sum() - cm[1, 1])
        oil_fn = int(cm[1, :].sum() - cm[1, 1])
        look_as_oil = int(cm[2, 1])
        oil_as_look = int(cm[1, 2])
        error_score = oil_fp + oil_fn + 2 * (look_as_oil + oil_as_look)
        candidates.append(
            (
                error_score,
                {
                    "sample_id": rec["sample_id"],
                    "oil_fp": oil_fp,
                    "oil_fn": oil_fn,
                    "look_as_oil": look_as_oil,
                    "oil_as_look": oil_as_look,
                },
                raw_img.astype(np.uint8),
                gt_mask,
                pred_mask,
            )
        )

    analysis = osd_error_analysis.analyze_confusion_matrix(total_cm)
    out_dir = args.run / "error_analysis"
    out_dir.mkdir(parents=True, exist_ok=True)

    candidates.sort(key=lambda x: x[0], reverse=True)
    saved_vis: list[str] = []
    for _, info, raw_u8, gt_m, pred_m in candidates[: args.num_visualizations]:
        fname = f"err_{args.split}_{info['sample_id'].replace('/', '_')}.png"
        vis_path = out_dir / fname
        osd_error_analysis.save_error_panel(
            raw_u8,
            gt_m,
            pred_m,
            info["sample_id"],
            info["oil_fp"],
            info["oil_fn"],
            info["look_as_oil"],
            vis_path,
        )
        saved_vis.append(str(vis_path).replace("\\", "/"))

    chart_path = out_dir / f"error_breakdown_{args.split}.png"
    osd_error_analysis.save_error_breakdown_chart(analysis, chart_path)
    saved_vis.append(str(chart_path).replace("\\", "/"))

    report = {
        "run": str(args.run).replace("\\", "/"),
        "split": args.split,
        "samples_analyzed": len(records),
        "confusion_matrix": total_cm.tolist(),
        "analysis": analysis,
        "worst_error_samples": [c[1] for c in candidates[:10]],
        "visualizations": saved_vis,
    }
    (out_dir / f"error_analysis_{args.split}.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps({"split": args.split, **analysis["oil_vs_lookalike"], **analysis["oil_error_breakdown"]}, indent=2))


if __name__ == "__main__":
    main()
