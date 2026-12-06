from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src import osd_data, osd_model, osd_uncertainty


def _predict_logits_full(model: torch.nn.Module, norm_img: np.ndarray) -> np.ndarray:
    """Return full-resolution (5, H, W) logits for a single normalized OSD image."""
    h, w = norm_img.shape
    pad_h = (8 - (h % 8)) % 8
    pad_w = (8 - (w % 8)) % 8
    tensor = torch.from_numpy(norm_img)[None, None, :, :]
    if pad_h or pad_w:
        tensor = torch.nn.functional.pad(tensor, (0, pad_w, 0, pad_h), mode="reflect")
    with torch.no_grad():
        logits = model(tensor)[0, :, :h, :w].cpu().numpy().astype(np.float32)
    return logits


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Phase 4: Validation-only temperature calibration, confidence maps & human-review deferral"
    )
    parser.add_argument("--data", type=Path, default=Path("data/raw/osd"))
    parser.add_argument("--audit", type=Path, default=Path("data/osd_audit.json"))
    parser.add_argument("--run", type=Path, default=Path("runs/osd_5class_baseline"))
    parser.add_argument("--checkpoint", type=str, default="best_model.pt")
    parser.add_argument("--sample-stride", type=int, default=4, help="Subsampling stride for ECE/NLL fitting")
    parser.add_argument("--num-visualizations", type=int, default=6)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    config = json.loads((args.run / "config.json").read_text(encoding="utf-8"))
    ckpt = torch.load(args.run / args.checkpoint, map_location="cpu", weights_only=True)
    stats = osd_data.OsdNormalizationStats(**ckpt["normalization"])

    audit = json.loads(args.audit.read_text(encoding="utf-8"))
    by_id = {r["sample_id"]: r for r in audit["records"]}

    val_records = [by_id[sid] for sid in config["splits"]["val"]]
    test_records = [r for r in audit["records"] if r["supplied_split"] == "test"]
    used_train_val = set(config["splits"]["train"]) | set(config["splits"]["val"])
    if any(r["sample_id"] in used_train_val for r in test_records):
        raise ValueError("Test leakage detected")

    model = osd_model.OsdUNet(
        in_channels=int(ckpt["in_channels"]),
        num_classes=int(ckpt["num_classes"]),
        base_channels=int(ckpt["base_channels"]),
    )
    model.load_state_dict(ckpt["model"])
    model.eval()

    # 1. Fit Temperature Scaling strictly on VALIDATION logits (subsampled cleanly for speed)
    val_logits_list: list[np.ndarray] = []
    val_targets_list: list[np.ndarray] = []
    stride = args.sample_stride
    for rec in val_records:
        img = osd_data.load_osd_image(args.data / rec["image"])
        gt = osd_data.load_osd_mask(args.data / rec["label_1d"])
        logits = _predict_logits_full(model, osd_data.normalize_osd_image(img, stats))
        sub_logits = logits[:, ::stride, ::stride].reshape(osd_data.NUM_OSD_CLASSES, -1)
        sub_gt = gt[::stride, ::stride].ravel()
        val_logits_list.append(sub_logits)
        val_targets_list.append(sub_gt)

    val_logits_flat = np.concatenate(val_logits_list, axis=1)
    val_targets_flat = np.concatenate(val_targets_list, axis=0)

    val_probs_before = osd_uncertainty.softmax_probs(val_logits_flat, temperature=1.0)
    val_cal_before = osd_uncertainty.compute_calibration_metrics(val_probs_before, val_targets_flat)

    temp_fit = osd_uncertainty.fit_temperature_scaling(val_logits_flat, val_targets_flat)
    temperature = float(temp_fit["temperature"])

    val_probs_after = osd_uncertainty.softmax_probs(val_logits_flat, temperature=temperature)
    val_cal_after = osd_uncertainty.compute_calibration_metrics(val_probs_after, val_targets_flat)

    # 2. Apply frozen temperature T & predeclared human-review policy on untouched 110 TEST scenes
    policy = osd_uncertainty.ReviewPolicy(
        confidence_threshold=0.70,
        margin_threshold=0.25,
        entropy_threshold=0.65,
        min_oil_pixels=250,
        defer_oil_fraction=0.35,
    )

    test_logits_list: list[np.ndarray] = []
    test_targets_list: list[np.ndarray] = []
    scene_decisions: list[dict[str, Any]] = []
    review_counts: dict[str, int] = {
        "AUTO_OIL_ALERT": 0,
        "DEFER_HUMAN_REVIEW": 0,
        "NO_OIL_ALERT": 0,
    }
    vis_candidates: list[tuple[float, dict[str, Any], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []

    for rec in test_records:
        raw_img = osd_data.load_osd_image(args.data / rec["image"])
        gt = osd_data.load_osd_mask(args.data / rec["label_1d"])
        logits = _predict_logits_full(model, osd_data.normalize_osd_image(raw_img, stats))

        test_logits_list.append(logits[:, ::stride, ::stride].reshape(osd_data.NUM_OSD_CLASSES, -1))
        test_targets_list.append(gt[::stride, ::stride].ravel())

        probs_cal = osd_uncertainty.softmax_probs(logits, temperature=temperature)
        maps = osd_uncertainty.compute_confidence_and_uncertainty(probs_cal)
        decision = osd_uncertainty.evaluate_scene_review_policy(
            probs_cal, policy=policy, sample_id=rec["sample_id"]
        )
        uncertain_oil_mask = decision.pop("uncertain_oil_mask")
        decision.pop("uncertain_mask")

        gt_oil_pixels = int((gt == 1).sum())
        gt_look_pixels = int((gt == 2).sum())
        decision["gt_oil_pixels"] = gt_oil_pixels
        decision["gt_lookalike_pixels"] = gt_look_pixels
        decision["has_gt_oil"] = gt_oil_pixels > 0

        review_counts[decision["review_status"]] += 1
        scene_decisions.append(decision)

        # Rank diverse scenes for confidence/uncertainty visualization
        score = float(decision["uncertain_oil_pixels"]) + (500.0 if decision["defer_to_human"] else 0.0)
        vis_candidates.append(
            (
                score,
                decision,
                raw_img.astype(np.uint8),
                gt,
                maps["pred_class"],
                maps["confidence"],
                uncertain_oil_mask,
            )
        )

    test_logits_flat = np.concatenate(test_logits_list, axis=1)
    test_targets_flat = np.concatenate(test_targets_list, axis=0)
    test_probs_before = osd_uncertainty.softmax_probs(test_logits_flat, temperature=1.0)
    test_probs_after = osd_uncertainty.softmax_probs(test_logits_flat, temperature=temperature)

    test_cal_before = osd_uncertainty.compute_calibration_metrics(test_probs_before, test_targets_flat)
    test_cal_after = osd_uncertainty.compute_calibration_metrics(test_probs_after, test_targets_flat)

    test_confs = np.max(test_probs_after, axis=0)
    test_corr = np.argmax(test_probs_after, axis=0) == test_targets_flat
    risk_cov = osd_uncertainty.compute_risk_coverage_curve(test_confs, test_corr)

    # Audit how human-review deferral handles false alarms vs real spills
    deferred = [d for d in scene_decisions if d["defer_to_human"]]
    auto_alerts = [d for d in scene_decisions if d["review_status"] == "AUTO_OIL_ALERT"]
    no_alerts = [d for d in scene_decisions if d["review_status"] == "NO_OIL_ALERT"]

    out_dir = args.run / "phase4_calibration"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Save representative confidence + human-review visualizations (deferred + auto-alert examples)
    vis_candidates.sort(key=lambda x: x[0], reverse=True)
    chosen = list(vis_candidates[: max(1, args.num_visualizations - 1)])
    # Also include highest-confidence AUTO_OIL_ALERT if any exists
    auto_candidates = [c for c in vis_candidates if c[1]["review_status"] == "AUTO_OIL_ALERT"]
    if auto_candidates:
        chosen.append(auto_candidates[-1])

    saved_vis: list[str] = []
    seen_ids: set[str] = set()
    for _, dec, raw_u8, gt_m, pred_m, conf_map, u_oil in chosen:
        if dec["sample_id"] in seen_ids:
            continue
        seen_ids.add(dec["sample_id"])
        vis_path = out_dir / f"conf_review_{dec['sample_id'].replace('/', '_')}.png"
        osd_uncertainty.save_confidence_uncertainty_panel(
            raw_u8, gt_m, pred_m, conf_map, u_oil, dec, vis_path
        )
        saved_vis.append(str(vis_path).replace("\\", "/"))

    summary_chart = out_dir / "calibration_and_review_summary.png"
    osd_uncertainty.save_calibration_and_review_chart(
        val_cal_before, val_cal_after, temperature, review_counts, risk_cov, summary_chart
    )
    saved_vis.append(str(summary_chart).replace("\\", "/"))

    report = {
        "run": str(args.run).replace("\\", "/"),
        "checkpoint": args.checkpoint,
        "calibration_fit_split": "val (150 samples; test never used for fitting)",
        "temperature_scaling": temp_fit,
        "review_policy": {
            "confidence_threshold": policy.confidence_threshold,
            "margin_threshold": policy.margin_threshold,
            "entropy_threshold": policy.entropy_threshold,
            "min_oil_pixels": policy.min_oil_pixels,
            "defer_oil_fraction": policy.defer_oil_fraction,
        },
        "validation_calibration": {
            "before": val_cal_before,
            "after": val_cal_after,
        },
        "test_calibration": {
            "before": test_cal_before,
            "after": test_cal_after,
        },
        "test_risk_coverage": risk_cov,
        "test_triage_summary": {
            "total_test_scenes": len(scene_decisions),
            "counts": review_counts,
            "deferred_false_alarm_scenes_without_gt_oil": sum(
                1 for d in deferred if not d["has_gt_oil"]
            ),
            "deferred_scenes_with_gt_oil": sum(1 for d in deferred if d["has_gt_oil"]),
            "auto_alert_scenes_with_gt_oil": sum(1 for d in auto_alerts if d["has_gt_oil"]),
            "auto_alert_false_alarm_scenes_without_gt_oil": sum(
                1 for d in auto_alerts if not d["has_gt_oil"]
            ),
            "no_alert_missed_gt_oil_scenes": sum(1 for d in no_alerts if d["has_gt_oil"]),
        },
        "visualizations": saved_vis,
        "scene_decisions": scene_decisions,
    }
    (out_dir / "calibration_and_review.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "temperature": temperature,
                "val_ece_before": val_cal_before["ece"],
                "val_ece_after": val_cal_after["ece"],
                "test_ece_before": test_cal_before["ece"],
                "test_ece_after": test_cal_after["ece"],
                "test_nll_before": test_cal_before["nll"],
                "test_nll_after": test_cal_after["nll"],
                "aurc": risk_cov["aurc"],
                "triage": report["test_triage_summary"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
