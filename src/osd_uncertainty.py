from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from src.osd_data import NUM_OSD_CLASSES


@dataclass(frozen=True)
class ReviewPolicy:
    confidence_threshold: float = 0.70
    margin_threshold: float = 0.25
    entropy_threshold: float = 0.65
    min_oil_pixels: int = 250
    defer_oil_fraction: float = 0.35

    def __post_init__(self) -> None:
        if not (0.0 < self.confidence_threshold <= 1.0):
            raise ValueError("confidence_threshold must be in (0, 1]")
        if not (0.0 <= self.margin_threshold <= 1.0):
            raise ValueError("margin_threshold must be in [0, 1]")
        if not (0.0 < self.entropy_threshold <= 1.0):
            raise ValueError("entropy_threshold must be in (0, 1]")
        if self.min_oil_pixels < 1:
            raise ValueError("min_oil_pixels must be >= 1")
        if not (0.0 < self.defer_oil_fraction <= 1.0):
            raise ValueError("defer_oil_fraction must be in (0, 1]")


def softmax_probs(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Numerically stable softmax over axis=0 for (C, H, W) or (C, N) logits."""
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError("Temperature must be positive and finite")
    scaled = logits.astype(np.float64) / float(temperature)
    shifted = scaled - np.max(scaled, axis=0, keepdims=True)
    exps = np.exp(shifted)
    return (exps / np.sum(exps, axis=0, keepdims=True)).astype(np.float32)


def compute_confidence_and_uncertainty(probs: np.ndarray) -> dict[str, np.ndarray]:
    """Compute per-pixel prediction, max confidence, top-2 margin, and normalized entropy.

    Expects `probs` of shape (C, H, W) summing to 1 along axis 0.
    """
    if probs.ndim != 3 or probs.shape[0] < 2:
        raise ValueError(f"Expected 3D probabilities (C, H, W) with C>=2, got {probs.shape}")
    num_classes = probs.shape[0]
    p = np.clip(probs.astype(np.float64), 1e-12, 1.0)
    pred_class = np.argmax(p, axis=0).astype(np.int64)
    sorted_p = np.sort(p, axis=0)
    confidence = sorted_p[-1].astype(np.float32)
    margin = (sorted_p[-1] - sorted_p[-2]).astype(np.float32)
    entropy = -np.sum(p * np.log(p), axis=0) / math.log(num_classes)
    normalized_entropy = np.clip(entropy, 0.0, 1.0).astype(np.float32)

    oil_look_diff = np.abs(p[1] - p[2]) if num_classes >= 3 else np.ones_like(confidence)
    oil_look_ambiguity = np.clip(1.0 - oil_look_diff, 0.0, 1.0).astype(np.float32)

    return {
        "pred_class": pred_class,
        "confidence": confidence,
        "margin": margin,
        "normalized_entropy": normalized_entropy,
        "oil_lookalike_ambiguity": oil_look_ambiguity,
    }


def compute_calibration_metrics(
    probs_flat: np.ndarray,
    targets_flat: np.ndarray,
    n_bins: int = 15,
) -> dict[str, Any]:
    """Compute multi-class ECE, NLL, Brier score, and reliability bins on (C, N) probabilities."""
    if probs_flat.ndim != 2 or targets_flat.ndim != 1:
        raise ValueError("Expected probs (C, N) and 1D targets (N,)")
    num_classes, n_samples = probs_flat.shape
    if targets_flat.shape[0] != n_samples or n_samples == 0:
        raise ValueError("Mismatched or empty sample counts for calibration")

    p = np.clip(probs_flat.astype(np.float64), 1e-12, 1.0)
    p = p / np.sum(p, axis=0, keepdims=True)
    preds = np.argmax(p, axis=0)
    confs = np.max(p, axis=0)
    correct = (preds == targets_flat).astype(np.float64)

    nll = float(-np.mean(np.log(p[targets_flat, np.arange(n_samples)])))

    one_hot = np.zeros_like(p)
    one_hot[targets_flat, np.arange(n_samples)] = 1.0
    brier = float(np.mean(np.sum((p - one_hot) ** 2, axis=0)))

    # Oil-specific binary calibration (class 1 vs rest)
    oil_prob = p[1] if num_classes > 1 else np.zeros(n_samples)
    oil_true = (targets_flat == 1).astype(np.float64)
    oil_brier = float(np.mean((oil_prob - oil_true) ** 2))

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins_out: list[dict[str, Any]] = []
    for b in range(n_bins):
        lo, hi = float(bin_edges[b]), float(bin_edges[b + 1])
        mask = (confs > lo) & (confs <= hi) if b > 0 else (confs >= lo) & (confs <= hi)
        cnt = int(mask.sum())
        if cnt == 0:
            bins_out.append({"bin_low": round(lo, 4), "bin_high": round(hi, 4), "count": 0, "acc": None, "conf": None})
            continue
        acc = float(correct[mask].mean())
        conf = float(confs[mask].mean())
        ece += (cnt / n_samples) * abs(acc - conf)
        bins_out.append({
            "bin_low": round(lo, 4),
            "bin_high": round(hi, 4),
            "count": cnt,
            "acc": round(acc, 6),
            "conf": round(conf, 6),
        })

    return {
        "n_samples": n_samples,
        "ece": round(float(ece), 6),
        "nll": round(nll, 6),
        "brier": round(brier, 6),
        "oil_brier": round(oil_brier, 6),
        "accuracy": round(float(correct.mean()), 6),
        "mean_confidence": round(float(confs.mean()), 6),
        "bins": bins_out,
    }


def fit_temperature_scaling(
    val_logits_flat: np.ndarray,
    val_targets_flat: np.ndarray,
    t_min: float = 0.25,
    t_max: float = 5.0,
) -> dict[str, Any]:
    """Fit scalar temperature T > 0 strictly on validation logits minimizing NLL."""
    if val_logits_flat.ndim != 2 or val_targets_flat.ndim != 1:
        raise ValueError("Expected logits (C, N) and targets (N,)")
    if val_logits_flat.shape[1] != val_targets_flat.shape[0] or val_targets_flat.size == 0:
        raise ValueError("Logits and targets must be non-empty and aligned")

    logits64 = val_logits_flat.astype(np.float64)
    n = val_targets_flat.shape[0]
    idx = np.arange(n)

    def nll_for_temp(t: float) -> float:
        scaled = logits64 / t
        scaled = scaled - np.max(scaled, axis=0, keepdims=True)
        log_sum_exp = np.log(np.sum(np.exp(scaled), axis=0))
        target_logits = scaled[val_targets_flat, idx]
        return float(np.mean(log_sum_exp - target_logits))

    # Coarse grid search followed by golden-section refinement (fast, deterministic, convex)
    grid = np.linspace(t_min, t_max, 40)
    best_idx = int(np.argmin([nll_for_temp(float(t)) for t in grid]))
    lo = float(grid[max(0, best_idx - 1)])
    hi = float(grid[min(len(grid) - 1, best_idx + 1)])

    phi = (math.sqrt(5.0) - 1.0) / 2.0
    c = hi - phi * (hi - lo)
    d = lo + phi * (hi - lo)
    fc = nll_for_temp(c)
    fd = nll_for_temp(d)
    for _ in range(30):
        if fc < fd:
            hi = d
            d = c
            fd = fc
            c = hi - phi * (hi - lo)
            fc = nll_for_temp(c)
        else:
            lo = c
            c = d
            fc = fd
            d = lo + phi * (hi - lo)
            fd = nll_for_temp(d)

    best_t = 0.5 * (lo + hi)
    return {
        "temperature": round(best_t, 5),
        "val_nll_before": round(nll_for_temp(1.0), 6),
        "val_nll_after": round(nll_for_temp(best_t), 6),
    }


def evaluate_scene_review_policy(
    probs: np.ndarray,
    policy: ReviewPolicy | None = None,
    sample_id: str = "",
) -> dict[str, Any]:
    """Classify scene into AUTO_OIL_ALERT, DEFER_HUMAN_REVIEW, or NO_OIL_ALERT."""
    pol = policy or ReviewPolicy()
    maps = compute_confidence_and_uncertainty(probs)
    pred = maps["pred_class"]
    conf = maps["confidence"]
    margin = maps["margin"]
    entropy = maps["normalized_entropy"]

    uncertain_px = (
        (conf < pol.confidence_threshold)
        | (margin < pol.margin_threshold)
        | (entropy > pol.entropy_threshold)
    )

    oil_pred_mask = pred == 1
    oil_pixels = int(oil_pred_mask.sum())

    # Also catch pixels where Oil probability competes closely with Look-alike (potential missed/borderline oil)
    oil_candidate_mask = oil_pred_mask | ((probs[1] >= 0.20) & (probs[2] >= 0.20))
    uncertain_oil_mask = oil_candidate_mask & uncertain_px
    uncertain_oil_pixels = int(uncertain_oil_mask.sum())

    mean_oil_conf = float(conf[oil_pred_mask].mean()) if oil_pixels > 0 else 1.0
    mean_oil_margin = float(margin[oil_pred_mask].mean()) if oil_pixels > 0 else 1.0
    mean_oil_entropy = float(entropy[oil_pred_mask].mean()) if oil_pixels > 0 else 0.0
    oil_uncertain_frac = (
        float((uncertain_px & oil_pred_mask).sum()) / oil_pixels if oil_pixels > 0 else 0.0
    )

    reasons: list[str] = []
    if oil_pixels < pol.min_oil_pixels and uncertain_oil_pixels < pol.min_oil_pixels:
        status = "NO_OIL_ALERT"
        defer = False
        reasons.append("Predicted oil and ambiguous oil-candidate pixels below alert threshold.")
    else:
        if oil_pixels >= pol.min_oil_pixels:
            if oil_uncertain_frac >= pol.defer_oil_fraction:
                reasons.append(
                    f"{oil_uncertain_frac * 100:.1f}% of predicted oil pixels are uncertain."
                )
            if mean_oil_conf < pol.confidence_threshold:
                reasons.append(
                    f"Mean oil confidence {mean_oil_conf:.3f} < {pol.confidence_threshold:.2f}."
                )
            if mean_oil_margin < pol.margin_threshold:
                reasons.append(
                    f"Mean Oil vs 2nd-class margin {mean_oil_margin:.3f} < {pol.margin_threshold:.2f}."
                )
        if oil_pixels < pol.min_oil_pixels and uncertain_oil_pixels >= pol.min_oil_pixels:
            reasons.append(
                f"{uncertain_oil_pixels} borderline Oil/Look-alike pixels detected without clear spill."
            )

        if reasons:
            status = "DEFER_HUMAN_REVIEW"
            defer = True
        else:
            status = "AUTO_OIL_ALERT"
            defer = False
            reasons.append("Oil prediction passes calibrated confidence and margin thresholds.")

    return {
        "sample_id": sample_id,
        "review_status": status,
        "defer_to_human": defer,
        "reasons": reasons,
        "predicted_oil_pixels": oil_pixels,
        "uncertain_oil_pixels": uncertain_oil_pixels,
        "oil_uncertain_fraction": round(oil_uncertain_frac, 4),
        "mean_oil_confidence": round(mean_oil_conf, 4),
        "mean_oil_margin": round(mean_oil_margin, 4),
        "mean_oil_entropy": round(mean_oil_entropy, 4),
        "overall_uncertain_fraction": round(float(uncertain_px.mean()), 4),
        "uncertain_mask": uncertain_px,
        "uncertain_oil_mask": uncertain_oil_mask,
    }


def compute_risk_coverage_curve(
    confs: np.ndarray,
    correct: np.ndarray,
    coverages: tuple[float, ...] = (1.0, 0.9, 0.8, 0.7, 0.6, 0.5),
) -> dict[str, Any]:
    """Compute risk (error rate) at varying coverage levels sorted by confidence descending."""
    if confs.shape != correct.shape or confs.size == 0:
        raise ValueError("confs and correct must be non-empty arrays with matching shape")
    order = np.argsort(-confs, kind="mergesort")
    sorted_corr = correct[order].astype(np.float64)
    n = sorted_corr.size
    cum_corr = np.cumsum(sorted_corr)

    points: list[dict[str, float]] = []
    risks: list[float] = []
    covs: list[float] = []
    for cov in sorted(coverages):
        k = max(1, min(n, int(round(cov * n))))
        acc = float(cum_corr[k - 1] / k)
        risk = 1.0 - acc
        cov_actual = k / n
        covs.append(cov_actual)
        risks.append(risk)
        points.append({
            "coverage": round(cov_actual, 3),
            "accuracy": round(acc, 5),
            "risk": round(risk, 5),
            "confidence_cutoff": round(float(confs[order[k - 1]]), 4),
        })

    # Trapezoidal AURC over sorted coverages
    aurc = 0.0
    for i in range(1, len(covs)):
        aurc += 0.5 * (risks[i] + risks[i - 1]) * (covs[i] - covs[i - 1])

    return {"aurc": round(float(aurc), 6), "points": points}


def _confidence_heatmap_rgb(confidence: np.ndarray) -> np.ndarray:
    """Colorize confidence [0..1] into a dark-blue/amber/cyan heatmap (low=red/amber, high=cyan)."""
    c = np.clip(confidence, 0.0, 1.0)
    r = np.where(c < 0.6, 244, (244 * (1.0 - c) / 0.4)).astype(np.uint8)
    g = (60 + 170 * c).astype(np.uint8)
    b = np.where(c < 0.5, 70, (70 + 175 * (c - 0.5) / 0.5)).astype(np.uint8)
    return np.stack([r, g, b], axis=-1)


def save_confidence_uncertainty_panel(
    raw_gray_u8: np.ndarray,
    gt_mask: np.ndarray,
    pred_mask: np.ndarray,
    confidence: np.ndarray,
    uncertain_oil_mask: np.ndarray,
    decision: dict[str, Any],
    out_path: Path,
) -> None:
    """Render 4-panel visualization: SAR | Pred Mask | Confidence Map | Human Review Flagged."""
    from eval_osd import mask_to_rgb

    scale = 0.42
    h, w = raw_gray_u8.shape
    pw, ph = max(1, int(w * scale)), max(1, int(h * scale))

    sar_rgb = np.stack([raw_gray_u8, raw_gray_u8, raw_gray_u8], axis=-1)
    conf_rgb = _confidence_heatmap_rgb(confidence)

    # Human review overlay: dimmed SAR + coral for high-conf oil, amber for deferred/uncertain oil
    review_rgb = (sar_rgb.astype(np.float32) * 0.45).astype(np.uint8)
    certain_oil = (pred_mask == 1) & (~uncertain_oil_mask)
    review_rgb[certain_oil] = [34, 211, 238]       # Cyan: confident oil
    review_rgb[uncertain_oil_mask] = [245, 158, 11]  # Amber: deferred for human review
    gt_outline = (gt_mask == 1) & (pred_mask != 1)
    review_rgb[gt_outline] = [16, 185, 129]        # Emerald: missed GT oil reference

    panels = [
        ("Input SAR", Image.fromarray(sar_rgb).resize((pw, ph), Image.Resampling.BILINEAR)),
        ("5-Class Prediction", Image.fromarray(mask_to_rgb(pred_mask)).resize((pw, ph), Image.Resampling.NEAREST)),
        ("Confidence Map", Image.fromarray(conf_rgb).resize((pw, ph), Image.Resampling.BILINEAR)),
        ("Human Review Overlay", Image.fromarray(review_rgb).resize((pw, ph), Image.Resampling.NEAREST)),
    ]

    pad = 14
    header_h = 48
    footer_h = 40
    canvas = Image.new("RGB", (pw * 4 + pad * 5, header_h + ph + footer_h + pad), (7, 18, 34))
    draw = ImageDraw.Draw(canvas)

    status = decision["review_status"]
    badge_color = (245, 158, 11) if status == "DEFER_HUMAN_REVIEW" else (34, 211, 238)
    draw.text(
        (pad, 12),
        f"{decision['sample_id']}  |  Decision: {status}  |  Oil Conf: {decision['mean_oil_confidence']:.2f}  |  Margin: {decision['mean_oil_margin']:.2f}",
        fill=badge_color,
    )

    for idx, (title, im) in enumerate(panels):
        x = pad + idx * (pw + pad)
        draw.text((x, header_h - 16), title, fill=(215, 235, 250))
        canvas.paste(im, (x, header_h))

    legend = [
        ((34, 211, 238), "Confident Oil"),
        ((245, 158, 11), "Uncertain / Defer Review"),
        ((16, 185, 129), "Missed GT Oil"),
        ((244, 63, 94), "Low Conf (Heatmap)"),
    ]
    lx = pad
    ly = header_h + ph + 12
    for color, label in legend:
        draw.rectangle([lx, ly, lx + 14, ly + 14], fill=color, outline=(180, 200, 220))
        draw.text((lx + 20, ly + 1), label, fill=(210, 225, 240))
        lx += 190

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def save_calibration_and_review_chart(
    val_before: dict[str, Any],
    val_after: dict[str, Any],
    temperature: float,
    review_counts: dict[str, int],
    risk_cov: dict[str, Any],
    out_path: Path,
) -> None:
    w, h = 960, 440
    canvas = Image.new("RGB", (w, h), (7, 18, 34))
    draw = ImageDraw.Draw(canvas)

    draw.text(
        (24, 18),
        f"Phase 4 Calibration (Temp T={temperature:.3f} fitted on Val) & Human Review Routing",
        fill=(34, 211, 238),
    )

    # Left: Reliability diagram
    px, py, size = 56, 72, 290
    draw.text((px, py - 22), "Validation Reliability Diagram (Before vs After Temp Scaling)", fill=(238, 246, 255))
    draw.rectangle([px, py, px + size, py + size], fill=(4, 11, 20), outline=(45, 90, 130))
    draw.line([px, py + size, px + size, py], fill=(100, 116, 139), width=1)

    def plot_bins(bins: list[dict[str, Any]], color: tuple[int, int, int]) -> None:
        pts: list[tuple[int, int]] = []
        for b in bins:
            if b["count"] > 0 and b["acc"] is not None and b["conf"] is not None:
                bx = int(px + float(b["conf"]) * size)
                by = int(py + size - float(b["acc"]) * size)
                pts.append((bx, by))
                draw.ellipse([bx - 3, by - 3, bx + 3, by + 3], fill=color)
        for i in range(1, len(pts)):
            draw.line([pts[i - 1], pts[i]], fill=color, width=2)

    plot_bins(val_before["bins"], (244, 63, 94))
    plot_bins(val_after["bins"], (16, 185, 129))
    draw.text((px, py + size + 10), f"Uncalibrated (Red): ECE={val_before['ece']:.4f}, NLL={val_before['nll']:.4f}", fill=(244, 63, 94))
    draw.text((px, py + size + 28), f"Calibrated (Green): ECE={val_after['ece']:.4f}, NLL={val_after['nll']:.4f}", fill=(16, 185, 129))

    # Right: Review routing counts & Risk-Coverage summary
    rx, ry = 460, 72
    draw.text((rx, ry - 22), "Test Scene Triage (110 Untouched Samples)", fill=(238, 246, 255))
    total_scenes = max(1, sum(review_counts.values()))
    bar_colors = {
        "DEFER_HUMAN_REVIEW": (245, 158, 11),
        "AUTO_OIL_ALERT": (34, 211, 238),
        "NO_OIL_ALERT": (100, 116, 139),
    }
    cy = ry + 10
    for key in ("DEFER_HUMAN_REVIEW", "AUTO_OIL_ALERT", "NO_OIL_ALERT"):
        cnt = review_counts.get(key, 0)
        pct = (cnt / total_scenes) * 100.0
        draw.text((rx, cy), f"{key}: {cnt} scenes ({pct:.1f}%)", fill=(220, 235, 250))
        draw.rectangle([rx, cy + 18, rx + 440, cy + 36], fill=(15, 34, 61), outline=(45, 90, 130))
        fw = int(440 * (cnt / total_scenes))
        if fw > 0:
            draw.rectangle([rx, cy + 18, rx + fw, cy + 36], fill=bar_colors[key])
        cy += 64

    draw.text((rx, cy + 12), f"Selective Risk-Coverage (AURC={risk_cov['aurc']:.4f}):", fill=(34, 211, 238))
    cy += 34
    for pt in risk_cov["points"][::2]:
        draw.text(
            (rx, cy),
            f"Cov {pt['coverage']*100:.0f}% -> Risk {pt['risk']*100:.2f}% (Conf >= {pt['confidence_cutoff']:.2f})",
            fill=(200, 220, 240),
        )
        cy += 22

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
