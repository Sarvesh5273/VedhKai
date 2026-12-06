from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch import nn

from src.osd_data import NUM_OSD_CLASSES, OSD_CLASS_NAMES


def compute_sqrt_inverse_weights(
    train_records: list[dict[str, Any]],
    num_classes: int = NUM_OSD_CLASSES,
    min_weight: float = 0.25,
    max_weight: float = 6.0,
) -> list[float]:
    """Compute smoothed inverse sqrt-frequency class weights from training records only."""
    totals = np.zeros(num_classes, dtype=np.float64)
    for rec in train_records:
        counts = rec.get("class_counts", {})
        for cid in range(num_classes):
            totals[cid] += float(counts.get(str(cid), 0))
    if np.any(totals <= 0):
        raise ValueError("Every OSD class must have positive pixels in training split")
    freqs = totals / totals.sum()
    raw = 1.0 / np.sqrt(freqs)
    # Normalize around median weight, then clip to keep optimization stable
    normed = raw / np.median(raw)
    clipped = np.clip(normed, min_weight, max_weight)
    return [round(float(w), 4) for w in clipped]


def compute_class_weights_by_mode(
    train_records: list[dict[str, Any]],
    mode: str = "sqrt_cap6",
    num_classes: int = NUM_OSD_CLASSES,
) -> list[float]:
    if mode == "sqrt_cap6":
        return compute_sqrt_inverse_weights(train_records, num_classes, 0.25, 6.0)
    if mode == "gentle_cap3":
        return compute_sqrt_inverse_weights(train_records, num_classes, 0.4, 3.0)
    if mode == "uniform":
        return [1.0] * num_classes
    raise ValueError(f"Unknown weight mode: {mode}")


def _validate_loss_inputs(
    logits: torch.Tensor,
    targets: torch.Tensor,
    valid: torch.Tensor,
) -> None:
    if logits.ndim != 4:
        raise ValueError(f"Expected 4D logits (B, C, H, W), got {tuple(logits.shape)}")
    if targets.shape != (logits.shape[0], logits.shape[2], logits.shape[3]):
        raise ValueError("Target shape must match (B, H, W)")
    if valid.shape != targets.shape:
        raise ValueError("Valid mask shape must match targets (B, H, W)")
    if int(valid.sum().item()) == 0:
        raise ValueError("Batch has no valid pixels")


def masked_cross_entropy_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    valid: torch.Tensor,
    class_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute weighted CrossEntropyLoss over valid (non-padded) pixels only."""
    _validate_loss_inputs(logits, targets, valid)
    masked_targets = torch.where(valid.bool(), targets.long(), torch.full_like(targets.long(), -100))
    return nn.functional.cross_entropy(
        logits,
        masked_targets,
        weight=class_weights,
        ignore_index=-100,
    )


def masked_soft_dice_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    valid: torch.Tensor,
    smooth: float = 1.0,
) -> torch.Tensor:
    """Compute multi-class Soft Dice loss averaged over classes present in valid pixels."""
    _validate_loss_inputs(logits, targets, valid)
    num_classes = logits.shape[1]
    probs = torch.softmax(logits, dim=1)
    valid_mask = valid.bool().unsqueeze(1)
    safe_targets = torch.where(valid.bool(), targets.long(), torch.zeros_like(targets.long()))
    one_hot = nn.functional.one_hot(safe_targets, num_classes=num_classes).permute(0, 3, 1, 2).float()
    probs = probs * valid_mask
    one_hot = one_hot * valid_mask

    intersection = (probs * one_hot).sum(dim=(0, 2, 3))
    cardinality = probs.sum(dim=(0, 2, 3)) + one_hot.sum(dim=(0, 2, 3))
    present = one_hot.sum(dim=(0, 2, 3)) > 0
    dice = (2.0 * intersection + smooth) / (cardinality + smooth)
    return 1.0 - dice[present].mean()


def masked_focal_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    valid: torch.Tensor,
    class_weights: torch.Tensor | None = None,
    gamma: float = 2.0,
) -> torch.Tensor:
    """Compute multi-class Focal Loss over valid pixels."""
    _validate_loss_inputs(logits, targets, valid)
    valid_bool = valid.bool()
    masked_targets = torch.where(valid_bool, targets.long(), torch.full_like(targets.long(), -100))
    ce_per_px = nn.functional.cross_entropy(
        logits,
        masked_targets,
        weight=class_weights,
        ignore_index=-100,
        reduction="none",
    )
    # Use unweighted log-prob for modulating factor (1 - pt)^gamma
    log_probs = nn.functional.log_softmax(logits, dim=1)
    safe_targets = torch.where(valid_bool, targets.long(), torch.zeros_like(targets.long()))
    pt = torch.exp(log_probs.gather(1, safe_targets.unsqueeze(1)).squeeze(1))
    focal_factor = (1.0 - pt) ** gamma
    loss_valid = (focal_factor * ce_per_px)[valid_bool]
    return loss_valid.mean()


def compute_osd_loss(
    loss_name: str,
    logits: torch.Tensor,
    targets: torch.Tensor,
    valid: torch.Tensor,
    class_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    if loss_name == "ce":
        return masked_cross_entropy_loss(logits, targets, valid, class_weights)
    if loss_name == "ce_dice":
        ce = masked_cross_entropy_loss(logits, targets, valid, class_weights)
        dice = masked_soft_dice_loss(logits, targets, valid)
        return 0.5 * ce + 0.5 * dice
    if loss_name == "focal_dice":
        focal = masked_focal_loss(logits, targets, valid, class_weights, gamma=2.0)
        dice = masked_soft_dice_loss(logits, targets, valid)
        return 0.5 * focal + 0.5 * dice
    raise ValueError(f"Unsupported loss function: {loss_name}")


def compute_multiclass_confusion(
    pred: torch.Tensor | np.ndarray,
    target: torch.Tensor | np.ndarray,
    valid: torch.Tensor | np.ndarray | None = None,
    num_classes: int = NUM_OSD_CLASSES,
) -> np.ndarray:
    """Return (num_classes, num_classes) confusion matrix where rows=true, cols=predicted."""
    pred_arr = pred.detach().cpu().numpy() if isinstance(pred, torch.Tensor) else np.asarray(pred)
    tgt_arr = (
        target.detach().cpu().numpy() if isinstance(target, torch.Tensor) else np.asarray(target)
    )
    if pred_arr.shape != tgt_arr.shape:
        raise ValueError(f"Shape mismatch: pred {pred_arr.shape} vs target {tgt_arr.shape}")

    if valid is not None:
        val_arr = (
            valid.detach().cpu().numpy() if isinstance(valid, torch.Tensor) else np.asarray(valid)
        )
        if val_arr.shape != tgt_arr.shape:
            raise ValueError("Valid mask shape must match target shape")
        keep = val_arr.astype(bool)
        pred_flat = pred_arr[keep].astype(np.int64).ravel()
        tgt_flat = tgt_arr[keep].astype(np.int64).ravel()
    else:
        pred_flat = pred_arr.astype(np.int64).ravel()
        tgt_flat = tgt_arr.astype(np.int64).ravel()

    if pred_flat.size == 0:
        return np.zeros((num_classes, num_classes), dtype=np.int64)

    if (
        pred_flat.min() < 0
        or pred_flat.max() >= num_classes
        or tgt_flat.min() < 0
        or tgt_flat.max() >= num_classes
    ):
        raise ValueError(f"Class indices must lie in [0, {num_classes - 1}]")

    indices = tgt_flat * num_classes + pred_flat
    counts = np.bincount(indices, minlength=num_classes * num_classes)
    return counts.reshape((num_classes, num_classes)).astype(np.int64)


def confusion_to_multiclass_metrics(
    cm: np.ndarray,
    class_names: dict[int, str] = OSD_CLASS_NAMES,
) -> dict[str, Any]:
    """Compute per-class IoU, Precision, Recall, F1 and macro summary from confusion matrix."""
    if cm.ndim != 2 or cm.shape[0] != cm.shape[1]:
        raise ValueError("Confusion matrix must be square (C, C)")
    num_classes = cm.shape[0]
    per_class: dict[str, dict[str, Any]] = {}
    ious: list[float] = []
    f1s: list[float] = []

    for cid in range(num_classes):
        tp = int(cm[cid, cid])
        fp = int(cm[:, cid].sum() - tp)
        fn = int(cm[cid, :].sum() - tp)
        support = int(cm[cid, :].sum())
        iou_den = tp + fp + fn
        prec_den = tp + fp
        rec_den = tp + fn
        f1_den = 2 * tp + fp + fn

        iou = tp / iou_den if iou_den else 0.0
        precision = tp / prec_den if prec_den else 0.0
        recall = tp / rec_den if rec_den else 0.0
        f1 = (2 * tp) / f1_den if f1_den else 0.0
        if iou_den > 0:
            ious.append(iou)
            f1s.append(f1)

        per_class[str(cid)] = {
            "name": class_names.get(cid, f"Class {cid}"),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "support": support,
            "iou": round(iou, 6),
            "precision": round(precision, 6),
            "recall": round(recall, 6),
            "f1": round(f1, 6),
        }

    total_pixels = int(cm.sum())
    correct_pixels = int(np.trace(cm))
    pixel_accuracy = correct_pixels / total_pixels if total_pixels else 0.0

    return {
        "mean_iou": round(float(np.mean(ious)) if ious else 0.0, 6),
        "mean_f1": round(float(np.mean(f1s)) if f1s else 0.0, 6),
        "pixel_accuracy": round(pixel_accuracy, 6),
        "total_pixels": total_pixels,
        "per_class": per_class,
    }
