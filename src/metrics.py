from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class ConfusionCounts:
    tp: int
    fp: int
    fn: int
    tn: int


@dataclass(frozen=True)
class SegmentationMetrics:
    iou: float
    precision: float
    recall: float
    f1: float


def compute_confusion(pred: torch.Tensor, target: torch.Tensor,
                      valid: torch.Tensor | None = None) -> ConfusionCounts:
    if pred.shape != target.shape or (valid is not None and valid.shape != target.shape):
        raise ValueError("Prediction, target and validity shapes must match")
    p = pred.bool()
    t = target.bool()
    if valid is not None:
        keep = valid.bool()
        p = p[keep]
        t = t[keep]
    tp = int((p & t).sum().item())
    fp = int((p & ~t).sum().item())
    fn = int((~p & t).sum().item())
    tn = int((~p & ~t).sum().item())
    return ConfusionCounts(tp=tp, fp=fp, fn=fn, tn=tn)


def confusion_to_metrics(counts: ConfusionCounts) -> SegmentationMetrics:
    denominator = counts.tp + counts.fp + counts.fn
    iou = counts.tp / denominator if denominator else 0.0
    precision = counts.tp / (counts.tp + counts.fp) if (counts.tp + counts.fp) else 0.0
    recall = counts.tp / (counts.tp + counts.fn) if (counts.tp + counts.fn) else 0.0
    f1_denom = 2 * counts.tp + counts.fp + counts.fn
    f1 = 2 * counts.tp / f1_denom if f1_denom else 0.0
    return SegmentationMetrics(iou=iou, precision=precision, recall=recall, f1=f1)


def accumulate(first: ConfusionCounts, second: ConfusionCounts) -> ConfusionCounts:
    return ConfusionCounts(
        tp=first.tp + second.tp,
        fp=first.fp + second.fp,
        fn=first.fn + second.fn,
        tn=first.tn + second.tn,
    )
