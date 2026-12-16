"""
ai/evaluation/metrics.py

Streaming confusion-matrix evaluation metrics for satellite flood segmentation.
Strictly excludes ignored pixels (Sen1Floods11 label == -1) and supports optional
JRC permanent-water breakdown (temporary flood water vs. permanent surface water).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import torch


def _safe_div(num: float, den: float) -> float:
    """Divide num by den returning 0.0 when denominator is zero."""
    return float(num / den) if den > 0.0 else 0.0


@dataclass(frozen=True)
class SegmentationMetrics:
    """Exact binary flood segmentation metrics over non-ignored pixels."""

    tp: int
    fp: int
    tn: int
    fn: int
    valid_pixels: int
    ignored_pixels: int
    water_iou: float
    nonwater_iou: float
    miou: float
    f1: float
    precision: float
    recall: float
    accuracy: float
    temp_flood_water_pixels: int | None = None
    temp_flood_recall: float | None = None
    perm_water_pixels: int | None = None
    perm_water_recall: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize metrics to plain dictionary."""
        return asdict(self)


class StreamingSegmentationEvaluator:
    """
    Accumulates exact TP/FP/TN/FN counts across mini-batches without storing full
    prediction tensors in memory (compliant with 16 GB RAM budget).
    """

    def __init__(self, threshold: float = 0.5, ignore_index: int = -1) -> None:
        if not (0.0 < threshold < 1.0):
            raise ValueError(f"threshold must be strictly inside (0, 1), got {threshold}")
        self.threshold = threshold
        self.logit_threshold = math.log(threshold / (1.0 - threshold))
        self.ignore_index = ignore_index

        self.tp = 0
        self.fp = 0
        self.tn = 0
        self.fn = 0
        self.ignored_pixels = 0

        self._has_jrc = False
        self._temp_water_tp = 0
        self._temp_water_fn = 0
        self._perm_water_tp = 0
        self._perm_water_fn = 0

    def reset(self) -> None:
        """Reset all accumulated counters."""
        self.tp = 0
        self.fp = 0
        self.tn = 0
        self.fn = 0
        self.ignored_pixels = 0
        self._has_jrc = False
        self._temp_water_tp = 0
        self._temp_water_fn = 0
        self._perm_water_tp = 0
        self._perm_water_fn = 0

    @torch.no_grad()
    def update(
        self,
        predictions: torch.Tensor,
        target: torch.Tensor,
        jrc_mask: torch.Tensor | None = None,
        is_logits: bool = True,
    ) -> None:
        """
        Update streaming confusion matrix from model logits or probabilities.

        Args:
            predictions: Tensor of shape (B, 1, H, W) or (B, H, W).
            target: Integer label tensor of shape (B, H, W) with values in {-1, 0, 1}.
            jrc_mask: Optional binary permanent-water tensor (B, H, W) with values {0, 1}.
            is_logits: If True, thresholds against logit(threshold); else against threshold.
        """
        if predictions.ndim == 4 and predictions.size(1) == 1:
            preds_2d = predictions.squeeze(1)
        elif predictions.ndim == 3:
            preds_2d = predictions
        else:
            raise ValueError(
                f"Expected predictions shape (B, 1, H, W) or (B, H, W), "
                f"got {tuple(predictions.shape)}"
            )

        if preds_2d.shape != target.shape:
            raise ValueError(
                f"Prediction/target shape mismatch: "
                f"{tuple(preds_2d.shape)} vs {tuple(target.shape)}"
            )

        invalid_mask = target == self.ignore_index
        valid_mask = ~invalid_mask

        # Guard against unexpected target labels (only ignore_index, 0, 1 allowed)
        unexpected = valid_mask & (target != 0) & (target != 1)
        if bool(unexpected.any().item()):
            raise ValueError("Target contains unexpected labels outside {ignore_index, 0, 1}")

        self.ignored_pixels += int(invalid_mask.sum().item())
        if not bool(valid_mask.any().item()):
            return

        thresh = self.logit_threshold if is_logits else self.threshold
        pred_pos = preds_2d >= thresh
        gt_pos = target == 1
        gt_neg = target == 0

        tp_mask = valid_mask & pred_pos & gt_pos
        fp_mask = valid_mask & pred_pos & gt_neg
        tn_mask = valid_mask & (~pred_pos) & gt_neg
        fn_mask = valid_mask & (~pred_pos) & gt_pos

        self.tp += int(tp_mask.sum().item())
        self.fp += int(fp_mask.sum().item())
        self.tn += int(tn_mask.sum().item())
        self.fn += int(fn_mask.sum().item())

        if jrc_mask is not None:
            if jrc_mask.shape != target.shape:
                raise ValueError(
                    f"jrc_mask shape mismatch: {tuple(jrc_mask.shape)} vs {tuple(target.shape)}"
                )
            self._has_jrc = True
            perm = jrc_mask > 0
            temp = ~perm
            self._perm_water_tp += int((tp_mask & perm).sum().item())
            self._perm_water_fn += int((fn_mask & perm).sum().item())
            self._temp_water_tp += int((tp_mask & temp).sum().item())
            self._temp_water_fn += int((fn_mask & temp).sum().item())

    def compute(self) -> SegmentationMetrics:
        """Compute exact IoU, mIoU, F1, Precision, Recall, and Accuracy."""
        valid_pixels = self.tp + self.fp + self.tn + self.fn
        water_iou = _safe_div(self.tp, self.tp + self.fp + self.fn)
        nonwater_iou = _safe_div(self.tn, self.tn + self.fp + self.fn)
        miou = 0.5 * (water_iou + nonwater_iou) if valid_pixels > 0 else 0.0
        precision = _safe_div(self.tp, self.tp + self.fp)
        recall = _safe_div(self.tp, self.tp + self.fn)
        f1 = _safe_div(2 * self.tp, 2 * self.tp + self.fp + self.fn)
        accuracy = _safe_div(self.tp + self.tn, valid_pixels)

        temp_total: int | None = None
        temp_rec: float | None = None
        perm_total: int | None = None
        perm_rec: float | None = None
        if self._has_jrc:
            temp_total = self._temp_water_tp + self._temp_water_fn
            perm_total = self._perm_water_tp + self._perm_water_fn
            temp_rec = _safe_div(self._temp_water_tp, temp_total)
            perm_rec = _safe_div(self._perm_water_tp, perm_total)

        return SegmentationMetrics(
            tp=self.tp,
            fp=self.fp,
            tn=self.tn,
            fn=self.fn,
            valid_pixels=valid_pixels,
            ignored_pixels=self.ignored_pixels,
            water_iou=water_iou,
            nonwater_iou=nonwater_iou,
            miou=miou,
            f1=f1,
            precision=precision,
            recall=recall,
            accuracy=accuracy,
            temp_flood_water_pixels=temp_total,
            temp_flood_recall=temp_rec,
            perm_water_pixels=perm_total,
            perm_water_recall=perm_rec,
        )
