"""Detection evaluation service: IoU-based matching with Hungarian algorithm.

Extracted from evaluate_visio_vs_gt.py.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..data_types import DetectionEvaluationMetrics
from .base import BaseEvaluationService


def compute_iou(box1: np.ndarray, box2: np.ndarray) -> float:
    """Compute IoU between two XYXY boxes."""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - inter

    return inter / union if union > 0 else 0.0


class DetectionEvaluationService(BaseEvaluationService):
    """Evaluates detection quality via IoU with Hungarian matching."""

    def __init__(self, iou_threshold: float = 0.3):
        self.iou_threshold = iou_threshold

    def evaluate(
        self,
        predictions: np.ndarray,
        ground_truth: np.ndarray,
        **kwargs,
    ) -> DetectionEvaluationMetrics:
        """Evaluate detection predictions against ground truth.

        Args:
            predictions: List of arrays, one per frame. Each (M_i, 4) XYXY.
            ground_truth: List of arrays, one per frame. Each (G_i, 4) XYXY.

        Returns:
            DetectionEvaluationMetrics.
        """
        total_tp, total_fp, total_fn = 0, 0, 0
        all_ious = []

        for pred_boxes, gt_boxes in zip(predictions, ground_truth):
            if len(gt_boxes) == 0 and len(pred_boxes) == 0:
                continue
            if len(gt_boxes) == 0:
                total_fp += len(pred_boxes)
                continue
            if len(pred_boxes) == 0:
                total_fn += len(gt_boxes)
                continue

            # IoU matrix
            iou_matrix = np.zeros((len(pred_boxes), len(gt_boxes)))
            for i, pb in enumerate(pred_boxes):
                for j, gb in enumerate(gt_boxes):
                    iou_matrix[i, j] = compute_iou(pb, gb)

            row_ind, col_ind = linear_sum_assignment(-iou_matrix)

            matched = 0
            for r, c in zip(row_ind, col_ind):
                if iou_matrix[r, c] >= self.iou_threshold:
                    matched += 1
                    all_ious.append(iou_matrix[r, c])

            total_tp += matched
            total_fp += len(pred_boxes) - matched
            total_fn += len(gt_boxes) - matched

        precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
        recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        mean_iou = float(np.mean(all_ious)) if all_ious else 0.0

        return DetectionEvaluationMetrics(
            mean_iou=mean_iou,
            precision=precision,
            recall=recall,
            f1=f1,
            n_tp=total_tp,
            n_fp=total_fp,
            n_fn=total_fn,
        )

    def summary(self, metrics: DetectionEvaluationMetrics) -> str:
        """Return human-readable summary of detection metrics."""
        return (
            f"Detection — IoU: {metrics.mean_iou:.3f}, "
            f"F1: {metrics.f1:.3f} (P={metrics.precision:.3f}, R={metrics.recall:.3f}), "
            f"TP={metrics.n_tp}, FP={metrics.n_fp}, FN={metrics.n_fn}"
        )
