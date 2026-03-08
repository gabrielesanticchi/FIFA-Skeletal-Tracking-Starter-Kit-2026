"""Pose evaluation service: Global MPJPE, Local MPJPE, and Total Score.

Implements the Codabench scoring formula: Total = Global MPJPE + 5 * Local MPJPE.
"""

from __future__ import annotations

import numpy as np

from ..constants import (
    SUBMISSION_JOINT_NAMES,
    SUBMISSION_LHIP_IDX,
    SUBMISSION_RHIP_IDX,
)
from ..data_types import PoseEvaluationMetrics
from .base import BaseEvaluationService


class PoseEvaluationService(BaseEvaluationService):
    """Computes Global MPJPE, Local MPJPE, and Total Score (Codabench formula)."""

    def evaluate(
        self,
        predictions: np.ndarray,
        ground_truth: np.ndarray,
        **kwargs,
    ) -> PoseEvaluationMetrics:
        """Evaluate 3D pose predictions against ground truth.

        Args:
            predictions: (N_persons, N_frames, 15, 3) predicted keypoints.
            ground_truth: (N_persons, N_frames, 15, 3) GT keypoints.

        Returns:
            PoseEvaluationMetrics with Global/Local MPJPE and per-joint errors.
        """
        assert predictions.shape == ground_truth.shape, (
            f"Shape mismatch: pred={predictions.shape}, gt={ground_truth.shape}"
        )
        n_persons, n_frames, n_joints, _ = predictions.shape
        assert n_joints == 15, f"Expected 15 joints, got {n_joints}"

        # Valid mask: both pred and GT must be non-NaN for all joints in a person-frame
        # Shape: (N_persons, N_frames)
        valid = (
            ~np.isnan(predictions).any(axis=(-1, -2))
            & ~np.isnan(ground_truth).any(axis=(-1, -2))
        )

        n_valid = int(valid.sum())
        if n_valid == 0:
            return PoseEvaluationMetrics(
                global_mpjpe=float("nan"),
                local_mpjpe=float("nan"),
                total_score=float("nan"),
                n_valid_frames=0,
                n_valid_person_frames=0,
            )

        # Extract valid person-frames: (M, 15, 3)
        pred_valid = predictions[valid]
        gt_valid = ground_truth[valid]

        # --- Global MPJPE ---
        errors = np.linalg.norm(pred_valid - gt_valid, axis=-1)  # (M, 15)
        global_mpjpe = float(errors.mean())

        # Per-joint global errors
        per_joint_global = {}
        for j in range(n_joints):
            per_joint_global[SUBMISSION_JOINT_NAMES[j]] = float(errors[:, j].mean())

        # --- Local MPJPE (root-relative) ---
        # Root = mid-hip = average of RHip and LHip
        root_pred = (
            pred_valid[:, SUBMISSION_RHIP_IDX:SUBMISSION_RHIP_IDX + 1, :]
            + pred_valid[:, SUBMISSION_LHIP_IDX:SUBMISSION_LHIP_IDX + 1, :]
        ) / 2.0  # (M, 1, 3)
        root_gt = (
            gt_valid[:, SUBMISSION_RHIP_IDX:SUBMISSION_RHIP_IDX + 1, :]
            + gt_valid[:, SUBMISSION_LHIP_IDX:SUBMISSION_LHIP_IDX + 1, :]
        ) / 2.0  # (M, 1, 3)

        pred_local = pred_valid - root_pred  # (M, 15, 3)
        gt_local = gt_valid - root_gt        # (M, 15, 3)

        local_errors = np.linalg.norm(pred_local - gt_local, axis=-1)  # (M, 15)
        local_mpjpe = float(local_errors.mean())

        # Per-joint local errors
        per_joint_local = {}
        for j in range(n_joints):
            per_joint_local[SUBMISSION_JOINT_NAMES[j]] = float(local_errors[:, j].mean())

        total_score = global_mpjpe + 5.0 * local_mpjpe

        # Count unique valid frames
        n_valid_frames = int(valid.any(axis=0).sum())

        return PoseEvaluationMetrics(
            global_mpjpe=global_mpjpe,
            local_mpjpe=local_mpjpe,
            total_score=total_score,
            per_joint_global=per_joint_global,
            per_joint_local=per_joint_local,
            n_valid_frames=n_valid_frames,
            n_valid_person_frames=n_valid,
        )

    def summary(self, metrics: PoseEvaluationMetrics) -> str:
        """Return human-readable summary of pose metrics."""
        lines = [
            f"Global MPJPE:  {metrics.global_mpjpe:.4f} m",
            f"Local MPJPE:   {metrics.local_mpjpe:.4f} m",
            f"Total Score:   {metrics.total_score:.4f}  (global + 5*local)",
            f"Valid person-frames: {metrics.n_valid_person_frames} "
            f"({metrics.n_valid_frames} unique frames)",
        ]

        if metrics.per_joint_global:
            lines.append("")
            lines.append("Per-joint Global MPJPE (m):")
            for name, err in metrics.per_joint_global.items():
                lines.append(f"  {name:12s}: {err:.4f}")

        if metrics.per_joint_local:
            lines.append("")
            lines.append("Per-joint Local MPJPE (m):")
            for name, err in metrics.per_joint_local.items():
                lines.append(f"  {name:12s}: {err:.4f}")

        return "\n".join(lines)
