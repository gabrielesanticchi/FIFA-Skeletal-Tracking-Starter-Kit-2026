"""Metric dataclasses for evaluation results."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class PoseEvaluationMetrics:
    """3D pose evaluation metrics (Codabench format)."""

    global_mpjpe: float            # meters
    local_mpjpe: float             # meters
    total_score: float             # global + 5 * local
    per_joint_global: dict[str, float] = field(default_factory=dict)
    per_joint_local: dict[str, float] = field(default_factory=dict)
    n_valid_frames: int = 0
    n_valid_person_frames: int = 0


@dataclass
class DetectionEvaluationMetrics:
    """Detection evaluation metrics (IoU-based)."""

    mean_iou: float
    precision: float
    recall: float
    f1: float
    n_tp: int = 0
    n_fp: int = 0
    n_fn: int = 0


@dataclass
class SequenceEvaluationResult:
    """Aggregated evaluation result for a single sequence."""

    sequence: str
    split: str
    pose_metrics: PoseEvaluationMetrics | None = None
    detection_metrics: DetectionEvaluationMetrics | None = None
