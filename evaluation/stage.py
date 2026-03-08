"""Evaluation stage orchestrator for FIFA Skeletal Tracking Challenge."""

from __future__ import annotations

from typing import Optional

import numpy as np

from .camera import intersect_ray_ground_plane, project_3d_to_2d, ray_from_pixel
from .data_loader import load_gt_cameras, load_gt_poses
from .data_types import SequenceEvaluationResult
from .services.pose import PoseEvaluationService
from .smpl import compute_gt_3d_keypoints


class EvaluationStage:
    """Orchestrates evaluation pipeline for a sequence."""

    def __init__(
        self,
        pose_service: Optional[PoseEvaluationService] = None,
    ):
        self.pose_service = pose_service or PoseEvaluationService()

    def run(
        self,
        sequence: str,
        split: str,
        mode: str = "sanity",
    ) -> SequenceEvaluationResult:
        """Load data, generate predictions based on mode, evaluate.

        Args:
            sequence: Sequence name (e.g. ARG_CRO_220001).
            split: Data split (train/val/test).
            mode: Evaluation mode:
                - "sanity": predictions = GT (expect MPJPE=0)
                - "roundtrip": GT 3D -> project to 2D -> lift back via ray-casting

        Returns:
            SequenceEvaluationResult with pose metrics.
        """
        print(f"Loading GT data for {sequence} ({split})...")
        poses = load_gt_poses(sequence, split)
        cameras = load_gt_cameras(sequence, split)

        print("Computing GT 3D keypoints via SMPL FK...")
        gt_keypoints = compute_gt_3d_keypoints(poses, cameras)
        n_persons, n_frames, n_joints, _ = gt_keypoints.shape
        print(f"  GT shape: {gt_keypoints.shape} "
              f"({n_persons} persons, {n_frames} frames, {n_joints} joints)")

        # Count valid person-frames
        valid_mask = ~np.isnan(gt_keypoints).any(axis=(-1, -2))
        n_valid = int(valid_mask.sum())
        print(f"  Valid person-frames: {n_valid}")

        if mode == "sanity":
            pred_keypoints = gt_keypoints.copy()
        elif mode == "roundtrip":
            pred_keypoints = self._roundtrip_predictions(
                gt_keypoints, cameras, n_persons, n_frames,
            )
        else:
            raise ValueError(f"Unknown mode: {mode}")

        print("Evaluating pose metrics...")
        pose_metrics = self.pose_service.evaluate(pred_keypoints, gt_keypoints)

        return SequenceEvaluationResult(
            sequence=sequence,
            split=split,
            pose_metrics=pose_metrics,
        )

    def _roundtrip_predictions(
        self,
        gt_keypoints: np.ndarray,
        cameras: dict,
        n_persons: int,
        n_frames: int,
    ) -> np.ndarray:
        """Generate predictions via GT 3D -> 2D projection -> ray-casting lift.

        For each valid person-frame:
        1. Project GT 3D keypoints to 2D using camera params
        2. Cast rays from 2D pixels back to 3D via ground-plane intersection
        3. For non-ground joints, use the GT Z-height offset from foot

        This tests the evaluation pipeline roundtrip accuracy.
        """
        K_all = cameras["K"]
        R_all = cameras["R"]
        t_all = cameras["t"]
        k_all = cameras.get("k")

        predictions = np.full_like(gt_keypoints, np.nan)

        for pid in range(n_persons):
            for fid in range(n_frames):
                gt_3d = gt_keypoints[pid, fid]  # (15, 3)
                if np.any(np.isnan(gt_3d)):
                    continue

                K = K_all[fid]
                R = R_all[fid] if len(R_all) > 1 else R_all[0]
                t = t_all[fid] if len(t_all) > 1 else t_all[0]
                k = k_all[fid] if k_all is not None else None
                k1 = float(k[0]) if k is not None else 0.0
                k2 = float(k[1]) if k is not None else 0.0

                # Project GT 3D to 2D
                pts_2d = project_3d_to_2d(gt_3d, K, R, t, k)

                # Lift each joint back to 3D
                for j in range(15):
                    if np.any(np.isnan(pts_2d[j])):
                        continue

                    origin, direction = ray_from_pixel(pts_2d[j], K, R, t, k1, k2)

                    # Use ground-plane intersection for ankle/foot joints,
                    # and height-offset method for other joints
                    # Ankle indices in submission: 11 (RAnkle), 12 (LAnkle),
                    # 13 (RBigToe), 14 (LBigToe)
                    if j in (11, 12, 13, 14):
                        # Intersect with z=0 ground plane
                        predictions[pid, fid, j] = intersect_ray_ground_plane(
                            origin, direction,
                        )
                    else:
                        # Intersect with z = gt_z plane (using GT height as proxy)
                        gt_z = gt_3d[j, 2]
                        if abs(direction[2]) > 1e-8:
                            t_param = (gt_z - origin[2]) / direction[2]
                            predictions[pid, fid, j] = origin + t_param * direction
                        else:
                            predictions[pid, fid, j] = gt_3d[j]

        return predictions

    def run_batch(
        self,
        sequences: list[str],
        split: str,
        mode: str = "sanity",
    ) -> list[SequenceEvaluationResult]:
        """Run evaluation on multiple sequences."""
        results = []
        for seq in sequences:
            try:
                result = self.run(seq, split, mode)
                results.append(result)
            except Exception as e:
                print(f"[ERROR] {seq}: {e}")
                import traceback
                traceback.print_exc()
        return results
