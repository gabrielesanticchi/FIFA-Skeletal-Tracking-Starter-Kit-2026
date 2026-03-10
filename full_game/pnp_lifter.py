"""PnP-based 3D skeleton lifting.

Instead of lifting joints independently via ray-casting, treats the
camera-relative 3D skeleton from SAM-3D-body as a rigid shape and uses
cv2.solvePnP to find the rotation and translation that best align all
joints simultaneously when projected through the known camera.

The rigid shape acts as a regularizer: all 15 joints vote together on
where the person is, preventing any single joint from drifting to a
geometrically impossible position.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np


@dataclass
class PnPResult:
    """Result of PnP-based skeleton lifting for one person-frame."""

    world_keypoints: np.ndarray  # (15, 3) in world coordinates
    reprojection_error: float  # mean pixel error
    success: bool  # whether PnP converged


# Mid-hip = mean of RHip (idx 7) and LHip (idx 8) in submission format
_ROOT_INDICES = (7, 8)

# Foot/ankle joints in submission format (used as ground-plane fallback)
_GROUND_JOINTS = {11, 12, 13, 14}  # RAnkle, LAnkle, RBigToe, LBigToe


class PnPLifter:
    """Lifts 2D+camera-relative-3D skeletons to world coordinates via PnP.

    For each person-frame:
    1. Center the camera-relative 3D skeleton at its root (mid-hip)
       to create a rigid shape template.
    2. Use cv2.solvePnP to find R_obj2cam, t_obj2cam that best project
       the template onto the observed 2D keypoints.
    3. Compose with the camera extrinsics to get world coordinates.

    Args:
        min_visible_joints: Minimum number of non-NaN 2D joints to attempt PnP.
            PnP requires at least 4 points; default 6 for robustness.
        use_ransac: Use solvePnPRansac instead of solvePnP for outlier
            robustness. Slower but more robust to 2D detection noise.
        ransac_reprojection_threshold: Max reprojection error (px) for
            RANSAC inlier classification.
    """

    def __init__(
        self,
        min_visible_joints: int = 6,
        use_ransac: bool = True,
        ransac_reprojection_threshold: float = 10.0,
    ):
        self.min_visible_joints = min_visible_joints
        self.use_ransac = use_ransac
        self.ransac_reprojection_threshold = ransac_reprojection_threshold

    # PnP solver fallback chain: try SQPNP first (fast, accurate),
    # fall back to EPnP if point variance is too low (small/distant players).
    _PNP_SOLVERS = [cv2.SOLVEPNP_SQPNP, cv2.SOLVEPNP_EPNP, cv2.SOLVEPNP_ITERATIVE]

    @staticmethod
    def _make_dist_coeffs(dist_coeffs: np.ndarray | None) -> np.ndarray:
        """Build OpenCV-compatible 5-element distortion vector."""
        if dist_coeffs is None:
            return np.zeros(5, dtype=np.float64)
        d = np.zeros(5, dtype=np.float64)
        d[0] = dist_coeffs[0]
        d[1] = dist_coeffs[1]
        # p1, p2 = 0 (tangential distortion not used)
        if len(dist_coeffs) > 4:
            d[4] = dist_coeffs[4]  # k3
        return d

    def _solve_pnp(
        self,
        obj_pts: np.ndarray,
        img_pts: np.ndarray,
        K: np.ndarray,
        dist: np.ndarray,
    ) -> tuple[bool, np.ndarray | None, np.ndarray | None]:
        """Try PnP with fallback solvers. Returns (success, rvec, tvec)."""
        K64 = K.astype(np.float64)
        dist_5 = dist.reshape(1, 5)
        obj = obj_pts.reshape(-1, 1, 3)
        img = img_pts.reshape(-1, 1, 2)

        for solver in self._PNP_SOLVERS:
            try:
                if self.use_ransac:
                    ok, rvec, tvec, inliers = cv2.solvePnPRansac(
                        objectPoints=obj,
                        imagePoints=img,
                        cameraMatrix=K64,
                        distCoeffs=dist_5,
                        reprojectionError=self.ransac_reprojection_threshold,
                        iterationsCount=200,
                        flags=solver,
                    )
                    if ok and inliers is not None and len(inliers) >= 4:
                        return True, rvec, tvec
                else:
                    ok, rvec, tvec = cv2.solvePnP(
                        objectPoints=obj,
                        imagePoints=img,
                        cameraMatrix=K64,
                        distCoeffs=dist_5,
                        flags=solver,
                    )
                    if ok:
                        return True, rvec, tvec
            except cv2.error:
                # SQPNP can throw on low-variance point clouds; try next solver
                continue

        return False, None, None

    def lift_skeleton(
        self,
        skel_2d: np.ndarray,
        skel_3d_cam: np.ndarray,
        K: np.ndarray,
        dist_coeffs: np.ndarray,
        R_camera: np.ndarray,
        t_camera: np.ndarray,
    ) -> PnPResult:
        """Lift one person-frame skeleton to world coordinates via PnP.

        Args:
            skel_2d: (15, 2) 2D keypoints in pixel coordinates.
            skel_3d_cam: (15, 3) camera-relative 3D keypoints from SAM-3D-body.
            K: (3, 3) camera intrinsic matrix.
            dist_coeffs: (5,) distortion coefficients [k1, k2, p1, p2, k3].
            R_camera: (3, 3) camera rotation (world-to-camera).
            t_camera: (3,) camera translation.

        Returns:
            PnPResult with world keypoints, reprojection error, and success flag.
        """
        _FAIL = PnPResult(
            world_keypoints=np.full((15, 3), np.nan, dtype=np.float64),
            reprojection_error=float("inf"),
            success=False,
        )

        # Find valid joints (non-NaN in both 2D and 3D)
        valid_2d = ~np.isnan(skel_2d).any(axis=-1)
        valid_3d = ~np.isnan(skel_3d_cam).any(axis=-1)
        valid = valid_2d & valid_3d
        n_valid = int(valid.sum())

        if n_valid < self.min_visible_joints:
            return _FAIL

        # Center 3D skeleton at root (mid-hip) to create object template
        root = np.nanmean(skel_3d_cam[list(_ROOT_INDICES)], axis=0)
        if np.isnan(root).any():
            return _FAIL
        skel_obj = skel_3d_cam - root  # (15, 3) in object frame

        # Extract valid points for PnP
        obj_pts = skel_obj[valid].astype(np.float64)
        img_pts = skel_2d[valid].astype(np.float64)

        dist = self._make_dist_coeffs(dist_coeffs)

        # Solve PnP with fallback chain
        success, rvec, tvec = self._solve_pnp(obj_pts, img_pts, K, dist)
        if not success:
            return _FAIL

        # Convert rvec to rotation matrix
        R_obj2cam, _ = cv2.Rodrigues(rvec)
        t_obj2cam = tvec.flatten()

        # Transform ALL joints (including invalid ones, using the template shape)
        # pts_cam = R_obj2cam @ pts_obj + t_obj2cam
        pts_cam = (R_obj2cam @ skel_obj.T).T + t_obj2cam  # (15, 3)

        # Transform to world coordinates:
        # pts_cam = R_camera @ pts_world + t_camera
        # => pts_world = R_camera.T @ (pts_cam - t_camera)
        pts_world = (R_camera.T @ (pts_cam - t_camera).T).T  # (15, 3)

        # Compute reprojection error for quality assessment
        proj_pts, _ = cv2.projectPoints(
            obj_pts.reshape(-1, 1, 3),
            rvec, tvec,
            K.astype(np.float64),
            dist.reshape(1, 5),
        )
        proj_pts = proj_pts.reshape(-1, 2)
        reproj_err = float(np.mean(np.linalg.norm(proj_pts - img_pts, axis=-1)))

        return PnPResult(
            world_keypoints=pts_world,
            reprojection_error=reproj_err,
            success=True,
        )

    def lift_skeleton_with_ground_constraint(
        self,
        skel_2d: np.ndarray,
        skel_3d_cam: np.ndarray,
        K: np.ndarray,
        dist_coeffs: np.ndarray,
        R_camera: np.ndarray,
        t_camera: np.ndarray,
    ) -> PnPResult:
        """PnP lifting with post-hoc ground-plane constraint for feet.

        Same as lift_skeleton, but after PnP solves for the body placement,
        clamps foot/ankle joints (z >= 0) and shifts the entire skeleton
        down if the lowest point is above ground.
        """
        result = self.lift_skeleton(
            skel_2d, skel_3d_cam, K, dist_coeffs, R_camera, t_camera,
        )
        if not result.success:
            return result

        pts = result.world_keypoints.copy()

        # Enforce ground plane: lowest foot joint should be at z ~ 0
        foot_indices = list(_GROUND_JOINTS)
        foot_z = pts[foot_indices, 2]
        valid_feet = ~np.isnan(foot_z)
        if valid_feet.any():
            min_foot_z = np.nanmin(foot_z)
            # Shift entire skeleton so lowest foot touches z=0
            if min_foot_z > 0.05:  # more than 5cm above ground
                pts[:, 2] -= min_foot_z
            # Clamp any foot below ground to z=0
            for idx in foot_indices:
                if pts[idx, 2] < 0:
                    pts[idx, 2] = 0.0

        return PnPResult(
            world_keypoints=pts,
            reprojection_error=result.reprojection_error,
            success=True,
        )
