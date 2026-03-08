"""SMPL forward kinematics for FIFA Skeletal Tracking.

Extracted from scripts/visualize_bbox_comparison.py and scripts/analyze_scanning.py.
Uses X-negated rest-pose joints to match the FIFA challenge data convention.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
import torch
from smplx.lbs import batch_rigid_transform

from .constants import SMPL_PARENTS, SMPL_REST_JOINTS, SMPL_TO_SUBMISSION_15


def rodrigues_rotation(axis_angle: np.ndarray) -> np.ndarray:
    """Convert axis-angle (3,) to rotation matrix (3,3) via Rodrigues' formula."""
    if np.allclose(axis_angle, 0):
        return np.eye(3)
    angle = np.linalg.norm(axis_angle)
    if angle == 0:
        return np.eye(3)
    axis = axis_angle / angle
    c, s = np.cos(angle), np.sin(angle)
    K = np.array([[0, -axis[2], axis[1]],
                  [axis[2], 0, -axis[0]],
                  [-axis[1], axis[0], 0]])
    return np.eye(3) + s * K + (1 - c) * (K @ K)


def smpl_forward_kinematics(
    global_orient: np.ndarray,
    body_pose: np.ndarray,
    transl: np.ndarray,
) -> np.ndarray:
    """Compute SMPL 24 joint world positions from pose parameters.

    Args:
        global_orient: (3,) axis-angle global rotation.
        body_pose: (69,) = 23 joints x 3 axis-angle.
        transl: (3,) root translation in world coords.

    Returns:
        (24, 3) joint positions in world coordinates.
    """
    if np.any(np.isnan(transl)) or np.any(np.isinf(transl)):
        transl = np.zeros(3, dtype=np.float32)
    if np.any(np.isnan(global_orient)) or np.any(np.isinf(global_orient)):
        global_orient = np.zeros(3, dtype=np.float32)
    if np.any(np.isnan(body_pose)) or np.any(np.isinf(body_pose)):
        body_pose = np.zeros(69, dtype=np.float32)

    rot_mats = [rodrigues_rotation(global_orient)]
    for i in range(23):
        aa = body_pose[i * 3:(i + 1) * 3]
        rot_mats.append(rodrigues_rotation(aa))

    rot_mats_t = torch.tensor(np.array(rot_mats), dtype=torch.float32).unsqueeze(0)
    J_t = torch.tensor(SMPL_REST_JOINTS, dtype=torch.float32).unsqueeze(0)

    with torch.no_grad():
        posed_joints, _ = batch_rigid_transform(rot_mats_t, J_t, SMPL_PARENTS)

    joints_3d = posed_joints[0].numpy() + transl
    return joints_3d


def smpl_fk_with_rotations(
    global_orient: np.ndarray,
    body_pose: np.ndarray,
    transl: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute SMPL joint positions AND world rotation matrices.

    Args:
        global_orient: (3,) axis-angle global rotation.
        body_pose: (69,) = 23 joints x 3 axis-angle.
        transl: (3,) root translation in world coords.

    Returns:
        joints_3d: (24, 3) joint positions in world coordinates.
        world_rotations: (24, 3, 3) rotation matrix per joint in world frame.
    """
    if np.any(np.isnan(transl)) or np.any(np.isinf(transl)):
        transl = np.zeros(3, dtype=np.float32)
    if np.any(np.isnan(global_orient)) or np.any(np.isinf(global_orient)):
        global_orient = np.zeros(3, dtype=np.float32)
    if np.any(np.isnan(body_pose)) or np.any(np.isinf(body_pose)):
        body_pose = np.zeros(69, dtype=np.float32)

    rot_mats = [rodrigues_rotation(global_orient)]
    for i in range(23):
        aa = body_pose[i * 3:(i + 1) * 3]
        rot_mats.append(rodrigues_rotation(aa))

    rot_mats_t = torch.tensor(np.array(rot_mats), dtype=torch.float32).unsqueeze(0)
    J_t = torch.tensor(SMPL_REST_JOINTS, dtype=torch.float32).unsqueeze(0)

    with torch.no_grad():
        posed_joints, A = batch_rigid_transform(rot_mats_t, J_t, SMPL_PARENTS)

    joints_3d = posed_joints[0].numpy() + transl
    world_rotations = A[0, :, :3, :3].numpy()  # (24, 3, 3)

    return joints_3d, world_rotations


def smpl_to_submission_joints(joints_24: np.ndarray) -> np.ndarray:
    """Select the 15 submission keypoints from SMPL 24 joints.

    Args:
        joints_24: (24, 3) SMPL joint positions.

    Returns:
        (15, 3) submission keypoints.
    """
    return joints_24[SMPL_TO_SUBMISSION_15]


def compute_gt_3d_keypoints(
    poses_npz: dict,
    cameras_npz: dict,
) -> np.ndarray:
    """Compute GT 3D keypoints (15 submission joints) for an entire sequence.

    Args:
        poses_npz: Dict with keys global_orient, body_pose, transl.
            transl: (N_persons, N_frames, 3)
            global_orient: (N_persons, N_frames, 3)
            body_pose: (N_persons, N_frames, 69)
        cameras_npz: Dict with keys K, R, t (not used for 3D GT, but kept for API).

    Returns:
        (N_persons, N_frames, 15, 3) world-coordinate keypoints.
        NaN for frames where a person is not visible.
    """
    transl = poses_npz["transl"]           # (N_persons, N_frames, 3)
    global_orient = poses_npz["global_orient"]  # (N_persons, N_frames, 3)
    body_pose = poses_npz["body_pose"]     # (N_persons, N_frames, 69)

    n_persons, n_frames, _ = transl.shape
    keypoints = np.full((n_persons, n_frames, 15, 3), np.nan, dtype=np.float32)

    for pid in range(n_persons):
        for fid in range(n_frames):
            tr = transl[pid, fid]
            if np.any(np.isnan(tr)):
                continue

            joints_24 = smpl_forward_kinematics(
                global_orient[pid, fid],
                body_pose[pid, fid],
                tr,
            )
            keypoints[pid, fid] = smpl_to_submission_joints(joints_24)

    return keypoints
