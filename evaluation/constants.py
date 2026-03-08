"""Shared constants for FIFA Skeletal Tracking evaluation.

Centralizes keypoint mappings, SMPL joint definitions, and skeleton topology
used across evaluation, visualization, and scanning analysis scripts.
"""

from __future__ import annotations

import numpy as np
import torch

# ---------------------------------------------------------------------------
# Project root
# ---------------------------------------------------------------------------
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------------------
# Submission keypoint format (15 joints from OpenPose BODY_25)
# ---------------------------------------------------------------------------

OPENPOSE_TO_OURS = [0, 2, 5, 3, 6, 4, 7, 9, 12, 10, 13, 11, 14, 22, 19]

SUBMISSION_JOINT_NAMES = [
    "Nose", "RShoulder", "LShoulder", "RElbow", "LElbow",
    "RWrist", "LWrist", "RHip", "LHip", "RKnee", "LKnee",
    "RAnkle", "LAnkle", "RBigToe", "LBigToe",
]

# Root joint indices in submission format (for Local MPJPE)
SUBMISSION_RHIP_IDX = 7
SUBMISSION_LHIP_IDX = 8

# ---------------------------------------------------------------------------
# SMPL 24 → Submission 15 mapping
# ---------------------------------------------------------------------------

# SMPL joint index → submission joint order
SMPL_TO_SUBMISSION_15 = [15, 17, 16, 19, 18, 21, 20, 2, 1, 5, 4, 8, 7, 11, 10]
# Nose=head(15), RShoulder=right_shoulder(17), LShoulder=left_shoulder(16),
# RElbow=right_elbow(19), LElbow=left_elbow(18), RWrist=right_wrist(21),
# LWrist=left_wrist(20), RHip=right_hip(2), LHip=left_hip(1),
# RKnee=right_knee(5), LKnee=left_knee(4), RAnkle=right_ankle(8),
# LAnkle=left_ankle(7), RBigToe=right_foot(11), LBigToe=left_foot(10)

# ---------------------------------------------------------------------------
# COCO 17 → Submission 15 mapping (partial: missing BigToe joints)
# ---------------------------------------------------------------------------

COCO_TO_SUBMISSION_INDICES = [
    0,   # 0  Nose
    6,   # 1  RShoulder  (COCO right_shoulder=6)
    5,   # 2  LShoulder  (COCO left_shoulder=5)
    8,   # 3  RElbow     (COCO right_elbow=8)
    7,   # 4  LElbow     (COCO left_elbow=7)
    10,  # 5  RWrist     (COCO right_wrist=10)
    9,   # 6  LWrist     (COCO left_wrist=9)
    12,  # 7  RHip       (COCO right_hip=12)
    11,  # 8  LHip       (COCO left_hip=11)
    14,  # 9  RKnee      (COCO right_knee=14)
    13,  # 10 LKnee      (COCO left_knee=13)
    16,  # 11 RAnkle     (COCO right_ankle=16)
    15,  # 12 LAnkle     (COCO left_ankle=15)
]

# ---------------------------------------------------------------------------
# SMPL 24-joint definitions
# ---------------------------------------------------------------------------

SMPL_JOINT_NAMES = [
    "pelvis", "left_hip", "right_hip", "spine1", "left_knee", "right_knee",
    "spine2", "left_ankle", "right_ankle", "spine3", "left_foot", "right_foot",
    "neck", "left_collar", "right_collar", "head", "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_hand", "right_hand",
]

# Kinematic tree parents (index 0 = root)
SMPL_PARENTS = torch.tensor(
    [0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21],
    dtype=torch.long,
)

# Mean-shape rest-pose joints in T-pose (Y-up body frame).
# X-axis is NEGATED vs canonical SMPL to match FIFA challenge data convention.
SMPL_REST_JOINTS = np.array([
    [ 0.000,  0.000,  0.000],  # 0:  pelvis
    [ 0.083, -0.091,  0.007],  # 1:  L_hip
    [-0.083, -0.091,  0.007],  # 2:  R_hip
    [ 0.000,  0.063, -0.028],  # 3:  spine1
    [ 0.087, -0.465, -0.004],  # 4:  L_knee
    [-0.087, -0.465, -0.004],  # 5:  R_knee
    [ 0.000,  0.141, -0.022],  # 6:  spine2
    [ 0.083, -0.849, -0.016],  # 7:  L_ankle
    [-0.083, -0.849, -0.016],  # 8:  R_ankle
    [ 0.000,  0.239,  0.003],  # 9:  spine3
    [ 0.083, -0.896,  0.098],  # 10: L_foot
    [-0.083, -0.896,  0.098],  # 11: R_foot
    [ 0.000,  0.337, -0.017],  # 12: neck
    [ 0.059,  0.303,  0.005],  # 13: L_collar
    [-0.059,  0.303,  0.005],  # 14: R_collar
    [ 0.000,  0.451,  0.020],  # 15: head
    [ 0.182,  0.308, -0.016],  # 16: L_shoulder
    [-0.182,  0.308, -0.016],  # 17: R_shoulder
    [ 0.434,  0.305, -0.024],  # 18: L_elbow
    [-0.434,  0.305, -0.024],  # 19: R_elbow
    [ 0.670,  0.306, -0.010],  # 20: L_wrist
    [-0.670,  0.306, -0.010],  # 21: R_wrist
    [ 0.722,  0.305,  0.020],  # 22: L_hand
    [-0.722,  0.305,  0.020],  # 23: R_hand
], dtype=np.float32)

# SMPL skeleton limb connections for visualization
SMPL_SKELETON = [
    (15, 12),                                      # head -> neck
    (12, 9), (9, 6), (6, 3), (3, 0),              # spine
    (16, 18), (18, 20),                            # left arm
    (17, 19), (19, 21),                            # right arm
    (13, 16), (14, 17),                            # collar -> shoulder
    (12, 13), (12, 14),                            # neck -> collars
    (0, 1), (0, 2),                                # pelvis -> hips
    (1, 4), (4, 7), (7, 10),                       # left leg
    (2, 5), (5, 8), (8, 11),                       # right leg
]

# Named joint indices for scanning analysis
JOINT_SPINE3 = 9
JOINT_NECK = 12
JOINT_HEAD = 15

# COCO 17 keypoint skeleton connections
COCO_SKELETON = [
    (0, 1), (0, 2), (1, 3), (2, 4),              # head
    (5, 6),                                        # shoulders
    (5, 7), (7, 9),                                # left arm
    (6, 8), (8, 10),                               # right arm
    (5, 11), (6, 12),                              # torso
    (11, 12),                                      # hips
    (11, 13), (13, 15),                            # left leg
    (12, 14), (14, 16),                            # right leg
]
