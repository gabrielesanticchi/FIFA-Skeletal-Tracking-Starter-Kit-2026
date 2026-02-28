"""OpenCV GUI to compare GT vs VISIO bounding boxes and skeletons.

GT shown in BLUE, VISIO inference shown in RED.

Usage:
    python scripts/visualize_bbox_comparison.py --sequence ARG_CRO_220001
    python scripts/visualize_bbox_comparison.py --sequence ARG_CRO_220001 --split train --fps 25

Controls:
    Left / Right arrows  : previous / next frame
    Space                : play / pause
    G                    : toggle GT boxes + skeleton
    V                    : toggle VISIO boxes + skeleton
    B                    : toggle bounding boxes on/off
    S                    : toggle skeletons on/off
    C                    : toggle scan event indicators on/off
    Q / Esc              : quit
    Trackbar             : scrub to any frame
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from smplx.lbs import batch_rigid_transform

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DISPLAY_W = 1280
DISPLAY_H = 720
MINIMAP_H = 200

GT_COLOR_BGR = (255, 100, 30)       # blue in BGR
VISIO_COLOR_BGR = (40, 40, 220)     # red in BGR
SCAN_COLOR_BGR = (50, 220, 50)      # green in BGR
SCAN_CIRCLE_RADIUS = 12
BOX_THICKNESS = 2
SKELETON_THICKNESS = 2
JOINT_RADIUS = 3
FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE = 0.45
FONT_THICKNESS = 1

# COCO 17 keypoint names and skeleton connections
COCO_KEYPOINT_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]

# COCO skeleton limb connections (pairs of keypoint indices)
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

# SMPL 24 joint names
SMPL_JOINT_NAMES = [
    "pelvis", "left_hip", "right_hip", "spine1", "left_knee", "right_knee",
    "spine2", "left_ankle", "right_ankle", "spine3", "left_foot", "right_foot",
    "neck", "left_collar", "right_collar", "head", "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_hand", "right_hand",
]

# SMPL skeleton limb connections (pairs of SMPL joint indices)
SMPL_SKELETON = [
    (15, 12),                                      # head → neck
    (12, 9), (9, 6), (6, 3), (3, 0),              # spine
    (16, 18), (18, 20),                            # left arm
    (17, 19), (19, 21),                            # right arm
    (13, 16), (14, 17),                            # collar → shoulder
    (12, 13), (12, 14),                            # neck → collars
    (0, 1), (0, 2),                                # pelvis → hips
    (1, 4), (4, 7), (7, 10),                       # left leg
    (2, 5), (5, 8), (8, 11),                       # right leg
]

# SMPL kinematic tree parents (index 0 = root, parent of root is itself for smplx convention)
SMPL_PARENTS = torch.tensor(
    [0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21],
    dtype=torch.long,
)

# SMPL mean-shape rest-pose joints in T-pose (Y-up body frame).
# X-axis is NEGATED vs canonical SMPL to match the FIFA challenge data convention
# (left/right mirror correction). Arms horizontal per SMPL convention.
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


# ---------------------------------------------------------------------------
# Pitch mini-map drawer (adapted from visio-tracking/scripts/visualize_homography.py)
# ---------------------------------------------------------------------------

class PitchDrawer:
    """Draws a 2D soccer pitch with standard markings using OpenCV."""

    PITCH_LENGTH = 105.0
    PITCH_WIDTH = 68.0
    PENALTY_AREA_LENGTH = 16.5
    PENALTY_AREA_WIDTH = 40.32
    GOAL_AREA_LENGTH = 5.5
    GOAL_AREA_WIDTH = 18.32
    CENTER_CIRCLE_RADIUS = 9.15
    PENALTY_SPOT_DISTANCE = 11.0

    def __init__(
        self,
        width: int = 600,
        height: int = 400,
        margin: int = 10,
        line_color: Tuple[int, int, int] = (255, 255, 255),
        bg_color: Tuple[int, int, int] = (34, 100, 34),
        line_thickness: int = 1,
    ):
        self.width = width
        self.height = height
        self.margin = margin
        self.line_color = line_color
        self.bg_color = bg_color
        self.line_thickness = line_thickness

        self.scale_x = (width - 2 * margin) / self.PITCH_LENGTH
        self.scale_y = (height - 2 * margin) / self.PITCH_WIDTH
        self.offset_x = width / 2
        self.offset_y = height / 2

    def pitch_to_pixel(self, x: float, y: float) -> Tuple[int, int]:
        """Convert pitch coords (meters, center=0) to pixel coords."""
        return int(self.offset_x + x * self.scale_x), int(self.offset_y - y * self.scale_y)

    def draw_pitch(self) -> np.ndarray:
        """Draw empty pitch with markings. Returns BGR image."""
        img = np.full((self.height, self.width, 3), self.bg_color, dtype=np.uint8)
        half_l = self.PITCH_LENGTH / 2
        half_w = self.PITCH_WIDTH / 2

        # Outline
        corners = [
            self.pitch_to_pixel(-half_l, half_w),
            self.pitch_to_pixel(half_l, half_w),
            self.pitch_to_pixel(half_l, -half_w),
            self.pitch_to_pixel(-half_l, -half_w),
        ]
        cv2.polylines(img, [np.array(corners)], True, self.line_color, self.line_thickness)

        # Center line
        cv2.line(img, self.pitch_to_pixel(0, half_w), self.pitch_to_pixel(0, -half_w),
                 self.line_color, self.line_thickness)

        # Center circle + spot
        center = self.pitch_to_pixel(0, 0)
        radius = int(self.CENTER_CIRCLE_RADIUS * self.scale_x)
        cv2.circle(img, center, radius, self.line_color, self.line_thickness)
        cv2.circle(img, center, 2, self.line_color, -1)

        for side in [-1, 1]:
            # Penalty area
            pa_x1, pa_x2 = side * half_l, side * (half_l - self.PENALTY_AREA_LENGTH)
            pa_y = self.PENALTY_AREA_WIDTH / 2
            cv2.polylines(img, [np.array([
                self.pitch_to_pixel(pa_x1, pa_y), self.pitch_to_pixel(pa_x2, pa_y),
                self.pitch_to_pixel(pa_x2, -pa_y), self.pitch_to_pixel(pa_x1, -pa_y),
            ])], False, self.line_color, self.line_thickness)

            # Goal area
            ga_x1, ga_x2 = side * half_l, side * (half_l - self.GOAL_AREA_LENGTH)
            ga_y = self.GOAL_AREA_WIDTH / 2
            cv2.polylines(img, [np.array([
                self.pitch_to_pixel(ga_x1, ga_y), self.pitch_to_pixel(ga_x2, ga_y),
                self.pitch_to_pixel(ga_x2, -ga_y), self.pitch_to_pixel(ga_x1, -ga_y),
            ])], False, self.line_color, self.line_thickness)

            # Penalty spot + arc
            ps_x = side * (half_l - self.PENALTY_SPOT_DISTANCE)
            cv2.circle(img, self.pitch_to_pixel(ps_x, 0), 2, self.line_color, -1)
            arc_center = self.pitch_to_pixel(ps_x, 0)
            arc_r = int(self.CENTER_CIRCLE_RADIUS * self.scale_x)
            start_a, end_a = (-53, 53) if side == -1 else (127, 233)
            cv2.ellipse(img, arc_center, (arc_r, arc_r), 0, start_a, end_a,
                        self.line_color, self.line_thickness)

        return img


# ---------------------------------------------------------------------------
# SMPL Forward Kinematics (using smplx batch_rigid_transform)
# ---------------------------------------------------------------------------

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

    Uses smplx batch_rigid_transform for correct FK chain.
    The rest-pose joints (SMPL_REST_JOINTS) have X-negated coordinates to match
    the FIFA challenge data convention. No body_pose negation is needed.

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


def project_joints_to_2d(
    joints_3d: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
    K: np.ndarray,
) -> np.ndarray:
    """Project (N, 3) world joints to (N, 2) pixel coords. NaN if behind camera."""
    pts_cam = (R @ joints_3d.T).T + t  # (N, 3)
    result = np.full((len(joints_3d), 2), np.nan)
    valid = pts_cam[:, 2] > 0
    result[valid, 0] = K[0, 0] * (pts_cam[valid, 0] / pts_cam[valid, 2]) + K[0, 2]
    result[valid, 1] = K[1, 1] * (pts_cam[valid, 1] / pts_cam[valid, 2]) + K[1, 2]
    return result


# ---------------------------------------------------------------------------
# Data loading helpers
# ---------------------------------------------------------------------------

def find_visio_json(sequence: str, split: str) -> Optional[Path]:
    """Auto-discover the VISIO detections JSON for a given sequence."""
    base = PROJECT_ROOT / "outputs" / "visio_results" / split
    for candidate in sorted(base.rglob(f"detections/{sequence}.json")):
        return candidate
    return None


def load_visio_data(
    sequence: str, split: str
) -> Dict[int, List[dict]]:
    """Parse VISIO JSON into frame-indexed dict with bbox + keypoints.

    Returns:
        dict mapping frame_id -> list of dicts with keys:
            bbox (list[4]), track_id (int), confidence (float),
            keypoints (list of [x, y, score], 17 COCO points)
    """
    json_path = find_visio_json(sequence, split)
    if json_path is None:
        print(f"[WARN] No VISIO JSON found for sequence '{sequence}' split '{split}'")
        return {}

    print(f"[INFO] Loading VISIO detections from: {json_path}")
    with open(json_path) as f:
        data = json.load(f)

    result: Dict[int, List[dict]] = {}
    for frame_info in data.get("frames", []):
        fid = int(frame_info["frame_id"])
        entries = []
        for det in frame_info.get("detections", []):
            bp = det.get("bbox_pitch", {})
            entries.append({
                "bbox": det["bbox"],
                "track_id": int(det.get("track_id", -1)),
                "confidence": float(det.get("confidence", 0.0)),
                "keypoints": det.get("keypoints", []),
                "pitch_x": bp.get("x_bottom_middle"),
                "pitch_y": -bp["y_bottom_middle"] if "y_bottom_middle" in bp else None,
            })
        result[fid] = entries
    return result


def load_gt_data(
    sequence: str, split: str
) -> Tuple[
    Dict[int, List[dict]],
    Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray],
    Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray],
]:
    """Load GT bboxes and SMPL data for skeleton computation.

    Returns:
        (gt_per_frame, K_all, R_all, t_all, global_orient, body_pose, transl)
        gt_per_frame: dict mapping frame_id -> list of dicts with bbox, person_id, joints_2d
    """
    cam_path = PROJECT_ROOT / "data" / "cameras" / split / f"{sequence}.npz"
    pose_path = PROJECT_ROOT / "data" / "poses" / split / f"{sequence}.npz"

    if not cam_path.exists():
        print(f"[WARN] Camera file not found: {cam_path}")
        return {}, None, None, None, None, None, None
    if not pose_path.exists():
        print(f"[WARN] Poses file not found: {pose_path}")
        return {}, None, None, None, None, None, None

    print("[INFO] Loading GT data (cameras + SMPL poses) ...")
    cam = np.load(cam_path)
    poses = np.load(pose_path)

    K_all = cam["K"]
    R_all = cam["R"]
    t_all = cam["t"]

    transl = poses["transl"]       # (N_persons, N_frames, 3)
    global_orient = poses["global_orient"]  # (N_persons, N_frames, 3)
    body_pose = poses["body_pose"]  # (N_persons, N_frames, 69)

    n_persons, n_frames, _ = transl.shape

    print(f"[INFO] Computing GT bboxes + skeletons for {n_persons} persons x {n_frames} frames ...")

    result: Dict[int, List[dict]] = {}

    for frame_id in range(n_frames):
        K = K_all[frame_id]
        R = R_all[frame_id]
        t = t_all[frame_id]
        entries = []

        for person_id in range(n_persons):
            tr = transl[person_id, frame_id]
            if np.any(np.isnan(tr)):
                continue

            # Compute SMPL 3D joints via FK
            joints_3d = smpl_forward_kinematics(
                global_orient[person_id, frame_id],
                body_pose[person_id, frame_id],
                tr,
            )

            # Project to 2D
            joints_2d = project_joints_to_2d(joints_3d, R, t, K)

            # Approximate bbox from projected joints
            valid_mask = ~np.isnan(joints_2d[:, 0])
            if valid_mask.sum() < 2:
                continue
            valid_pts = joints_2d[valid_mask]
            x_min, y_min = valid_pts.min(axis=0)
            x_max, y_max = valid_pts.max(axis=0)
            # Add padding proportional to size
            pad_x = (x_max - x_min) * 0.1
            pad_y = (y_max - y_min) * 0.05
            bbox = [x_min - pad_x, y_min - pad_y, x_max + pad_x, y_max + pad_y]

            entries.append({
                "bbox": bbox,
                "person_id": person_id,
                "joints_2d": joints_2d,  # (24, 2) SMPL joints in pixel coords
            })

        result[frame_id] = entries

    return result, K_all, R_all, t_all, global_orient, body_pose, transl


def load_scan_events(sequence: str) -> Dict[int, set]:
    """Load scanning events and build frame→set(person_id) lookup.

    Reads from outputs/scanning/{sequence}/scanning_metrics.json.
    A scan event activates a window of ±5 frames around the peak frame.

    Returns:
        Dict mapping frame_id -> set of person_ids actively scanning.
    """
    metrics_path = PROJECT_ROOT / "outputs" / "scanning" / sequence / "scanning_metrics.json"
    if not metrics_path.exists():
        print(f"[WARN] No scanning data found: {metrics_path}")
        print("       Run: python scripts/analyze_scanning.py --sequence {sequence} --split train")
        return {}

    with open(metrics_path) as f:
        data = json.load(f)

    SCAN_WINDOW = 5  # frames before/after peak to highlight
    frame_scanners: Dict[int, set] = {}

    for event in data.get("events", []):
        pid = event["player_id"]
        peak = event["frame"]
        for fid in range(peak - SCAN_WINDOW, peak + SCAN_WINDOW + 1):
            if fid < 0:
                continue
            if fid not in frame_scanners:
                frame_scanners[fid] = set()
            frame_scanners[fid].add(pid)

    print(f"[INFO] Loaded scanning events: {len(data.get('events', []))} events, "
          f"{len(frame_scanners)} frames with active scans")
    return frame_scanners


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

def draw_coco_skeleton(
    canvas: np.ndarray,
    keypoints: list,
    color_bgr: Tuple[int, int, int],
    scale: float,
    x_off: int,
    y_off: int,
    conf_threshold: float = 0.3,
) -> None:
    """Draw COCO 17-keypoint skeleton on canvas."""
    if not keypoints or len(keypoints) < 17:
        return

    pts = []
    for kp in keypoints:
        x, y, score = kp[0], kp[1], kp[2]
        if score >= conf_threshold:
            pts.append((int(x * scale) + x_off, int(y * scale) + y_off))
        else:
            pts.append(None)

    # Draw limbs
    for i, j in COCO_SKELETON:
        if pts[i] is not None and pts[j] is not None:
            cv2.line(canvas, pts[i], pts[j], color_bgr, SKELETON_THICKNESS, cv2.LINE_AA)

    # Draw joints
    for pt in pts:
        if pt is not None:
            cv2.circle(canvas, pt, JOINT_RADIUS, color_bgr, -1, cv2.LINE_AA)


def draw_smpl_skeleton(
    canvas: np.ndarray,
    joints_2d: np.ndarray,
    color_bgr: Tuple[int, int, int],
    scale: float,
    x_off: int,
    y_off: int,
) -> None:
    """Draw SMPL 24-joint skeleton on canvas."""
    pts = []
    for j in range(len(joints_2d)):
        x, y = joints_2d[j]
        if np.isnan(x) or np.isnan(y):
            pts.append(None)
        else:
            pts.append((int(x * scale) + x_off, int(y * scale) + y_off))

    # Draw limbs
    for i, j in SMPL_SKELETON:
        if i < len(pts) and j < len(pts) and pts[i] is not None and pts[j] is not None:
            cv2.line(canvas, pts[i], pts[j], color_bgr, SKELETON_THICKNESS, cv2.LINE_AA)

    # Draw joints
    for pt in pts:
        if pt is not None:
            cv2.circle(canvas, pt, JOINT_RADIUS, color_bgr, -1, cv2.LINE_AA)


def render_frame(
    img: np.ndarray,
    gt_entries: List[dict],
    visio_entries: List[dict],
    show_gt: bool,
    show_visio: bool,
    show_boxes: bool,
    show_skeletons: bool,
    show_scans: bool = False,
    scanning_pids: Optional[set] = None,
) -> np.ndarray:
    """Draw bboxes, skeletons, and scan indicators on image."""
    orig_h, orig_w = img.shape[:2]
    scale = min(DISPLAY_W / orig_w, DISPLAY_H / orig_h)
    new_w = int(orig_w * scale)
    new_h = int(orig_h * scale)

    frame = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    # Center on black canvas
    canvas = np.zeros((DISPLAY_H, DISPLAY_W, 3), dtype=np.uint8)
    x_off = (DISPLAY_W - new_w) // 2
    y_off = (DISPLAY_H - new_h) // 2
    canvas[y_off:y_off + new_h, x_off:x_off + new_w] = frame

    def sc(bbox: list) -> Tuple[int, int, int, int]:
        x1, y1, x2, y2 = bbox
        return (
            int(x1 * scale) + x_off,
            int(y1 * scale) + y_off,
            int(x2 * scale) + x_off,
            int(y2 * scale) + y_off,
        )

    scanning_set = scanning_pids or set()

    # Draw GT (blue)
    if show_gt:
        for entry in gt_entries:
            if show_boxes:
                x1, y1, x2, y2 = sc(entry["bbox"])
                cv2.rectangle(canvas, (x1, y1), (x2, y2), GT_COLOR_BGR, BOX_THICKNESS)
                label = f"GT {entry['person_id']}"
                cv2.putText(canvas, label, (x1 + 2, y1 + 12), FONT, FONT_SCALE, GT_COLOR_BGR, FONT_THICKNESS)

            if show_skeletons and entry.get("joints_2d") is not None:
                draw_smpl_skeleton(canvas, entry["joints_2d"], GT_COLOR_BGR, scale, x_off, y_off)

            # Scan indicator: green circle at bottom-center of bbox
            if show_scans and entry["person_id"] in scanning_set:
                bx1, by1, bx2, by2 = sc(entry["bbox"])
                cx = (bx1 + bx2) // 2
                cy = by2 + SCAN_CIRCLE_RADIUS + 2
                cv2.circle(canvas, (cx, cy), SCAN_CIRCLE_RADIUS, SCAN_COLOR_BGR, 2, cv2.LINE_AA)
                cv2.circle(canvas, (cx, cy), 3, SCAN_COLOR_BGR, -1, cv2.LINE_AA)
                cv2.putText(canvas, "SCAN", (cx - 16, cy - SCAN_CIRCLE_RADIUS - 4),
                            FONT, 0.35, SCAN_COLOR_BGR, 1, cv2.LINE_AA)

    # Draw VISIO (red)
    if show_visio:
        for entry in visio_entries:
            if show_boxes:
                x1, y1, x2, y2 = sc(entry["bbox"])
                cv2.rectangle(canvas, (x1, y1), (x2, y2), VISIO_COLOR_BGR, BOX_THICKNESS)
                label = f"T{entry['track_id']} {entry['confidence']:.2f}"
                cv2.putText(canvas, label, (x1 + 2, max(10, y1 - 4)), FONT, FONT_SCALE, VISIO_COLOR_BGR, FONT_THICKNESS)

            if show_skeletons and entry.get("keypoints"):
                draw_coco_skeleton(canvas, entry["keypoints"], VISIO_COLOR_BGR, scale, x_off, y_off)

    return canvas


# ---------------------------------------------------------------------------
# HUD overlay
# ---------------------------------------------------------------------------

def draw_hud(
    canvas: np.ndarray,
    frame_id: int,
    n_frames: int,
    show_gt: bool,
    show_visio: bool,
    show_boxes: bool,
    show_skeletons: bool,
    show_scans: bool,
    playing: bool,
    n_gt: int,
    n_visio: int,
    n_scanning: int = 0,
) -> np.ndarray:
    """Draw status bar at top of canvas."""
    overlay = canvas.copy()
    cv2.rectangle(overlay, (0, 0), (DISPLAY_W, 32), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, canvas, 0.4, 0, canvas)

    status = "PLAY" if playing else "PAUSE"
    gt_str = f"GT:ON({n_gt})" if show_gt else "GT:OFF"
    visio_str = f"VIS:ON({n_visio})" if show_visio else "VIS:OFF"
    box_str = "Box:ON" if show_boxes else "Box:OFF"
    skel_str = "Skel:ON" if show_skeletons else "Skel:OFF"
    scan_str = f"Scan:ON({n_scanning})" if show_scans else "Scan:OFF"

    text = (
        f"Frame {frame_id + 1}/{n_frames}  |  {status}  |  "
        f"{gt_str}  {visio_str}  {box_str}  {skel_str}  {scan_str}  |  "
        f"[G]T [V]ISIO [B]ox [S]kel [C]scan [Space]Play [Q]uit"
    )
    cv2.putText(canvas, text, (8, 22), FONT, 0.42, (200, 200, 200), 1, cv2.LINE_AA)

    return canvas


# ---------------------------------------------------------------------------
# Trackbar callback
# ---------------------------------------------------------------------------

def _on_trackbar(val: int) -> None:
    pass


# ---------------------------------------------------------------------------
# Main viewer loop
# ---------------------------------------------------------------------------

def run_viewer(sequence: str, split: str, fps: int) -> None:
    frames_dir = PROJECT_ROOT / "data" / "images" / split / sequence / "img1"
    if not frames_dir.exists():
        print(f"[ERROR] Frames directory not found: {frames_dir}")
        return

    frame_files = sorted(frames_dir.glob("*.jpg"))
    n_frames = len(frame_files)
    if n_frames == 0:
        print(f"[ERROR] No .jpg frames found in: {frames_dir}")
        return
    print(f"[INFO] Found {n_frames} frames for sequence '{sequence}'")

    gt_data, _K, _R, _t, _go, _bp, gt_transl = load_gt_data(sequence, split)
    visio_data = load_visio_data(sequence, split)
    scan_events = load_scan_events(sequence)

    print(f"[INFO] GT data: {len(gt_data)} frames, VISIO data: {len(visio_data)} frames")

    # Pitch mini-map drawer — preserve 105:68 aspect ratio
    pitch_map_w = int(MINIMAP_H * 105.0 / 68.0)
    pitch_drawer = PitchDrawer(width=pitch_map_w, height=MINIMAP_H, margin=10)

    print("[INFO] Opening viewer window ...")

    win_name = f"BBox + Skeleton Viewer - {sequence} ({split})"
    cv2.namedWindow(win_name, cv2.WINDOW_AUTOSIZE)
    cv2.createTrackbar("Frame", win_name, 0, max(0, n_frames - 1), _on_trackbar)

    current_frame = 0
    playing = False
    show_gt = True
    show_visio = True
    show_boxes = True
    show_skeletons = True
    show_scans = bool(scan_events)  # on by default if data exists
    delay_ms = max(1, int(1000 / fps))

    cached_frame_id = -1
    cached_img: Optional[np.ndarray] = None

    while True:
        # Check trackbar
        tb_val = cv2.getTrackbarPos("Frame", win_name)
        if tb_val != current_frame and not playing:
            current_frame = tb_val

        # Load image
        if current_frame != cached_frame_id:
            filename = f"{current_frame + 1:06d}.jpg"
            img_path = frames_dir / filename
            if img_path.exists():
                cached_img = cv2.imread(str(img_path))
            else:
                cached_img = np.zeros((1080, 1920, 3), dtype=np.uint8)
            cached_frame_id = current_frame

        # Render
        gt_entries = gt_data.get(current_frame, [])
        visio_entries = visio_data.get(current_frame, [])
        scanning_pids = scan_events.get(current_frame, set())

        canvas = render_frame(
            cached_img, gt_entries, visio_entries,
            show_gt, show_visio, show_boxes, show_skeletons,
            show_scans, scanning_pids,
        )
        canvas = draw_hud(
            canvas, current_frame, n_frames,
            show_gt, show_visio, show_boxes, show_skeletons,
            show_scans, playing, len(gt_entries), len(visio_entries),
            len(scanning_pids),
        )

        # --- Pitch mini-map ---
        minimap = pitch_drawer.draw_pitch()

        # GT positions (blue dots)
        if show_gt and gt_transl is not None:
            n_persons = gt_transl.shape[0]
            for pid in range(n_persons):
                tr = gt_transl[pid, current_frame]
                if np.any(np.isnan(tr)):
                    continue
                px, py = pitch_drawer.pitch_to_pixel(tr[0], tr[1])
                cv2.circle(minimap, (px, py), 5, GT_COLOR_BGR, -1, cv2.LINE_AA)
                cv2.putText(minimap, str(pid), (px + 6, py + 3),
                            FONT, 0.3, GT_COLOR_BGR, 1, cv2.LINE_AA)

        # VISIO positions (red dots)
        if show_visio:
            for entry in visio_entries:
                vx, vy = entry.get("pitch_x"), entry.get("pitch_y")
                if vx is None or vy is None:
                    continue
                if abs(vx) > 55 or abs(vy) > 36:
                    continue
                px, py = pitch_drawer.pitch_to_pixel(vx, vy)
                cv2.circle(minimap, (px, py), 5, VISIO_COLOR_BGR, -1, cv2.LINE_AA)
                cv2.putText(minimap, f"T{entry['track_id']}", (px + 6, py + 3),
                            FONT, 0.3, VISIO_COLOR_BGR, 1, cv2.LINE_AA)

        # Center minimap on full-width black strip
        minimap_strip = np.zeros((MINIMAP_H, DISPLAY_W, 3), dtype=np.uint8)
        mx = (DISPLAY_W - minimap.shape[1]) // 2
        minimap_strip[:, mx:mx + minimap.shape[1]] = minimap

        # Stack video + minimap
        full_canvas = np.vstack([canvas, minimap_strip])

        cv2.imshow(win_name, full_canvas)
        cv2.setTrackbarPos("Frame", win_name, current_frame)

        # Handle keys
        key = cv2.waitKey(delay_ms if playing else 30) & 0xFF

        if key == ord('q') or key == 27:   # q or Esc
            break
        elif key == ord(' '):
            playing = not playing
        elif key == ord('g'):
            show_gt = not show_gt
        elif key == ord('v'):
            show_visio = not show_visio
        elif key == ord('b'):
            show_boxes = not show_boxes
        elif key == ord('s'):
            show_skeletons = not show_skeletons
        elif key == ord('c'):
            show_scans = not show_scans
        elif key == 81 or key == 2:        # Left arrow
            playing = False
            current_frame = max(0, current_frame - 1)
        elif key == 83 or key == 3:        # Right arrow
            playing = False
            current_frame = min(n_frames - 1, current_frame + 1)

        # Advance if playing
        if playing:
            current_frame += 1
            if current_frame >= n_frames:
                current_frame = n_frames - 1
                playing = False

    cv2.destroyAllWindows()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Overlay GT (blue) and VISIO (red) bounding boxes + skeletons on frames."
    )
    parser.add_argument("--sequence", required=True, help="Sequence name, e.g. ARG_CRO_220001")
    parser.add_argument("--split", default="train", help="Data split (default: train)")
    parser.add_argument("--fps", type=int, default=25, help="Playback FPS (default: 25)")
    args = parser.parse_args()

    run_viewer(args.sequence, args.split, args.fps)


if __name__ == "__main__":
    main()
