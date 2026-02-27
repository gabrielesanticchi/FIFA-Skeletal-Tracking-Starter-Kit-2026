#!/usr/bin/env python
"""Evaluate VISIO pipeline output against FIFA challenge ground truth.

Compares:
1. Detection: IoU between VISIO bboxes and GT bboxes (from tracking parquet)
2. Tracking: Pitch position accuracy (VISIO homography projection vs SMPL transl)
3. Pose: 2D keypoint accuracy (VISIO COCO 17 vs GT projected SMPL joints)

Usage:
    python scripts/evaluate_visio_vs_gt.py --sequence ARG_CRO_220001 --split train
    python scripts/evaluate_visio_vs_gt.py --sequence ARG_CRO_220001 --split train --visualize
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

# ─────────────────────────────────────────────────────────────────────────────
# KEYPOINT MAPPING: COCO 17 → 15 submission keypoints
# ─────────────────────────────────────────────────────────────────────────────
# Submission uses 15 of OpenPose BODY_25. COCO 17 covers 13 of those.
# Missing: RBigToe (submission idx 13) and LBigToe (submission idx 14).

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

SUBMISSION_JOINT_NAMES = [
    "Nose", "RShoulder", "LShoulder", "RElbow", "LElbow",
    "RWrist", "LWrist", "RHip", "LHip", "RKnee", "LKnee",
    "RAnkle", "LAnkle", "RBigToe", "LBigToe",
]


# ─────────────────────────────────────────────────────────────────────────────
# DATA LOADING
# ─────────────────────────────────────────────────────────────────────────────

def load_visio_json(json_path: Path) -> dict:
    """Load VISIO pipeline JSON output."""
    with open(json_path) as f:
        data = json.load(f)
    return data


def load_gt_tracking(seq_name: str, split: str = "train") -> pd.DataFrame:
    """Load GT tracking parquet.

    Columns: x, y, player_id, timestamp (=frame_idx), is_valid
    """
    path = DATA_DIR / "tracking" / split / f"{seq_name}.parquet"
    return pd.read_parquet(path)


def load_gt_poses(seq_name: str, split: str = "train") -> dict:
    """Load GT SMPL poses.

    Keys: global_orient, body_pose, transl, betas
    transl: (N_persons, N_frames, 3) in world coordinates
    """
    path = DATA_DIR / "poses" / split / f"{seq_name}.npz"
    return dict(np.load(path))


def load_gt_cameras(seq_name: str, split: str = "train") -> dict:
    """Load GT camera parameters.

    Keys: K (N,3,3), k (N,5), R (N,3,3), t (N,3), Rt (N,3,4)
    For train: R, t available for ALL frames.
    """
    path = DATA_DIR / "cameras" / split / f"{seq_name}.npz"
    return dict(np.load(path))


# ─────────────────────────────────────────────────────────────────────────────
# VISIO RESULT PARSING
# ─────────────────────────────────────────────────────────────────────────────

def parse_visio_frames(visio_data: dict) -> dict:
    """Parse VISIO JSON into structured per-frame data.

    Returns:
        Dict mapping frame_id -> list of detection dicts with keys:
        bbox, track_id, bbox_pitch, keypoints, confidence
    """
    frames = {}
    for frame in visio_data["frames"]:
        fid = frame["frame_id"]
        dets = []
        for det in frame["detections"]:
            d = {
                "bbox": np.array(det["bbox"]),  # [x1, y1, x2, y2]
                "track_id": det.get("track_id"),
                "confidence": det.get("confidence", 0.0),
                "bbox_pitch": det.get("bbox_pitch"),
                "keypoints": np.array(det["keypoints"]) if det.get("keypoints") else None,
                "keypoint_scores": np.array(det["keypoint_scores"]) if det.get("keypoint_scores") else None,
            }
            dets.append(d)
        frames[fid] = dets
    return frames


def parse_gt_tracking_per_frame(tracking_df: pd.DataFrame) -> dict:
    """Convert GT tracking DataFrame to per-frame dict.

    Returns:
        Dict mapping frame_idx -> list of dicts with keys:
        player_id, x, y, is_valid
    """
    frames = {}
    for _, row in tracking_df.iterrows():
        fid = int(row["timestamp"])
        if fid not in frames:
            frames[fid] = []
        frames[fid].append({
            "player_id": int(row["player_id"]),
            "x": row["x"],
            "y": row["y"],
            "is_valid": row["is_valid"],
        })
    return frames


# ─────────────────────────────────────────────────────────────────────────────
# BBOX UTILITIES
# ─────────────────────────────────────────────────────────────────────────────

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


def bbox_bottom_center(bbox: np.ndarray) -> np.ndarray:
    """Get bottom-center point of XYXY bbox."""
    return np.array([(bbox[0] + bbox[2]) / 2, bbox[3]])


# ─────────────────────────────────────────────────────────────────────────────
# GT BBOX RECONSTRUCTION FROM SMPL + CAMERA
# ─────────────────────────────────────────────────────────────────────────────

def project_3d_to_2d(
    pts_3d: np.ndarray,
    K: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
    k: np.ndarray | None = None,
) -> np.ndarray:
    """Project 3D world points to 2D pixel coordinates.

    Args:
        pts_3d: (N, 3) points in world coordinates.
        K: (3, 3) intrinsic matrix.
        R: (3, 3) rotation matrix.
        t: (3,) translation vector.
        k: (5,) distortion coefficients (optional).

    Returns:
        (N, 2) pixel coordinates.
    """
    # p_cam = R @ p_world + t
    pts_cam = (R @ pts_3d.T).T + t  # (N, 3)

    # Normalize
    x = pts_cam[:, 0] / pts_cam[:, 2]
    y = pts_cam[:, 1] / pts_cam[:, 2]

    # Apply radial distortion if provided
    if k is not None and len(k) >= 2:
        r2 = x**2 + y**2
        distortion = 1.0 + k[0] * r2 + k[1] * r2**2
        x = x * distortion
        y = y * distortion

    # Apply intrinsics
    px = K[0, 0] * x + K[0, 2]
    py = K[1, 1] * y + K[1, 2]

    return np.column_stack([px, py])


def smpl_transl_to_bbox_approx(
    transl: np.ndarray,
    K: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
    k: np.ndarray | None = None,
    player_height: float = 1.8,
) -> np.ndarray:
    """Approximate a bounding box from SMPL translation (foot position + height).

    Creates a simple box by projecting the foot point and a head-height point.

    Args:
        transl: (3,) world position (roughly at pelvis/foot).
        K, R, t, k: Camera parameters.
        player_height: Approximate player height in meters.

    Returns:
        (4,) XYXY bounding box in pixels.
    """
    foot = transl.copy()
    foot[2] = 0.0  # Ground plane
    head = transl.copy()
    head[2] = player_height

    pts = np.array([foot, head])
    px = project_3d_to_2d(pts, K, R, t, k)

    foot_px, head_px = px[0], px[1]
    height_px = abs(foot_px[1] - head_px[1])
    width_px = height_px * 0.4  # Approximate aspect ratio

    cx = (foot_px[0] + head_px[0]) / 2
    top_y = min(foot_px[1], head_px[1])
    bot_y = max(foot_px[1], head_px[1])

    return np.array([cx - width_px / 2, top_y, cx + width_px / 2, bot_y])


# ─────────────────────────────────────────────────────────────────────────────
# EVALUATION: DETECTION IoU
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_detection_iou(
    visio_frames: dict,
    gt_transl: np.ndarray,
    cameras: dict,
) -> dict:
    """Evaluate detection quality via IoU with GT-derived bboxes.

    Args:
        visio_frames: Parsed VISIO per-frame detections.
        gt_transl: (N_persons, N_frames, 3) GT translations.
        cameras: GT camera parameters.

    Returns:
        Dict with metrics: mean_iou, precision, recall, f1, per_frame.
    """
    n_persons, n_frames, _ = gt_transl.shape
    K_all = cameras["K"]
    R_all = cameras["R"]
    t_all = cameras["t"]
    k_all = cameras.get("k")

    per_frame = []
    total_tp, total_fp, total_fn = 0, 0, 0
    all_ious = []

    for fid in range(n_frames):
        if fid not in visio_frames:
            # VISIO didn't process this frame
            n_valid_gt = np.sum(~np.isnan(gt_transl[:, fid, 0]))
            total_fn += n_valid_gt
            per_frame.append({"frame_id": fid, "iou": 0.0, "matched": 0, "gt": int(n_valid_gt), "pred": 0})
            continue

        K = K_all[fid]
        R = R_all[fid] if len(R_all) > 1 else R_all[0]
        t = t_all[fid] if len(t_all) > 1 else t_all[0]
        k = k_all[fid] if k_all is not None else None

        # Build GT bboxes for valid persons
        gt_boxes = []
        for pid in range(n_persons):
            if np.isnan(gt_transl[pid, fid, 0]):
                continue
            bbox = smpl_transl_to_bbox_approx(gt_transl[pid, fid], K, R, t, k)
            gt_boxes.append(bbox)
        gt_boxes = np.array(gt_boxes) if gt_boxes else np.empty((0, 4))

        # VISIO predictions
        pred_boxes = np.array([d["bbox"] for d in visio_frames[fid]])
        if len(pred_boxes) == 0:
            total_fn += len(gt_boxes)
            per_frame.append({"frame_id": fid, "iou": 0.0, "matched": 0, "gt": len(gt_boxes), "pred": 0})
            continue

        if len(gt_boxes) == 0:
            total_fp += len(pred_boxes)
            per_frame.append({"frame_id": fid, "iou": 0.0, "matched": 0, "gt": 0, "pred": len(pred_boxes)})
            continue

        # Compute IoU matrix and Hungarian matching
        iou_matrix = np.zeros((len(pred_boxes), len(gt_boxes)))
        for i, pb in enumerate(pred_boxes):
            for j, gb in enumerate(gt_boxes):
                iou_matrix[i, j] = compute_iou(pb, gb)

        # Hungarian matching (maximize IoU = minimize -IoU)
        row_ind, col_ind = linear_sum_assignment(-iou_matrix)

        iou_thresh = 0.3
        matched = 0
        frame_ious = []
        for r, c in zip(row_ind, col_ind):
            iou_val = iou_matrix[r, c]
            if iou_val >= iou_thresh:
                matched += 1
                frame_ious.append(iou_val)
                all_ious.append(iou_val)

        total_tp += matched
        total_fp += len(pred_boxes) - matched
        total_fn += len(gt_boxes) - matched

        mean_iou = np.mean(frame_ious) if frame_ious else 0.0
        per_frame.append({
            "frame_id": fid,
            "iou": float(mean_iou),
            "matched": matched,
            "gt": len(gt_boxes),
            "pred": len(pred_boxes),
        })

    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return {
        "mean_iou": float(np.mean(all_ious)) if all_ious else 0.0,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "total_tp": total_tp,
        "total_fp": total_fp,
        "total_fn": total_fn,
        "per_frame": per_frame,
    }


# ─────────────────────────────────────────────────────────────────────────────
# EVALUATION: PITCH POSITION ACCURACY
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_pitch_position(
    visio_frames: dict,
    gt_tracking: dict,
    gt_transl: np.ndarray,
    cameras: dict,
) -> dict:
    """Evaluate pitch position accuracy.

    Compares VISIO bbox_pitch (from homography) to GT (x, y) from tracking.

    Args:
        visio_frames: Parsed VISIO per-frame detections.
        gt_tracking: Parsed GT tracking per-frame data.
        gt_transl: (N_persons, N_frames, 3) GT translations.
        cameras: GT camera parameters.

    Returns:
        Dict with mean_error_m, median_error_m, per_frame errors.
    """
    n_persons, n_frames, _ = gt_transl.shape
    K_all = cameras["K"]
    R_all = cameras["R"]
    t_all = cameras["t"]
    k_all = cameras.get("k")

    all_errors = []
    per_frame = []

    for fid in range(n_frames):
        if fid not in visio_frames:
            per_frame.append({"frame_id": fid, "mean_error": None, "n_matched": 0})
            continue

        visio_dets = visio_frames[fid]

        # Get VISIO pitch positions (from homography)
        visio_positions = []
        visio_bboxes = []
        for det in visio_dets:
            bp = det["bbox_pitch"]
            if bp is not None:
                # bbox_pitch is a dict with x_bottom_middle, y_bottom_middle keys
                if isinstance(bp, dict):
                    visio_positions.append([bp["x_bottom_middle"], -bp["y_bottom_middle"]])
                else:
                    visio_positions.append(bp)
                visio_bboxes.append(det["bbox"])

        if not visio_positions:
            per_frame.append({"frame_id": fid, "mean_error": None, "n_matched": 0})
            continue

        visio_positions = np.array(visio_positions)  # (M, 2)
        visio_bboxes = np.array(visio_bboxes)

        # Get GT positions
        K = K_all[fid]
        R = R_all[fid] if len(R_all) > 1 else R_all[0]
        t = t_all[fid] if len(t_all) > 1 else t_all[0]
        k = k_all[fid] if k_all is not None else None

        gt_positions = []
        gt_bboxes = []
        for pid in range(n_persons):
            if np.isnan(gt_transl[pid, fid, 0]):
                continue
            gt_pos = gt_transl[pid, fid, :2]  # (x, y) in world coords
            gt_bbox = smpl_transl_to_bbox_approx(gt_transl[pid, fid], K, R, t, k)
            gt_positions.append(gt_pos)
            gt_bboxes.append(gt_bbox)

        if not gt_positions:
            per_frame.append({"frame_id": fid, "mean_error": None, "n_matched": 0})
            continue

        gt_positions = np.array(gt_positions)  # (G, 2)
        gt_bboxes = np.array(gt_bboxes)

        # Match predictions to GT using bbox IoU
        iou_matrix = np.zeros((len(visio_bboxes), len(gt_bboxes)))
        for i, pb in enumerate(visio_bboxes):
            for j, gb in enumerate(gt_bboxes):
                iou_matrix[i, j] = compute_iou(pb, gb)

        row_ind, col_ind = linear_sum_assignment(-iou_matrix)

        frame_errors = []
        for r, c in zip(row_ind, col_ind):
            if iou_matrix[r, c] < 0.2:
                continue
            error = np.linalg.norm(visio_positions[r] - gt_positions[c])
            frame_errors.append(error)
            all_errors.append(error)

        mean_err = float(np.mean(frame_errors)) if frame_errors else None
        per_frame.append({
            "frame_id": fid,
            "mean_error": mean_err,
            "n_matched": len(frame_errors),
        })

    return {
        "mean_error_m": float(np.mean(all_errors)) if all_errors else None,
        "median_error_m": float(np.median(all_errors)) if all_errors else None,
        "std_error_m": float(np.std(all_errors)) if all_errors else None,
        "p90_error_m": float(np.percentile(all_errors, 90)) if all_errors else None,
        "n_matched": len(all_errors),
        "per_frame": per_frame,
    }


# ─────────────────────────────────────────────────────────────────────────────
# EVALUATION: 2D POSE (KEYPOINT) ACCURACY
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_2d_pose(
    visio_frames: dict,
    gt_transl: np.ndarray,
    gt_body_pose: np.ndarray,
    gt_global_orient: np.ndarray,
    cameras: dict,
) -> dict:
    """Evaluate 2D pose estimation quality.

    Since we don't have direct 2D GT keypoints for train split (only SMPL params),
    we compare VISIO COCO keypoints against GT-derived approximate positions:
    - Match VISIO detections to GT persons via bbox IoU
    - For matched pairs, compare the foot/ankle keypoints (most reliable from SMPL)

    For a more complete evaluation, use val split with skel_2d GT.

    Returns:
        Dict with per-joint pixel errors and PCK at various thresholds.
    """
    n_persons, n_frames, _ = gt_transl.shape
    K_all = cameras["K"]
    R_all = cameras["R"]
    t_all = cameras["t"]
    k_all = cameras.get("k")

    # We'll compute a simple metric: how close are the ankle keypoints
    # (COCO indices 15, 16) to the GT projected foot position
    ankle_errors = []
    n_keypoints_compared = 0

    for fid in range(n_frames):
        if fid not in visio_frames:
            continue

        K = K_all[fid]
        R = R_all[fid] if len(R_all) > 1 else R_all[0]
        t = t_all[fid] if len(t_all) > 1 else t_all[0]
        k = k_all[fid] if k_all is not None else None

        visio_dets = visio_frames[fid]

        # Build GT foot projections
        gt_foot_px = []
        gt_bboxes = []
        for pid in range(n_persons):
            if np.isnan(gt_transl[pid, fid, 0]):
                continue
            foot_3d = gt_transl[pid, fid].copy()
            foot_3d[2] = 0.0  # Ground plane
            px = project_3d_to_2d(foot_3d.reshape(1, 3), K, R, t, k)
            gt_foot_px.append(px[0])
            gt_bboxes.append(smpl_transl_to_bbox_approx(gt_transl[pid, fid], K, R, t, k))

        if not gt_foot_px:
            continue

        gt_foot_px = np.array(gt_foot_px)
        gt_bboxes = np.array(gt_bboxes)

        # Match via bbox IoU
        visio_bboxes = np.array([d["bbox"] for d in visio_dets])
        if len(visio_bboxes) == 0:
            continue

        iou_matrix = np.zeros((len(visio_bboxes), len(gt_bboxes)))
        for i, pb in enumerate(visio_bboxes):
            for j, gb in enumerate(gt_bboxes):
                iou_matrix[i, j] = compute_iou(pb, gb)

        row_ind, col_ind = linear_sum_assignment(-iou_matrix)

        for r, c in zip(row_ind, col_ind):
            if iou_matrix[r, c] < 0.2:
                continue

            det = visio_dets[r]
            if det["keypoints"] is None:
                continue

            kps = det["keypoints"]  # (17, 3) with [x, y, conf] for COCO

            # Compare ankle keypoints (COCO 15=left_ankle, 16=right_ankle)
            # with GT foot projection
            for ankle_idx in [15, 16]:
                if kps[ankle_idx, 2] > 0.3:  # Confidence threshold
                    pred_px = kps[ankle_idx, :2]
                    gt_px = gt_foot_px[c]
                    error = np.linalg.norm(pred_px - gt_px)
                    ankle_errors.append(error)
                    n_keypoints_compared += 1

    # Compute PCK at various thresholds
    ankle_errors_arr = np.array(ankle_errors) if ankle_errors else np.array([])
    pck_thresholds = [5, 10, 20, 50]
    pck = {}
    for thresh in pck_thresholds:
        if len(ankle_errors_arr) > 0:
            pck[f"pck@{thresh}px"] = float(np.mean(ankle_errors_arr < thresh))
        else:
            pck[f"pck@{thresh}px"] = None

    return {
        "ankle_mean_error_px": float(np.mean(ankle_errors_arr)) if len(ankle_errors_arr) > 0 else None,
        "ankle_median_error_px": float(np.median(ankle_errors_arr)) if len(ankle_errors_arr) > 0 else None,
        "n_keypoints_compared": n_keypoints_compared,
        **pck,
        "note": "Train split only allows ankle-to-foot comparison (no full 2D GT). Use val split for full keypoint evaluation.",
    }


# ─────────────────────────────────────────────────────────────────────────────
# VISUALIZATION
# ─────────────────────────────────────────────────────────────────────────────

def draw_pitch(ax: plt.Axes, alpha: float = 0.3) -> None:
    """Draw a soccer pitch on matplotlib axes."""
    # Pitch outline
    pitch_length, pitch_width = 105.0, 68.0
    ax.plot(
        [-pitch_length / 2, pitch_length / 2, pitch_length / 2, -pitch_length / 2, -pitch_length / 2],
        [-pitch_width / 2, -pitch_width / 2, pitch_width / 2, pitch_width / 2, -pitch_width / 2],
        "k-", linewidth=1, alpha=alpha,
    )
    # Center line
    ax.plot([0, 0], [-pitch_width / 2, pitch_width / 2], "k-", linewidth=0.5, alpha=alpha)
    # Center circle
    circle = plt.Circle((0, 0), 9.15, fill=False, color="k", linewidth=0.5, alpha=alpha)
    ax.add_patch(circle)
    ax.set_xlim(-60, 60)
    ax.set_ylim(-40, 40)
    ax.set_aspect("equal")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")


def visualize_pitch_positions(
    visio_frames: dict,
    gt_transl: np.ndarray,
    frame_ids: list[int],
    output_path: Path,
) -> None:
    """Plot VISIO vs GT positions on pitch for selected frames."""
    n_cols = min(3, len(frame_ids))
    n_rows = (len(frame_ids) + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6 * n_cols, 5 * n_rows))
    if not isinstance(axes, np.ndarray):
        axes = np.array([axes])
    axes = axes.flatten()

    n_persons = gt_transl.shape[0]

    for idx, fid in enumerate(frame_ids):
        ax = axes[idx]
        draw_pitch(ax)
        ax.set_title(f"Frame {fid}")

        # GT positions
        for pid in range(n_persons):
            if not np.isnan(gt_transl[pid, fid, 0]):
                ax.plot(gt_transl[pid, fid, 0], gt_transl[pid, fid, 1], "go", markersize=6, alpha=0.7)

        # VISIO positions
        if fid in visio_frames:
            for det in visio_frames[fid]:
                bp = det["bbox_pitch"]
                if bp is not None:
                    if isinstance(bp, dict):
                        px, py = bp["x_bottom_middle"], -bp["y_bottom_middle"]
                    else:
                        px, py = bp[0], -bp[1]
                    ax.plot(px, py, "rx", markersize=6, alpha=0.7)

        gt_patch = mpatches.Patch(color="green", label="GT")
        pred_patch = mpatches.Patch(color="red", label="VISIO")
        ax.legend(handles=[gt_patch, pred_patch], fontsize=8, loc="upper right")

    # Hide unused axes
    for idx in range(len(frame_ids), len(axes)):
        axes[idx].set_visible(False)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved pitch position plot: {output_path}")


def visualize_error_over_time(
    pitch_results: dict,
    detection_results: dict,
    output_path: Path,
) -> None:
    """Plot position error and detection IoU over time."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

    # Pitch position error
    frames_with_error = [(f["frame_id"], f["mean_error"])
                         for f in pitch_results["per_frame"]
                         if f["mean_error"] is not None]
    if frames_with_error:
        fids, errors = zip(*frames_with_error)
        ax1.plot(fids, errors, "b-", alpha=0.5, linewidth=0.5)
        # Rolling average
        window = 25
        if len(errors) > window:
            rolling = np.convolve(errors, np.ones(window) / window, mode="valid")
            ax1.plot(list(fids)[window - 1:], rolling, "r-", linewidth=1.5, label=f"Rolling avg ({window})")
        ax1.set_ylabel("Position Error (m)")
        ax1.set_title("Pitch Position Error Over Time")
        ax1.axhline(y=pitch_results["mean_error_m"], color="gray", linestyle="--", alpha=0.5,
                     label=f"Mean: {pitch_results['mean_error_m']:.2f}m")
        ax1.legend()
        ax1.grid(True, alpha=0.3)

    # Detection IoU
    frames_with_iou = [(f["frame_id"], f["iou"])
                       for f in detection_results["per_frame"]
                       if f["iou"] > 0]
    if frames_with_iou:
        fids, ious = zip(*frames_with_iou)
        ax2.plot(fids, ious, "g-", alpha=0.5, linewidth=0.5)
        window = 25
        if len(ious) > window:
            rolling = np.convolve(ious, np.ones(window) / window, mode="valid")
            ax2.plot(list(fids)[window - 1:], rolling, "r-", linewidth=1.5, label=f"Rolling avg ({window})")
        ax2.set_ylabel("Mean IoU")
        ax2.set_xlabel("Frame")
        ax2.set_title("Detection IoU Over Time")
        ax2.axhline(y=detection_results["mean_iou"], color="gray", linestyle="--", alpha=0.5,
                     label=f"Mean: {detection_results['mean_iou']:.3f}")
        ax2.legend()
        ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved error-over-time plot: {output_path}")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def find_visio_json(seq_name: str, split: str) -> Optional[Path]:
    """Find the VISIO pipeline JSON output for a sequence.

    Searches outputs/visio_results/{split}/**/detections/{seq_name}.json
    """
    search_dir = PROJECT_ROOT / "outputs" / "visio_results" / split
    if not search_dir.exists():
        return None

    # Search in experiment run directories
    candidates = list(search_dir.rglob(f"detections/{seq_name}.json"))
    if candidates:
        # Return most recent (last by sort)
        return sorted(candidates)[-1]
    return None


def evaluate_sequence(seq_name: str, split: str, visualize: bool = False) -> dict:
    """Run full evaluation for a single sequence.

    Args:
        seq_name: Sequence name.
        split: Data split.
        visualize: Generate visualization plots.

    Returns:
        Dict with all evaluation metrics.
    """
    print(f"\n{'=' * 80}")
    print(f"Evaluating: {seq_name} ({split})")
    print(f"{'=' * 80}")

    # Find VISIO output
    json_path = find_visio_json(seq_name, split)
    if json_path is None:
        print(f"[ERROR] No VISIO output found for {seq_name}")
        print(f"  Run: python scripts/run_visio_on_fifa.py --sequence {seq_name} --split {split}")
        return {}

    print(f"  VISIO JSON: {json_path}")

    # Load data
    print("  Loading VISIO output...")
    visio_data = load_visio_json(json_path)
    visio_frames = parse_visio_frames(visio_data)
    print(f"    Frames: {len(visio_frames)}, Total detections: {sum(len(d) for d in visio_frames.values())}")

    print("  Loading GT data...")
    gt_poses = load_gt_poses(seq_name, split)
    gt_transl = gt_poses["transl"]  # (N_persons, N_frames, 3)
    gt_tracking_df = load_gt_tracking(seq_name, split)
    gt_tracking = parse_gt_tracking_per_frame(gt_tracking_df)
    cameras = load_gt_cameras(seq_name, split)
    print(f"    GT: {gt_transl.shape[0]} persons, {gt_transl.shape[1]} frames")
    print(f"    Camera: R shape={cameras['R'].shape}, K shape={cameras['K'].shape}")

    results = {"sequence": seq_name, "split": split}

    # 1. Detection IoU
    print("\n  [1/3] Detection IoU...")
    det_results = evaluate_detection_iou(visio_frames, gt_transl, cameras)
    results["detection"] = {
        "mean_iou": det_results["mean_iou"],
        "precision": det_results["precision"],
        "recall": det_results["recall"],
        "f1": det_results["f1"],
    }
    print(f"    Mean IoU: {det_results['mean_iou']:.3f}")
    print(f"    Precision: {det_results['precision']:.3f}")
    print(f"    Recall: {det_results['recall']:.3f}")
    print(f"    F1: {det_results['f1']:.3f}")

    # 2. Pitch Position
    print("\n  [2/3] Pitch Position Accuracy...")
    pitch_results = evaluate_pitch_position(visio_frames, gt_tracking, gt_transl, cameras)
    results["pitch_position"] = {
        "mean_error_m": pitch_results["mean_error_m"],
        "median_error_m": pitch_results["median_error_m"],
        "std_error_m": pitch_results["std_error_m"],
        "p90_error_m": pitch_results["p90_error_m"],
        "n_matched": pitch_results["n_matched"],
    }
    if pitch_results["mean_error_m"] is not None:
        print(f"    Mean error: {pitch_results['mean_error_m']:.2f} m")
        print(f"    Median error: {pitch_results['median_error_m']:.2f} m")
        print(f"    P90 error: {pitch_results['p90_error_m']:.2f} m")
        print(f"    Matched: {pitch_results['n_matched']} person-frames")
    else:
        print(f"    No pitch positions available (calibration may not have run)")

    # 3. 2D Pose (limited for train split)
    print("\n  [3/3] 2D Pose Accuracy (ankle-to-foot)...")
    pose_results = evaluate_2d_pose(
        visio_frames, gt_transl,
        gt_poses["body_pose"], gt_poses["global_orient"],
        cameras,
    )
    results["pose_2d"] = pose_results
    if pose_results["ankle_mean_error_px"] is not None:
        print(f"    Ankle mean error: {pose_results['ankle_mean_error_px']:.1f} px")
        print(f"    Ankle median error: {pose_results['ankle_median_error_px']:.1f} px")
        for k, v in pose_results.items():
            if k.startswith("pck@") and v is not None:
                print(f"    {k}: {v:.3f}")
        print(f"    Keypoints compared: {pose_results['n_keypoints_compared']}")
    else:
        print(f"    No keypoints available (pose stage may not have run)")

    # Visualize
    if visualize:
        out_dir = PROJECT_ROOT / "outputs" / "evaluation" / seq_name
        out_dir.mkdir(parents=True, exist_ok=True)

        print("\n  Generating visualizations...")

        # Pitch positions at sampled frames
        n_frames = gt_transl.shape[1]
        sample_frames = list(range(0, n_frames, max(1, n_frames // 6)))[:6]
        visualize_pitch_positions(visio_frames, gt_transl, sample_frames, out_dir / "pitch_positions.png")

        # Error over time
        visualize_error_over_time(pitch_results, det_results, out_dir / "error_over_time.png")

        # Save metrics JSON
        metrics_path = out_dir / "metrics.json"
        with open(metrics_path, "w") as f:
            json.dump(results, f, indent=2, default=str)
        print(f"  Saved metrics: {metrics_path}")

    return results


def main():
    parser = argparse.ArgumentParser(description="Evaluate VISIO pipeline vs FIFA GT")
    parser.add_argument("--sequence", nargs="+", required=True, help="Sequence name(s)")
    parser.add_argument("--split", default="train", choices=["train", "val", "test"])
    parser.add_argument("--visualize", action="store_true", help="Generate visualization plots")
    args = parser.parse_args()

    all_results = {}
    for seq_name in args.sequence:
        try:
            results = evaluate_sequence(seq_name, args.split, args.visualize)
            if results:
                all_results[seq_name] = results
        except Exception as e:
            print(f"\n[ERROR] {seq_name}: {e}")
            import traceback
            traceback.print_exc()

    # Summary across sequences
    if len(all_results) > 1:
        print(f"\n{'=' * 80}")
        print("AGGREGATE SUMMARY")
        print(f"{'=' * 80}")
        for seq, res in all_results.items():
            det = res.get("detection", {})
            pitch = res.get("pitch_position", {})
            print(f"  {seq}:")
            print(f"    Det F1={det.get('f1', 'N/A'):.3f}, "
                  f"IoU={det.get('mean_iou', 'N/A'):.3f}, "
                  f"Pitch={pitch.get('mean_error_m', 'N/A')}m")


if __name__ == "__main__":
    main()
