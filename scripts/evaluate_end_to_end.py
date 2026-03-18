"""End-to-end evaluation: VISIO pipeline → camera pose → 3D lifting → compare with GT.

Uses VISIO detection JSON (with 2D keypoints from ViTPose + calibration keypoints)
and the new camera pose stage (PnP from correspondences) to produce 3D world
positions, then compares with GT from SMPL FK on train data.

Since SAM-3D-body camera-relative 3D is not available for train, this uses
ray-casting (ground-plane intersection) for position estimation.

Usage:
    python scripts/evaluate_end_to_end.py [--sequence SEQ]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

# Add visio-tracking to path
VISIO_TRACKING_ROOT = Path('/Users/soccerment/Desktop/VISIO/visio-tracking')
sys.path.insert(0, str(VISIO_TRACKING_ROOT))

from evaluate_camera_pose import (
    KP_WORLD_2D,
    get_correspondences,
    solve_camera_pnp,
)
from src.models.camera_pose.pnp_lifter import PnPLifter


def load_gt_3d_from_smpl(
    tracking_path: Path, poses_path: Path, camera_path: Path
) -> dict:
    """Load GT 3D skeleton joints from SMPL FK (train split only).

    Returns dict: {frame_id: list of (player_id, world_joints_15x3)}
    """
    # This requires smplx which we may not have readily
    # For now, load the tracking data for positions and return None for joints
    # The actual SMPL FK is complex — defer to existing code in visualize_bbox_comparison.py
    return None


def raycast_feet_to_ground(
    pixel_2d: np.ndarray,
    K: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
) -> np.ndarray:
    """Back-project 2D pixel to 3D via ground-plane (z=0) intersection.

    Args:
        pixel_2d: (2,) or (N, 2) pixel coordinates.
        K: (3, 3) intrinsics.
        R: (3, 3) world-to-camera rotation.
        t: (3,) translation.

    Returns:
        (3,) or (N, 3) world coordinates on z=0.
    """
    single = pixel_2d.ndim == 1
    if single:
        pixel_2d = pixel_2d.reshape(1, 2)

    K_inv = np.linalg.inv(K.astype(np.float64))
    cam_origin = -R.T @ t

    results = np.full((len(pixel_2d), 3), np.nan, dtype=np.float64)
    for i, (u, v) in enumerate(pixel_2d):
        if np.isnan(u) or np.isnan(v):
            continue
        p_homo = np.array([u, v, 1.0], dtype=np.float64)
        ray_cam = K_inv @ p_homo
        ray_world = R.T @ ray_cam
        if abs(ray_world[2]) < 1e-10:
            continue
        t_hit = -cam_origin[2] / ray_world[2]
        if t_hit < 0:
            continue
        pt = cam_origin + t_hit * ray_world
        pt[2] = 0.0
        results[i] = pt

    return results[0] if single else results


def main():
    parser = argparse.ArgumentParser(description='End-to-end evaluation')
    parser.add_argument('--sequence', type=str, default='ARG_CRO_220001')
    parser.add_argument('--visio-results-dir', type=str,
                        default='outputs/visio_results/train/fifa_eval/20260227_194458/detections')
    parser.add_argument('--data-dir', type=str, default='data')
    parser.add_argument('--max-frames', type=int, default=0)
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    data_dir = project_root / args.data_dir
    visio_dir = project_root / args.visio_results_dir
    seq = args.sequence

    # Load camera GT
    camera_path = data_dir / 'cameras' / 'train' / f'{seq}.npz'
    cam_data = np.load(str(camera_path))
    K_all = cam_data['K'].astype(np.float64)
    k_all = cam_data['k'].astype(np.float64) if 'k' in cam_data else None
    R_gt_all = cam_data['R'].astype(np.float64)
    t_gt_all = cam_data['t'].astype(np.float64)

    # Load tracking GT (for ground-truth pitch positions)
    tracking_path = data_dir / 'tracking' / 'train' / f'{seq}.parquet'
    gt_positions = None
    if tracking_path.exists():
        try:
            import pandas as pd
            tracking_df = pd.read_parquet(str(tracking_path))
            # Group by timestamp (frame)
            gt_positions = {}
            for ts, group in tracking_df.groupby('timestamp'):
                frame_id = int(ts)
                positions = []
                for _, row in group.iterrows():
                    if row['is_valid']:
                        positions.append({
                            'player_id': int(row['player_id']),
                            'x': float(row['x']),
                            'y': float(row['y']),
                        })
                gt_positions[frame_id] = positions
            print(f"Loaded GT tracking: {len(gt_positions)} frames, "
                  f"{sum(len(v) for v in gt_positions.values())} total positions")
        except ImportError:
            print("pandas not available — skipping GT position comparison")

    # Load VISIO detection JSON
    visio_path = visio_dir / f'{seq}.json'
    with open(visio_path) as f:
        visio_data = json.load(f)
    frames = visio_data['frames']
    print(f"VISIO frames: {len(frames)}")

    # ==================
    # Step 1: Camera pose estimation (PnP from calibration keypoints + interpolation)
    # ==================
    print("\n--- Step 1: Camera Pose Estimation ---")

    # PnP on keyframes
    keyframe_poses = []  # (list_idx, R, t)
    for i, frame_data in enumerate(frames):
        calib_kps = frame_data.get('calibration_keypoints', {})
        if not calib_kps:
            continue
        frame_id = frame_data['frame_id']
        K = K_all[min(frame_id, len(K_all)-1)]
        dist = k_all[min(frame_id, len(k_all)-1)] if k_all is not None else None

        world_3d, image_2d = get_correspondences(calib_kps, min_confidence=0.1)
        if len(world_3d) < 4:
            continue

        ok, R_est, t_est, _ = solve_camera_pnp(world_3d, image_2d, K, dist)
        if ok:
            keyframe_poses.append((i, R_est, t_est))

    print(f"  PnP keyframes: {len(keyframe_poses)}/{len(frames)}")

    # Interpolate all frames (slerp + linear)
    def rot2quat(R):
        trace = np.trace(R)
        if trace > 0:
            s = 0.5 / np.sqrt(trace + 1.0)
            return np.array([0.25/s, (R[2,1]-R[1,2])*s, (R[0,2]-R[2,0])*s, (R[1,0]-R[0,1])*s])
        elif R[0,0] > R[1,1] and R[0,0] > R[2,2]:
            s = 2.0*np.sqrt(1.0+R[0,0]-R[1,1]-R[2,2])
            return np.array([(R[2,1]-R[1,2])/s, 0.25*s, (R[0,1]+R[1,0])/s, (R[0,2]+R[2,0])/s])
        elif R[1,1] > R[2,2]:
            s = 2.0*np.sqrt(1.0+R[1,1]-R[0,0]-R[2,2])
            return np.array([(R[0,2]-R[2,0])/s, (R[0,1]+R[1,0])/s, 0.25*s, (R[1,2]+R[2,1])/s])
        else:
            s = 2.0*np.sqrt(1.0+R[2,2]-R[0,0]-R[1,1])
            return np.array([(R[1,0]-R[0,1])/s, (R[0,2]+R[2,0])/s, (R[1,2]+R[2,1])/s, 0.25*s])

    def quat2rot(q):
        q = q / np.linalg.norm(q)
        w, x, y, z = q
        return np.array([
            [1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)],
            [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
            [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)],
        ])

    def slerp(q0, q1, t):
        dot = np.dot(q0, q1)
        if dot < 0: q1, dot = -q1, -dot
        dot = np.clip(dot, -1, 1)
        if dot > 0.9995:
            r = q0 + t * (q1 - q0)
            return r / np.linalg.norm(r)
        theta = np.arccos(dot)
        r = np.sin((1-t)*theta)/np.sin(theta) * q0 + np.sin(t*theta)/np.sin(theta) * q1
        return r / np.linalg.norm(r)

    kf_quats = [(idx, rot2quat(R), t) for idx, R, t in keyframe_poses]

    estimated_poses = {}  # frame_id -> (R, t)
    max_frames = args.max_frames if args.max_frames > 0 else len(frames)

    for i, frame_data in enumerate(frames[:max_frames]):
        frame_id = frame_data['frame_id']

        # Check if keyframe
        is_kf = False
        for kf_idx, kf_R, kf_t in keyframe_poses:
            if kf_idx == i:
                estimated_poses[frame_id] = (kf_R, kf_t)
                is_kf = True
                break

        if not is_kf:
            prev_kf, next_kf = None, None
            for kf_idx, kf_q, kf_t in kf_quats:
                if kf_idx <= i: prev_kf = (kf_idx, kf_q, kf_t)
                if kf_idx > i and next_kf is None:
                    next_kf = (kf_idx, kf_q, kf_t)
                    break

            if prev_kf and next_kf:
                alpha = (i - prev_kf[0]) / max(next_kf[0] - prev_kf[0], 1)
                q_i = slerp(prev_kf[1], next_kf[1], alpha)
                t_i = (1 - alpha) * prev_kf[2] + alpha * next_kf[2]
                estimated_poses[frame_id] = (quat2rot(q_i), t_i)
            elif prev_kf:
                estimated_poses[frame_id] = (quat2rot(prev_kf[1]), prev_kf[2].copy())
            elif next_kf:
                estimated_poses[frame_id] = (quat2rot(next_kf[1]), next_kf[2].copy())

    print(f"  Estimated poses: {len(estimated_poses)}/{max_frames} frames")

    # ==================
    # Step 2: 3D position estimation via ray-casting (bottom-center of bbox → ground)
    # ==================
    print("\n--- Step 2: 3D Position via Ray-casting ---")

    position_errors = []
    n_matched = 0
    n_frames_with_gt = 0

    for frame_data in frames[:max_frames]:
        frame_id = frame_data['frame_id']
        if frame_id not in estimated_poses:
            continue
        if gt_positions is None or frame_id not in gt_positions:
            continue

        n_frames_with_gt += 1
        R_est, t_est = estimated_poses[frame_id]
        K = K_all[min(frame_id, len(K_all)-1)]
        gt_pos = gt_positions[frame_id]

        # Get VISIO detections for this frame
        detections = frame_data.get('detections', [])
        if not detections:
            continue

        # Project bottom-center of each VISIO bbox to ground
        est_positions = []
        for det in detections:
            bbox = det['bbox']
            # Bottom center of bbox
            bc_x = (bbox[0] + bbox[2]) / 2
            bc_y = bbox[3]  # bottom
            world_pt = raycast_feet_to_ground(
                np.array([bc_x, bc_y]), K, R_est, t_est
            )
            if not np.isnan(world_pt[0]):
                est_positions.append(world_pt[:2])  # XY only

        if not est_positions or not gt_pos:
            continue

        est_arr = np.array(est_positions)
        gt_arr = np.array([[p['x'], p['y']] for p in gt_pos])

        # Hungarian matching (greedy nearest-neighbor for simplicity)
        from scipy.optimize import linear_sum_assignment
        cost = np.linalg.norm(est_arr[:, None] - gt_arr[None, :], axis=-1)
        row_ind, col_ind = linear_sum_assignment(cost)

        for r, c in zip(row_ind, col_ind):
            err = cost[r, c]
            if err < 20.0:  # ignore clearly wrong matches
                position_errors.append(err)
                n_matched += 1

    if position_errors:
        pos_errors = np.array(position_errors)
        print(f"\n  Frames with GT: {n_frames_with_gt}")
        print(f"  Matched detections: {n_matched}")
        print(f"\n  Pitch Position Error (meters, ray-cast bottom-center → ground):")
        print(f"    Mean:   {np.mean(pos_errors):6.2f}")
        print(f"    Median: {np.median(pos_errors):6.2f}")
        print(f"    P90:    {np.percentile(pos_errors, 90):6.2f}")
        print(f"    Max:    {np.max(pos_errors):6.2f}")

    # ==================
    # Step 3: Camera pose accuracy (compare with GT R, t)
    # ==================
    print("\n--- Step 3: Camera Pose vs GT ---")
    rot_errors = []
    cam_errors = []

    for frame_id, (R_est, t_est) in estimated_poses.items():
        if frame_id >= len(R_gt_all):
            continue
        R_gt = R_gt_all[frame_id]
        t_gt = t_gt_all[frame_id]

        R_diff = R_est @ R_gt.T
        trace = np.clip(np.trace(R_diff), -1, 3)
        rot_err = np.degrees(np.arccos(np.clip((trace - 1) / 2, -1, 1)))
        rot_errors.append(rot_err)

        c_est = -R_est.T @ t_est
        c_gt = -R_gt.T @ t_gt
        cam_errors.append(np.linalg.norm(c_est - c_gt))

    if rot_errors:
        print(f"  Rotation error:  mean={np.mean(rot_errors):.3f}deg, "
              f"median={np.median(rot_errors):.3f}deg")
        print(f"  Camera position: mean={np.mean(cam_errors):.3f}m, "
              f"median={np.median(cam_errors):.3f}m")

    # ==================
    # Summary
    # ==================
    print(f"\n{'='*65}")
    print(f"End-to-End Pipeline Evaluation: {seq}")
    print(f"{'='*65}")
    print(f"Pipeline: VISIO Detection+Tracking+Calibration+Pose → Camera Pose (PnP) → Ray-cast")
    print(f"Frames evaluated: {max_frames}")
    if position_errors:
        print(f"Pitch position error (ray-cast): {np.mean(pos_errors):.2f}m mean, "
              f"{np.median(pos_errors):.2f}m median")
    if rot_errors:
        print(f"Camera pose error: {np.mean(rot_errors):.3f}° rotation, "
              f"{np.mean(cam_errors):.3f}m position")
    print(f"{'='*65}")


if __name__ == '__main__':
    main()
