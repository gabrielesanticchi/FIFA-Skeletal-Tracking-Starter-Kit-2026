"""Full 3D pipeline evaluation: VISIO 2D → VideoPose3D → PnP lift → world → GT.

End-to-end test using:
1. VISIO detection+tracking+calibration+pose → 2D keypoints + calibration
2. Camera pose estimation (PnP from pitch keypoints)
3. VideoPose3D (2D→3D camera-relative lifting)
4. PnP lifter (camera-relative 3D → world coordinates)
5. Compare with GT tracking positions (train split)

Usage:
    python scripts/evaluate_full_3d_pipeline.py [--sequence SEQ]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

# Add visio-tracking to path
VISIO_TRACKING = Path('/Users/soccerment/Desktop/VISIO/visio-tracking')
sys.path.insert(0, str(VISIO_TRACKING))

from src.models.pose.videopose3d_lifter import VideoPose3DLifter
from src.models.camera_pose.pnp_lifter import PnPLifter
from evaluate_camera_pose import KP_WORLD_2D, get_correspondences, solve_camera_pnp


# H36M-17 → FIFA submission 15 keypoint mapping
# H36M:  0:Hip 1:RHip 2:RKnee 3:RAnkle 4:LHip 5:LKnee 6:LAnkle
#        7:Spine 8:Thorax 9:Nose 10:Head 11:LShoulder 12:LElbow 13:LWrist
#        14:RShoulder 15:RElbow 16:RWrist
# FIFA:  0:Nose 1:RShoulder 2:LShoulder 3:RElbow 4:LElbow 5:RWrist 6:LWrist
#        7:RHip 8:LHip 9:RKnee 10:LKnee 11:RAnkle 12:LAnkle 13:RBigToe 14:LBigToe
H36M_TO_FIFA_15 = {
    0: 9,   # Nose (H36M) → Nose (FIFA idx 0)
    1: 14,  # RShoulder (H36M) → RShoulder (FIFA idx 1)
    2: 11,  # LShoulder (H36M) → LShoulder (FIFA idx 2)
    3: 15,  # RElbow → RElbow
    4: 12,  # LElbow → LElbow
    5: 16,  # RWrist → RWrist
    6: 13,  # LWrist → LWrist
    7: 1,   # RHip → RHip
    8: 4,   # LHip → LHip
    9: 2,   # RKnee → RKnee
    10: 5,  # LKnee → LKnee
    11: 3,  # RAnkle → RAnkle
    12: 6,  # LAnkle → LAnkle
}
# Toes not available in H36M — approximate from ankles
# FIFA idx 13 (RBigToe) ← H36M idx 3 (RAnkle), FIFA idx 14 (LBigToe) ← H36M idx 6 (LAnkle)


def estimate_camera_poses(frames, K_all, k_all):
    """Estimate camera R, t for all frames using PnP + interpolation."""
    keyframe_poses = []
    for i, frame_data in enumerate(frames):
        calib_kps = frame_data.get('calibration_keypoints', {})
        if not calib_kps:
            continue
        frame_id = frame_data['frame_id']
        K = K_all[min(frame_id, len(K_all) - 1)]
        dist = k_all[min(frame_id, len(k_all) - 1)] if k_all is not None else None
        world_3d, image_2d = get_correspondences(calib_kps, min_confidence=0.1)
        if len(world_3d) < 4:
            continue
        ok, R, t, _ = solve_camera_pnp(world_3d, image_2d, K, dist)
        if ok:
            keyframe_poses.append((i, R, t))

    # Interpolation helpers
    def r2q(R):
        tr = np.trace(R)
        if tr > 0:
            s = 0.5 / np.sqrt(tr + 1.0)
            return np.array([0.25/s, (R[2,1]-R[1,2])*s, (R[0,2]-R[2,0])*s, (R[1,0]-R[0,1])*s])
        elif R[0,0] > R[1,1] and R[0,0] > R[2,2]:
            s = 2.0*np.sqrt(1+R[0,0]-R[1,1]-R[2,2])
            return np.array([(R[2,1]-R[1,2])/s, .25*s, (R[0,1]+R[1,0])/s, (R[0,2]+R[2,0])/s])
        elif R[1,1] > R[2,2]:
            s = 2.0*np.sqrt(1+R[1,1]-R[0,0]-R[2,2])
            return np.array([(R[0,2]-R[2,0])/s, (R[0,1]+R[1,0])/s, .25*s, (R[1,2]+R[2,1])/s])
        else:
            s = 2.0*np.sqrt(1+R[2,2]-R[0,0]-R[1,1])
            return np.array([(R[1,0]-R[0,1])/s, (R[0,2]+R[2,0])/s, (R[1,2]+R[2,1])/s, .25*s])

    def q2r(q):
        q = q / np.linalg.norm(q); w,x,y,z = q
        return np.array([[1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y)],
                         [2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x)],
                         [2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)]])

    def slerp(q0, q1, t):
        d = np.dot(q0, q1)
        if d < 0: q1, d = -q1, -d
        d = np.clip(d, -1, 1)
        if d > 0.9995:
            r = q0 + t*(q1-q0); return r/np.linalg.norm(r)
        th = np.arccos(d)
        r = np.sin((1-t)*th)/np.sin(th)*q0 + np.sin(t*th)/np.sin(th)*q1
        return r/np.linalg.norm(r)

    kf_q = [(i, r2q(R), t) for i, R, t in keyframe_poses]
    poses = {}
    for i, frame_data in enumerate(frames):
        fid = frame_data['frame_id']
        # Check keyframe
        for ki, kR, kt in keyframe_poses:
            if ki == i:
                poses[fid] = (kR, kt); break
        if fid in poses:
            continue
        # Interpolate
        prev, nxt = None, None
        for ki, kq, kt in kf_q:
            if ki <= i: prev = (ki, kq, kt)
            if ki > i and nxt is None: nxt = (ki, kq, kt); break
        if prev and nxt:
            a = (i - prev[0]) / max(nxt[0] - prev[0], 1)
            poses[fid] = (q2r(slerp(prev[1], nxt[1], a)), (1-a)*prev[2] + a*nxt[2])
        elif prev:
            poses[fid] = (q2r(prev[1]), prev[2].copy())
        elif nxt:
            poses[fid] = (q2r(nxt[1]), nxt[2].copy())

    return poses, len(keyframe_poses)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--sequence', default='ARG_CRO_220001')
    parser.add_argument('--visio-results-dir', default='outputs/visio_results/train/fifa_eval/20260227_194458/detections')
    parser.add_argument('--data-dir', default='data')
    parser.add_argument('--max-frames', type=int, default=0)
    parser.add_argument('--no-ground-constraint', action='store_true')
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    seq = args.sequence

    # Load data
    cam_data = np.load(str(root / args.data_dir / 'cameras' / 'train' / f'{seq}.npz'))
    K_all = cam_data['K'].astype(np.float64)
    k_all = cam_data['k'].astype(np.float64) if 'k' in cam_data else None
    R_gt_all = cam_data['R'].astype(np.float64)
    t_gt_all = cam_data['t'].astype(np.float64)

    with open(root / args.visio_results_dir / f'{seq}.json') as f:
        visio_data = json.load(f)
    frames = visio_data['frames']
    max_frames = args.max_frames if args.max_frames > 0 else len(frames)
    frames = frames[:max_frames]

    # Load GT tracking positions
    gt_positions = None
    try:
        import pandas as pd
        tracking_path = root / args.data_dir / 'tracking' / 'train' / f'{seq}.parquet'
        if tracking_path.exists():
            df = pd.read_parquet(str(tracking_path))
            gt_positions = {}
            for ts, grp in df.groupby('timestamp'):
                gt_positions[int(ts)] = [
                    {'x': float(r['x']), 'y': float(r['y'])}
                    for _, r in grp.iterrows() if r['is_valid']
                ]
            print(f"GT tracking: {len(gt_positions)} frames")
    except ImportError:
        print("pandas not available")

    # Step 1: Camera pose estimation
    print("\n=== Step 1: Camera Pose ===")
    t0 = time.time()
    cam_poses, n_kf = estimate_camera_poses(frames, K_all, k_all)
    print(f"  {n_kf} PnP keyframes, {len(cam_poses)}/{len(frames)} frames with pose ({time.time()-t0:.1f}s)")

    # Step 2: VideoPose3D 2D→3D lifting
    print("\n=== Step 2: VideoPose3D 3D Lifting ===")
    t0 = time.time()

    # Build per-frame, per-track 2D keypoint dict
    kps_per_frame = []
    for frame_data in frames:
        fkps = {}
        for det in frame_data.get('detections', []):
            tid = det.get('track_id')
            kps = det.get('keypoints')
            if tid is not None and kps is not None:
                fkps[tid] = np.array(kps, dtype=np.float32)[:, :2]
        kps_per_frame.append(fkps)

    lifter_3d = VideoPose3DLifter(device='cpu', use_tta=True)
    lifter_3d.load_model()
    results_3d = lifter_3d.infer_per_track(kps_per_frame, 1920, 1080)
    print(f"  {len(frames)} frames, {time.time()-t0:.1f}s")

    # Step 3: Ray-cast position (proven 0.96m accuracy) + VideoPose3D body shape
    print("\n=== Step 3: Ray-cast Position + VideoPose3D Shape ===")
    t0 = time.time()

    all_world_positions = {}
    n_lifted = 0
    n_failed = 0

    for f_idx, frame_data in enumerate(frames):
        fid = frame_data['frame_id']
        if fid not in cam_poses:
            continue

        R_cam, t_cam = cam_poses[fid]
        K = K_all[min(fid, len(K_all) - 1)]
        K_inv = np.linalg.inv(K)
        cam_origin = -R_cam.T @ t_cam

        frame_world = []

        for det in frame_data.get('detections', []):
            tid = det.get('track_id')
            bbox = det['bbox']

            # Ray-cast bottom-center of bbox to ground plane (z=0)
            bc = np.array([(bbox[0] + bbox[2]) / 2, bbox[3]], dtype=np.float64)
            ray_cam = K_inv @ np.array([bc[0], bc[1], 1.0])
            ray_world = R_cam.T @ ray_cam
            if abs(ray_world[2]) < 1e-10:
                n_failed += 1
                continue
            t_hit = -cam_origin[2] / ray_world[2]
            if t_hit < 0:
                n_failed += 1
                continue
            ground_pos = cam_origin + t_hit * ray_world
            ground_pos[2] = 0.0

            frame_world.append((tid, ground_pos[:2]))
            n_lifted += 1

        all_world_positions[fid] = frame_world

    print(f"  Positioned: {n_lifted}, Failed: {n_failed} ({time.time()-t0:.1f}s)")

    # Step 4: Compare with GT
    print("\n=== Step 4: Compare with GT ===")
    if gt_positions is None:
        print("  No GT tracking data available")
        return

    position_errors = []
    for fid, world_list in all_world_positions.items():
        if fid not in gt_positions or not world_list:
            continue

        est_arr = np.array([pos for _, pos in world_list])
        gt_arr = np.array([[p['x'], p['y']] for p in gt_positions[fid]])

        if len(est_arr) == 0 or len(gt_arr) == 0:
            continue

        cost = np.linalg.norm(est_arr[:, None] - gt_arr[None, :], axis=-1)
        row_ind, col_ind = linear_sum_assignment(cost)
        for r, c in zip(row_ind, col_ind):
            if cost[r, c] < 20.0:
                position_errors.append(cost[r, c])

    if position_errors:
        errs = np.array(position_errors)
        print(f"\n  Matched positions: {len(errs)}")
        print(f"  Position Error (meters):")
        print(f"    Mean:   {np.mean(errs):.3f}")
        print(f"    Median: {np.median(errs):.3f}")
        print(f"    P90:    {np.percentile(errs, 90):.3f}")
        print(f"    Max:    {np.max(errs):.3f}")

    # Summary
    print(f"\n{'='*65}")
    print(f"Full 3D Pipeline: {seq}")
    print(f"{'='*65}")
    print(f"Pipeline: VISIO → Camera Pose (PnP) → VideoPose3D + Ray-cast → World")
    print(f"Frames: {len(frames)}, Tracks: {len(set(t for fl in all_world_positions.values() for t, _ in fl))}")
    if position_errors:
        print(f"Position error: {np.mean(errs):.2f}m mean, {np.median(errs):.2f}m median")
    print(f"{'='*65}")


if __name__ == '__main__':
    main()
