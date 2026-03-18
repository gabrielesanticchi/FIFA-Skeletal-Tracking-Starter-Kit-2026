"""Evaluate camera pose estimation from VISIO calibration keypoints vs FIFA GT.

Two methods compared:
1. Direct PnP: Use detected pitch keypoints + known world 3D coords + K → R, t
2. Homography decomposition: Decompose image→world homography using K → R, t

Usage:
    python scripts/evaluate_camera_pose.py [--sequence SEQ] [--visio-results-dir DIR]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np


# SoccerNet keypoint index → world 2D coordinate mapping (NBJW convention)
# Coordinates in OPTA format [0, 105] × [0, 68], then centered to [-52.5, 52.5] × [-34, 34]
_KP_WORLD_RAW = [
    [0., 0.], [52.5, 0.], [105., 0.], [0., 13.84], [16.5, 13.84],
    [88.5, 13.84], [105., 13.84], [0., 24.84], [5.5, 24.84], [99.5, 24.84],
    [105., 24.84], [0., 30.34], [0., 30.34], [105., 30.34], [105., 30.34],
    [0., 37.66], [0., 37.66], [105., 37.66], [105., 37.66], [0., 43.16],
    [5.5, 43.16], [99.5, 43.16], [105., 43.16], [0., 54.16], [16.5, 54.16],
    [88.5, 54.16], [105., 54.16], [0., 68.], [52.5, 68.], [105., 68.],
    [16.5, 26.68], [52.5, 24.85], [88.5, 26.68], [16.5, 41.31],
    [52.5, 43.15], [88.5, 41.31], [19.99, 32.29], [43.68, 31.53],
    [61.31, 31.53], [85., 32.29], [19.99, 35.7], [43.68, 36.46],
    [61.31, 36.46], [85., 35.7], [11., 34.], [16.5, 34.], [20.15, 34.],
    [46.03, 27.53], [58.97, 27.53], [43.35, 34.], [52.5, 34.], [61.5, 34.],
    [46.03, 40.47], [58.97, 40.47], [84.85, 34.], [88.5, 34.], [94., 34.],
]
# Auxiliary keypoints (indices 58+)
_KP_AUX_RAW = [
    [5.5, 0], [16.5, 0], [88.5, 0], [99.5, 0], [5.5, 13.84], [99.5, 13.84],
    [16.5, 24.84], [88.5, 24.84], [16.5, 43.16], [88.5, 43.16],
    [5.5, 54.16], [99.5, 54.16], [5.5, 68], [16.5, 68], [88.5, 68], [99.5, 68],
]

# Center coordinates: FIFA world origin is at pitch center
KP_WORLD_2D = {
    i + 1: (x - 52.5, y - 34.0) for i, (x, y) in enumerate(_KP_WORLD_RAW)
}
for i, (x, y) in enumerate(_KP_AUX_RAW):
    KP_WORLD_2D[58 + i] = (x - 52.5, y - 34.0)


def get_correspondences(
    calibration_keypoints: dict,
    min_confidence: float = 0.1,
    flip_y: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract 2D-3D correspondences from calibration keypoints.

    Args:
        calibration_keypoints: Dict of {idx_str: {x, y, confidence}}.
        min_confidence: Minimum confidence threshold.
        flip_y: Negate Y in world coordinates. Required when the calibration
            model (NBJW/SoccerNet) uses opposite Y convention vs the target
            coordinate system (FIFA GT). Default True for FIFA challenge.

    Returns:
        world_3d: (N, 3) world coordinates (z=0 ground plane).
        image_2d: (N, 2) pixel coordinates.
    """
    world_pts = []
    image_pts = []

    for idx_str, kp_data in calibration_keypoints.items():
        idx = int(idx_str)
        if idx not in KP_WORLD_2D:
            continue

        conf = kp_data.get('confidence', kp_data.get('p', 0))
        if conf < min_confidence:
            continue

        wx, wy = KP_WORLD_2D[idx]
        if flip_y:
            wy = -wy
        world_pts.append([wx, wy, 0.0])
        image_pts.append([kp_data['x'], kp_data['y']])

    if not world_pts:
        return np.zeros((0, 3)), np.zeros((0, 2))

    return np.array(world_pts, dtype=np.float64), np.array(image_pts, dtype=np.float64)


def solve_camera_pnp(
    world_3d: np.ndarray,
    image_2d: np.ndarray,
    K: np.ndarray,
    dist_coeffs: np.ndarray | None = None,
    use_ransac: bool = True,
) -> tuple[bool, np.ndarray, np.ndarray, float]:
    """Solve for camera R, t using PnP from pitch keypoint correspondences.

    Returns:
        (success, R, t, reprojection_error)
    """
    if len(world_3d) < 4:
        return False, np.eye(3), np.zeros(3), float('inf')

    K64 = K.astype(np.float64)
    dist = np.zeros(5, dtype=np.float64) if dist_coeffs is None else dist_coeffs.astype(np.float64)
    dist = dist.reshape(1, 5)

    obj = world_3d.reshape(-1, 1, 3)
    img = image_2d.reshape(-1, 1, 2)

    # Try PnP solvers
    solvers = [cv2.SOLVEPNP_SQPNP, cv2.SOLVEPNP_EPNP, cv2.SOLVEPNP_ITERATIVE]

    for solver in solvers:
        try:
            if use_ransac:
                ok, rvec, tvec, inliers = cv2.solvePnPRansac(
                    objectPoints=obj, imagePoints=img,
                    cameraMatrix=K64, distCoeffs=dist,
                    reprojectionError=8.0, iterationsCount=300,
                    flags=solver,
                )
                if ok and inliers is not None and len(inliers) >= 4:
                    # Refine with LM
                    try:
                        rvec, tvec = cv2.solvePnPRefineLM(
                            objectPoints=obj, imagePoints=img,
                            cameraMatrix=K64, distCoeffs=dist,
                            rvec=rvec.copy(), tvec=tvec.copy(),
                        )
                    except cv2.error:
                        pass

                    R, _ = cv2.Rodrigues(rvec)
                    t = tvec.flatten()

                    # Compute reprojection error
                    proj, _ = cv2.projectPoints(obj, rvec, tvec, K64, dist)
                    proj = proj.reshape(-1, 2)
                    reproj_err = float(np.mean(np.linalg.norm(
                        proj - img.reshape(-1, 2), axis=-1
                    )))

                    return True, R, t, reproj_err
            else:
                ok, rvec, tvec = cv2.solvePnP(
                    objectPoints=obj, imagePoints=img,
                    cameraMatrix=K64, distCoeffs=dist,
                    flags=solver,
                )
                if ok:
                    R, _ = cv2.Rodrigues(rvec)
                    t = tvec.flatten()
                    proj, _ = cv2.projectPoints(obj, rvec, tvec, K64, dist)
                    proj = proj.reshape(-1, 2)
                    reproj_err = float(np.mean(np.linalg.norm(
                        proj - img.reshape(-1, 2), axis=-1
                    )))
                    return True, R, t, reproj_err
        except cv2.error:
            continue

    return False, np.eye(3), np.zeros(3), float('inf')


def rotation_error_deg(R_est: np.ndarray, R_gt: np.ndarray) -> float:
    """Geodesic rotation error in degrees."""
    R_diff = R_est @ R_gt.T
    trace = np.clip(np.trace(R_diff), -1.0, 3.0)
    angle_rad = np.arccos(np.clip((trace - 1.0) / 2.0, -1.0, 1.0))
    return float(np.degrees(angle_rad))


def camera_center_error(R_est, t_est, R_gt, t_gt) -> float:
    """Error in estimated camera world position (meters)."""
    center_est = -R_est.T @ t_est
    center_gt = -R_gt.T @ t_gt
    return float(np.linalg.norm(center_est - center_gt))


def reprojection_error_on_pitch(
    R_est, t_est, R_gt, t_gt, K, pitch_points_3d: np.ndarray
) -> float:
    """Mean reprojection error of pitch points projected through estimated vs GT camera."""
    pts_cam_gt = (R_gt @ pitch_points_3d.T).T + t_gt
    valid_gt = pts_cam_gt[:, 2] > 0.1
    pts_proj_gt = (K @ pts_cam_gt.T).T
    pts_proj_gt = pts_proj_gt[:, :2] / pts_proj_gt[:, 2:3]

    pts_cam_est = (R_est @ pitch_points_3d.T).T + t_est
    valid_est = pts_cam_est[:, 2] > 0.1
    pts_proj_est = (K @ pts_cam_est.T).T
    pts_proj_est = pts_proj_est[:, :2] / pts_proj_est[:, 2:3]

    valid = valid_gt & valid_est
    in_image = (
        (pts_proj_gt[:, 0] > -500) & (pts_proj_gt[:, 0] < 2500) &
        (pts_proj_gt[:, 1] > -500) & (pts_proj_gt[:, 1] < 1500) &
        (pts_proj_est[:, 0] > -500) & (pts_proj_est[:, 0] < 2500) &
        (pts_proj_est[:, 1] > -500) & (pts_proj_est[:, 1] < 1500)
    )
    valid = valid & in_image

    if valid.sum() < 5:
        return float('inf')

    errors = np.linalg.norm(pts_proj_est[valid] - pts_proj_gt[valid], axis=1)
    return float(np.mean(errors))


def load_pitch_points(path: Path) -> np.ndarray:
    """Load pitch marking 3D coordinates (N, 3) from pitch_points.txt."""
    pts = np.loadtxt(str(path))
    return np.unique(pts, axis=0)


def main():
    parser = argparse.ArgumentParser(description='Evaluate camera pose from VISIO calibration')
    parser.add_argument('--sequence', type=str, default='ARG_CRO_220001')
    parser.add_argument('--visio-results-dir', type=str,
                        default='outputs/visio_results/train/fifa_eval/20260227_194458/detections')
    parser.add_argument('--data-dir', type=str, default='data')
    parser.add_argument('--pitch-points', type=str, default='data/pitch_points.txt')
    parser.add_argument('--max-frames', type=int, default=0,
                        help='Max frames to evaluate (0 = all)')
    parser.add_argument('--min-kp-confidence', type=float, default=0.1)
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    data_dir = project_root / args.data_dir
    visio_dir = project_root / args.visio_results_dir
    seq = args.sequence

    # Load GT camera data
    camera_path = data_dir / 'cameras' / 'train' / f'{seq}.npz'
    if not camera_path.exists():
        print(f"Camera file not found: {camera_path}")
        return

    cam_data = np.load(str(camera_path))
    K_all = cam_data['K'].astype(np.float64)
    k_all = cam_data['k'].astype(np.float64) if 'k' in cam_data else None
    R_gt_all = cam_data['R'].astype(np.float64)
    t_gt_all = cam_data['t'].astype(np.float64)
    n_frames_gt = len(K_all)

    print(f"Sequence: {seq}")
    print(f"GT frames: {n_frames_gt}")
    print(f"K shape: {K_all.shape}, R shape: {R_gt_all.shape}, t shape: {t_gt_all.shape}")

    # Load VISIO detection JSON
    visio_path = visio_dir / f'{seq}.json'
    if not visio_path.exists():
        print(f"VISIO detection file not found: {visio_path}")
        return

    with open(visio_path) as f:
        visio_data = json.load(f)

    frames = visio_data['frames']
    n_frames_visio = len(frames)
    print(f"VISIO frames: {n_frames_visio}")

    # Load pitch points for reprojection error
    pitch_pts_path = project_root / args.pitch_points
    pitch_pts = load_pitch_points(pitch_pts_path) if pitch_pts_path.exists() else None
    if pitch_pts is not None:
        print(f"Pitch points: {len(pitch_pts)} unique 3D points")

    # ========================
    # Pass 1: PnP on keyframes
    # ========================
    keyframes = []  # (frame_idx_in_list, frame_id, R, t)
    kf_rot_errors = []
    kf_cam_errors = []
    kf_reproj_errors = []

    max_frames = args.max_frames if args.max_frames > 0 else n_frames_visio

    for i, frame_data in enumerate(frames[:max_frames]):
        frame_id = frame_data['frame_id']
        if frame_id >= n_frames_gt:
            break

        calib_kps = frame_data.get('calibration_keypoints', {})
        if not calib_kps:
            continue

        K = K_all[frame_id]
        dist = k_all[frame_id] if k_all is not None else None
        R_gt = R_gt_all[frame_id]
        t_gt = t_gt_all[frame_id]

        world_3d, image_2d = get_correspondences(
            calib_kps, min_confidence=args.min_kp_confidence,
        )
        if len(world_3d) < 4:
            continue

        ok, R_est, t_est, pnp_reproj = solve_camera_pnp(
            world_3d, image_2d, K, dist, use_ransac=True,
        )
        if not ok:
            continue

        keyframes.append((i, frame_id, R_est, t_est))
        kf_rot_errors.append(rotation_error_deg(R_est, R_gt))
        kf_cam_errors.append(camera_center_error(R_est, t_est, R_gt, t_gt))
        kf_reproj_errors.append(pnp_reproj)

    print(f"\nPass 1 (PnP keyframes): {len(keyframes)} solved")

    # =================================
    # Pass 2: Interpolate all frames
    # =================================
    def rot_to_quat(R):
        trace = np.trace(R)
        if trace > 0:
            s = 0.5 / np.sqrt(trace + 1.0)
            return np.array([0.25/s, (R[2,1]-R[1,2])*s, (R[0,2]-R[2,0])*s, (R[1,0]-R[0,1])*s])
        elif R[0,0] > R[1,1] and R[0,0] > R[2,2]:
            s = 2.0 * np.sqrt(1.0 + R[0,0] - R[1,1] - R[2,2])
            return np.array([(R[2,1]-R[1,2])/s, 0.25*s, (R[0,1]+R[1,0])/s, (R[0,2]+R[2,0])/s])
        elif R[1,1] > R[2,2]:
            s = 2.0 * np.sqrt(1.0 + R[1,1] - R[0,0] - R[2,2])
            return np.array([(R[0,2]-R[2,0])/s, (R[0,1]+R[1,0])/s, 0.25*s, (R[1,2]+R[2,1])/s])
        else:
            s = 2.0 * np.sqrt(1.0 + R[2,2] - R[0,0] - R[1,1])
            return np.array([(R[1,0]-R[0,1])/s, (R[0,2]+R[2,0])/s, (R[1,2]+R[2,1])/s, 0.25*s])

    def quat_to_rot(q):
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
        dot = np.clip(dot, -1.0, 1.0)
        if dot > 0.9995:
            r = q0 + t * (q1 - q0)
            return r / np.linalg.norm(r)
        theta = np.arccos(dot)
        r = np.sin((1-t)*theta)/np.sin(theta) * q0 + np.sin(t*theta)/np.sin(theta) * q1
        return r / np.linalg.norm(r)

    kf_quats = [(idx_in_list, rot_to_quat(R), t) for idx_in_list, _, R, t in keyframes]

    all_rot_errors = []
    all_cam_errors = []
    all_reproj_pitch = []
    interp_rot_errors = []
    interp_cam_errors = []

    for i, frame_data in enumerate(frames[:max_frames]):
        frame_id = frame_data['frame_id']
        if frame_id >= n_frames_gt:
            break

        K = K_all[frame_id]
        R_gt = R_gt_all[frame_id]
        t_gt = t_gt_all[frame_id]

        # Check if this is a keyframe
        is_keyframe = False
        R_est, t_est = None, None
        for kf_list_idx, _, kf_R, kf_t in keyframes:
            if kf_list_idx == i:
                R_est, t_est = kf_R, kf_t
                is_keyframe = True
                break

        if R_est is None:
            # Interpolate
            prev_kf, next_kf = None, None
            for kf_list_idx, kf_q, kf_t in kf_quats:
                if kf_list_idx <= i:
                    prev_kf = (kf_list_idx, kf_q, kf_t)
                if kf_list_idx > i and next_kf is None:
                    next_kf = (kf_list_idx, kf_q, kf_t)
                    break

            if prev_kf and next_kf:
                alpha = (i - prev_kf[0]) / max(next_kf[0] - prev_kf[0], 1)
                q_interp = slerp(prev_kf[1], next_kf[1], alpha)
                t_est = (1 - alpha) * prev_kf[2] + alpha * next_kf[2]
                R_est = quat_to_rot(q_interp)
            elif prev_kf:
                R_est = quat_to_rot(prev_kf[1])
                t_est = prev_kf[2].copy()
            elif next_kf:
                R_est = quat_to_rot(next_kf[1])
                t_est = next_kf[2].copy()
            else:
                continue

        rot_err = rotation_error_deg(R_est, R_gt)
        cam_err = camera_center_error(R_est, t_est, R_gt, t_gt)
        all_rot_errors.append(rot_err)
        all_cam_errors.append(cam_err)

        if not is_keyframe:
            interp_rot_errors.append(rot_err)
            interp_cam_errors.append(cam_err)

        if pitch_pts is not None:
            rp = reprojection_error_on_pitch(R_est, t_est, R_gt, t_gt, K, pitch_pts)
            all_reproj_pitch.append(rp)

        if frame_id < 3 or frame_id % 200 == 0:
            tag = "PnP" if is_keyframe else "INT"
            print(f"  Frame {frame_id:4d} [{tag}]: "
                  f"rot={rot_err:6.3f}deg, cam_err={cam_err:5.2f}m"
                  + (f", pitch_reproj={all_reproj_pitch[-1]:5.1f}px" if all_reproj_pitch else ""))

    # Summary
    n_all = len(all_rot_errors)
    n_kf = len(kf_rot_errors)
    n_interp = len(interp_rot_errors)

    print(f"\n{'='*65}")
    print(f"Camera Pose Evaluation: {seq}")
    print(f"{'='*65}")
    print(f"Total frames: {n_all} ({n_kf} PnP keyframes + {n_interp} interpolated)")

    if kf_rot_errors:
        print(f"\n--- PnP Keyframes ({n_kf} frames) ---")
        print(f"  Rot error:    mean={np.mean(kf_rot_errors):.3f}deg, "
              f"median={np.median(kf_rot_errors):.3f}deg, "
              f"P90={np.percentile(kf_rot_errors, 90):.3f}deg")
        print(f"  Cam center:   mean={np.mean(kf_cam_errors):.3f}m, "
              f"median={np.median(kf_cam_errors):.3f}m, "
              f"P90={np.percentile(kf_cam_errors, 90):.3f}m")
        print(f"  PnP reproj:   mean={np.mean(kf_reproj_errors):.2f}px, "
              f"median={np.median(kf_reproj_errors):.2f}px")

    if interp_rot_errors:
        print(f"\n--- Interpolated Frames ({n_interp} frames) ---")
        print(f"  Rot error:    mean={np.mean(interp_rot_errors):.3f}deg, "
              f"median={np.median(interp_rot_errors):.3f}deg, "
              f"P90={np.percentile(interp_rot_errors, 90):.3f}deg")
        print(f"  Cam center:   mean={np.mean(interp_cam_errors):.3f}m, "
              f"median={np.median(interp_cam_errors):.3f}m, "
              f"P90={np.percentile(interp_cam_errors, 90):.3f}m")

    if all_rot_errors:
        print(f"\n--- All Frames ({n_all} frames) ---")
        print(f"  Rot error:    mean={np.mean(all_rot_errors):.3f}deg, "
              f"median={np.median(all_rot_errors):.3f}deg, "
              f"P90={np.percentile(all_rot_errors, 90):.3f}deg, "
              f"max={np.max(all_rot_errors):.3f}deg")
        print(f"  Cam center:   mean={np.mean(all_cam_errors):.3f}m, "
              f"median={np.median(all_cam_errors):.3f}m, "
              f"P90={np.percentile(all_cam_errors, 90):.3f}m, "
              f"max={np.max(all_cam_errors):.3f}m")

        if all_reproj_pitch:
            rp = np.array(all_reproj_pitch)
            valid = rp[rp < 1000]
            if len(valid) > 0:
                print(f"  Pitch reproj: mean={np.mean(valid):.2f}px, "
                      f"median={np.median(valid):.2f}px, "
                      f"P90={np.percentile(valid, 90):.2f}px")

    print(f"{'='*65}")


if __name__ == '__main__':
    main()
