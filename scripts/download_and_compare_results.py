"""Download SageMaker pipeline results from S3 and run comparison.

Downloads detection JSONs (with camera pose + VideoPose3D 3D joints) from
the SageMaker batch output, then evaluates pitch position accuracy using
ray-casting with the estimated camera pose.

Usage:
    python scripts/download_and_compare_results.py \
        --s3-prefix s3://visio-datasets/fifa-skeletal-tracking-light-2025/processing/results/20260318_104226 \
        --split val
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

# Add scripts to path for evaluate_camera_pose imports
sys.path.insert(0, str(Path(__file__).parent))
from evaluate_camera_pose import (
    KP_WORLD_2D,
    get_correspondences,
    solve_camera_pnp,
    rotation_error_deg,
    camera_center_error,
)

SEQUENCES = {
    'val': [
        'ARG_CRO_225412', 'ARG_FRA_184210', 'ENG_FRA_231427',
        'MOR_POR_184642', 'MOR_POR_193202', 'NET_ARG_004041',
    ],
    'test': [
        'ARG_CRO_000737', 'ARG_FRA_183303', 'BRA_KOR_230503',
        'BRA_KOR_234113', 'CRO_MOR_182145', 'CRO_MOR_190500',
        'CRO_MOR_193052', 'ENG_FRA_220243', 'ENG_FRA_223104',
        'ENG_FRA_224512', 'FRA_MOR_220726', 'FRA_MOR_221546',
        'MOR_POR_180940', 'NET_ARG_003203',
    ],
}


def download_results(s3_prefix: str, local_dir: Path, sequences: list[str]) -> dict[str, Path]:
    """Download detection JSONs from S3 for each sequence.

    Returns dict: sequence -> local JSON path.
    """
    import subprocess

    results = {}
    local_dir.mkdir(parents=True, exist_ok=True)

    for seq in sequences:
        # Find the detection JSON in S3 (nested under run_id)
        list_cmd = f"aws s3 ls --recursive {s3_prefix}/{seq}/ 2>/dev/null | grep 'detections/{seq}.json'"
        try:
            out = subprocess.check_output(list_cmd, shell=True, text=True).strip()
        except subprocess.CalledProcessError:
            print(f"  {seq}: NOT FOUND on S3")
            continue

        if not out:
            print(f"  {seq}: no detection JSON found")
            continue

        # Extract S3 key from ls output
        s3_key = out.split()[-1]
        s3_uri = f"s3://visio-datasets/{s3_key}"
        local_path = local_dir / f"{seq}.json"

        subprocess.run(
            ['aws', 's3', 'cp', s3_uri, str(local_path), '--quiet'],
            check=True,
        )
        size_mb = local_path.stat().st_size / 1e6
        print(f"  {seq}: {size_mb:.1f} MB")
        results[seq] = local_path

    return results


def evaluate_sequence(
    seq: str,
    json_path: Path,
    data_dir: Path,
    split: str,
) -> dict:
    """Evaluate one sequence: camera pose + pitch position."""
    result = {'sequence': seq, 'split': split}

    # Load detection JSON
    with open(json_path) as f:
        det_data = json.load(f)
    frames = det_data['frames']
    result['n_frames'] = len(frames)
    result['n_detections'] = sum(len(f.get('detections', [])) for f in frames)

    # Load camera data
    # Camera files are in data/cameras/{split}/ or data/cameras/ (flat)
    cam_path = data_dir / 'cameras' / split / f'{seq}.npz'
    if not cam_path.exists():
        cam_path = data_dir / 'cameras' / f'{seq}.npz'
    if not cam_path.exists():
        print(f"  {seq}: camera file not found")
        return result

    cam_data = np.load(str(cam_path))
    K_all = cam_data['K'].astype(np.float64)
    k_all = cam_data['k'].astype(np.float64) if 'k' in cam_data else None
    R_gt = cam_data['R'].astype(np.float64) if 'R' in cam_data else None
    t_gt = cam_data['t'].astype(np.float64) if 't' in cam_data else None

    # Check if GT extrinsics available (train has per-frame, val/test only frame 0)
    has_full_gt = R_gt is not None and len(R_gt) > 1

    # Evaluate camera pose from calibration keypoints
    cam_rot_errors = []
    cam_pos_errors = []
    n_kf = 0

    for frame_data in frames:
        fid = frame_data['frame_id']
        calib_kps = frame_data.get('calibration_keypoints', {})
        if not calib_kps:
            continue

        K = K_all[min(fid, len(K_all) - 1)]
        dist = k_all[min(fid, len(k_all) - 1)] if k_all is not None else None
        world_3d, image_2d = get_correspondences(calib_kps, min_confidence=0.1)
        if len(world_3d) < 4:
            continue

        ok, R_est, t_est, reproj = solve_camera_pnp(world_3d, image_2d, K, dist)
        if not ok:
            continue
        n_kf += 1

        if has_full_gt and fid < len(R_gt):
            rot_err = rotation_error_deg(R_est, R_gt[fid])
            cam_err = camera_center_error(R_est, t_est, R_gt[fid], t_gt[fid])
            cam_rot_errors.append(rot_err)
            cam_pos_errors.append(cam_err)

    result['n_camera_keyframes'] = n_kf

    if cam_rot_errors:
        result['camera_rot_error_deg'] = float(np.mean(cam_rot_errors))
        result['camera_pos_error_m'] = float(np.mean(cam_pos_errors))

    # Evaluate pitch position (ray-cast from bbox bottom-center)
    # First compute camera poses for all frames (PnP + interpolation)
    keyframe_poses = []
    for i, frame_data in enumerate(frames):
        calib_kps = frame_data.get('calibration_keypoints', {})
        if not calib_kps:
            continue
        fid = frame_data['frame_id']
        K = K_all[min(fid, len(K_all) - 1)]
        dist = k_all[min(fid, len(k_all) - 1)] if k_all is not None else None
        w3d, i2d = get_correspondences(calib_kps, 0.1)
        if len(w3d) < 4:
            continue
        ok, R_e, t_e, _ = solve_camera_pnp(w3d, i2d, K, dist)
        if ok:
            keyframe_poses.append((i, R_e, t_e))

    if not keyframe_poses:
        return result

    # Simple interpolation (hold nearest keyframe)
    cam_poses = {}
    for i, frame_data in enumerate(frames):
        fid = frame_data['frame_id']
        # Find nearest keyframe
        best = min(keyframe_poses, key=lambda kf: abs(kf[0] - i))
        cam_poses[fid] = (best[1], best[2])

    # Ray-cast positions
    positions_per_frame = {}
    for frame_data in frames:
        fid = frame_data['frame_id']
        if fid not in cam_poses:
            continue
        R_cam, t_cam = cam_poses[fid]
        K = K_all[min(fid, len(K_all) - 1)]
        K_inv = np.linalg.inv(K)
        cam_origin = -R_cam.T @ t_cam

        frame_positions = []
        for det in frame_data.get('detections', []):
            bbox = det['bbox']
            bc = np.array([(bbox[0] + bbox[2]) / 2, bbox[3]], dtype=np.float64)
            ray_cam = K_inv @ np.array([bc[0], bc[1], 1.0])
            ray_world = R_cam.T @ ray_cam
            if abs(ray_world[2]) < 1e-10:
                continue
            t_hit = -cam_origin[2] / ray_world[2]
            if t_hit < 0:
                continue
            pos = cam_origin + t_hit * ray_world
            frame_positions.append(pos[:2])

        positions_per_frame[fid] = frame_positions

    result['n_positions'] = sum(len(v) for v in positions_per_frame.values())

    # Compare with GT tracking if available (train/val only)
    tracking_path = data_dir / 'tracking' / split / f'{seq}.parquet'
    if not tracking_path.exists():
        tracking_path = data_dir / 'tracking' / 'train' / f'{seq}.parquet'

    if tracking_path.exists():
        try:
            import pandas as pd
            df = pd.read_parquet(str(tracking_path))
            gt_positions = {}
            for ts, grp in df.groupby('timestamp'):
                gt_positions[int(ts)] = [
                    [float(r['x']), float(r['y'])]
                    for _, r in grp.iterrows() if r['is_valid']
                ]

            pos_errors = []
            for fid, est_list in positions_per_frame.items():
                if fid not in gt_positions or not est_list:
                    continue
                est_arr = np.array(est_list)
                gt_arr = np.array(gt_positions[fid])
                if len(est_arr) == 0 or len(gt_arr) == 0:
                    continue
                cost = np.linalg.norm(est_arr[:, None] - gt_arr[None, :], axis=-1)
                ri, ci = linear_sum_assignment(cost)
                for r, c in zip(ri, ci):
                    if cost[r, c] < 20.0:
                        pos_errors.append(cost[r, c])

            if pos_errors:
                errs = np.array(pos_errors)
                result['position_error_mean_m'] = float(np.mean(errs))
                result['position_error_median_m'] = float(np.median(errs))
                result['position_error_p90_m'] = float(np.percentile(errs, 90))
                result['n_matched'] = len(errs)
        except ImportError:
            pass

    return result


def main():
    parser = argparse.ArgumentParser(description='Download and compare SageMaker results')
    parser.add_argument('--s3-prefix', required=True,
                        help='S3 prefix for results (e.g., s3://bucket/path/results/timestamp)')
    parser.add_argument('--split', choices=['val', 'test', 'all'], default='all')
    parser.add_argument('--data-dir', default='data')
    parser.add_argument('--output-dir', default='outputs/sagemaker_results')
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    data_dir = root / args.data_dir
    output_dir = root / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.split == 'all':
        sequences = SEQUENCES['val'] + SEQUENCES['test']
    else:
        sequences = SEQUENCES[args.split]

    print(f"Downloading results for {len(sequences)} sequences...")
    json_paths = download_results(args.s3_prefix, output_dir, sequences)
    print(f"Downloaded: {len(json_paths)}/{len(sequences)}")

    # Evaluate each sequence
    print(f"\n{'='*70}")
    print("Evaluation Results")
    print(f"{'='*70}")

    all_results = []
    for seq in sequences:
        if seq not in json_paths:
            print(f"\n{seq}: MISSING")
            continue

        # Determine split
        split = 'val' if seq in SEQUENCES['val'] else 'test'
        result = evaluate_sequence(seq, json_paths[seq], data_dir, split)
        all_results.append(result)

        print(f"\n{seq} ({split}):")
        print(f"  Frames: {result.get('n_frames', 'N/A')}, "
              f"Detections: {result.get('n_detections', 'N/A')}")
        print(f"  Camera keyframes: {result.get('n_camera_keyframes', 'N/A')}")
        if 'camera_rot_error_deg' in result:
            print(f"  Camera rot error: {result['camera_rot_error_deg']:.3f}deg")
            print(f"  Camera pos error: {result['camera_pos_error_m']:.3f}m")
        if 'position_error_mean_m' in result:
            print(f"  Position error: {result['position_error_mean_m']:.2f}m mean, "
                  f"{result['position_error_median_m']:.2f}m median "
                  f"({result['n_matched']} matched)")

    # Summary
    print(f"\n{'='*70}")
    print("Summary")
    print(f"{'='*70}")

    completed = [r for r in all_results if r.get('n_frames')]
    print(f"Sequences completed: {len(completed)}/{len(sequences)}")

    pos_results = [r for r in all_results if 'position_error_mean_m' in r]
    if pos_results:
        mean_errors = [r['position_error_mean_m'] for r in pos_results]
        print(f"Position error (across {len(pos_results)} sequences with GT):")
        print(f"  Mean of means: {np.mean(mean_errors):.3f}m")
        print(f"  Best: {min(mean_errors):.3f}m ({pos_results[np.argmin(mean_errors)]['sequence']})")
        print(f"  Worst: {max(mean_errors):.3f}m ({pos_results[np.argmax(mean_errors)]['sequence']})")

    cam_results = [r for r in all_results if 'camera_rot_error_deg' in r]
    if cam_results:
        rot_errors = [r['camera_rot_error_deg'] for r in cam_results]
        pos_errors = [r['camera_pos_error_m'] for r in cam_results]
        print(f"Camera pose (across {len(cam_results)} sequences with GT):")
        print(f"  Rotation: {np.mean(rot_errors):.3f}deg mean")
        print(f"  Position: {np.mean(pos_errors):.3f}m mean")

    # Save results JSON
    results_path = output_dir / 'evaluation_results.json'
    with open(results_path, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to: {results_path}")

    print(f"{'='*70}")


if __name__ == '__main__':
    main()
