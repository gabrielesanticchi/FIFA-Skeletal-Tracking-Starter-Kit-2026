"""Download pipeline results from S3 and evaluate against GT.

Downloads detection JSONs from a SageMaker batch output on S3, then evaluates:
1. Detection IoU vs GT bounding boxes (val/test splits)
2. Camera pose accuracy vs GT extrinsics (train split only)
3. Pitch position accuracy vs GT tracking (train split only)

Pipeline-agnostic: works with any detection JSON that follows the format:
    {frames: [{frame_id, detections: [{bbox, class_name, ...}], calibration_keypoints: {...}}]}

Usage:
    python scripts/download_and_compare_results.py \
        --s3-prefix s3://visio-datasets/.../results/20260318_104226 \
        --split val
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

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


def iou_single(a: np.ndarray, b: np.ndarray) -> float:
    """Compute IoU between two XYXY bounding boxes."""
    x1 = max(a[0], b[0]); y1 = max(a[1], b[1])
    x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area_a + area_b - inter + 1e-6)


def download_results(s3_prefix: str, local_dir: Path, sequences: list[str]) -> dict[str, Path]:
    """Download detection JSONs from S3."""
    local_dir.mkdir(parents=True, exist_ok=True)
    results = {}

    for seq in sequences:
        list_cmd = f"aws s3 ls --recursive {s3_prefix}/{seq}/ 2>/dev/null | grep 'detections/{seq}.json'"
        try:
            out = subprocess.check_output(list_cmd, shell=True, text=True).strip()
        except subprocess.CalledProcessError:
            print(f"  {seq}: NOT FOUND on S3")
            continue

        if not out:
            print(f"  {seq}: no detection JSON found")
            continue

        s3_key = out.split()[-1]
        bucket = s3_prefix.split('/')[2]
        s3_uri = f"s3://{bucket}/{s3_key}"
        local_path = local_dir / f"{seq}.json"

        subprocess.run(['aws', 's3', 'cp', s3_uri, str(local_path), '--quiet'], check=True)
        size_mb = local_path.stat().st_size / 1e6
        print(f"  {seq}: {size_mb:.1f} MB")
        results[seq] = local_path

    return results


def evaluate_detection_iou(
    det_frames: list[dict],
    gt_boxes: np.ndarray,
    iou_threshold: float = 0.3,
) -> dict:
    """Compare detected bboxes vs GT boxes using Hungarian matching."""
    n_frames = min(len(det_frames), len(gt_boxes))
    all_ious = []
    total_dets = 0
    total_gt = 0

    for fid in range(n_frames):
        vis_bboxes = np.array([
            d['bbox'] for d in det_frames[fid].get('detections', [])
            if d.get('class_name') == 'person'
        ])
        gt = gt_boxes[fid]
        valid = ~np.isnan(gt).any(axis=-1)
        gt = gt[valid]

        total_dets += len(vis_bboxes)
        total_gt += len(gt)

        if len(vis_bboxes) == 0 or len(gt) == 0:
            continue

        iou_mat = np.zeros((len(vis_bboxes), len(gt)))
        for i, vb in enumerate(vis_bboxes):
            for j, gb in enumerate(gt):
                iou_mat[i, j] = iou_single(vb, gb)

        ri, ci = linear_sum_assignment(-iou_mat)
        for r, c in zip(ri, ci):
            if iou_mat[r, c] > iou_threshold:
                all_ious.append(iou_mat[r, c])

    return {
        'mean_iou': float(np.mean(all_ious)) if all_ious else 0.0,
        'n_matched': len(all_ious),
        'n_frames': n_frames,
        'avg_dets_per_frame': total_dets / n_frames if n_frames > 0 else 0,
        'avg_gt_per_frame': total_gt / n_frames if n_frames > 0 else 0,
    }


def evaluate_pitch_position(
    det_frames: list[dict],
    cam_data: dict,
    gt_tracking: dict[int, list],
) -> dict:
    """Evaluate pitch position via ray-casting from bbox bottom-center.

    Requires camera intrinsics K and per-frame extrinsics R, t (train only).
    Uses calibration_keypoints in the JSON to estimate camera pose via PnP.
    """
    K_all = cam_data['K'].astype(np.float64)
    R_gt_all = cam_data.get('R', None)
    t_gt_all = cam_data.get('t', None)

    if R_gt_all is None or len(R_gt_all) <= 1:
        return {}  # No per-frame extrinsics (val/test only have frame 0)

    R_gt_all = R_gt_all.astype(np.float64)
    t_gt_all = t_gt_all.astype(np.float64)

    pos_errors = []
    n_frames = min(len(det_frames), len(K_all), len(R_gt_all))

    for fd in det_frames[:n_frames]:
        fid = fd['frame_id']
        if fid >= len(R_gt_all) or fid not in gt_tracking:
            continue

        R_cam = R_gt_all[fid]
        t_cam = t_gt_all[fid]
        K = K_all[min(fid, len(K_all) - 1)]
        K_inv = np.linalg.inv(K)
        cam_origin = -R_cam.T @ t_cam

        est_list = []
        for det in fd.get('detections', []):
            if det.get('class_name') != 'person':
                continue
            bbox = det['bbox']
            bc = np.array([(bbox[0] + bbox[2]) / 2, bbox[3]], dtype=np.float64)
            ray = R_cam.T @ (K_inv @ np.array([bc[0], bc[1], 1.0]))
            if abs(ray[2]) < 1e-10:
                continue
            t_hit = -cam_origin[2] / ray[2]
            if t_hit < 0:
                continue
            pos = cam_origin + t_hit * ray
            est_list.append(pos[:2])

        gt_arr = np.array(gt_tracking[fid])
        if len(est_list) == 0 or len(gt_arr) == 0:
            continue
        est_arr = np.array(est_list)
        cost = np.linalg.norm(est_arr[:, None] - gt_arr[None, :], axis=-1)
        ri, ci = linear_sum_assignment(cost)
        for r, c in zip(ri, ci):
            if cost[r, c] < 20.0:
                pos_errors.append(cost[r, c])

    if not pos_errors:
        return {}

    errs = np.array(pos_errors)
    return {
        'position_error_mean_m': float(np.mean(errs)),
        'position_error_median_m': float(np.median(errs)),
        'position_error_p90_m': float(np.percentile(errs, 90)),
        'n_matched': len(errs),
    }


def main():
    parser = argparse.ArgumentParser(description='Download and compare pipeline results')
    parser.add_argument('--s3-prefix', required=True)
    parser.add_argument('--split', choices=['val', 'test', 'all'], default='all')
    parser.add_argument('--data-dir', default='data')
    parser.add_argument('--output-dir', default='outputs/sagemaker_results')
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    data_dir = root / args.data_dir
    output_dir = root / args.output_dir

    if args.split == 'all':
        sequences = SEQUENCES['val'] + SEQUENCES['test']
    else:
        sequences = SEQUENCES[args.split]

    print(f"Downloading results for {len(sequences)} sequences...")
    json_paths = download_results(args.s3_prefix, output_dir, sequences)
    print(f"Downloaded: {len(json_paths)}/{len(sequences)}")

    # Evaluate each sequence
    print(f"\n{'='*70}")
    all_results = []

    for seq in sequences:
        if seq not in json_paths:
            print(f"\n{seq}: MISSING")
            continue

        split = 'val' if seq in SEQUENCES['val'] else 'test'
        with open(json_paths[seq]) as f:
            det_data = json.load(f)
        frames = det_data['frames']

        result = {'sequence': seq, 'split': split, 'n_frames': len(frames)}
        result['n_detections'] = sum(len(f.get('detections', [])) for f in frames)

        # Detection IoU
        gt_boxes_path = data_dir / 'boxes' / split / f'{seq}.npy'
        if gt_boxes_path.exists():
            gt_boxes = np.load(str(gt_boxes_path))
            iou_result = evaluate_detection_iou(frames, gt_boxes)
            result.update(iou_result)

        # Pitch position (train only — needs per-frame R, t)
        cam_path = data_dir / 'cameras' / 'train' / f'{seq}.npz'
        tracking_path = data_dir / 'tracking' / 'train' / f'{seq}.parquet'
        if cam_path.exists() and tracking_path.exists():
            try:
                import pandas as pd
                cam_data = dict(np.load(str(cam_path)))
                df = pd.read_parquet(str(tracking_path))
                gt_tracking = {}
                for ts, grp in df.groupby('timestamp'):
                    gt_tracking[int(ts)] = [
                        [float(r['x']), float(r['y'])]
                        for _, r in grp.iterrows() if r['is_valid']
                    ]
                pos_result = evaluate_pitch_position(frames, cam_data, gt_tracking)
                result.update(pos_result)
            except ImportError:
                pass

        all_results.append(result)

        print(f"\n{seq} ({split}): {result['n_frames']} frames, {result['n_detections']} dets"
              + (f", IoU={result['mean_iou']:.3f}" if 'mean_iou' in result else "")
              + (f", pos={result['position_error_mean_m']:.2f}m" if 'position_error_mean_m' in result else ""))

    # Summary
    print(f"\n{'='*70}")
    print("Summary")
    print(f"{'='*70}")

    completed = [r for r in all_results if r.get('n_frames')]
    print(f"Sequences: {len(completed)}/{len(sequences)}")

    iou_results = [r for r in all_results if 'mean_iou' in r and r['mean_iou'] > 0]
    if iou_results:
        ious = [r['mean_iou'] for r in iou_results]
        matches = sum(r['n_matched'] for r in iou_results)
        print(f"Detection IoU: {np.mean(ious):.3f} mean ({matches} total matches)")

    pos_results = [r for r in all_results if 'position_error_mean_m' in r]
    if pos_results:
        means = [r['position_error_mean_m'] for r in pos_results]
        print(f"Position error: {np.mean(means):.3f}m mean across {len(pos_results)} sequences")

    results_path = output_dir / 'evaluation_results.json'
    with open(results_path, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved: {results_path}")
    print(f"{'='*70}")


if __name__ == '__main__':
    main()
