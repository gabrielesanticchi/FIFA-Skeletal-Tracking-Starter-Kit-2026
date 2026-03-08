#!/usr/bin/env python
"""Generate a Codabench submission for the FIFA Skeletal Tracking Challenge.

Uses the baseline approach:
1. Camera tracking via optical flow (from frame 0 extrinsics)
2. Ray-cast lowest 2D keypoint to ground plane → foot anchor
3. Rotate camera-relative 3D skeleton to world frame, anchor at foot
4. (Optional) Fine-tune translation via reprojection minimization
5. Smooth trajectories
6. Package into submission ZIP

Usage:
    # Val split only (public leaderboard)
    python scripts/generate_submission.py --split val

    # Test split only (hidden leaderboard)
    python scripts/generate_submission.py --split test

    # Both splits
    python scripts/generate_submission.py --split val test

    # Single sequence for debugging
    python scripts/generate_submission.py --split val --sequence ARG_CRO_225412

    # Skip reprojection fine-tuning (faster, CPU-only)
    python scripts/generate_submission.py --split val --no-finetune
"""

from __future__ import annotations

import argparse
import os
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.constants import OPENPOSE_TO_OURS
from lib.camera_tracker import CameraTracker, CameraTrackerOptions
from lib.postprocess import smoothen

DATA_DIR = PROJECT_ROOT / "data"


def load_sequences(sequences_file: Path) -> list[str]:
    """Load sequence names from a text file."""
    with open(sequences_file) as f:
        lines = f.read().splitlines()
    return [s.strip() for s in lines if s.strip() and not s.startswith("#")]


def ray_from_xy(
    xy: np.ndarray,
    K: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
    k1: float = 0.0,
    k2: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Cast a ray from camera center through pixel (x, y) with distortion correction."""
    p = np.array([xy[0], xy[1], 1.0])
    p_norm = np.linalg.inv(K) @ p
    x_d, y_d = p_norm[0], p_norm[1]

    r2 = x_d**2 + y_d**2
    factor = 1 + k1 * r2 + k2 * (r2**2)

    x_undist = x_d / factor
    y_undist = y_d / factor

    d_cam = np.array([x_undist, y_undist, 1.0])
    direction = R.T @ d_cam
    direction = direction / np.linalg.norm(direction)

    origin = -R.T @ t
    return origin, direction


def intersection_over_plane(o: np.ndarray, d: np.ndarray) -> np.ndarray:
    """Intersect ray with z=0 ground plane."""
    t = -o[2] / d[2]
    return o + t * d


def process_sequence(
    sequence: str,
    split: str,
    finetune: bool = True,
    refine_interval_max: int = 1,
) -> np.ndarray:
    """Process a single sequence and return predictions.

    Returns:
        (N_persons, N_frames, 15, 3) float32 predictions in world coordinates.
    """
    # Load data
    cameras = dict(np.load(DATA_DIR / "cameras" / split / f"{sequence}.npz"))
    boxes = np.load(DATA_DIR / "boxes" / split / f"{sequence}.npy")
    skel_2d = np.load(DATA_DIR / "skel_2d" / split / f"{sequence}.npy")
    skel_3d = np.load(DATA_DIR / "skel_3d" / split / f"{sequence}.npy")
    video_path = DATA_DIR / "videos" / split / f"{sequence}.mp4"

    # Select the 15 submission keypoints from 25 OpenPose
    skel_2d = skel_2d[:, :, OPENPOSE_TO_OURS]
    skel_3d = skel_3d[:, :, OPENPOSE_TO_OURS]

    NUM_FRAMES, NUM_PERSONS, _ = boxes.shape
    predictions = np.full((NUM_PERSONS, NUM_FRAMES, 15, 3), np.nan, dtype=np.float64)

    pitch_points = np.loadtxt(DATA_DIR / "pitch_points.txt")

    # Camera tracking
    refine_interval = np.clip(NUM_FRAMES // 500, a_min=1, a_max=refine_interval_max)
    tracker_options = CameraTrackerOptions(
        refine_interval=refine_interval,
        debug_stages=(),
    )

    video = cv2.VideoCapture(str(video_path))
    camera_tracker = CameraTracker(
        pitch_points=pitch_points,
        fps=50.0,
        options=tracker_options,
    )
    camera_tracker.initialize(
        frame_idx=0,
        K=cameras["K"][0],
        k=cameras["k"][0],
        R=cameras["R"][0],
        t=cameras["t"][0],
    )

    Rt = []
    for frame_idx in (pbar := tqdm(range(NUM_FRAMES), desc=sequence)):
        success, img = video.read()
        if not success:
            print(f"  Failed to read frame {frame_idx}")
            break

        state = camera_tracker.track(
            frame_idx=frame_idx,
            frame=img,
            K=cameras["K"][frame_idx],
            dist_coeffs=cameras["k"][frame_idx],
        )
        yaw, pitch_angle, roll = state.get_ypr()
        pbar.set_postfix_str(f"yaw={yaw:.1f}, pitch={pitch_angle:.1f}, roll={roll:.1f}")
        Rt.append((state.R.copy(), state.t.copy()))

        for person in range(NUM_PERSONS):
            box = boxes[frame_idx, person]
            if np.isnan(box).any():
                continue

            s2d = skel_2d[frame_idx, person]
            s3d = skel_3d[frame_idx, person]

            # Find lowest 2D keypoint (highest y) for ground anchor
            IDX = np.argmax(s2d[:, 1])
            x, y = s2d[IDX]

            K = cameras["K"][frame_idx]
            k = cameras["k"][frame_idx]
            R, t = Rt[-1]

            o, d = ray_from_xy((x, y), K, R, t, k[0], k[1])
            anchor = intersection_over_plane(o, d)

            # Rotate camera-relative 3D to world frame, anchor at foot
            world_skel = s3d @ R
            world_skel = world_skel - world_skel[IDX] + anchor

            predictions[person, frame_idx] = world_skel

    video.release()

    # Fine-tune translation via reprojection optimization
    if finetune:
        try:
            import torch
            _finetune_translation(predictions, skel_2d, cameras, Rt, boxes, NUM_PERSONS)
        except ImportError:
            print(f"  [WARN] torch not available, skipping reprojection fine-tuning")
        except Exception as e:
            print(f"  [WARN] Fine-tuning failed: {e}")

    # Smooth trajectories
    for person in range(NUM_PERSONS):
        predictions[person] = smoothen(predictions[person])

    return predictions.astype(np.float32)


def _finetune_translation(
    predictions: np.ndarray,
    skel_2d: np.ndarray,
    cameras: dict,
    Rt: list,
    boxes: np.ndarray,
    num_persons: int,
) -> None:
    """Fine-tune mid-hip translation via reprojection minimization."""
    import torch
    import torch.optim as optim

    mid_hip_3d = predictions[..., [7, 8], :].mean(axis=-2, keepdims=False)
    mid_hip_2d = skel_2d[..., [7, 8], :].mean(axis=-2, keepdims=False).transpose(1, 0, 2)

    R_arr = np.array([k[0] for k in Rt])
    t_arr = np.array([k[1] for k in Rt])
    C_arr = (-t_arr[:, None] @ R_arr).squeeze(1)

    camera_params = {
        "K": cameras["K"][None].repeat(num_persons, axis=0),
        "R": R_arr[None].repeat(num_persons, axis=0),
        "C": C_arr[None].repeat(num_persons, axis=0),
        "k": cameras["k"][None, ..., :2].repeat(num_persons, axis=0),
    }
    valid = ~np.isnan(boxes).any(axis=-1).transpose(1, 0)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    pts_3d = torch.tensor(mid_hip_3d[valid], dtype=torch.float32).to(device)
    pts_2d = torch.tensor(mid_hip_2d[valid], dtype=torch.float32).to(device)
    R_t = torch.tensor(camera_params["R"][valid], dtype=torch.float32).to(device)
    C_t = torch.tensor(camera_params["C"][valid], dtype=torch.float32).to(device)
    K_t = torch.tensor(camera_params["K"][valid], dtype=torch.float32).to(device)
    k_t = torch.tensor(camera_params["k"][valid], dtype=torch.float32).to(device)

    # Inline reprojection optimization (from main.py)
    t_param = torch.nn.Parameter(torch.zeros_like(pts_3d))
    offset = torch.tensor([3, 3, 0.2], dtype=pts_3d.dtype, device=device)
    lower_bounds = t_param - offset
    upper_bounds = t_param + offset

    def closure():
        optimizer.zero_grad()
        obj_pts = pts_3d + t_param
        pts_c = (R_t @ ((obj_pts - C_t).unsqueeze(-1))).squeeze(-1)
        img_pts = pts_c[:, :2] / pts_c[:, 2:]
        r2 = (img_pts**2).sum(dim=-1, keepdim=True)
        r2 = torch.clamp(r2, 0, 0.5 / min(max(torch.abs(k_t).max().item(), 1.0), 1.0))
        p = torch.arange(1, k_t.shape[-1] + 1, device=device)
        img_pts = img_pts * (torch.ones_like(r2) + (k_t * r2.pow(p)).sum(-1, keepdim=True))
        img_pts_h = torch.cat([img_pts, torch.ones_like(img_pts[:, :1])], dim=-1)
        img_pts = (K_t @ img_pts_h.unsqueeze(-1)).squeeze(-1)[:, :2]
        loss = torch.nn.functional.mse_loss(img_pts, pts_2d)
        loss.backward()
        return loss

    optimizer = optim.LBFGS([t_param], line_search_fn="strong_wolfe")
    for _ in range(10):
        optimizer.step(closure)
        with torch.no_grad():
            t_param.copy_(torch.clamp(t_param, lower_bounds, upper_bounds))

    traj_3d = t_param.detach().cpu().numpy()
    predictions[valid] = predictions[valid] + traj_3d[:, None, :]


def package_submission(
    solutions: dict[str, np.ndarray],
    split: str,
    output_dir: Path,
) -> Path:
    """Package predictions into a Codabench submission ZIP.

    Args:
        solutions: Dict mapping sequence_name → (N_persons, N_frames, 15, 3) float32.
        split: "val" or "test".
        output_dir: Directory for output files.

    Returns:
        Path to the generated ZIP file.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    npz_path = output_dir / f"submission_{split}.npz"
    zip_path = output_dir / f"submission_{split}.zip"

    np.savez_compressed(npz_path, **solutions)

    with zipfile.ZipFile(zip_path, "w") as zipf:
        zipf.write(npz_path, arcname="submission.npz")
    npz_path.unlink()

    return zip_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate Codabench submission for FIFA Skeletal Tracking",
    )
    parser.add_argument(
        "--split", nargs="+", required=True, choices=["val", "test"],
        help="Split(s) to generate submission for",
    )
    parser.add_argument(
        "--sequence", nargs="*", default=None,
        help="Specific sequence(s) to process (default: all in split)",
    )
    parser.add_argument(
        "--no-finetune", action="store_true",
        help="Skip reprojection fine-tuning (faster, CPU-only)",
    )
    parser.add_argument(
        "--refine-interval", type=int, default=1,
        help="Max camera refinement interval (default: 1)",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=PROJECT_ROOT / "outputs",
        help="Output directory (default: outputs/)",
    )
    args = parser.parse_args()

    for split in args.split:
        print(f"\n{'=' * 70}")
        print(f"Generating submission for {split} split")
        print(f"{'=' * 70}")

        # Determine sequences
        if args.sequence:
            sequences = args.sequence
        else:
            seq_file = DATA_DIR / f"sequences_{split}.txt"
            sequences = load_sequences(seq_file)

        print(f"Sequences ({len(sequences)}): {sequences}")

        solutions = {}
        for seq in sequences:
            print(f"\nProcessing {seq}...")
            try:
                pred = process_sequence(
                    seq, split,
                    finetune=not args.no_finetune,
                    refine_interval_max=args.refine_interval,
                )
                solutions[seq] = pred
                n_valid = (~np.isnan(pred).any(axis=(-1, -2))).sum()
                print(f"  Shape: {pred.shape}, valid person-frames: {n_valid}")
            except Exception as e:
                print(f"  [ERROR] {seq}: {e}")
                import traceback
                traceback.print_exc()

        if not solutions:
            print(f"\n[ERROR] No sequences processed for {split}")
            continue

        # Verify all sequences are present
        seq_file = DATA_DIR / f"sequences_{split}.txt"
        required = load_sequences(seq_file)
        missing = [s for s in required if s not in solutions]
        if missing:
            print(f"\n[WARN] Missing sequences: {missing}")
            print("Submission may be rejected by Codabench.")

        # Package
        zip_path = package_submission(solutions, split, args.output_dir)
        print(f"\nSubmission ready: {zip_path}")
        print(f"  Size: {zip_path.stat().st_size / 1024:.1f} KB")
        print(f"  Upload to: https://www.codabench.org/competitions/5767/")


if __name__ == "__main__":
    main()
