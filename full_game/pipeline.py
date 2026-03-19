"""Full-game inference pipeline for FIFA Skeletal Tracking Challenge.

Orchestrates the complete workflow:
1. Load data (videos, cameras, pre-computed 2D/3D skeletons or run model)
2. Track camera pose across frames (optical flow from frame-0 extrinsics)
3. Lift 2D+3D skeletons to world coordinates via PnP
4. (Optional) Refine via reprojection minimization
5. Smooth trajectories
6. Package into submission format
"""

from __future__ import annotations

import sys
import zipfile
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.constants import OPENPOSE_TO_OURS
# PnPLifter lives in visio-tracking; add its path if needed
import sys as _sys
from pathlib import Path as _Path
_VT = _Path(__file__).resolve().parents[1].parent / 'visio-tracking'
if _VT.exists() and str(_VT) not in _sys.path:
    _sys.path.insert(0, str(_VT))
from src.models.camera_pose.pnp_lifter import PnPLifter
from lib.camera_tracker import CameraTracker, CameraTrackerOptions
from lib.postprocess import smoothen

DATA_DIR = PROJECT_ROOT / "data"


class FullGamePipeline:
    """End-to-end inference pipeline using PnP-based 3D lifting.

    Args:
        use_ground_constraint: Apply ground-plane constraint after PnP.
        use_ransac: Use RANSAC variant of PnP for outlier robustness.
        min_visible_joints: Minimum non-NaN joints to attempt PnP.
        finetune: Refine mid-hip translation via reprojection minimization.
        smooth: Apply trajectory smoothing.
        refine_interval_max: Camera refinement interval cap.
        ransac_threshold: RANSAC reprojection threshold in pixels.
    """

    def __init__(
        self,
        use_ground_constraint: bool = True,
        use_ransac: bool = True,
        min_visible_joints: int = 6,
        finetune: bool = True,
        smooth: bool = True,
        refine_interval_max: int = 1,
        ransac_threshold: float = 10.0,
    ):
        self.lifter = PnPLifter(
            min_visible_joints=min_visible_joints,
            use_ransac=use_ransac,
            ransac_reprojection_threshold=ransac_threshold,
        )
        self.use_ground_constraint = use_ground_constraint
        self.finetune = finetune
        self.smooth = smooth
        self.refine_interval_max = refine_interval_max

    def process_sequence(
        self,
        sequence: str,
        split: str,
        data_dir: Optional[Path] = None,
    ) -> np.ndarray:
        """Process a single sequence through the full pipeline.

        Args:
            sequence: Sequence name (e.g. ARG_CRO_225412).
            split: Data split (val/test).
            data_dir: Override data directory (default: project data/).

        Returns:
            (N_persons, N_frames, 15, 3) float32 in world coordinates.
        """
        data_dir = data_dir or DATA_DIR

        # --- 1. Load data ---
        cameras = dict(np.load(data_dir / "cameras" / split / f"{sequence}.npz"))
        boxes = np.load(data_dir / "boxes" / split / f"{sequence}.npy")
        skel_2d = np.load(data_dir / "skel_2d" / split / f"{sequence}.npy")
        skel_3d = np.load(data_dir / "skel_3d" / split / f"{sequence}.npy")
        video_path = data_dir / "videos" / split / f"{sequence}.mp4"

        # Select the 15 submission keypoints from 25 OpenPose
        skel_2d = skel_2d[:, :, OPENPOSE_TO_OURS]
        skel_3d = skel_3d[:, :, OPENPOSE_TO_OURS]

        NUM_FRAMES, NUM_PERSONS, _, _ = skel_2d.shape
        predictions = np.full(
            (NUM_PERSONS, NUM_FRAMES, 15, 3), np.nan, dtype=np.float64,
        )

        pitch_points = np.loadtxt(data_dir / "pitch_points.txt")

        # --- 2. Camera tracking ---
        refine_interval = np.clip(
            NUM_FRAMES // 500, a_min=1, a_max=self.refine_interval_max,
        )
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

        Rt_list: list[tuple[np.ndarray, np.ndarray]] = []
        pnp_stats = {"success": 0, "fail": 0, "skip": 0}
        reproj_errors: list[float] = []

        # --- 3. Frame-by-frame processing ---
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
            R_cam = state.R.copy()
            t_cam = state.t.copy()
            Rt_list.append((R_cam, t_cam))

            yaw, pitch_angle, roll = state.get_ypr()
            pbar.set_postfix_str(
                f"yaw={yaw:.1f} pitch={pitch_angle:.1f} "
                f"pnp_ok={pnp_stats['success']}",
            )

            K = cameras["K"][frame_idx]
            dist = cameras["k"][frame_idx]

            for person in range(NUM_PERSONS):
                box = boxes[frame_idx, person]
                if np.isnan(box).any():
                    pnp_stats["skip"] += 1
                    continue

                s2d = skel_2d[frame_idx, person]  # (15, 2)
                s3d = skel_3d[frame_idx, person]  # (15, 3)

                # PnP-based lifting
                if self.use_ground_constraint:
                    result = self.lifter.lift_skeleton_with_ground_constraint(
                        s2d, s3d, K, dist, R_cam, t_cam,
                    )
                else:
                    result = self.lifter.lift_skeleton(
                        s2d, s3d, K, dist, R_cam, t_cam,
                    )

                if result.success:
                    predictions[person, frame_idx] = result.world_keypoints
                    pnp_stats["success"] += 1
                    reproj_errors.append(result.reprojection_error)
                else:
                    pnp_stats["fail"] += 1

        video.release()

        # --- Stats ---
        total = pnp_stats["success"] + pnp_stats["fail"]
        if total > 0:
            success_rate = pnp_stats["success"] / total * 100
            mean_reproj = np.mean(reproj_errors) if reproj_errors else float("nan")
            print(f"  PnP stats: {pnp_stats['success']}/{total} succeeded "
                  f"({success_rate:.1f}%), mean reproj err: {mean_reproj:.2f}px")

        # --- 4. Reprojection fine-tuning ---
        if self.finetune:
            self._finetune_translation(
                predictions, skel_2d, cameras, Rt_list, boxes, NUM_PERSONS,
            )

        # --- 5. Smoothing ---
        if self.smooth:
            for person in range(NUM_PERSONS):
                predictions[person] = smoothen(predictions[person])

        return predictions.astype(np.float32)

    def _finetune_translation(
        self,
        predictions: np.ndarray,
        skel_2d: np.ndarray,
        cameras: dict,
        Rt_list: list[tuple[np.ndarray, np.ndarray]],
        boxes: np.ndarray,
        num_persons: int,
    ) -> None:
        """Fine-tune mid-hip translation via reprojection minimization.

        Same LBFGS approach as the baseline, applied as a refinement step
        after PnP gives the initial placement.
        """
        try:
            import torch
            import torch.optim as optim
        except ImportError:
            print("  [WARN] torch not available, skipping reprojection fine-tuning")
            return

        mid_hip_3d = predictions[..., [7, 8], :].mean(axis=-2, keepdims=False)
        mid_hip_2d = skel_2d[..., [7, 8], :].mean(axis=-2, keepdims=False)
        mid_hip_2d = mid_hip_2d.transpose(1, 0, 2)

        R_arr = np.array([rt[0] for rt in Rt_list])
        t_arr = np.array([rt[1] for rt in Rt_list])
        C_arr = (-t_arr[:, None] @ R_arr).squeeze(1)

        camera_params = {
            "K": cameras["K"][None].repeat(num_persons, axis=0),
            "R": R_arr[None].repeat(num_persons, axis=0),
            "C": C_arr[None].repeat(num_persons, axis=0),
            "k": cameras["k"][None, ..., :2].repeat(num_persons, axis=0),
        }
        valid = ~np.isnan(boxes).any(axis=-1).transpose(1, 0)
        # Also require valid predictions
        valid = valid & ~np.isnan(mid_hip_3d).any(axis=-1)
        valid = valid & ~np.isnan(mid_hip_2d).any(axis=-1)

        if not valid.any():
            return

        device = "cuda" if torch.cuda.is_available() else "cpu"

        pts_3d = torch.tensor(mid_hip_3d[valid], dtype=torch.float32).to(device)
        pts_2d = torch.tensor(mid_hip_2d[valid], dtype=torch.float32).to(device)
        R_t = torch.tensor(camera_params["R"][valid], dtype=torch.float32).to(device)
        C_t = torch.tensor(camera_params["C"][valid], dtype=torch.float32).to(device)
        K_t = torch.tensor(camera_params["K"][valid], dtype=torch.float32).to(device)
        k_t = torch.tensor(camera_params["k"][valid], dtype=torch.float32).to(device)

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
            r2 = torch.clamp(
                r2, 0,
                0.5 / min(max(torch.abs(k_t).max().item(), 1.0), 1.0),
            )
            p = torch.arange(1, k_t.shape[-1] + 1, device=device)
            img_pts = img_pts * (
                torch.ones_like(r2) + (k_t * r2.pow(p)).sum(-1, keepdim=True)
            )
            img_pts_h = torch.cat(
                [img_pts, torch.ones_like(img_pts[:, :1])], dim=-1,
            )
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

    def run(
        self,
        split: str,
        sequences: Optional[list[str]] = None,
        output_dir: Optional[Path] = None,
    ) -> dict[str, np.ndarray]:
        """Run pipeline on all sequences in a split.

        Args:
            split: "val" or "test".
            sequences: Specific sequences (default: all in split).
            output_dir: Where to save outputs (default: outputs/).

        Returns:
            Dict mapping sequence_name -> (N_persons, N_frames, 15, 3).
        """
        if sequences is None:
            seq_file = DATA_DIR / f"sequences_{split}.txt"
            with open(seq_file) as f:
                sequences = [
                    s.strip() for s in f.read().splitlines()
                    if s.strip() and not s.startswith("#")
                ]

        print(f"\n{'=' * 70}")
        print(f"Full-game PnP pipeline: {split} split ({len(sequences)} sequences)")
        print(f"{'=' * 70}")

        solutions: dict[str, np.ndarray] = {}
        for seq in sequences:
            print(f"\nProcessing {seq}...")
            try:
                pred = self.process_sequence(seq, split)
                solutions[seq] = pred
                n_valid = (~np.isnan(pred).any(axis=(-1, -2))).sum()
                print(f"  Output shape: {pred.shape}, "
                      f"valid person-frames: {n_valid}")
            except Exception as e:
                print(f"  [ERROR] {seq}: {e}")
                import traceback
                traceback.print_exc()

        return solutions

    @staticmethod
    def package_submission(
        solutions: dict[str, np.ndarray],
        split: str,
        output_dir: Path,
    ) -> Path:
        """Package predictions into a Codabench submission ZIP.

        Args:
            solutions: Dict mapping sequence_name -> predictions array.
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
