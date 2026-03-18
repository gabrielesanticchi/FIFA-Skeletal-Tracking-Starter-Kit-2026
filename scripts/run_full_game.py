#!/usr/bin/env python
"""Run the full-game PnP inference pipeline on FIFA Skeletal Tracking data.

Uses PnP-based 3D lifting instead of independent ray-casting:
the camera-relative 3D skeleton is treated as a rigid shape and placed
in world space via cv2.solvePnP, where all joints vote together.

Usage:
    # Single sequence (quick test)
    python scripts/run_full_game.py --split val --sequence ARG_CRO_225412

    # All val sequences
    python scripts/run_full_game.py --split val

    # Both splits for Codabench submission
    python scripts/run_full_game.py --split val test

    # Fast mode: skip fine-tuning and smoothing
    python scripts/run_full_game.py --split val --no-finetune --no-smooth

    # Compare PnP vs baseline ray-casting
    python scripts/run_full_game.py --split val --sequence ARG_CRO_225412 --compare

    # Custom output directory (overrides timestamped default)
    python scripts/run_full_game.py --split val --output-dir outputs/my_experiment
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from full_game.pipeline import FullGamePipeline


def _make_output_dir(base: Path | None) -> Path:
    """Create a timestamped output directory: outputs/YYYYMMDD_HHMMSS/full_game."""
    if base is not None:
        return base
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return PROJECT_ROOT / "outputs" / timestamp / "full_game"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Full-game PnP inference for FIFA Skeletal Tracking",
    )
    parser.add_argument(
        "--split", nargs="+", required=True, choices=["val", "test"],
        help="Split(s) to process",
    )
    parser.add_argument(
        "--sequence", nargs="*", default=None,
        help="Specific sequence(s) (default: all in split)",
    )
    parser.add_argument(
        "--no-finetune", action="store_true",
        help="Skip reprojection fine-tuning",
    )
    parser.add_argument(
        "--no-smooth", action="store_true",
        help="Skip trajectory smoothing",
    )
    parser.add_argument(
        "--no-ground-constraint", action="store_true",
        help="Disable ground-plane constraint on feet",
    )
    parser.add_argument(
        "--no-ransac", action="store_true",
        help="Use plain solvePnP instead of RANSAC variant",
    )
    parser.add_argument(
        "--min-joints", type=int, default=6,
        help="Minimum visible joints to attempt PnP (default: 6)",
    )
    parser.add_argument(
        "--ransac-threshold", type=float, default=10.0,
        help="RANSAC reprojection threshold in pixels (default: 10.0)",
    )
    parser.add_argument(
        "--refine-interval", type=int, default=1,
        help="Camera refinement interval cap (default: 1)",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=None,
        help="Output directory (default: outputs/YYYYMMDD_HHMMSS/full_game/)",
    )
    parser.add_argument(
        "--compare", action="store_true",
        help="Also run baseline ray-casting and compare metrics",
    )
    args = parser.parse_args()

    output_dir = _make_output_dir(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {output_dir}")

    pipeline = FullGamePipeline(
        use_ground_constraint=not args.no_ground_constraint,
        use_ransac=not args.no_ransac,
        min_visible_joints=args.min_joints,
        finetune=not args.no_finetune,
        smooth=not args.no_smooth,
        refine_interval_max=args.refine_interval,
        ransac_threshold=args.ransac_threshold,
    )

    for split in args.split:
        solutions = pipeline.run(
            split=split,
            sequences=args.sequence,
        )

        if not solutions:
            print(f"\n[ERROR] No sequences processed for {split}")
            continue

        # Package submission
        zip_path = FullGamePipeline.package_submission(
            solutions, split, output_dir,
        )
        print(f"\nSubmission ready: {zip_path}")
        print(f"  Size: {zip_path.stat().st_size / 1024:.1f} KB")
        print(f"  Upload to: https://www.codabench.org/competitions/5767/")

        # Save per-sequence NPZ for inspection
        for seq_name, pred in solutions.items():
            seq_path = output_dir / split / f"{seq_name}.npy"
            seq_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(seq_path, pred)
            print(f"  Saved: {seq_path}")

        # Print summary statistics
        _print_summary(solutions, split)

        # Optional baseline comparison
        if args.compare:
            _compare_with_baseline(solutions, split, args)


def _print_summary(solutions: dict[str, np.ndarray], split: str) -> None:
    """Print summary statistics for the processed sequences."""
    print(f"\n{'=' * 50}")
    print(f"Summary: {split} split")
    print(f"{'=' * 50}")
    for seq_name, pred in solutions.items():
        valid = ~np.isnan(pred).any(axis=(-1, -2))
        n_valid = int(valid.sum())
        n_persons, n_frames = pred.shape[:2]

        # Compute Z statistics for valid predictions
        z_vals = pred[valid, :, 2]
        z_mean = np.nanmean(z_vals)
        z_min = np.nanmin(z_vals)
        z_max = np.nanmax(z_vals)

        print(f"  {seq_name}: {n_persons}p x {n_frames}f, "
              f"valid={n_valid}, "
              f"Z: mean={z_mean:.2f} min={z_min:.2f} max={z_max:.2f}")


def _compare_with_baseline(
    pnp_solutions: dict[str, np.ndarray],
    split: str,
    args: argparse.Namespace,
) -> None:
    """Run baseline ray-casting and compare with PnP results."""
    try:
        from scripts.generate_submission import process_sequence as baseline_process
    except ImportError:
        print("\n[WARN] Cannot import baseline for comparison")
        return

    print(f"\n{'=' * 50}")
    print("Baseline comparison (ray-casting vs PnP)")
    print(f"{'=' * 50}")

    for seq_name, pnp_pred in pnp_solutions.items():
        try:
            baseline_pred = baseline_process(
                seq_name, split,
                finetune=not args.no_finetune,
                refine_interval_max=args.refine_interval,
            )

            # Compare valid predictions
            both_valid = (
                ~np.isnan(pnp_pred).any(axis=(-1, -2))
                & ~np.isnan(baseline_pred).any(axis=(-1, -2))
            )

            if both_valid.any():
                diff = np.linalg.norm(
                    pnp_pred[both_valid] - baseline_pred[both_valid],
                    axis=-1,
                )
                print(f"  {seq_name}: mean diff={np.mean(diff):.3f}m, "
                      f"median={np.median(diff):.3f}m, "
                      f"max={np.max(diff):.3f}m")
            else:
                print(f"  {seq_name}: no overlapping valid frames")
        except Exception as e:
            print(f"  {seq_name}: baseline failed: {e}")


if __name__ == "__main__":
    main()
