#!/usr/bin/env python
"""Run VISIO tracking pipeline on FIFA challenge sequences.

Adapter script that:
1. Points the VISIO pipeline at pre-extracted FIFA frames
2. Runs Detection → Tracking → Calibration → Pose
3. Saves JSON results for downstream evaluation

IMPORTANT: This script must be run using the VISIO tracking venv, not the FIFA project venv.

Usage:
    # Single sequence (must extract frames first with FIFA .venv)
    source .venv/bin/activate && python scripts/extract_frames.py --sequence ARG_CRO_220001 --split train

    # Run pipeline with VISIO tracking venv
    source /Users/soccerment/Desktop/VISIO/visio-tracking/.venv/bin/activate
    cd /Users/soccerment/Desktop/VISIO/FIFA-Skeletal-Tracking-Starter-Kit-2026
    python scripts/run_visio_on_fifa.py --sequence ARG_CRO_220001 --split train

    # Multiple sequences
    python scripts/run_visio_on_fifa.py --sequence ARG_CRO_220001 ARG_FRA_180702 --split train
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
VISIO_TRACKING_ROOT = Path("/Users/soccerment/Desktop/VISIO/visio-tracking")

# Add VISIO tracking to sys.path so we can import its modules
sys.path.insert(0, str(VISIO_TRACKING_ROOT))

from src.config.yaml_loader import load_pipeline_config
from src.config.pipeline_config import PipelineConfig, LoggingConfig
from src.pipeline.orchestrator import Pipeline


def run_sequence(seq_name: str, split: str, config_path: Path, device: str | None = None) -> dict | None:
    """Run VISIO pipeline on a single FIFA sequence.

    Args:
        seq_name: Sequence name (e.g., 'ARG_CRO_220001').
        split: Data split ('train', 'val', 'test').
        config_path: Path to VISIO FIFA YAML config.
        device: Override device ('cpu', 'cuda', 'mps').

    Returns:
        Pipeline summary dict, or None if skipped/failed.
    """
    frames_dir = PROJECT_ROOT / "data" / "images" / split
    img_dir = frames_dir / seq_name / "img1"

    if not img_dir.exists() or not any(img_dir.glob("*.jpg")):
        print(f"[SKIP] No extracted frames at {img_dir}")
        print(f"       Run: python scripts/extract_frames.py --sequence {seq_name} --split {split}")
        return None

    n_frames = len(list(img_dir.glob("*.jpg")))
    print(f"\n{'=' * 80}")
    print(f"Running VISIO pipeline on {seq_name} ({n_frames} frames)")
    print(f"{'=' * 80}")

    # Load base config
    configs = load_pipeline_config(config_path)

    # Override data paths for this sequence
    configs['data_config'].data_dir = frames_dir
    configs['data_config'].output_dir = PROJECT_ROOT / "outputs" / "visio_results" / split

    # Override device if specified
    if device:
        if configs['detector_config']:
            configs['detector_config'].device = device
        if configs['calibration_config']:
            configs['calibration_config'].device = device
        if configs['pose_config']:
            configs['pose_config'].device = device

    # Fix calibration checkpoint paths relative to VISIO tracking root
    if configs['calibration_config']:
        calib = configs['calibration_config']
        if not calib.checkpoint_kp.is_absolute():
            calib.checkpoint_kp = VISIO_TRACKING_ROOT / calib.checkpoint_kp
        if not calib.checkpoint_l.is_absolute():
            calib.checkpoint_l = VISIO_TRACKING_ROOT / calib.checkpoint_l

    # Fix pose paths relative to VISIO tracking root
    if configs['pose_config']:
        pose = configs['pose_config']
        if not pose.bmp_repo_path.is_absolute():
            pose.bmp_repo_path = VISIO_TRACKING_ROOT / pose.bmp_repo_path

    # Build stages list
    stages = ['detection']
    if configs['enable_tracking']:
        stages.append('tracking')
    if configs['enable_calibration']:
        stages.append('calibration')
    if configs['enable_pose']:
        stages.append('pose')

    # Build logging config
    logging_config_dict = configs.get('logging', {})
    logging_config = LoggingConfig(
        log_level=logging_config_dict.get('level', 'INFO'),
        log_to_file=logging_config_dict.get('log_to_file', True),
    )

    # Build pipeline config
    pipeline_config = PipelineConfig(
        stages=stages,
        detector_config=configs['detector_config'],
        tracker_config=configs['tracker_config'],
        calibration_config=configs['calibration_config'],
        pose_config=configs['pose_config'],
        data_config=configs['data_config'],
        output_config=configs['output_config'],
        logging_config=logging_config,
        experiment_name=configs['experiment'].get('name', 'fifa_eval'),
        parallel_calibration_pose=configs.get('parallel_calibration_pose', False),
    )

    # Validate
    pipeline_config.validate()

    # Run
    pipeline = Pipeline(pipeline_config)
    summary = pipeline.run(clip_name=seq_name)

    print(f"\nCompleted {seq_name}:")
    print(f"  Frames: {summary['statistics']['total_frames']}")
    print(f"  Detections: {summary['statistics']['total_detections']}")
    print(f"  Avg det/frame: {summary['statistics']['avg_detections_per_frame']:.1f}")
    for out_type, path in summary['output_paths'].items():
        print(f"  Output ({out_type}): {path}")

    return summary


def get_sequences(split: str, sequences: list[str] | None = None) -> list[str]:
    """Get list of sequences to process."""
    if sequences:
        return sequences

    data_dir = PROJECT_ROOT / "data"
    if split == "train":
        seq_file = data_dir / "sequences_train_2025.txt"
    elif split == "val":
        seq_file = data_dir / "sequences_val.txt"
    elif split == "test":
        seq_file = data_dir / "sequences_test.txt"
    else:
        raise ValueError(f"Unknown split: {split}")

    return [line.strip() for line in seq_file.read_text().splitlines() if line.strip()]


def main():
    parser = argparse.ArgumentParser(
        description="Run VISIO tracking pipeline on FIFA challenge sequences"
    )
    parser.add_argument(
        "--split",
        required=True,
        choices=["train", "val", "test"],
        help="Data split",
    )
    parser.add_argument(
        "--sequence",
        nargs="+",
        default=None,
        help="Specific sequence name(s). If omitted with --all, processes all.",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Process all sequences with extracted frames",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "visio_fifa.yaml",
        help="Path to VISIO FIFA config YAML",
    )
    parser.add_argument(
        "--device",
        default=None,
        choices=["cpu", "cuda", "mps"],
        help="Override compute device for all models",
    )
    args = parser.parse_args()

    if not args.sequence and not args.all:
        parser.error("Either --sequence or --all must be specified")

    sequences = get_sequences(args.split, args.sequence)
    print(f"Will process {len(sequences)} sequence(s) from {args.split} split")
    print(f"Config: {args.config}")
    print(f"Device: {args.device or 'from config'}")

    results = {}
    for seq_name in sequences:
        try:
            summary = run_sequence(seq_name, args.split, args.config, args.device)
            if summary:
                results[seq_name] = summary
        except Exception as e:
            print(f"\n[ERROR] {seq_name}: {e}")
            import traceback
            traceback.print_exc()
            continue

    print(f"\n{'=' * 80}")
    print(f"BATCH SUMMARY: {len(results)}/{len(sequences)} sequences completed")
    print(f"{'=' * 80}")
    for seq_name, summary in results.items():
        timing = summary.get('timing', {})
        total = timing.get('total_pipeline', 0)
        minutes = int(total // 60)
        seconds = total % 60
        time_str = f"{minutes}m {seconds:.1f}s" if minutes > 0 else f"{seconds:.1f}s"
        print(f"  {seq_name}: {summary['statistics']['total_frames']} frames, "
              f"{summary['statistics']['total_detections']} dets, {time_str}")


if __name__ == "__main__":
    main()
