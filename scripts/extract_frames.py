#!/usr/bin/env python
"""Extract frames from FIFA MP4 videos into VISIO-compatible directory structure.

Usage:
    # Single sequence
    python scripts/extract_frames.py --sequence ARG_CRO_220001 --split train

    # All sequences in a split
    python scripts/extract_frames.py --split train --all

    # Multiple specific sequences
    python scripts/extract_frames.py --sequence ARG_CRO_220001 ARG_FRA_180702 --split train
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"


def extract_frames(
    video_path: Path,
    output_dir: Path,
    frame_stride: int = 1,
) -> int:
    """Extract frames from video to VISIO-compatible directory.

    Args:
        video_path: Path to MP4 video.
        output_dir: Output directory (frames saved as output_dir/img1/000001.jpg).
        frame_stride: Extract every Nth frame (1 = all frames).

    Returns:
        Number of frames extracted.
    """
    img_dir = output_dir / "img1"
    img_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print(f"  Video: {total_frames} frames, {fps:.1f} FPS, {width}x{height}")

    extracted = 0
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % frame_stride == 0:
            # VISIO expects 1-indexed filenames: 000001.jpg, 000002.jpg, ...
            out_path = img_dir / f"{extracted + 1:06d}.jpg"
            cv2.imwrite(str(out_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            extracted += 1

        frame_idx += 1

    cap.release()
    print(f"  Extracted {extracted} frames → {img_dir}")
    return extracted


def get_sequences(split: str, sequences: list[str] | None = None) -> list[str]:
    """Get list of sequences to process.

    Args:
        split: Data split ('train', 'val', 'test').
        sequences: Specific sequences to process (None = all in split).

    Returns:
        List of sequence names.
    """
    if sequences:
        return sequences

    # Read from sequences file
    if split == "train":
        seq_file = DATA_DIR / "sequences_train_2025.txt"
    elif split == "val":
        seq_file = DATA_DIR / "sequences_val.txt"
    elif split == "test":
        seq_file = DATA_DIR / "sequences_test.txt"
    else:
        raise ValueError(f"Unknown split: {split}")

    if not seq_file.exists():
        raise FileNotFoundError(f"Sequences file not found: {seq_file}")

    return [line.strip() for line in seq_file.read_text().splitlines() if line.strip()]


def main():
    parser = argparse.ArgumentParser(description="Extract frames from FIFA videos")
    parser.add_argument(
        "--split",
        required=True,
        choices=["train", "val", "test"],
        help="Data split to process",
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
        help="Process all sequences in the split",
    )
    parser.add_argument(
        "--frame-stride",
        type=int,
        default=1,
        help="Extract every Nth frame (default: 1 = all)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Override output directory (default: data/images/{split}/{seq}/)",
    )
    args = parser.parse_args()

    if not args.sequence and not args.all:
        parser.error("Either --sequence or --all must be specified")

    sequences = get_sequences(args.split, args.sequence)
    print(f"Processing {len(sequences)} sequence(s) from {args.split} split\n")

    for seq_name in sequences:
        video_path = DATA_DIR / "videos" / args.split / f"{seq_name}.mp4"
        if not video_path.exists():
            print(f"[SKIP] Video not found: {video_path}")
            continue

        if args.output_dir:
            out_dir = args.output_dir / seq_name
        else:
            out_dir = DATA_DIR / "images" / args.split / seq_name

        # Skip if already extracted
        img_dir = out_dir / "img1"
        if img_dir.exists() and any(img_dir.glob("*.jpg")):
            n_existing = len(list(img_dir.glob("*.jpg")))
            print(f"[SKIP] {seq_name}: {n_existing} frames already extracted")
            continue

        print(f"[EXTRACT] {seq_name}")
        extract_frames(video_path, out_dir, args.frame_stride)
        print()

    print("Done.")


if __name__ == "__main__":
    main()
