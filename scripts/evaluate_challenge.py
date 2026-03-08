#!/usr/bin/env python
"""Evaluate 3D pose predictions using Codabench metrics (MPJPE).

Usage:
    python scripts/evaluate_challenge.py --sequence ARG_CRO_220001 --split train --mode sanity
    python scripts/evaluate_challenge.py --sequence ARG_CRO_220001 --split train --mode roundtrip
    python scripts/evaluate_challenge.py --sequence ARG_CRO_220001 ARG_CRO_220954 ARG_CRO_221101 --split train --mode roundtrip

Modes:
    sanity:    predictions = GT (expect MPJPE = 0)
    roundtrip: GT 3D -> project to 2D -> lift back to 3D via ray-casting
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.stage import EvaluationStage


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate 3D pose using Codabench MPJPE metrics",
    )
    parser.add_argument(
        "--sequence", nargs="+", required=True,
        help="Sequence name(s), e.g. ARG_CRO_220001",
    )
    parser.add_argument(
        "--split", default="train", choices=["train", "val", "test"],
        help="Data split (default: train)",
    )
    parser.add_argument(
        "--mode", default="sanity", choices=["sanity", "roundtrip"],
        help="Evaluation mode (default: sanity)",
    )
    args = parser.parse_args()

    stage = EvaluationStage()

    print(f"{'=' * 70}")
    print(f"FIFA Skeletal Tracking — Challenge Evaluation")
    print(f"Mode: {args.mode} | Split: {args.split}")
    print(f"Sequences: {args.sequence}")
    print(f"{'=' * 70}")

    results = stage.run_batch(args.sequence, args.split, args.mode)

    # Print summary
    print(f"\n{'=' * 70}")
    print("RESULTS SUMMARY")
    print(f"{'=' * 70}")

    for result in results:
        print(f"\n--- {result.sequence} ---")
        if result.pose_metrics is not None:
            print(stage.pose_service.summary(result.pose_metrics))
        else:
            print("  No pose metrics available.")

    # Aggregate if multiple sequences
    if len(results) > 1:
        valid_results = [r for r in results if r.pose_metrics is not None]
        if valid_results:
            avg_global = sum(r.pose_metrics.global_mpjpe for r in valid_results) / len(valid_results)
            avg_local = sum(r.pose_metrics.local_mpjpe for r in valid_results) / len(valid_results)
            avg_total = avg_global + 5.0 * avg_local
            print(f"\n--- AGGREGATE ({len(valid_results)} sequences) ---")
            print(f"Avg Global MPJPE: {avg_global:.4f} m")
            print(f"Avg Local MPJPE:  {avg_local:.4f} m")
            print(f"Avg Total Score:  {avg_total:.4f}")

    # Save results
    for result in results:
        if result.pose_metrics is None:
            continue
        out_dir = PROJECT_ROOT / "outputs" / "evaluation" / result.sequence
        out_dir.mkdir(parents=True, exist_ok=True)
        metrics_path = out_dir / "challenge_metrics.json"

        output = {
            "sequence": result.sequence,
            "split": result.split,
            "mode": args.mode,
            "pose_metrics": asdict(result.pose_metrics),
        }
        with open(metrics_path, "w") as f:
            json.dump(output, f, indent=2)
        print(f"\nSaved: {metrics_path}")

    # Leaderboard reference
    print(f"\n{'=' * 70}")
    print("Codabench Leaderboard Reference (1st place):")
    print("  Total=1.03, Global=0.58, Local=0.09")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()
