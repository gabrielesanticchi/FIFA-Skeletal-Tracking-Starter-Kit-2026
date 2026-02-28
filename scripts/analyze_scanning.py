#!/usr/bin/env python
"""Scanning analysis: extract head yaw and detect scan events from SMPL poses.

Computes trunk-relative head orientation (yaw) per player per frame,
detects discrete scanning events (rapid head turns), and outputs metrics + plots.

Usage:
    python scripts/analyze_scanning.py --sequence ARG_CRO_220001 --split train
    python scripts/analyze_scanning.py --sequence ARG_CRO_220001 --split train --player 5
    python scripts/analyze_scanning.py --sequence ARG_CRO_220001 --split train --fps 50
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import torch
from scipy.signal import find_peaks, savgol_filter
from smplx.lbs import batch_rigid_transform

# ---------------------------------------------------------------------------
# Constants (reused from visualize_bbox_comparison.py)
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

SMPL_PARENTS = torch.tensor(
    [0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21],
    dtype=torch.long,
)

# X-negated rest-pose joints for FIFA convention
SMPL_REST_JOINTS = np.array([
    [ 0.000,  0.000,  0.000],  # 0:  pelvis
    [ 0.083, -0.091,  0.007],  # 1:  L_hip
    [-0.083, -0.091,  0.007],  # 2:  R_hip
    [ 0.000,  0.063, -0.028],  # 3:  spine1
    [ 0.087, -0.465, -0.004],  # 4:  L_knee
    [-0.087, -0.465, -0.004],  # 5:  R_knee
    [ 0.000,  0.141, -0.022],  # 6:  spine2
    [ 0.083, -0.849, -0.016],  # 7:  L_ankle
    [-0.083, -0.849, -0.016],  # 8:  R_ankle
    [ 0.000,  0.239,  0.003],  # 9:  spine3
    [ 0.083, -0.896,  0.098],  # 10: L_foot
    [-0.083, -0.896,  0.098],  # 11: R_foot
    [ 0.000,  0.337, -0.017],  # 12: neck
    [ 0.059,  0.303,  0.005],  # 13: L_collar
    [-0.059,  0.303,  0.005],  # 14: R_collar
    [ 0.000,  0.451,  0.020],  # 15: head
    [ 0.182,  0.308, -0.016],  # 16: L_shoulder
    [-0.182,  0.308, -0.016],  # 17: R_shoulder
    [ 0.434,  0.305, -0.024],  # 18: L_elbow
    [-0.434,  0.305, -0.024],  # 19: R_elbow
    [ 0.670,  0.306, -0.010],  # 20: L_wrist
    [-0.670,  0.306, -0.010],  # 21: R_wrist
    [ 0.722,  0.305,  0.020],  # 22: L_hand
    [-0.722,  0.305,  0.020],  # 23: R_hand
], dtype=np.float32)

# SMPL joint indices
JOINT_SPINE3 = 9
JOINT_NECK = 12
JOINT_HEAD = 15

# Scanning detection parameters
SCAN_MIN_AMPLITUDE_DEG = 15.0   # minimum yaw excursion to count as a scan
SCAN_MIN_PROMINENCE_DEG = 10.0  # minimum prominence for peak detection
SCAN_SMOOTHING_WINDOW = 11      # Savitzky-Golay window (frames), ~0.22s at 50 FPS
SCAN_SMOOTHING_ORDER = 3        # polynomial order for Savitzky-Golay


# ---------------------------------------------------------------------------
# Forward kinematics with rotation output
# ---------------------------------------------------------------------------

def rodrigues_rotation(axis_angle: np.ndarray) -> np.ndarray:
    """Convert axis-angle (3,) to rotation matrix (3,3)."""
    if np.allclose(axis_angle, 0):
        return np.eye(3)
    angle = np.linalg.norm(axis_angle)
    if angle == 0:
        return np.eye(3)
    axis = axis_angle / angle
    c, s = np.cos(angle), np.sin(angle)
    K = np.array([[0, -axis[2], axis[1]],
                  [axis[2], 0, -axis[0]],
                  [-axis[1], axis[0], 0]])
    return np.eye(3) + s * K + (1 - c) * (K @ K)


def smpl_fk_with_rotations(
    global_orient: np.ndarray,
    body_pose: np.ndarray,
    transl: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute SMPL joint positions AND world rotation matrices.

    Args:
        global_orient: (3,) axis-angle global rotation.
        body_pose: (69,) = 23 joints x 3 axis-angle.
        transl: (3,) root translation in world coords.

    Returns:
        joints_3d: (24, 3) joint positions in world coordinates.
        world_rotations: (24, 3, 3) rotation matrix per joint in world frame.
    """
    if np.any(np.isnan(transl)) or np.any(np.isinf(transl)):
        transl = np.zeros(3, dtype=np.float32)
    if np.any(np.isnan(global_orient)) or np.any(np.isinf(global_orient)):
        global_orient = np.zeros(3, dtype=np.float32)
    if np.any(np.isnan(body_pose)) or np.any(np.isinf(body_pose)):
        body_pose = np.zeros(69, dtype=np.float32)

    rot_mats = [rodrigues_rotation(global_orient)]
    for i in range(23):
        aa = body_pose[i * 3:(i + 1) * 3]
        rot_mats.append(rodrigues_rotation(aa))

    rot_mats_t = torch.tensor(np.array(rot_mats), dtype=torch.float32).unsqueeze(0)
    J_t = torch.tensor(SMPL_REST_JOINTS, dtype=torch.float32).unsqueeze(0)

    with torch.no_grad():
        posed_joints, A = batch_rigid_transform(rot_mats_t, J_t, SMPL_PARENTS)

    joints_3d = posed_joints[0].numpy() + transl
    world_rotations = A[0, :, :3, :3].numpy()  # (24, 3, 3)

    return joints_3d, world_rotations


def rotation_matrix_to_euler_ypr(R: np.ndarray) -> Tuple[float, float, float]:
    """Extract yaw, pitch, roll from a rotation matrix (ZYX convention).

    Returns:
        (yaw, pitch, roll) in radians.
        yaw = rotation about Z (vertical axis) — the horizontal scanning angle.
    """
    sy = np.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2)
    singular = sy < 1e-6

    if not singular:
        yaw = np.arctan2(R[1, 0], R[0, 0])
        pitch = np.arctan2(-R[2, 0], sy)
        roll = np.arctan2(R[2, 1], R[2, 2])
    else:
        yaw = np.arctan2(-R[1, 2], R[1, 1])
        pitch = np.arctan2(-R[2, 0], sy)
        roll = 0.0

    return yaw, pitch, roll


# ---------------------------------------------------------------------------
# Scanning computation
# ---------------------------------------------------------------------------

def compute_head_yaw_series(
    global_orient: np.ndarray,
    body_pose: np.ndarray,
    transl: np.ndarray,
    n_persons: int,
    n_frames: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute trunk-relative head yaw for all persons across all frames.

    Args:
        global_orient: (N_persons, N_frames, 3)
        body_pose: (N_persons, N_frames, 69)
        transl: (N_persons, N_frames, 3)
        n_persons: number of persons
        n_frames: number of frames

    Returns:
        yaw_deg: (N_persons, N_frames) head yaw in degrees (NaN if not visible)
        positions: (N_persons, N_frames, 2) pitch positions XY (NaN if not visible)
    """
    yaw_deg = np.full((n_persons, n_frames), np.nan)
    positions = np.full((n_persons, n_frames, 2), np.nan)

    for pid in range(n_persons):
        visible_count = 0
        for fid in range(n_frames):
            tr = transl[pid, fid]
            if np.any(np.isnan(tr)):
                continue

            _, world_rots = smpl_fk_with_rotations(
                global_orient[pid, fid],
                body_pose[pid, fid],
                tr,
            )

            # Trunk-relative head rotation
            R_trunk = world_rots[JOINT_SPINE3]
            R_head = world_rots[JOINT_HEAD]
            R_rel = R_trunk.T @ R_head

            yaw, _, _ = rotation_matrix_to_euler_ypr(R_rel)
            yaw_deg[pid, fid] = np.degrees(yaw)
            positions[pid, fid] = tr[:2]
            visible_count += 1

        if visible_count > 0:
            print(f"  Player {pid:2d}: {visible_count:5d} visible frames")

    return yaw_deg, positions


def detect_scan_events(
    yaw_series: np.ndarray,
    fps: int = 50,
    min_amplitude: float = SCAN_MIN_AMPLITUDE_DEG,
    min_prominence: float = SCAN_MIN_PROMINENCE_DEG,
) -> List[Dict]:
    """Detect discrete scanning events from a yaw time-series.

    Args:
        yaw_series: (N_frames,) yaw in degrees (may contain NaN).
        fps: video frame rate.
        min_amplitude: minimum peak-to-trough excursion in degrees.
        min_prominence: minimum prominence for peak detection.

    Returns:
        List of scan event dicts with keys:
            frame, amplitude_deg, direction ('left'/'right'), duration_ms
    """
    # Interpolate NaN gaps for smoothing
    valid = ~np.isnan(yaw_series)
    if valid.sum() < SCAN_SMOOTHING_WINDOW + 2:
        return []

    # Work on valid segments only
    yaw_clean = yaw_series.copy()
    # Linear interpolation of small NaN gaps
    nans = np.isnan(yaw_clean)
    if nans.any() and not nans.all():
        idx = np.arange(len(yaw_clean))
        yaw_clean[nans] = np.interp(idx[nans], idx[~nans], yaw_clean[~nans])

    # Smooth
    if len(yaw_clean) >= SCAN_SMOOTHING_WINDOW:
        yaw_smooth = savgol_filter(yaw_clean, SCAN_SMOOTHING_WINDOW, SCAN_SMOOTHING_ORDER)
    else:
        yaw_smooth = yaw_clean

    # Find peaks (rightward head turns) and troughs (leftward)
    min_distance = int(fps * 0.15)  # minimum 150ms between events
    peaks, peak_props = find_peaks(
        yaw_smooth,
        prominence=min_prominence,
        distance=min_distance,
    )
    troughs, trough_props = find_peaks(
        -yaw_smooth,
        prominence=min_prominence,
        distance=min_distance,
    )

    events = []

    for i, pk in enumerate(peaks):
        amp = peak_props["prominences"][i]
        if amp >= min_amplitude:
            events.append({
                "frame": int(pk),
                "time_s": pk / fps,
                "amplitude_deg": float(amp),
                "direction": "right",
                "yaw_at_peak": float(yaw_smooth[pk]),
            })

    for i, tr in enumerate(troughs):
        amp = trough_props["prominences"][i]
        if amp >= min_amplitude:
            events.append({
                "frame": int(tr),
                "time_s": tr / fps,
                "amplitude_deg": float(amp),
                "direction": "left",
                "yaw_at_peak": float(yaw_smooth[tr]),
            })

    # Sort by frame
    events.sort(key=lambda e: e["frame"])
    return events


def compute_player_metrics(
    yaw_series: np.ndarray,
    scan_events: List[Dict],
    fps: int = 50,
) -> Dict:
    """Compute scanning metrics for a single player.

    Returns:
        Dict with scanning frequency, amplitude stats, yaw range.
    """
    valid = ~np.isnan(yaw_series)
    n_visible = int(valid.sum())
    if n_visible == 0:
        return {"n_visible_frames": 0}

    duration_s = n_visible / fps
    duration_min = duration_s / 60.0
    n_scans = len(scan_events)

    yaw_valid = yaw_series[valid]
    amplitudes = [e["amplitude_deg"] for e in scan_events]

    return {
        "n_visible_frames": n_visible,
        "duration_s": round(duration_s, 2),
        "yaw_range_deg": round(float(np.nanmax(yaw_valid) - np.nanmin(yaw_valid)), 1),
        "yaw_mean_deg": round(float(np.nanmean(yaw_valid)), 1),
        "yaw_std_deg": round(float(np.nanstd(yaw_valid)), 1),
        "n_scans": n_scans,
        "scan_freq_per_min": round(n_scans / duration_min, 2) if duration_min > 0 else 0,
        "scan_mean_amplitude_deg": round(float(np.mean(amplitudes)), 1) if amplitudes else 0,
        "scan_median_amplitude_deg": round(float(np.median(amplitudes)), 1) if amplitudes else 0,
        "scan_max_amplitude_deg": round(float(np.max(amplitudes)), 1) if amplitudes else 0,
        "n_scans_left": sum(1 for e in scan_events if e["direction"] == "left"),
        "n_scans_right": sum(1 for e in scan_events if e["direction"] == "right"),
    }


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def plot_yaw_timeseries(
    yaw_deg: np.ndarray,
    scan_events: List[Dict],
    player_id: int,
    fps: int,
    out_path: Path,
) -> None:
    """Plot yaw time-series with scan events marked."""
    fig, ax = plt.subplots(figsize=(14, 4))

    frames = np.arange(len(yaw_deg))
    time_s = frames / fps

    # Raw yaw
    valid = ~np.isnan(yaw_deg)
    ax.plot(time_s[valid], yaw_deg[valid], linewidth=0.5, alpha=0.4, color="gray", label="Raw yaw")

    # Smoothed
    if valid.sum() >= SCAN_SMOOTHING_WINDOW:
        yaw_clean = yaw_deg.copy()
        nans = np.isnan(yaw_clean)
        if nans.any() and not nans.all():
            idx = np.arange(len(yaw_clean))
            yaw_clean[nans] = np.interp(idx[nans], idx[~nans], yaw_clean[~nans])
        yaw_smooth = savgol_filter(yaw_clean, SCAN_SMOOTHING_WINDOW, SCAN_SMOOTHING_ORDER)
        ax.plot(time_s, yaw_smooth, linewidth=1.0, color="steelblue", label="Smoothed yaw")

    # Scan events
    for e in scan_events:
        color = "red" if e["direction"] == "right" else "blue"
        marker = "v" if e["direction"] == "right" else "^"
        ax.plot(e["time_s"], e["yaw_at_peak"], marker, color=color, markersize=6, alpha=0.8)

    ax.axhline(0, color="black", linewidth=0.5, alpha=0.3)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Head Yaw (deg, trunk-relative)")
    ax.set_title(f"Player {player_id} — Head Yaw Time-Series ({len(scan_events)} scan events)")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, alpha=0.3)

    # Legend for scan directions
    right_patch = mpatches.Patch(color="red", label="Right scan")
    left_patch = mpatches.Patch(color="blue", label="Left scan")
    ax.legend(handles=[right_patch, left_patch, *ax.get_legend_handles_labels()[0][:2]],
              loc="upper right", fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_scanning_frequency_bar(
    player_metrics: Dict[int, Dict],
    out_path: Path,
) -> None:
    """Bar chart of scanning frequency per player."""
    players = sorted(player_metrics.keys())
    freqs = [player_metrics[p].get("scan_freq_per_min", 0) for p in players]

    fig, ax = plt.subplots(figsize=(12, 5))
    colors = ["steelblue" if f > 0 else "lightgray" for f in freqs]
    ax.bar([str(p) for p in players], freqs, color=colors)
    ax.set_xlabel("Player ID")
    ax.set_ylabel("Scans / minute")
    ax.set_title("Scanning Frequency per Player")
    ax.grid(True, alpha=0.3, axis="y")

    if freqs:
        mean_freq = np.mean([f for f in freqs if f > 0]) if any(f > 0 for f in freqs) else 0
        ax.axhline(mean_freq, color="red", linestyle="--", alpha=0.5,
                    label=f"Mean: {mean_freq:.1f}/min")
        ax.legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_amplitude_histogram(
    all_events: List[Dict],
    out_path: Path,
) -> None:
    """Histogram of scan amplitudes across all players."""
    if not all_events:
        return

    amplitudes = [e["amplitude_deg"] for e in all_events]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(amplitudes, bins=30, color="steelblue", edgecolor="white", alpha=0.8)
    ax.axvline(np.mean(amplitudes), color="red", linestyle="--",
               label=f"Mean: {np.mean(amplitudes):.1f} deg")
    ax.axvline(np.median(amplitudes), color="orange", linestyle="--",
               label=f"Median: {np.median(amplitudes):.1f} deg")
    ax.set_xlabel("Scan Amplitude (degrees)")
    ax.set_ylabel("Count")
    ax.set_title(f"Scan Amplitude Distribution (N={len(amplitudes)})")
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_pitch_scan_arrows(
    positions: np.ndarray,
    yaw_deg: np.ndarray,
    n_persons: int,
    sample_frame: int,
    out_path: Path,
) -> None:
    """Draw pitch map with player positions and head direction arrows."""
    fig, ax = plt.subplots(figsize=(12, 8))

    # Draw pitch
    ax.set_facecolor("#2d8c2d")
    pitch_l, pitch_w = 105.0, 68.0
    hl, hw = pitch_l / 2, pitch_w / 2

    # Outline + center line
    ax.plot([-hl, hl, hl, -hl, -hl], [-hw, -hw, hw, hw, -hw], "w-", linewidth=1.5)
    ax.plot([0, 0], [-hw, hw], "w-", linewidth=1.5)

    # Center circle
    circle = plt.Circle((0, 0), 9.15, fill=False, color="white", linewidth=1.5)
    ax.add_patch(circle)

    # Penalty areas
    for side in [-1, 1]:
        pa_x = side * hl
        pa_x2 = side * (hl - 16.5)
        pa_y = 40.32 / 2
        ax.plot([pa_x, pa_x2, pa_x2, pa_x], [-pa_y, -pa_y, pa_y, pa_y], "w-", linewidth=1.5)
        ga_x2 = side * (hl - 5.5)
        ga_y = 18.32 / 2
        ax.plot([pa_x, ga_x2, ga_x2, pa_x], [-ga_y, -ga_y, ga_y, ga_y], "w-", linewidth=1.5)

    # Players + head direction arrows
    for pid in range(n_persons):
        x, y = positions[pid, sample_frame]
        yaw = yaw_deg[pid, sample_frame]
        if np.isnan(x) or np.isnan(yaw):
            continue

        ax.plot(x, y, "o", color="steelblue", markersize=8, zorder=5)
        ax.text(x + 1, y + 1, str(pid), fontsize=7, color="white", zorder=6)

        # Arrow showing head direction (yaw is trunk-relative, but gives good visual)
        arrow_len = 3.0
        dx = arrow_len * np.cos(np.radians(yaw))
        dy = arrow_len * np.sin(np.radians(yaw))
        ax.annotate("", xy=(x + dx, y + dy), xytext=(x, y),
                     arrowprops=dict(arrowstyle="->", color="yellow", lw=2), zorder=7)

    ax.set_xlim(-60, 60)
    ax.set_ylim(-40, 40)
    ax.set_aspect("equal")
    ax.set_title(f"Head Orientation — Frame {sample_frame}")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Scanning analysis from SMPL poses")
    parser.add_argument("--sequence", required=True, help="Sequence name")
    parser.add_argument("--split", default="train", help="Data split (default: train)")
    parser.add_argument("--fps", type=int, default=50, help="Video FPS (default: 50)")
    parser.add_argument("--player", type=int, nargs="*", default=None,
                        help="Specific player ID(s) to analyze (default: all)")
    args = parser.parse_args()

    pose_path = PROJECT_ROOT / "data" / "poses" / args.split / f"{args.sequence}.npz"
    if not pose_path.exists():
        print(f"[ERROR] Poses file not found: {pose_path}")
        return

    out_dir = PROJECT_ROOT / "outputs" / "scanning" / args.sequence
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load data
    print(f"Loading SMPL poses from {pose_path} ...")
    poses = np.load(pose_path)
    global_orient = poses["global_orient"]  # (N_persons, N_frames, 3)
    body_pose = poses["body_pose"]          # (N_persons, N_frames, 69)
    transl = poses["transl"]               # (N_persons, N_frames, 3)
    n_persons, n_frames, _ = transl.shape
    print(f"  {n_persons} persons, {n_frames} frames ({n_frames / args.fps:.1f}s at {args.fps} FPS)")

    # Compute head yaw for all persons
    print("\nComputing trunk-relative head yaw ...")
    yaw_deg, positions = compute_head_yaw_series(
        global_orient, body_pose, transl, n_persons, n_frames,
    )

    # Select players to analyze
    if args.player is not None:
        player_ids = args.player
    else:
        # All players with enough visible frames
        player_ids = [pid for pid in range(n_persons)
                      if np.sum(~np.isnan(yaw_deg[pid])) > args.fps]  # > 1s visibility

    print(f"\nAnalyzing {len(player_ids)} players ...")

    # Detect scan events and compute metrics per player
    all_metrics: Dict[int, Dict] = {}
    all_events: List[Dict] = []

    for pid in player_ids:
        events = detect_scan_events(yaw_deg[pid], fps=args.fps)
        metrics = compute_player_metrics(yaw_deg[pid], events, fps=args.fps)
        all_metrics[pid] = metrics

        for e in events:
            e["player_id"] = pid
        all_events.extend(events)

        if metrics["n_visible_frames"] > 0:
            print(f"  Player {pid:2d}: {metrics['n_scans']:3d} scans "
                  f"({metrics['scan_freq_per_min']:.1f}/min), "
                  f"yaw range {metrics['yaw_range_deg']:.0f} deg, "
                  f"mean amplitude {metrics['scan_mean_amplitude_deg']:.0f} deg")

    # Summary
    active_players = [m for m in all_metrics.values() if m.get("n_scans", 0) > 0]
    print(f"\n{'='*60}")
    print(f"SUMMARY — {args.sequence}")
    print(f"{'='*60}")
    print(f"  Players analyzed: {len(player_ids)}")
    print(f"  Players with scans: {len(active_players)}")
    print(f"  Total scan events: {len(all_events)}")
    if active_players:
        mean_freq = np.mean([m["scan_freq_per_min"] for m in active_players])
        print(f"  Mean scanning frequency: {mean_freq:.1f} scans/min")
    if all_events:
        amps = [e["amplitude_deg"] for e in all_events]
        print(f"  Amplitude — mean: {np.mean(amps):.1f} deg, "
              f"median: {np.median(amps):.1f} deg, max: {np.max(amps):.1f} deg")

    # Save metrics JSON
    metrics_path = out_dir / "scanning_metrics.json"
    output = {
        "sequence": args.sequence,
        "split": args.split,
        "fps": args.fps,
        "n_persons": n_persons,
        "n_frames": n_frames,
        "per_player": {str(pid): all_metrics[pid] for pid in player_ids},
        "summary": {
            "n_players_analyzed": len(player_ids),
            "n_players_with_scans": len(active_players),
            "total_scan_events": len(all_events),
            "mean_scan_freq_per_min": round(float(np.mean(
                [m["scan_freq_per_min"] for m in active_players])), 2) if active_players else 0,
        },
        "events": all_events,
    }
    with open(metrics_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nMetrics saved to: {metrics_path}")

    # Plots
    print("Generating plots ...")

    # Per-player yaw time-series (up to 6 most active)
    top_players = sorted(player_ids,
                         key=lambda p: all_metrics[p].get("n_scans", 0),
                         reverse=True)[:6]
    for pid in top_players:
        if all_metrics[pid].get("n_visible_frames", 0) > 0:
            events = [e for e in all_events if e["player_id"] == pid]
            plot_yaw_timeseries(
                yaw_deg[pid], events, pid, args.fps,
                out_dir / f"yaw_player_{pid:02d}.png",
            )

    # Scanning frequency bar chart
    plot_scanning_frequency_bar(all_metrics, out_dir / "scanning_frequency.png")

    # Amplitude histogram
    plot_amplitude_histogram(all_events, out_dir / "scan_amplitude_histogram.png")

    # Pitch map with arrows at a sample frame (middle of sequence)
    mid_frame = n_frames // 2
    plot_pitch_scan_arrows(
        positions, yaw_deg, n_persons, mid_frame,
        out_dir / f"pitch_scan_arrows_frame_{mid_frame}.png",
    )

    print(f"Plots saved to: {out_dir}/")
    print("Done.")


if __name__ == "__main__":
    main()
