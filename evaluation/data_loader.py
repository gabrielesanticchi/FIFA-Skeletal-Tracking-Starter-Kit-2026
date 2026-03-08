"""Data loading utilities for FIFA Skeletal Tracking evaluation.

Centralizes GT and prediction data loading from the project data directory.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from .constants import PROJECT_ROOT

DATA_DIR = PROJECT_ROOT / "data"


def load_gt_poses(sequence: str, split: str = "train") -> dict:
    """Load GT SMPL poses.

    Returns:
        Dict with keys: global_orient, body_pose, transl, betas.
        transl: (N_persons, N_frames, 3) in world coordinates.
    """
    path = DATA_DIR / "poses" / split / f"{sequence}.npz"
    return dict(np.load(path))


def load_gt_cameras(sequence: str, split: str = "train") -> dict:
    """Load GT camera parameters.

    Returns:
        Dict with keys: K (N,3,3), k (N,5), R, t.
        Train split: R (N,3,3), t (N,3) for ALL frames.
        Val/test: R (1,3,3), t (1,3) for frame 0 only.
    """
    path = DATA_DIR / "cameras" / split / f"{sequence}.npz"
    return dict(np.load(path))


def load_gt_tracking(sequence: str, split: str = "train") -> pd.DataFrame:
    """Load GT tracking parquet.

    Columns: x, y, player_id, timestamp (=frame_idx), is_valid.
    """
    path = DATA_DIR / "tracking" / split / f"{sequence}.parquet"
    return pd.read_parquet(path)


def find_visio_json(sequence: str, split: str) -> Optional[Path]:
    """Auto-discover the VISIO detections JSON for a given sequence.

    Searches outputs/visio_results/{split}/**/detections/{sequence}.json
    Returns the most recent match (by sorted path), or None.
    """
    search_dir = PROJECT_ROOT / "outputs" / "visio_results" / split
    if not search_dir.exists():
        return None

    candidates = list(search_dir.rglob(f"detections/{sequence}.json"))
    if candidates:
        return sorted(candidates)[-1]
    return None


def load_visio_detections(sequence: str, split: str) -> dict:
    """Load and parse VISIO pipeline JSON output.

    Returns:
        Raw JSON dict with 'frames' key, or empty dict if not found.
    """
    json_path = find_visio_json(sequence, split)
    if json_path is None:
        return {}

    with open(json_path) as f:
        return json.load(f)
