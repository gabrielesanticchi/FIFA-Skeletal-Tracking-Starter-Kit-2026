# FIFA Skeletal Tracking Challenge 2026

[Homepage](https://inside.fifa.com/innovation/innovation-programme/skeletal-tracking) |
[Data (HuggingFace)](https://huggingface.co/datasets/tijiang13/FIFA-Skeletal-Tracking-Light-2026/tree/main) |
[Benchmark - Validation Set](https://www.codabench.org/competitions/11681/) |
[Benchmark - Challenge/Test Set](https://www.codabench.org/competitions/11682/) |
[Discord (SoccerNet)](https://discord.com/invite/cPbqf2mAwF)

## Challenge Overview

The FIFA Skeletal Tracking Challenge tasks participants with **reconstructing 3D skeletal poses of soccer players from broadcast video footage**. Given monocular broadcast camera sequences from FIFA World Cup 2022 matches, the goal is to estimate the 3D position (in world/pitch coordinates) of 15 body keypoints for every visible player in every frame.

The challenge simulates a realistic scenario: camera intrinsics and distortion are provided per-frame (as modern cameras can export these), but **extrinsic parameters (rotation and translation) are only given for the first frame**. Participants must track the camera pose across subsequent frames autonomously.

### Baseline Approach

The provided starter kit implements a naive baseline:

1. **Camera pose tracking** via optical flow on field markings (frame-by-frame)
2. **Camera rotation refinement** using detected pitch line correspondences
3. **3D skeleton projection**: ray-casting from 2D foot keypoints to the ground plane (z=0) to anchor each player
4. **Translation optimization**: L-BFGS minimization of reprojection error between projected 3D skeletons and detected 2D keypoints
5. **Post-processing**: Gaussian trajectory smoothing and linear interpolation of gaps

### Evaluation

Submissions are evaluated on the [Codabench](https://www.codabench.org/) platform. The primary metric is based on 3D pose accuracy in world coordinates. Two separate leaderboards exist:

- **Validation set** (6 sequences) — with public scores for development
- **Test set** (14 sequences) — hidden scores for final ranking

---

## Data

### Directory Structure

All data lives under `data/` in a unified layout. The 2026 challenge data and the 2025 training data (with GT annotations) coexist in the same directories.

```
data/
├── videos/
│   ├── {sequence}.mp4          # 20 challenge sequences (2026, flat)
│   └── train/
│       └── {sequence}.mp4      # 89 training sequences (from 2025)
├── cameras/
│   └── {sequence}.npz          # 109 camera files (20 challenge + 89 train)
├── boxes/
│   └── {sequence}.npy          # 20 bounding box files (challenge only)
├── skel_2d/
│   └── {sequence}.npy          # 20 skeleton files (challenge only)
├── skel_3d/
│   └── {sequence}.npy          # 20 skeleton files (challenge only)
├── poses/
│   └── {sequence}.npz          # 89 SMPL GT pose files (train only)
├── tracking/
│   └── {sequence}.parquet      # 89 tracking GT files (train only)
├── images/                     # Extracted frames (generate via video2image.py)
│   └── {sequence}/
│       ├── 00000.jpg
│       └── ...
├── sequences_full.txt          # 20 challenge sequence names
├── sequences_val.txt           # 6 validation sequence names
├── sequences_test.txt          # 14 test sequence names
├── sequences_train_2025.txt    # 89 training sequence names (from 2025)
└── pitch_points.txt            # 714 field marking 3D coordinates
```

### Sequences

**20 total sequences** from 8 FIFA World Cup 2022 matches, split into:

| Split | Count | Sequences |
|-------|-------|-----------|
| **Validation** | 6 | `ARG_CRO_225412`, `MOR_POR_193202`, `NET_ARG_004041`, `ENG_FRA_231427`, `MOR_POR_184642`, `ARG_FRA_184210` |
| **Test** | 14 | `ARG_CRO_000737`, `ARG_FRA_183303`, `BRA_KOR_230503`, `CRO_MOR_190500`, `ENG_FRA_223104`, `FRA_MOR_220726`, `MOR_POR_180940`, `CRO_MOR_182145`, `NET_ARG_003203`, `ENG_FRA_224512`, `CRO_MOR_193052`, `FRA_MOR_221546`, `ENG_FRA_220243`, `BRA_KOR_234113` |

Naming convention: `{TEAM1}_{TEAM2}_{HHMMSS}` where `HHMMSS` is a timestamp identifier.

### Data Source Availability

| Data | Source | Notes |
|------|--------|-------|
| Videos (`.mp4`) | FIFA (via OneDrive/license agreement) | Requires separate FIFA data license |
| Cameras (`.npz`) | [HuggingFace](https://huggingface.co/datasets/tijiang13/FIFA-Skeletal-Tracking-Light-2026/tree/main) | Provided for all 20 sequences |
| Boxes (`.npy`) | [HuggingFace](https://huggingface.co/datasets/tijiang13/FIFA-Skeletal-Tracking-Light-2026/tree/main) | Provided for all 20 sequences |
| Skeletons 2D/3D (`.npy`) | [HuggingFace](https://huggingface.co/datasets/tijiang13/FIFA-Skeletal-Tracking-Light-2026/tree/main) or generate via `preprocess.py` | Uses SAM-3D-body (DINOv3 backbone) |
| Images (`.jpg`) | Generate from videos | Use `video2image.py` or OpenCV/FFmpeg |
| Pitch points (`.txt`) | Included in repo | 714 field marking coordinates |

### Local Data Inventory

| Directory | Files | Size | Source | Notes |
|-----------|-------|------|--------|-------|
| `videos/` (flat) | 20 | 776 MB | FIFA OneDrive | 2026 challenge sequences |
| `videos/train/` | 89 | 4.0 GB | S3 (`fifa-skeletal-tracking-light-2025`) | 2025 training sequences |
| `cameras/` | 109 | ~49 MB | HuggingFace + S3 | All sequences (20 challenge + 89 train) |
| `boxes/` | 20 | 21 MB | HuggingFace | 2026 challenge only (per-sequence `.npy`) |
| `skel_2d/` | 20 | 266 MB | HuggingFace | 2026 challenge only |
| `skel_3d/` | 20 | 399 MB | HuggingFace | 2026 challenge only |
| `poses/` | 89 | 984 MB | S3 | SMPL GT annotations (train only) |
| `tracking/` | 89 | 38 MB | S3 | Tracking GT (train only, `.parquet`) |
| **Total** | | **~6.5 GB** | | |

**Not yet generated locally:**
- `images/` — frame extraction from videos (run `video2image.py`; only needed for `preprocess.py`)
- Per-sequence `skel_2d`/`skel_3d` for training sequences (generate via `preprocess.py` or derive from the `visio-scanning` repo)

---

## Data Formats

### Cameras (`cameras/{sequence}.npz`)

Each `.npz` file contains per-sequence camera parameters:

```python
{
    "K": np.ndarray,  # shape (N_frames, 3, 3) — Intrinsic matrix per frame
    "k": np.ndarray,  # shape (N_frames, 5)    — Distortion coefficients per frame [k1, k2, p1, p2, k3]
    "R": np.ndarray,  # shape (1, 3, 3)        — Rotation matrix (first frame only)
    "t": np.ndarray,  # shape (1, 3)           — Translation vector (first frame only)
}
```

**Details:**

- **Intrinsics (`K`)**: Vary per-frame due to broadcast camera zoom/pan. Standard 3x3 pinhole model.
- **Distortion (`k`)**: 5 coefficients per OpenCV convention, but **only `k1` and `k2` (radial) are valid**; `p1`, `p2`, `k3` are zero.
- **Extrinsics (`R`, `t`)**: Only provided for frame 0. Defines the world-to-camera transformation for the initial frame. Participants must estimate `R` and `t` for all subsequent frames.
- **Resolution**: 1920 x 1080 pixels, 50 FPS.

**Coordinate convention:**
- World origin at pitch center (0, 0, 0)
- Camera extrinsics transform world points to camera coordinates: `p_cam = R @ p_world + t`
- Camera center in world coordinates: `C = -R^T @ t`

### Bounding Boxes (`boxes/{sequence}.npy`)

Per-sequence NumPy array:

```python
np.ndarray  # shape (N_frames, N_subjects, 4) — XYXY format
```

- **Format**: `[x_min, y_min, x_max, y_max]` in pixel coordinates
- **`(x_min, y_min)`**: Top-left corner of the bounding box
- **`(x_max, y_max)`**: Bottom-right corner of the bounding box
- **Missing subjects**: Set to `np.nan` (all 4 values) when a subject is not visible in a frame
- **`N_subjects`**: Fixed per sequence (maximum number of tracked individuals)

### 2D Skeleton Keypoints (`skel_2d/{sequence}.npy`)

Per-sequence NumPy array:

```python
np.ndarray  # shape (N_frames, N_subjects, 25, 2) — pixel coordinates
```

- **25 keypoints** in OpenPose BODY_25 format (see keypoint table below)
- **Coordinates**: `(x, y)` in pixel space (1920 x 1080)
- **Missing**: `np.nan` when subject not visible
- **Source**: Generated by SAM-3D-body model from bounding box crops

### 3D Skeleton Keypoints (`skel_3d/{sequence}.npy`)

Per-sequence NumPy array:

```python
np.ndarray  # shape (N_frames, N_subjects, 25, 3) — camera-relative coordinates
```

- **25 keypoints** in OpenPose BODY_25 format
- **Coordinates**: `(x, y, z)` in **camera-relative** metric space (meters)
- **Missing**: `np.nan` when subject not visible
- **Source**: Generated by SAM-3D-body model; must be transformed to world coordinates using estimated camera pose

### OpenPose BODY_25 Keypoint Layout

The 2D and 3D skeleton files use the full 25-keypoint format:

| Index | Joint | Index | Joint |
|-------|-------|-------|-------|
| 0 | Nose | 13 | LKnee |
| 1 | Neck | 14 | LAnkle |
| 2 | RShoulder | 15 | REye |
| 3 | RElbow | 16 | LEye |
| 4 | RWrist | 17 | REar |
| 5 | LShoulder | 18 | LEar |
| 6 | LElbow | 19 | LBigToe |
| 7 | LWrist | 20 | LSmallToe |
| 8 | MidHip | 21 | LHeel |
| 9 | RHip | 22 | RBigToe |
| 10 | RKnee | 23 | RSmallToe |
| 11 | RAnkle | 24 | RHeel |
| 12 | LHip | | |

### Submission Keypoint Subset (15 keypoints)

The baseline selects **15 of the 25 keypoints** for the final submission via the mapping:

```python
OPENPOSE_TO_OURS = [0, 2, 5, 3, 6, 4, 7, 9, 12, 10, 13, 11, 14, 22, 19]
```

| Output Index | BODY_25 Index | Joint |
|-------------|---------------|-------|
| 0 | 0 | Nose |
| 1 | 2 | RShoulder |
| 2 | 5 | LShoulder |
| 3 | 3 | RElbow |
| 4 | 6 | LElbow |
| 5 | 4 | RWrist |
| 6 | 7 | LWrist |
| 7 | 9 | RHip |
| 8 | 12 | LHip |
| 9 | 10 | RKnee |
| 10 | 13 | LKnee |
| 11 | 11 | RAnkle |
| 12 | 14 | LAnkle |
| 13 | 22 | RBigToe |
| 14 | 19 | LBigToe |

### Pitch Points (`pitch_points.txt`)

Plain text file with 714 lines, each containing 3D world coordinates:

```
X Y Z
```

- **X**: Along pitch length, range ~[-52.45, +52.45] m
- **Y**: Along pitch width, range ~[-33.95, +33.95] m
- **Z**: Always 0 (ground plane)
- **Purpose**: Field marking reference points for camera pose refinement. Includes sidelines, goal lines, center circle, penalty areas, and other standard markings.

### Submission Format

Predictions are packaged as a ZIP file containing a compressed NPZ:

```python
# Output shape per sequence: (N_persons, N_frames, 15, 3)
# Coordinates in world space (meters), pitch-centered origin
```

Use `prepare_submission.py` to create submission files:

```bash
# After running main.py to generate output/submission_full.npz:
python prepare_submission.py
# Produces: outputs/submission_val.zip, outputs/submission_test.zip
```

Each ZIP contains a single `submission.npz` with sequence names as keys mapping to `float32` arrays.

---

## Pipeline

### Installation

```bash
pip install numpy torch opencv-python tqdm scipy
```

For skeleton preprocessing (optional — preprocessed data available on HuggingFace):

```bash
pip install sam-3d-body  # SAM-3D-body from Facebook Research
```

### Step 1: Data Preparation

1. Place videos in `data/videos/{sequence}.mp4`
2. Download cameras and boxes from HuggingFace into `data/cameras/` and `data/boxes/`
3. Extract frames: `python video2image.py` (or use preprocessed images)
4. Generate skeletons: `python preprocess.py` (or download from HuggingFace)

### Step 2: Run Baseline

```bash
# Run on all sequences and generate submission files
bash ./scripts/run_jobs.sh

# Or run manually:
python main.py --sequences data/sequences_full.txt --output output/submission_full.npz
python prepare_submission.py
```

### Step 3: Submit

Upload `outputs/submission_val.zip` to the [Validation Benchmark](https://www.codabench.org/competitions/11681/) and `outputs/submission_test.zip` to the [Test Benchmark](https://www.codabench.org/competitions/11682/).

### Sample Visualizations

| ARG_CRO_225412 | MOR_POR_193202 | NET_ARG_004041 |
|----------------|----------------|----------------|
| ![sample1](media/gif/ARG_CRO_225412.gif) | ![sample2](media/gif/MOR_POR_193202.gif) | ![sample3](media/gif/NET_ARG_004041.gif) |

---

## Differences from the 2025 Edition

The 2026 challenge introduces several changes compared to the 2025 FIFA Skeletal Tracking Challenge:

### Dataset Scope

| Aspect | 2025 | 2026 |
|--------|------|------|
| Total sequences | 104 (89 train + 8 test + 7 challenge) | 20 (6 val + 14 test) |
| Splits | train / test / challenge | val / test |
| Training data with GT poses | 89 sequences (SMPL) | None — no training split |

The 2026 edition removes the large training set with ground-truth SMPL poses. Participants no longer have access to supervised training data with 3D annotations, making the challenge more focused on **zero-shot / self-supervised approaches** and camera pose estimation.

### Data Format Changes

| Aspect | 2025 | 2026 |
|--------|------|------|
| Bounding boxes | Single `boxes.npz` (all sequences) | Per-sequence `boxes/{seq}.npy` |
| 2D skeletons | Single `skel_2d.npz` | Per-sequence `skel_2d/{seq}.npy` |
| 3D skeletons | Single `skel_3d.npz` | Per-sequence `skel_3d/{seq}.npy` |
| Videos | Organized in `train_data/`, `test_data/`, `challenge_data/` subdirs | Flat `videos/{seq}.mp4` |
| SMPL poses | 89 `.npz` files in `poses/` | Not provided |
| Tracking data | 89 `.parquet` files in `tracking/` | Not provided |

### Skeleton Extraction

| Aspect | 2025 | 2026 |
|--------|------|------|
| Model | 4D-Humans (HMR2.0) | SAM-3D-body (DINOv3 backbone) |
| Output | SMPL parameters + derived skeletons | Direct 2D/3D keypoint estimation |
| Keypoints | SMPL 24-joint + nose = 25 (BODY_25) | SAM3D 70-joint → converted to BODY_25 (25) |

### Sequence Overlap

The 6 validation sequences in 2026 correspond to 6 of the 7 challenge sequences from 2025 (excluding `CRO_MOR_182145`, which moved to the 2026 test set). The 14 test sequences in 2026 are a subset of the 2025 training sequences, meaning ground-truth SMPL poses from 2025 are theoretically available for those — though the 2026 challenge does not provide them.

---

## Acknowledgements

- [SAM-3D-body](https://github.com/facebookresearch/sam-3d-body) (Facebook Research) for 2D/3D skeleton estimation
- [WorldPose Dataset](https://github.com/eth-ait/WorldPoseDataset) for visualization tools and data processing reference
- FIFA Innovation Programme for organizing the challenge and providing match footage

## License

This project is licensed under the MIT License.
