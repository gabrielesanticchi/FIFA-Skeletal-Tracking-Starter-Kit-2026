# CLAUDE.md — FIFA Skeletal Tracking 2026

## Project Purpose

This repository is our working environment for the **FIFA Skeletal Tracking Challenge 2026**. The goal is to reconstruct **3D skeletal poses of soccer players** (15 keypoints per person, in world/pitch coordinates) from monocular broadcast video of FIFA World Cup 2022 matches.

We are **not** using the provided naive baseline (`main.py`). Instead, we are adapting the **VISIO Tracking Pipeline** (located at `/Users/soccerment/Desktop/VISIO/visio-tracking/`) — a modular, production-grade computer vision system built by Soccerment R&D — to solve this challenge with our own pipeline.

## Challenge Constraints

- **Input**: Broadcast video (1920x1080, 50 FPS) + camera intrinsics per frame + first-frame extrinsics
- **Output**: 3D position of 15 body keypoints per visible player per frame, in pitch-centered world coordinates (meters)
- **Key difficulty**: Camera extrinsics (R, t) are only given for frame 0. Participants must track the camera pose across all subsequent frames.
- **Evaluation**: Codabench leaderboard, 3D pose accuracy in world coordinates
- **Splits**: val (6 sequences, public scores), test (14 sequences, hidden scores)

## Our Pipeline (VISIO Tracking)

The VISIO pipeline (`/Users/soccerment/Desktop/VISIO/visio-tracking/`) runs 9 modular stages:

```
Detection (RT-DETR v2) → Tracking (ByteTrack) → Calibration (NBJW HRNet + KLT optical flow)
→ Pose (ViTPose) → ReID → Jersey → Team Clustering → Team Side → Identity Resolution
```

**Key performance** (750-frame clip, ml.g4dn.xlarge GPU): ~3m 19s, $0.06/clip.

For the FIFA challenge, the critical stages are:
1. **Detection**: RT-DETR v2 r18vd for player bounding boxes
2. **Tracking**: ByteTrack for temporal consistency
3. **Calibration**: NBJW + KLT optical flow to estimate camera pose per frame (this is the core challenge — replacing the baseline's simple optical flow tracker)
4. **Pose**: ViTPose for 2D keypoint estimation, then 3D lifting via camera projection

The challenge-specific adaptation needed is the **3D lifting step**: projecting 2D keypoints to world coordinates using the estimated camera pose and ground-plane constraint.

## Data Layout

All data lives under `data/`, organized by split:

```
data/
├── videos/{train,val,test}/     # MP4 files (89 train + 6 val + 14 test)
├── cameras/{train,val,test}/    # Camera params .npz (K, k per frame; R, t for frame 0)
├── boxes/{val,test}/            # Bounding boxes .npy (N_frames, N_subjects, 4) XYXY
├── skel_2d/{val,test}/          # 2D skeletons .npy (N_frames, N_subjects, 25, 2) — SAM-3D-body
├── skel_3d/{val,test}/          # 3D skeletons .npy (N_frames, N_subjects, 25, 3) — camera-relative
├── poses/train/                 # GT SMPL poses .npz (global_orient, body_pose, transl, betas)
├── tracking/train/              # GT tracking .parquet
├── sequences_{full,val,test}.txt
├── sequences_train_2025.txt
└── pitch_points.txt             # 714 field marking 3D coordinates (z=0 ground plane)
```

**Data sources:**
- Train (89 sequences): from 2025 edition, S3 `s3://visio-datasets/fifa-skeletal-tracking-light-2025/`
- Val + Test (20 sequences): 2026 challenge, HuggingFace + FIFA OneDrive
- `boxes/`, `skel_2d/`, `skel_3d/` only exist for val/test (no training annotations in per-sequence format)
- `poses/` and `tracking/` only exist for training (GT annotations from 2025)

## Key Data Formats

**Camera files** (`cameras/{split}/{seq}.npz`):
- `K`: (N_frames, 3, 3) — intrinsics per frame (varies due to zoom/pan)
- `k`: (N_frames, 5) — distortion coefficients (only k1, k2 valid)
- `R`: (1, 3, 3) — rotation (frame 0 only)
- `t`: (1, 3) — translation (frame 0 only)

**Coordinate system**: World origin at pitch center. X: [-52.5, +52.5]m (length), Y: [-34, +34]m (width), Z: height above ground.

**Submission keypoints** (15 of OpenPose BODY_25):
```python
OPENPOSE_TO_OURS = [0, 2, 5, 3, 6, 4, 7, 9, 12, 10, 13, 11, 14, 22, 19]
# Nose, RShoulder, LShoulder, RElbow, LElbow, RWrist, LWrist,
# RHip, LHip, RKnee, LKnee, RAnkle, LAnkle, RBigToe, LBigToe
```

**Submission format**: ZIP containing `submission.npz` — keys are sequence names, values are `float32` arrays of shape `(N_persons, N_frames, 15, 3)`.

## Baseline Code (Reference Only)

The starter kit's baseline (`main.py`, `lib/`) is kept for reference but is **not our approach**:
- `main.py`: Naive ray-casting + reprojection optimization
- `lib/camera_tracker.py`: Optical flow camera tracking (basic)
- `lib/postprocess.py`: Trajectory smoothing
- `preprocess.py`: SAM-3D-body skeleton extraction (uses `facebook/sam-3d-body-dinov3`)
- `prepare_submission.py`: Package predictions into submission ZIP
- `video2image.py`: Frame extraction utility

## Development Notes

- **Python virtual environment**: Activate `.venv` in project root before running code
- **Package installation**: Always use `uv pip install <package>`, never plain `pip install`
- **Large data files**: Excluded from git via `.gitignore` (videos, cameras, boxes, skeletons, poses, tracking, images)
- **Git remote**: `git@github.com:gabrielesanticchi/FIFA-Skeletal-Tracking-Starter-Kit-2026.git`, branch `main`
- **Related repos**:
  - `/Users/soccerment/Desktop/VISIO/visio-tracking/` — our custom pipeline (source of truth for detection, tracking, calibration, pose)
  - `/Users/soccerment/Desktop/VISIO/visio-scanning/` — 2025 edition work (data classes, visualization, GSR pipeline design docs)
- **AWS**: Training videos and 2025 data on `s3://visio-datasets/fifa-skeletal-tracking-light-2025/`
- **HuggingFace**: 2026 challenge data at `tijiang13/FIFA-Skeletal-Tracking-Light-2026`

## What We Need To Build

1. **Adapt VISIO pipeline to FIFA challenge format**: Wire our detection + tracking + calibration + pose stages to consume the FIFA data format (camera NPZ, video MP4) and produce the submission format (per-sequence NPZ with 15 keypoints in world coords)
2. **Camera pose estimation**: Our NBJW calibration produces homographies; we need to extract R, t from the homography given K (intrinsics) — or adapt the baseline's camera tracker approach with our superior calibration
3. **2D → 3D lifting**: Project ViTPose 2D keypoints (17 COCO format) to 3D world coordinates using estimated camera pose + ground-plane constraint, then map to the 15 submission keypoints
4. **Validation loop**: Run on val split, submit to Codabench, iterate
