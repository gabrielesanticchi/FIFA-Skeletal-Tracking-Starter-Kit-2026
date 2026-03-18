# FIFA Skeletal Tracking 2026 — Pipeline Milestones

## M1: Evaluation Framework
**Status**: Done
- SMPL FK with X-negated rest joints (FIFA convention)
- Camera projection/ray-casting utilities
- Codabench-compatible metrics: Global MPJPE, Local MPJPE, Total Score
- Sanity (MPJPE=0) and roundtrip (3D→2D→3D) evaluation modes

## M2: VISIO Pipeline Integration (Preliminary)
**Status**: Done
- Detection (RT-DETR v2) + Tracking (ByteTrack) + Calibration (NBJW) + Pose (ViTPose) on FIFA data
- Evaluation: Detection F1=0.931, Pitch error=1.18m, PCK@20px=90.3%
- Y-axis sign convention fix between VISIO and FIFA GT

## M3: PnP-based 3D Skeleton Lifting
**Status**: Done — migrated to visio-tracking
- `cv2.solvePnP` treats camera-relative 3D skeleton as rigid shape, all joints vote together
- SQPNP → EPnP → Iterative fallback chain + RANSAC + ground-plane constraint
- Synthetic roundtrip: 0.00cm error without ground constraint, 7.89cm with
- **Migrated to**: `visio-tracking/src/models/camera_pose/pnp_lifter.py`

## M4: Camera Pose Estimation Stage
**Status**: Done — integrated in visio-tracking pipeline
- PnP from NBJW calibration keypoints + known 3D world coords
- Two-pass: PnP on keyframes → SLERP/linear interpolation for non-keyframes
- **Critical finding**: SoccerNet/NBJW Y-axis is negated vs FIFA GT (`flip_y=True`)
- Evaluation on ARG_CRO_220001 (1032 frames):

| Metric | PnP Keyframes (42) | Interpolated (990) | All (1032) |
|--------|--------------------|--------------------|------------|
| Rotation error | 0.38° mean | 0.37° mean | **0.37° mean** |
| Camera position | 0.47m mean | 0.44m mean | **0.44m mean** |
| Pitch reproj | 4.4px mean | — | **7.9px mean** |

## M5: VideoPose3D Integration (2D→3D Lifting)
**Status**: Done — integrated in visio-tracking
- Takes COCO-17 2D keypoints from ViTPose → outputs H36M-17 3D camera-relative joints
- Pretrained checkpoint `pretrained_h36m_detectron_coco.bin` (243-frame receptive field)
- Temporal model with test-time augmentation (horizontal flip + average)
- Runs on CPU: 1032 frames × 47 tracks in 6.2s
- **Key finding**: VideoPose3D output is root-relative and ~40% undersized vs real metric scale
  → PnP lifter places people too close. Hybrid approach: ray-cast for position, VideoPose3D for body shape.

## M6: End-to-End Pipeline Evaluation on Train
**Status**: Done
- Full pipeline: VISIO (det+track+calib+pose) → Camera Pose (PnP) → VideoPose3D → Ray-cast → World
- Evaluated on ARG_CRO_220001 (1032 frames, train GT)

| Component | Metric | Value |
|-----------|--------|-------|
| Detection | F1 | 0.931 |
| Detection | Mean IoU | 0.723 |
| Camera Pose | Rotation error | 0.37° mean |
| Camera Pose | Position error | 0.44m mean |
| Pitch Position | Ray-cast error | **0.96m mean, 0.71m median** |
| Coverage | Matched detections | 99% (20,899/21,111) |
| Total time | CPU (1032 frames) | ~7s |

---

## Remaining Gaps

### G1: Absolute-scale 3D Body Model (SAM-3D-body)
**Status**: Not installed — requires CUDA + detectron2 (SageMaker GPU)
- VideoPose3D gives root-relative 3D with undersized scale → cannot use PnP directly
- SAM-3D-body gives absolute camera-relative 3D → enables direct PnP world lifting
- Would run as part of full VISIO pipeline Docker on SageMaker

### G2: Person Track-to-Slot Mapping
**Status**: Not addressed
- Submission: `(N_persons, N_frames, 15, 3)` with fixed person slots
- ByteTrack track_ids need mapping to stable slots
- Challenge eval uses per-frame Hungarian matching → identity consistency not scored

### G3: Submission Packaging
**Status**: Not done
- Wire up full pipeline output → 15-joint submission format
- Run on val + test splits
- Submit to Codabench

---

## visio-tracking Pipeline Stages

```
visio-tracking/                              Status
├── src/pipeline/stages/
│   ├── detection_stage.py          ✓ RT-DETR v2 (r18vd)
│   ├── tracking_stage.py           ✓ ByteTrack
│   ├── calibration_stage.py        ✓ NBJW + KLT optical flow
│   ├── camera_pose_stage.py        ✓ PnP from pitch keypoints + SLERP interp
│   ├── pose_estimation_stage.py    ✓ ViTPose (BBoxMaskPose)
│   ├── reid_stage.py               ✓ PRTReID
│   ├── jersey_stage.py             ✓ MMOCR (DBNet + SAR)
│   ├── team_clustering_stage.py    ✓ K-means on embeddings
│   ├── team_side_stage.py          ✓ Pitch position labeling
│   └── identity_resolution_stage.py ✓ Jersey + team fusion
├── src/models/
│   ├── calibration/nbjw_calibrator.py       ✓ HRNet keypoint + line detection
│   ├── camera_pose/homography_decomposer.py ✓ H→R,t (fallback)
│   ├── camera_pose/pnp_lifter.py            ✓ PnP 3D skeleton lifting
│   ├── pose/bmp_pose_estimator.py           ✓ ViTPose inference
│   └── pose/videopose3d_lifter.py           ✓ 2D→3D temporal lifting
├── external_repos/
│   ├── RT-DETR/          ✓ Detection backbone
│   ├── BBoxMaskPose/     ✓ Pose estimation
│   ├── ByteTrack/        ✓ Multi-object tracking
│   ├── VideoPose3D/      ✓ 2D-to-3D lifting
│   ├── sn-gamestate/     ✓ NBJW calibration
│   └── PnLCalib/         ✓ Alternative calibration
├── pretrained_models/
│   ├── calibration/      ✓ NBJW HRNet weights
│   └── videopose3d/      ✓ pretrained_h36m_detectron_coco.bin
├── Dockerfile            ✓ Updated with VideoPose3D + camera_pose
└── configs/pipeline.yaml
```
