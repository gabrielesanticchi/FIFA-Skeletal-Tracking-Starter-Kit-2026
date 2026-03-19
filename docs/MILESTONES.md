# FIFA Skeletal Tracking 2026 — Milestones

## M1: Evaluation Framework
**Status**: Done
- SMPL FK with X-negated rest joints (FIFA convention)
- Camera projection/ray-casting utilities
- Codabench-compatible metrics: Global MPJPE, Local MPJPE, Total Score
- Sanity (MPJPE=0) and roundtrip (3D→2D→3D) evaluation modes

## M2: Pipeline Integration
**Status**: Done
- Full inference pipeline running on SageMaker GPU instances (ml.g4dn.xlarge)
- Docker-containerized: build, push to ECR, batch processing via SageMaker Processing Jobs
- Stages: detection → tracking → calibration → pose → camera pose estimation → 2D→3D lifting
- Per-sequence output: detection JSON with bboxes, track IDs, 2D keypoints, camera pose, 3D joints

## M3: Full Inference on Val + Test
**Status**: Done (20/20 sequences)
- All 6 val + 14 test sequences processed on SageMaker
- Results on S3: `s3://visio-datasets/fifa-skeletal-tracking-light-2025/processing/results/20260318_104226/`
- ~4–15 min per clip depending on length (569–4275 frames)

## M4: Evaluation Against GT

### Detection Quality (IoU vs GT boxes — val + test)

| Split | Sequences | Frames | Detections | Mean IoU | Matches |
|-------|-----------|--------|------------|----------|---------|
| val | 6 | 5,173 | 93,095 | 0.746 | 70,419 |
| test | 14 | 25,700 | 587,022 | 0.754 | 457,688 |
| **Total** | **20** | **30,873** | **680,117** | **0.753** | **528,107** |

### Camera Pose Accuracy (train GT — per-frame R, t available)

| Sequence | Keyframes | Rotation Error | Position Error |
|----------|-----------|---------------|----------------|
| ARG_CRO_220001 | 42 | 0.38° mean | 0.49m mean |
| ARG_CRO_221101 | 48 | 0.64° mean | 0.54m mean |
| ARG_CRO_222547 | 41 | 0.36° mean | 0.80m mean |

### Pitch Position Accuracy (train GT — tracking positions)

| Sequence | Matched | Mean Error | Median Error | P90 |
|----------|---------|------------|--------------|-----|
| ARG_CRO_220001 | 20,920 | 1.12m | 0.83m | 1.84m |
| ARG_CRO_221101 | 23,327 | 1.10m | 0.88m | 1.92m |
| ARG_CRO_222547 | 16,392 | 1.33m | 1.06m | 2.40m |

---

## Remaining Gaps

### G1: Submission Packaging
- Wire up pipeline JSON output → 15-joint submission NPZ format
- Map H36M-17 joints to FIFA 15-joint format
- Handle person slot assignment (track_id → fixed slot)

### G2: 3D Skeleton Accuracy
- Current 2D→3D lifting produces root-relative shapes with approximate scale
- Absolute-scale body model (SAM-3D-body) would enable direct PnP world lifting
- Would improve 3D joint accuracy beyond the current ray-cast + shape approach

### G3: Codabench Submission
- Submit to val leaderboard for official MPJPE score
- Iterate on weakest components based on results
