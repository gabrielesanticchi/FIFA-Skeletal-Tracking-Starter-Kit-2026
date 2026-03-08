Challenge Overview
The FIFA AI Computer Vision Innovation Challenge aims to generate accurate skeletal tracking data using only the main broadcast camera (Camera 1) from football matches. This initiative seeks to democratise access to advanced tracking technologies that are currently limited to elite competitions due to high infrastructure costs.

Task
Participants are challenged to develop methods capable of estimating full-body skeletal poses of all players in a match using footage from a single, dynamic broadcast camera. The approach needs to deal with challenges such as occlusion, motion blur and camera calibration as the broadcast camera moves and zooms during play.

Data
Camera intrinsic and extrinsic parameters (for first frame)
Player IDs and bounding boxes
Starter kit which offers a reference implementation to help participants get started.
Links
Details on data and starter-kit are available at: https://github.com/FIFA-Skeletal-Light-Tracking-Challenge/FIFA-Skeletal-Tracking-Starter-Kit-2026
Official FIFA challenge page available at: https://inside.fifa.com/innovation/innovation-programme/skeletal-tracking

Evaluation Criteria
Submissions will be evaluated using the following metrics:

Global MPJPE (Mean Per Joint Position Error): Measures the absolute error per joint between the prediction and ground truth.
Local MPJPE (Mean Per Joint Position Error relative to root joints): Captures local accuracy by evaluating joint positions relative to the root joint. Unlike PA-MPJPE, no scaling or rotation is applied.

The final score is computed as:
Final Score = global MPJPE + 5 × Local MPJPE

The weighting factor 5 ensures that both terms contribute meaningfully. As local MPJPE is typically an order of magnitude smaller, this scaling brings them to a comparable range.