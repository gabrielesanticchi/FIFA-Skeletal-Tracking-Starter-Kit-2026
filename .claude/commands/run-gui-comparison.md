Launch the OpenCV visualization GUI comparing GT bounding boxes + skeletons (blue) vs VISIO inference (red) on a FIFA sequence.

Usage: /run-gui-comparison [sequence] [split]
- Default sequence: ARG_CRO_220001
- Default split: train

Run the following command, replacing the sequence and split if the user provided arguments:

```
source .venv/bin/activate && python scripts/visualize_bbox_comparison.py --sequence $ARGUMENTS --split train
```

If no arguments are provided, use the default:
```
source .venv/bin/activate && python scripts/visualize_bbox_comparison.py --sequence ARG_CRO_220001 --split train
```

Controls reminder:
- Space: play/pause
- Left/Right arrows: step frames
- G: toggle GT overlay
- V: toggle VISIO overlay
- B: toggle bounding boxes
- S: toggle skeletons
- Q/Esc: quit
