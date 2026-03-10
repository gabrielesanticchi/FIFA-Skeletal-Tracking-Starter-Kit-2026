"""Full-game inference pipeline for FIFA Skeletal Tracking Challenge.

Implements PnP-based 3D skeleton lifting: treats each camera-relative 3D
skeleton as a rigid shape and uses cv2.solvePnP to find the optimal world
placement where all joints vote together.
"""

from .pnp_lifter import PnPLifter
from .pipeline import FullGamePipeline

__all__ = ["PnPLifter", "FullGamePipeline"]
