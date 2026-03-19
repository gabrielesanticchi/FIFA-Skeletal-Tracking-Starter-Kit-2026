"""Full-game inference pipeline for FIFA Skeletal Tracking Challenge.

Uses PnP-based 3D skeleton lifting from the visio-tracking pipeline.
"""

from .pipeline import FullGamePipeline

__all__ = ["FullGamePipeline"]
