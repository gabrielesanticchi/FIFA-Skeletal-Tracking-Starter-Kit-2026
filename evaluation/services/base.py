"""Abstract base class for evaluation services."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np


class BaseEvaluationService(ABC):
    """Abstract base for all evaluation services."""

    @abstractmethod
    def evaluate(self, predictions: np.ndarray, ground_truth: np.ndarray, **kwargs) -> Any:
        """Run evaluation and return metrics dataclass."""
        ...

    @abstractmethod
    def summary(self, metrics: Any) -> str:
        """Return human-readable summary of metrics."""
        ...
