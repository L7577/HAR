"""Abstract base for pose estimators."""

from abc import ABC, abstractmethod
import numpy as np
from har_engine.types import KeypointFrame


class BasePoseEstimator(ABC):
    """Abstract interface for pose estimation backends.

    Implementations can use MediaPipe, YOLO, RTMPose, etc.
    """

    @abstractmethod
    def extract(self, frame: np.ndarray) -> KeypointFrame:
        """Extract 33 keypoints from a single RGB image frame.

        Args:
            frame: RGB image as numpy array (H, W, 3), uint8.

        Returns:
            List of 33 Keypoint objects.
        """
        ...

    @abstractmethod
    def extract_batch(
        self, frames: list[np.ndarray]
    ) -> list[KeypointFrame]:
        """Extract keypoints from multiple frames (may be optimized).

        Args:
            frames: List of RGB image arrays.

        Returns:
            List of KeypointFrame (one per input frame).
        """
        ...
