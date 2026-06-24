"""MediaPipe Pose implementation for server-side keypoint extraction."""

import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from har_engine.types import Keypoint, KeypointFrame
from .base import BasePoseEstimator
from .schemas import NUM_KEYPOINTS


class MediaPipeEstimator(BasePoseEstimator):
    """MediaPipe Pose estimator for server-side (offline video analysis).

    Uses MediaPipe's Python API with the PoseLandmarker task.
    """

    def __init__(
        self,
        model_path: str | None = None,
        num_poses: int = 1,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ):
        """Initialize the MediaPipe pose estimator.

        Args:
            model_path: Path to pose landmarker .task file.
                        If None, downloads the default heavy model.
            num_poses: Maximum number of poses to detect.
            min_detection_confidence: Minimum confidence for detection.
            min_tracking_confidence: Minimum confidence for tracking.
        """
        if model_path is None:
            model_path = "/opt/har-model/pose_landmarker_heavy.task"
        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.PoseLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.IMAGE,
            num_poses=num_poses,
            min_pose_detection_confidence=min_detection_confidence,
            min_pose_presence_confidence=min_tracking_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._landmarker = vision.PoseLandmarker.create_from_options(options)

    def extract(self, frame: np.ndarray) -> KeypointFrame:
        """Extract keypoints from a single frame."""
        # MediaPipe expects RGB
        if frame.dtype != np.uint8:
            frame = (frame * 255).astype(np.uint8)

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
        result = self._landmarker.detect(mp_image)

        keypoints = [Keypoint(0.0, 0.0, 0.0, 0.0) for _ in range(NUM_KEYPOINTS)]

        if result.pose_landmarks:
            for i, lm in enumerate(result.pose_landmarks[0]):
                if i < NUM_KEYPOINTS:
                    keypoints[i] = Keypoint(
                        x=lm.x, y=lm.y, z=lm.z,
                        visibility=lm.visibility if hasattr(lm, 'visibility') else 1.0,
                    )

        return keypoints

    def extract_batch(
        self, frames: list[np.ndarray]
    ) -> list[KeypointFrame]:
        """Extract keypoints from multiple frames."""
        return [self.extract(frame) for frame in frames]
