"""MediaPipe FaceMesh wrapper for server-side facial keypoint extraction."""

import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from har_engine.types import Keypoint

FACE_KEYPOINTS = 468


class FaceMeshEstimator:
    """MediaPipe FaceLandmarker for server-side face analysis.

    Extracts 468 3D facial keypoints from RGB images.
    """

    def __init__(
        self,
        model_path: str | None = None,
        num_faces: int = 1,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ):
        if model_path is None:
            model_path = "/opt/har-model/face_landmarker.task"
        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.IMAGE,
            num_faces=num_faces,
            min_face_detection_confidence=min_detection_confidence,
            min_face_presence_confidence=min_tracking_confidence,
            min_tracking_confidence=min_tracking_confidence,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)

    def extract(self, frame: np.ndarray) -> list[Keypoint]:
        """Extract 468 facial keypoints from a single RGB frame.

        Returns a list of 468 Keypoints. If no face is detected, returns
        zero-visibility keypoints.
        """
        if frame.dtype != np.uint8:
            frame = (frame * 255).astype(np.uint8)

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
        result = self._landmarker.detect(mp_image)

        keypoints = [Keypoint(0.5, 0.5, 0.0, 0.0) for _ in range(FACE_KEYPOINTS)]

        if result.face_landmarks:
            for i, lm in enumerate(result.face_landmarks[0]):
                if i < FACE_KEYPOINTS:
                    keypoints[i] = Keypoint(
                        x=lm.x,
                        y=lm.y,
                        z=lm.z,
                        visibility=1.0,  # FaceLandmarker doesn't provide per-point visibility
                    )

        return keypoints

    def extract_batch(self, frames: list[np.ndarray]) -> list[list[Keypoint]]:
        """Extract facial keypoints from multiple frames."""
        return [self.extract(frame) for frame in frames]
