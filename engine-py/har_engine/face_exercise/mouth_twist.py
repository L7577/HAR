"""Mouth twist exercise — lateral mouth corner displacement.

Target: 法令纹 (nasolabial folds)
Movement: alternating left/right mouth corner displacement
"""

from har_engine.face_base import FaceExerciseAnalyzer, FaceMeshFrame
from har_engine.face_pipeline import ThresholdDetector
from har_engine.face_quality import evaluate_rep
from har_engine.face_metrics import (
    mouth_corner_displacement,
    bilateral_symmetry,
    LEFT_MOUTH_CORNER,
    RIGHT_MOUTH_CORNER,
)
from har_engine.face_types import FaceRepData, FaceRepGrade


class MouthTwistAnalyzer(FaceExerciseAnalyzer):
    """Detect alternating left/right mouth corner twists.

    One rep = twist left → return to center → twist right → return to center
    (or vice versa). Quality assessed on symmetry and displacement.
    """

    required_keypoints = [
        LEFT_MOUTH_CORNER, RIGHT_MOUTH_CORNER,
        168, 1,  # nose reference for normalisation
    ]
    target_displacement = 0.04
    target_hold_ms = None  # dynamic exercise, no static hold
    symmetry_threshold = 0.8

    def __init__(self):
        self._detector = ThresholdDetector(threshold=0.04, dead_zone=0.01)
        self._reference: FaceMeshFrame | None = None

    def calculate_metrics(self, keypoints: FaceMeshFrame) -> dict[str, float]:
        if self._reference is None:
            self._reference = keypoints
        # Use average horizontal displacement of both corners as the signal
        left_disp = mouth_corner_displacement(keypoints, self._reference, "left")
        right_disp = mouth_corner_displacement(keypoints, self._reference, "right")
        sym = bilateral_symmetry(keypoints, [(LEFT_MOUTH_CORNER, RIGHT_MOUTH_CORNER)])
        return {
            "left_h": left_disp["horizontal"],
            "right_h": right_disp["horizontal"],
            "avg_displacement": abs(left_disp["horizontal"] + right_disp["horizontal"]) / 2.0,
            "symmetry": sym,
        }

    def update_state(self, metrics: dict[str, float]) -> dict:
        state = self._detector.update(metrics["avg_displacement"])
        return {
            "phase": state.phase,
            "rep_count": self._detector.rep_count,
            "displacement": state.current_displacement,
        }

    def evaluate_rep(self, rep: FaceRepData) -> FaceRepGrade:
        return evaluate_rep(rep, self.target_displacement, self.target_hold_ms)

    def alerts(self, metrics: dict[str, float], state: dict) -> list[str]:
        result = []
        if metrics["symmetry"] < self.symmetry_threshold:
            result.append("嘴部动作不对称")
        if state.get("phase") == "active":
            if metrics["avg_displacement"] < 0.03:
                result.append("扭动幅度大一些")
        return result

    def reset(self) -> None:
        self._detector.reset()
        self._reference = None
