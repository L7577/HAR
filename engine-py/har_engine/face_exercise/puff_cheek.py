"""Puff cheek exercise — bilateral cheek expansion with hold.

Target: 法令纹 (nasolabial folds), 面颊松弛
Movement: inflate both cheeks, hold, release
"""

from har_engine.face_base import FaceExerciseAnalyzer, FaceMeshFrame
from har_engine.face_pipeline import HoldTimer, ThresholdDetector
from har_engine.face_quality import evaluate_rep
from har_engine.face_metrics import (
    cheek_radial,
    bilateral_symmetry,
    LEFT_CHEEK,
    RIGHT_CHEEK,
    LEFT_MOUTH_CORNER,
    RIGHT_MOUTH_CORNER,
)
from har_engine.face_types import FaceRepData, FaceRepGrade


class PuffCheekAnalyzer(FaceExerciseAnalyzer):
    """Detect cheek puffing (鼓腮) with hold duration tracking.

    One rep = puff cheeks past threshold → hold for target duration → release.
    """

    required_keypoints = [
        LEFT_CHEEK, RIGHT_CHEEK,
        LEFT_MOUTH_CORNER, RIGHT_MOUTH_CORNER,
        168, 1,
    ]
    target_displacement = 0.04
    target_hold_ms = 3000  # 3-second hold
    symmetry_threshold = 0.8

    def __init__(self):
        self._detector = ThresholdDetector(threshold=0.04, dead_zone=0.01)
        self._hold_timer = HoldTimer(target_min=0.03, target_max=0.15, min_frames=15)
        self._reference: FaceMeshFrame | None = None

    def calculate_metrics(self, keypoints: FaceMeshFrame) -> dict[str, float]:
        if self._reference is None:
            self._reference = keypoints
        left_r = cheek_radial(keypoints, "left")
        right_r = cheek_radial(keypoints, "right")
        # Reference radial distances
        ref_left = cheek_radial(self._reference, "left")
        ref_right = cheek_radial(self._reference, "right")
        sym = bilateral_symmetry(keypoints, [
            (LEFT_CHEEK, RIGHT_CHEEK),
            (LEFT_MOUTH_CORNER, RIGHT_MOUTH_CORNER),
        ])
        return {
            "left_radial": left_r,
            "right_radial": right_r,
            "left_expansion": max(0.0, left_r - ref_left),
            "right_expansion": max(0.0, right_r - ref_right),
            "avg_expansion": (max(0.0, left_r - ref_left) + max(0.0, right_r - ref_right)) / 2.0,
            "symmetry": sym,
        }

    def update_state(self, metrics: dict[str, float]) -> dict:
        detector_state = self._detector.update(metrics["avg_expansion"])
        hold_state = self._hold_timer.update(metrics["avg_expansion"])
        return {
            "phase": detector_state.phase,
            "rep_count": self._detector.rep_count,
            "displacement": detector_state.current_displacement,
            "hold_frames": hold_state.hold_frames,
            "is_holding": hold_state.is_holding,
            "hold_complete": hold_state.hold_complete,
        }

    def evaluate_rep(self, rep: FaceRepData) -> FaceRepGrade:
        return evaluate_rep(rep, self.target_displacement, self.target_hold_ms)

    def alerts(self, metrics: dict[str, float], state: dict) -> list[str]:
        result = []
        if metrics["symmetry"] < self.symmetry_threshold:
            result.append("鼓腮不对称，弱侧多用力")
        if state.get("phase") == "active" and not state.get("is_holding"):
            if metrics["avg_expansion"] < 0.03:
                result.append("鼓气力度大一些")
        return result

    def reset(self) -> None:
        self._detector.reset()
        self._hold_timer.reset()
        self._reference = None
