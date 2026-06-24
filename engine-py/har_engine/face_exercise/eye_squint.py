"""Eye squint exercise — controlled eye closure.

Target: 鱼尾纹 (crow's feet), 眼轮匝肌
Movement: squint eyes closed → relax open
"""

from har_engine.face_base import FaceExerciseAnalyzer, FaceMeshFrame
from har_engine.face_pipeline import RepCounter
from har_engine.face_quality import evaluate_rep
from har_engine.face_metrics import (
    eye_ratio,
    bilateral_symmetry,
    LEFT_EYE_INNER,
    LEFT_EYE_OUTER,
    RIGHT_EYE_INNER,
    RIGHT_EYE_OUTER,
)
from har_engine.face_types import FaceRepData, FaceRepGrade


class EyeSquintAnalyzer(FaceExerciseAnalyzer):
    """Detect eye squinting (眯眼) — controlled closure and opening of eyes.

    One rep = close eyes past threshold → open back to baseline.
    Uses eye aspect ratio (EAR) as the primary metric.
    """

    required_keypoints = [
        LEFT_EYE_INNER, LEFT_EYE_OUTER,
        RIGHT_EYE_INNER, RIGHT_EYE_OUTER,
        159, 145,   # left upper/lower eyelid
        386, 374,   # right upper/lower eyelid
    ]
    target_displacement = 0.03  # desired change in eye ratio
    target_hold_ms = None       # dynamic exercise
    symmetry_threshold = 0.85

    def __init__(self):
        self._counter = RepCounter(min_rom=0.02)
        self._baseline_left: float | None = None
        self._baseline_right: float | None = None

    def calculate_metrics(self, keypoints: FaceMeshFrame) -> dict[str, float]:
        left_ear = eye_ratio(keypoints, "left")
        right_ear = eye_ratio(keypoints, "right")
        if self._baseline_left is None:
            self._baseline_left = left_ear
            self._baseline_right = right_ear
        # Deviation from baseline (how much eye closed compared to open)
        left_close = max(0.0, self._baseline_left - left_ear)
        right_close = max(0.0, self._baseline_right - right_ear)
        sym = bilateral_symmetry(keypoints, [
            (LEFT_EYE_INNER, RIGHT_EYE_INNER),
            (LEFT_EYE_OUTER, RIGHT_EYE_OUTER),
        ])
        return {
            "left_eye_ratio": left_ear,
            "right_eye_ratio": right_ear,
            "left_close": left_close,
            "right_close": right_close,
            "avg_close": (left_close + right_close) / 2.0,
            "symmetry": sym,
        }

    def update_state(self, metrics: dict[str, float]) -> dict:
        state = self._counter.update(metrics["avg_close"])
        return {
            "phase": state.phase,
            "rep_count": self._counter.rep_count,
            "displacement": state.current_displacement,
        }

    def evaluate_rep(self, rep: FaceRepData) -> FaceRepGrade:
        return evaluate_rep(rep, self.target_displacement, self.target_hold_ms)

    def alerts(self, metrics: dict[str, float], state: dict) -> list[str]:
        result = []
        if metrics["symmetry"] < self.symmetry_threshold:
            result.append("双眼用力不均匀")
        if state.get("phase") == "moving":
            if metrics["avg_close"] < 0.015:
                result.append("眼睛再眯紧一些")
        return result

    def reset(self) -> None:
        self._counter.reset()
        self._baseline_left = None
        self._baseline_right = None
