"""Squat exercise analyzer."""

import numpy as np

from har_engine.base import BaseAnalyzer
from har_engine.types import KeypointFrame, FrameResult, RepData, RepGrade
from har_engine.angle import (
    vector_angle,
    midpoint,
    torso_angle_from_vertical,
    knee_over_toes,
)
from har_engine.pipeline import EMAFilter, KeypointSmoother, StateMachine


# MediaPipe Pose keypoint indices
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_HIP = 23
RIGHT_HIP = 24
LEFT_KNEE = 25
RIGHT_KNEE = 26
LEFT_ANKLE = 27
RIGHT_ANKLE = 28
LEFT_FOOT_INDEX = 31
RIGHT_FOOT_INDEX = 32


class SquatAnalyzer(BaseAnalyzer):
    """Deep squat action analyzer using rule-based angle thresholds."""

    REQUIRED_KP = [
        LEFT_SHOULDER, RIGHT_SHOULDER,   # torso calculation
        LEFT_HIP, RIGHT_HIP,             # torso + knee angle vertex
        LEFT_KNEE, RIGHT_KNEE,           # knee angle mid-point
        LEFT_ANKLE, RIGHT_ANKLE,         # knee angle end-point
        LEFT_FOOT_INDEX, RIGHT_FOOT_INDEX,  # knee-over-toes check
    ]

    # Quality thresholds (degrees)
    GOOD_DEPTH_MAX = 100.0       # knee angle <= 100 = good depth
    OK_DEPTH_MAX = 110.0         # knee angle 100-110 = acceptable
    GOOD_TORSO_MAX = 10.0        # torso lean <= 10 = good
    OK_TORSO_MAX = 20.0          # torso lean 10-20 = acceptable

    def __init__(self):
        self._kp_smoother = KeypointSmoother(alpha=0.3)
        self._left_knee_ema = EMAFilter(alpha=0.7)
        self._right_knee_ema = EMAFilter(alpha=0.7)
        self._torso_ema = EMAFilter(alpha=0.7)
        self._state_machine = StateMachine(hysteresis_frames=2)
        self._rep_data: list[dict] = []      # collects angle snapshots for current rep
        self._completed_reps: list[RepData] = []
        self._timeline: list[dict] = []
        self._frame_timestamp: float = 0.0
        self._skip_count: int = 0            # consecutive skipped frames

    @property
    def required_keypoints(self) -> list[int]:
        return self.REQUIRED_KP

    def calculate_angles(self, keypoints: KeypointFrame) -> dict[str, float]:
        """Compute knee angles and torso angle from keypoints."""
        # Extract keypoint positions
        l_hip = keypoints[LEFT_HIP].as_array()
        r_hip = keypoints[RIGHT_HIP].as_array()
        l_knee = keypoints[LEFT_KNEE].as_array()
        r_knee = keypoints[RIGHT_KNEE].as_array()
        l_ankle = keypoints[LEFT_ANKLE].as_array()
        r_ankle = keypoints[RIGHT_ANKLE].as_array()
        l_shoulder = keypoints[LEFT_SHOULDER].as_array()
        r_shoulder = keypoints[RIGHT_SHOULDER].as_array()

        # Knee angles
        left_knee_angle = vector_angle(l_hip, l_knee, l_ankle)
        right_knee_angle = vector_angle(r_hip, r_knee, r_ankle)

        # Torso angle from vertical
        mid_shoulder = midpoint(l_shoulder, r_shoulder)
        mid_hip = midpoint(l_hip, r_hip)
        torso_angle = torso_angle_from_vertical(mid_shoulder, mid_hip)

        return {
            "left_knee": round(left_knee_angle, 1),
            "right_knee": round(right_knee_angle, 1),
            "torso": round(torso_angle, 1),
        }

    def _check_keypoints_valid(self, keypoints: KeypointFrame) -> bool:
        """Check if essential keypoints have sufficient visibility."""
        essential = [LEFT_HIP, RIGHT_HIP, LEFT_KNEE, RIGHT_KNEE]
        for idx in essential:
            if keypoints[idx].visibility < 0.5:
                return False
        return True

    def update_state(self, angles: dict[str, float], dt: float) -> str:
        """Update state machine using the straighter (more extended) knee.

        Uses max rather than average because side-angle cameras and asymmetric
        stance produce 20-30° offsets between left/right knee measurements.
        The straighter leg better indicates standing vs. squatting.

        Raw angles are already smoothed upstream by KeypointSmoother;
        additional EMA here would add lag that misses rapid pulse squats."""
        best_knee = max(angles["left_knee"], angles["right_knee"])
        return self._state_machine.update(best_knee)

    def evaluate_rep(self, rep: RepData) -> RepGrade:
        """Grade a completed rep based on depth, torso lean, and knee position."""
        depth = rep.min_angles.get("avg_knee", 180.0)

        # Grade depth
        if depth <= self.GOOD_DEPTH_MAX:
            depth_grade = "good"
        elif depth <= self.OK_DEPTH_MAX:
            depth_grade = "shallow"
        else:
            depth_grade = "poor_form"

        # Grade torso
        torso = rep.max_torso_deviation
        if torso > self.OK_TORSO_MAX:
            torso_grade = "poor_form"
        elif torso > self.GOOD_TORSO_MAX:
            torso_grade = "ok"
        else:
            torso_grade = "good"

        # Overall grade: worst of the two
        grade_order = {"good": 0, "shallow": 1, "ok": 2, "poor_form": 3}
        if grade_order.get(depth_grade, 0) >= grade_order.get(torso_grade, 0):
            overall = depth_grade
        else:
            overall = torso_grade
        if rep.knee_over_toes_detected:
            overall = "poor_form"

        alerts = []
        if depth > self.GOOD_DEPTH_MAX:
            alerts.append("蹲深一些")
        if depth > self.OK_DEPTH_MAX:
            alerts.append("深度严重不足")
        if torso > self.GOOD_TORSO_MAX:
            alerts.append("腰背挺直")
        if rep.knee_over_toes_detected:
            alerts.append("膝盖不要超过脚尖")

        return RepGrade(
            rep_number=rep.rep_number,
            depth_angle=round(depth, 1),
            torso_deviation=round(rep.max_torso_deviation, 1),
            knee_over_toes=rep.knee_over_toes_detected,
            grade=overall,
            alerts=alerts,
        )

    def alerts(self, angles: dict[str, float], state: str) -> list[str]:
        """Generate real-time coaching alerts."""
        result = []
        avg_knee = (angles["left_knee"] + angles["right_knee"]) / 2.0
        torso = angles["torso"]

        # Form alerts during descent and bottom
        if state in ("descending", "bottom"):
            if torso > self.GOOD_TORSO_MAX:
                result.append("腰背挺直")

        if state == "bottom":
            if avg_knee > self.GOOD_DEPTH_MAX:
                result.append("蹲深一些")

        return result
