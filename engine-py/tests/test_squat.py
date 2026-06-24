"""Tests for SquatAnalyzer."""

import pytest
import numpy as np
from har_engine.analyzers.squat import SquatAnalyzer
from har_engine.types import Keypoint, RepData


def make_keypoint(x: float, y: float, z: float = 0.0, v: float = 1.0) -> Keypoint:
    return Keypoint(x=x, y=y, z=z, visibility=v)


def make_standing_pose() -> list[Keypoint]:
    """Create a standing pose with body upright. y=0 is top of image."""
    kps = [Keypoint(0.0, 0.0, 0.0, 0.0)] * 33
    # Shoulders (top of body = small y)
    kps[11] = make_keypoint(0.42, 0.20)
    kps[12] = make_keypoint(0.58, 0.20)
    # Hips
    kps[23] = make_keypoint(0.44, 0.45)
    kps[24] = make_keypoint(0.56, 0.45)
    # Knees
    kps[25] = make_keypoint(0.45, 0.68)
    kps[26] = make_keypoint(0.55, 0.68)
    # Ankles
    kps[27] = make_keypoint(0.44, 0.93)
    kps[28] = make_keypoint(0.56, 0.93)
    # Feet
    kps[31] = make_keypoint(0.46, 0.95)
    kps[32] = make_keypoint(0.54, 0.95)
    return kps


def make_squat_bottom_pose() -> list[Keypoint]:
    """Create a deep squat pose (~90 degree knee angle)."""
    kps = [Keypoint(0.0, 0.0, 0.0, 0.0)] * 33
    kps[11] = make_keypoint(0.40, 0.35)
    kps[12] = make_keypoint(0.60, 0.35)
    kps[23] = make_keypoint(0.44, 0.52)
    kps[24] = make_keypoint(0.56, 0.52)
    # Knees forward creating acute knee angle
    kps[25] = make_keypoint(0.58, 0.68)
    kps[26] = make_keypoint(0.64, 0.68)
    # Ankles
    kps[27] = make_keypoint(0.44, 0.85)
    kps[28] = make_keypoint(0.56, 0.85)
    kps[31] = make_keypoint(0.44, 0.88)
    kps[32] = make_keypoint(0.56, 0.88)
    return kps


class TestSquatAnalyzerAngles:
    def test_standing_angles(self):
        analyzer = SquatAnalyzer()
        kps = make_standing_pose()
        angles = analyzer.calculate_angles(kps)
        # Standing legs should be close to 180 degrees
        assert angles["left_knee"] > 160
        assert angles["right_knee"] > 160
        # Torso should be nearly vertical
        assert angles["torso"] < 10

    def test_squat_bottom_angles(self):
        analyzer = SquatAnalyzer()
        kps = make_squat_bottom_pose()
        angles = analyzer.calculate_angles(kps)
        # Squat: knee should be bent
        assert angles["left_knee"] < 135
        assert angles["right_knee"] < 135


class TestSquatAnalyzerAlerts:
    def test_no_alerts_standing(self):
        analyzer = SquatAnalyzer()
        kps = make_standing_pose()
        angles = analyzer.calculate_angles(kps)
        result = analyzer.alerts(angles, "standing")
        assert result == []


class TestSquatAnalyzerRepGrading:
    def test_good_rep(self):
        analyzer = SquatAnalyzer()
        rep = RepData(
            rep_number=1,
            min_angles={"avg_knee": 90.0},
            max_torso_deviation=5.0,
            knee_over_toes_detected=False,
            frames=[],
        )
        grade = analyzer.evaluate_rep(rep)
        assert grade.grade == "good"
        assert grade.alerts == []

    def test_shallow_rep(self):
        analyzer = SquatAnalyzer()
        rep = RepData(
            rep_number=1,
            min_angles={"avg_knee": 105.0},
            max_torso_deviation=8.0,
            knee_over_toes_detected=False,
            frames=[],
        )
        grade = analyzer.evaluate_rep(rep)
        assert grade.grade == "shallow"
        assert "蹲深一些" in grade.alerts

    def test_poor_form_knee_over_toes(self):
        analyzer = SquatAnalyzer()
        rep = RepData(
            rep_number=1,
            min_angles={"avg_knee": 85.0},
            max_torso_deviation=5.0,
            knee_over_toes_detected=True,
            frames=[],
        )
        grade = analyzer.evaluate_rep(rep)
        assert grade.grade == "poor_form"
        assert any("膝盖" in a for a in grade.alerts)


class TestSquatAnalyzerUpdateState:
    def test_uses_max_not_average(self):
        """update_state feeds max(left,right) to state machine, so asymmetric
        knee angles (common with side-angle cameras) don't block detection."""
        analyzer = SquatAnalyzer()
        # Reset warmup by feeding enough frames
        for _ in range(15):
            analyzer.update_state({"left_knee": 170.0, "right_knee": 170.0, "torso": 5.0}, 0.1)

        # Left knee clearly standing, right knee still bent (side-angle)
        state = analyzer.update_state(
            {"left_knee": 140.0, "right_knee": 100.0, "torso": 5.0}, 0.1
        )
        # With max, 140 > 125 → standing candidate after hysteresis
        assert state != "bottom", (
            f"max(140,100)=140 should prevent bottom state, got '{state}'"
        )

    def test_brief_rise_triggers_ascending(self):
        """A single frame above 100° rising from deep bottom (30°) should
        immediately register as ascending candidate, not be delayed by EMA.
        This is critical for rapid pulse squats."""
        analyzer = SquatAnalyzer()
        # Deep bottom
        for _ in range(15):
            analyzer.update_state({"left_knee": 30.0, "right_knee": 30.0, "torso": 5.0}, 0.1)
        assert analyzer._state_machine.state == "bottom"

        # Rapid rise above 100 — should start ascending on first frame
        state = analyzer.update_state(
            {"left_knee": 108.0, "right_knee": 95.0, "torso": 5.0}, 0.1
        )
        # max(108,95)=108 > 100 → ascending candidate (but needs 2 frames)
        # After second frame:
        state = analyzer.update_state(
            {"left_knee": 110.0, "right_knee": 96.0, "torso": 5.0}, 0.1
        )
        assert state == "ascending", (
            f"Raw knee 110° should trigger ascending immediately, got '{state}'"
        )
