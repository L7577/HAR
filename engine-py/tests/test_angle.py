"""Tests for angle calculation utilities."""

import numpy as np
import pytest
from har_engine.angle import (
    vector_angle,
    midpoint,
    torso_angle_from_vertical,
    knee_over_toes,
)


class TestVectorAngle:
    def test_right_angle(self):
        """90-degree angle at origin."""
        a = np.array([1.0, 0.0, 0.0])
        b = np.array([0.0, 0.0, 0.0])
        c = np.array([0.0, 1.0, 0.0])
        assert pytest.approx(vector_angle(a, b, c), abs=0.001) == 90.0

    def test_straight_line(self):
        """Three collinear points = 180 degrees."""
        a = np.array([1.0, 0.0, 0.0])
        b = np.array([0.0, 0.0, 0.0])
        c = np.array([-1.0, 0.0, 0.0])
        assert pytest.approx(vector_angle(a, b, c), abs=0.001) == 180.0

    def test_45_degree(self):
        """45-degree angle."""
        a = np.array([1.0, 0.0, 0.0])
        b = np.array([0.0, 0.0, 0.0])
        c = np.array([1.0, 1.0, 0.0])
        assert pytest.approx(vector_angle(a, b, c), abs=0.001) == 45.0

    def test_acute_knee_angle(self):
        """Simulate a deep squat knee angle (~80 degrees)."""
        hip = np.array([0.1, 1.0, 0.0])
        knee = np.array([0.5, 0.5, 0.0])
        ankle = np.array([0.0, 0.2, 0.0])
        angle = vector_angle(hip, knee, ankle)
        assert 70 < angle < 90


class TestMidpoint:
    def test_midpoint_2d(self):
        a = np.array([0.0, 0.0, 0.0])
        b = np.array([2.0, 2.0, 0.0])
        m = midpoint(a, b)
        np.testing.assert_array_equal(m, np.array([1.0, 1.0, 0.0]))


class TestTorsoAngle:
    def test_vertical_torso(self):
        """Torso perfectly vertical = 0 degree deviation."""
        mid_shoulder = np.array([0.5, 0.4, 0.0])  # above hips in screen coords (y=0 is top)
        mid_hip = np.array([0.5, 0.7, 0.0])
        assert pytest.approx(torso_angle_from_vertical(mid_shoulder, mid_hip), abs=0.001) == 0.0

    def test_leaning_torso(self):
        """Torso leaning forward ~45 degrees."""
        mid_shoulder = np.array([0.3, 0.4, 0.0])
        mid_hip = np.array([0.5, 0.7, 0.0])
        angle = torso_angle_from_vertical(mid_shoulder, mid_hip)
        assert 30 < angle < 60


class TestKneeOverToes:
    def test_knee_behind_toes(self):
        """Knee x <= foot_index x, knee NOT over toes."""
        knee = np.array([0.4, 0.5, 0.0])
        ankle = np.array([0.45, 0.3, 0.0])
        foot_index = np.array([0.5, 0.28, 0.0])
        assert knee_over_toes(knee, ankle, foot_index) is False

    def test_knee_past_toes(self):
        """Knee x > foot_index x, knee IS over toes."""
        knee = np.array([0.6, 0.5, 0.0])
        ankle = np.array([0.45, 0.3, 0.0])
        foot_index = np.array([0.5, 0.28, 0.0])
        assert knee_over_toes(knee, ankle, foot_index) is True
