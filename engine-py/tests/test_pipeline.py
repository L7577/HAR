"""Tests for pipeline components."""

import pytest
from har_engine.pipeline import EMAFilter, KeypointSmoother, StateMachine
from har_engine.types import Keypoint


class TestEMAFilter:
    def test_initial_value(self):
        f = EMAFilter(alpha=0.5)
        assert f.update(10.0) == 10.0

    def test_convergence(self):
        f = EMAFilter(alpha=0.5)
        f.update(0.0)
        smoothed = f.update(10.0)
        assert smoothed == 5.0  # 0.5*10 + 0.5*0

    def test_reset(self):
        f = EMAFilter(alpha=0.5)
        f.update(10.0)
        f.reset()
        assert f.value is None

    def test_invalid_alpha(self):
        with pytest.raises(ValueError):
            EMAFilter(alpha=0)
        with pytest.raises(ValueError):
            EMAFilter(alpha=1.5)


class TestKeypointSmoother:
    def test_first_frame_passthrough(self):
        smoother = KeypointSmoother(alpha=0.3)
        kps = [Keypoint(x=0.5, y=0.5, z=0.0, visibility=1.0)]
        result = smoother.update(kps)
        assert result[0].x == 0.5

    def test_smoothing_applied(self):
        smoother = KeypointSmoother(alpha=0.3)
        kps1 = [Keypoint(x=0.0, y=0.5, z=0.0, visibility=1.0)]
        kps2 = [Keypoint(x=1.0, y=0.5, z=0.0, visibility=1.0)]
        smoother.update(kps1)
        result = smoother.update(kps2)
        assert result[0].x == pytest.approx(0.3)  # 0.3*1.0 + 0.7*0.0


class TestStateMachine:
    def test_initial_state(self):
        sm = StateMachine(warmup_frames=0)
        assert sm.state == "standing"
        assert sm.rep_count == 0

    def test_full_rep_cycle(self):
        """Simulate one complete squat cycle."""
        sm = StateMachine(hysteresis_frames=2, warmup_frames=0)

        # Descend: 170 -> 140 -> 110 -> 90
        for _ in range(2):
            sm.update(170)  # still standing
        assert sm.state == "standing"

        for _ in range(2):
            sm.update(140)  # trigger descending
        assert sm.state == "descending"

        for _ in range(2):
            sm.update(90)   # trigger bottom
        assert sm.state == "bottom"

        # Ascend: 110 -> 150 -> 170
        for _ in range(2):
            sm.update(110)  # trigger ascending
        assert sm.state == "ascending"

        for _ in range(2):
            sm.update(160)  # trigger standing
        assert sm.state == "standing"
        assert sm.rep_count == 1

    def test_shallow_squat_no_count(self):
        """Shallow squat that never reaches bottom should not count."""
        sm = StateMachine(hysteresis_frames=2, warmup_frames=0)

        for _ in range(2):
            sm.update(170)
        for _ in range(2):
            sm.update(130)  # descending, not deep enough
        for _ in range(2):
            sm.update(160)  # reverses back to standing
        assert sm.state == "standing"
        assert sm.rep_count == 0

    def test_reset(self):
        sm = StateMachine(hysteresis_frames=2, warmup_frames=0)
        for _ in range(2):
            sm.update(130)
        sm.reset()
        assert sm.state == "standing"
        assert sm.rep_count == 0
