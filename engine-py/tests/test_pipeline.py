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

        # Standing: knee > 125 → stays standing
        for _ in range(2):
            sm.update(170)  # still standing
        assert sm.state == "standing"

        # Descend: 170 → 120 → 110 → 90
        for _ in range(2):
            sm.update(120)  # trigger descending (120 <= 125)
        assert sm.state == "descending"

        for _ in range(2):
            sm.update(90)   # trigger bottom
        assert sm.state == "bottom"

        # Ascend: 110 → 130 → 160
        for _ in range(2):
            sm.update(110)  # trigger ascending
        assert sm.state == "ascending"

        for _ in range(2):
            sm.update(130)  # trigger standing (130 >= 125)
        assert sm.state == "standing"
        assert sm.rep_count == 1

    def test_shallow_squat_no_count(self):
        """Shallow squat that never reaches bottom should not count."""
        sm = StateMachine(hysteresis_frames=2, warmup_frames=0)

        for _ in range(2):
            sm.update(170)
        for _ in range(2):
            sm.update(115)  # descending, but 115 > 100 so never reaches bottom
        for _ in range(2):
            sm.update(135)  # reverses back to standing (135 >= 125)
        assert sm.state == "standing"
        assert sm.rep_count == 0

    def test_reset(self):
        sm = StateMachine(hysteresis_frames=2, warmup_frames=0)
        for _ in range(2):
            sm.update(130)
        sm.reset()
        assert sm.state == "standing"
        assert sm.rep_count == 0

    def test_partial_rep_bounce_counts(self):
        """Bottom→ascending→bottom (partial squat without full standing)
        should count as a rep. This matches fast-paced pulse squats."""
        sm = StateMachine(hysteresis_frames=2, warmup_frames=0)

        # Start with a full rep to get into the rhythm
        for _ in range(2):
            sm.update(170)  # standing
        for _ in range(2):
            sm.update(120)  # descending
        for _ in range(2):
            sm.update(85)   # bottom
        assert sm.state == "bottom"

        # Partial rep: rise to 110°, then drop back
        for _ in range(2):
            sm.update(110)  # ascending
        assert sm.state == "ascending"
        for _ in range(2):
            sm.update(90)   # back to bottom
        assert sm.state == "bottom"
        assert sm.rep_count == 1, f"Partial rep not counted: {sm.rep_count}"

        # Another partial rep
        for _ in range(2):
            sm.update(108)  # ascending
        for _ in range(2):
            sm.update(95)   # back to bottom
        assert sm.rep_count == 2, f"Second partial rep not counted: {sm.rep_count}"

        # Third partial
        for _ in range(2):
            sm.update(105)  # ascending (barely above threshold)
        for _ in range(2):
            sm.update(92)   # back to bottom
        assert sm.rep_count == 3, f"Third partial rep not counted: {sm.rep_count}"

    def test_multi_rep_with_moderate_standing_angle(self):
        """Simulate 3 consecutive squats where standing knee angle only reaches
        128° (typical for side-angle camera or non-locking knees).
        With THRESHOLD_STANDING=125 and hysteresis=2, all 3 reps should count."""
        sm = StateMachine(hysteresis_frames=2, warmup_frames=0)

        # Rep 1 — stand, then descend (must be <=125), squat, ascend, stand
        for _ in range(2):
            sm.update(170)  # standing (170 > 125 → no transition)
        for _ in range(2):
            sm.update(120)  # descending (120 <= 125)
        for _ in range(2):
            sm.update(90)   # bottom (90 <= 100)
        for _ in range(2):
            sm.update(110)  # ascending (110 > 100)
        for _ in range(2):
            sm.update(128)  # standing (128 >= 125)
        assert sm.state == "standing"
        assert sm.rep_count == 1, f"Rep 1 not counted, rep_count={sm.rep_count}"

        # Rep 2 — quick transition, only 2 frames at standing peak
        for _ in range(2):
            sm.update(122)  # descending (122 <= 125)
        for _ in range(2):
            sm.update(85)   # bottom
        for _ in range(2):
            sm.update(108)  # ascending
        for _ in range(2):
            sm.update(127)  # standing (127 >= 125)
        assert sm.rep_count == 2, f"Rep 2 not counted, rep_count={sm.rep_count}"

        # Rep 3 — marginal case: standing peak 126°
        for _ in range(2):
            sm.update(122)  # descending
        for _ in range(2):
            sm.update(88)   # bottom
        for _ in range(2):
            sm.update(108)  # ascending
        for _ in range(2):
            sm.update(126)  # standing (126 >= 125, barely)
        assert sm.rep_count == 3, f"Rep 3 not counted, rep_count={sm.rep_count}"
