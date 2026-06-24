"""Tests for face exercise pipeline components."""

import pytest
from har_engine.face_pipeline import (
    ThresholdDetector,
    HoldTimer,
    RepCounter,
    FacePipelineState,
)


class TestThresholdDetector:
    def test_initial_ready(self):
        td = ThresholdDetector(threshold=0.05, dead_zone=0.01)
        result = td.update(0.0)
        assert result.phase == "ready"

    def test_crosses_threshold_activates(self):
        td = ThresholdDetector(threshold=0.05, dead_zone=0.01)
        # Small move — no activation
        r1 = td.update(0.02)
        assert r1.phase == "ready"
        # Cross threshold → active
        r2 = td.update(0.06)
        assert r2.phase == "active"

    def test_return_to_dead_zone_completes_rep(self):
        td = ThresholdDetector(threshold=0.05, dead_zone=0.01)
        td.update(0.06)  # active
        result = td.update(0.005)  # back to dead zone
        assert result.phase == "return"
        assert result.rep_completed is True

    def test_rep_count_increments(self):
        td = ThresholdDetector(threshold=0.05, dead_zone=0.01)
        td.update(0.06)  # active
        td.update(0.005)  # return → rep 1
        assert td.rep_count == 1
        td.update(0.07)  # active again
        td.update(0.003)  # return → rep 2
        assert td.rep_count == 2

    def test_reset_clears_count(self):
        td = ThresholdDetector(threshold=0.05, dead_zone=0.01)
        td.update(0.06)
        td.update(0.005)
        assert td.rep_count == 1
        td.reset()
        assert td.rep_count == 0
        assert td.update(0.0).phase == "ready"


class TestHoldTimer:
    def test_starts_at_zero(self):
        ht = HoldTimer(target_min=0.03, target_max=0.08, min_frames=15)
        result = ht.update(0.0)
        assert result.hold_frames == 0
        assert result.is_holding is False

    def test_in_zone_accumulates_frames(self):
        ht = HoldTimer(target_min=0.03, target_max=0.08, min_frames=15)
        ht.update(0.05)
        ht.update(0.04)
        result = ht.update(0.06)
        assert result.hold_frames == 3

    def test_out_of_zone_resets_hold_counter(self):
        ht = HoldTimer(target_min=0.03, target_max=0.08, min_frames=15)
        ht.update(0.05)  # hold frame 1
        ht.update(0.05)  # hold frame 2
        ht.update(0.01)  # out of zone → resets
        result = ht.update(0.05)  # back in zone
        assert result.hold_frames == 1

    def test_hold_complete_when_min_frames_reached(self):
        ht = HoldTimer(target_min=0.03, target_max=0.08, min_frames=5)
        for _ in range(5):
            result = ht.update(0.05)
        assert result.is_holding is True
        assert result.hold_complete is True

    def test_reset(self):
        ht = HoldTimer(target_min=0.03, target_max=0.08, min_frames=5)
        for _ in range(5):
            ht.update(0.05)
        assert ht.hold_frames == 5
        ht.reset()
        assert ht.hold_frames == 0
        assert ht.update(0.0).is_holding is False


class TestRepCounter:
    def test_initial_count_zero(self):
        rc = RepCounter(min_rom=0.03)
        assert rc.rep_count == 0

    def test_full_cycle_counts_one_rep(self):
        rc = RepCounter(min_rom=0.03)
        # Start at baseline
        assert rc.update(0.0).phase == "idle"
        # Moving out (must exceed min_rom)
        assert rc.update(0.04).phase == "moving"
        # Peak
        assert rc.update(0.08).phase == "moving"
        # Returning
        assert rc.update(0.04).phase == "returning"
        # Back to baseline → rep complete
        result = rc.update(0.0)
        assert result.phase == "idle"
        assert rc.rep_count == 1

    def test_insufficient_rom_no_count(self):
        rc = RepCounter(min_rom=0.03)
        rc.update(0.02)  # below min_rom — stays idle
        result = rc.update(0.01)
        assert rc.rep_count == 0  # never crossed min_rom
        assert result.phase == "idle"

    def test_reset(self):
        rc = RepCounter(min_rom=0.03)
        rc.update(0.06)  # moving out
        rc.update(0.08)  # peak
        rc.update(0.0)   # returning
        rc.update(0.0)   # complete
        assert rc.rep_count == 1
        rc.reset()
        assert rc.rep_count == 0


class TestFacePipelineState:
    def test_default_state(self):
        state = FacePipelineState()
        assert state.phase == "idle"
        assert state.rep_count == 0
        assert state.hold_frames == 0
        assert state.current_displacement == 0.0
        assert state.is_symmetric is True

    def test_custom_state(self):
        state = FacePipelineState(
            phase="active",
            rep_count=3,
            hold_frames=12,
            current_displacement=0.06,
            is_symmetric=False,
        )
        assert state.rep_count == 3
        assert state.is_symmetric is False
