"""Tests for face exercise quality evaluation."""

import pytest
from har_engine.face_types import FaceRepData, FaceRepGrade
from har_engine.face_quality import (
    score_symmetry,
    score_rom,
    score_hold,
    score_rhythm,
    evaluate_rep,
)


class TestScoreSymmetry:
    def test_perfect_symmetry(self):
        s = score_symmetry(0.0, 0.0)  # equal left/right displacement
        assert s == 1.0

    def test_good_symmetry(self):
        s = score_symmetry(0.05, 0.055)
        assert 0.85 <= s <= 1.0

    def test_poor_symmetry(self):
        s = score_symmetry(0.03, 0.08)  # large asymmetry
        assert s < 0.8


class TestScoreROM:
    def test_meets_target(self):
        s = score_rom(0.05, target=0.04)
        assert s >= 1.0

    def test_below_target(self):
        s = score_rom(0.02, target=0.04)
        assert s < 0.7


class TestScoreHold:
    def test_meets_target(self):
        s = score_hold(3500, target_ms=3000)
        assert s >= 1.0

    def test_short_hold(self):
        s = score_hold(1000, target_ms=3000)
        assert s < 0.5

    def test_none_target_returns_none(self):
        assert score_hold(3000, target_ms=None) is None


class TestScoreRhythm:
    def test_consistent_intervals(self):
        intervals = [1000, 1020, 980, 1010]
        s = score_rhythm(intervals)
        assert s > 0.85

    def test_irregular_intervals(self):
        intervals = [1000, 500, 2000, 800]
        s = score_rhythm(intervals)
        assert s < 0.7

    def test_single_rep_returns_none(self):
        assert score_rhythm([1000]) is None


class TestEvaluateRep:
    def test_good_rep_all_dimensions(self):
        rep = FaceRepData(
            max_displacement=0.06,
            symmetry_ratio=0.95,
            hold_duration_ms=3200,
            rom_score=0.9,
            timestamp_start=0.0,
            timestamp_end=2.0,
        )
        grade = evaluate_rep(
            rep,
            target_displacement=0.05,
            target_hold_ms=3000,
            symmetry_threshold=0.8,
        )
        assert grade.rep_number == 1
        assert grade.overall == "good"
        assert grade.symmetry_score > 0.8
        assert grade.rom_score > 0.8
        assert grade.hold_score is not None and grade.hold_score > 0.8
        assert len(grade.alerts) == 0

    def test_poor_rep_generates_alerts(self):
        rep = FaceRepData(
            max_displacement=0.02,
            symmetry_ratio=0.65,
            hold_duration_ms=1000,
            rom_score=0.4,
            timestamp_start=0.0,
            timestamp_end=2.0,
        )
        grade = evaluate_rep(
            rep,
            target_displacement=0.05,
            target_hold_ms=3000,
            symmetry_threshold=0.8,
        )
        assert grade.overall == "poor_form"
        assert len(grade.alerts) > 0

    def test_no_hold_for_dynamic_exercise(self):
        rep = FaceRepData(
            max_displacement=0.06,
            symmetry_ratio=0.90,
            hold_duration_ms=0,
            rom_score=0.85,
            timestamp_start=0.0,
            timestamp_end=1.5,
        )
        grade = evaluate_rep(
            rep,
            target_displacement=0.05,
            target_hold_ms=None,  # dynamic exercise
        )
        assert grade.hold_score is None
        # Should not generate hold-related alerts
        has_hold_alert = any("保持" in a for a in grade.alerts)
        assert not has_hold_alert
