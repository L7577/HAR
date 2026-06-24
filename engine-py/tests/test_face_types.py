"""Tests for face analysis data types."""

import pytest
from har_engine.face_types import (
    RegionScore,
    SkinReport,
    ExercisePlan,
    FaceRepData,
    FaceRepGrade,
)


class TestRegionScore:
    def test_create_region_score(self):
        rs = RegionScore(
            region="nasolabial_left",
            score=72.5,
            grade="moderate",
            confidence=0.85,
        )
        assert rs.region == "nasolabial_left"
        assert rs.score == 72.5
        assert rs.grade == "moderate"
        assert rs.confidence == 0.85

    def test_score_clamped_zero_to_100(self):
        rs = RegionScore("test", score=150.0, grade="pronounced", confidence=1.0)
        assert 0 <= rs.score <= 100
        assert rs.score == 100.0

    def test_confidence_clamped_zero_to_1(self):
        rs = RegionScore("test", score=50.0, grade="mild", confidence=2.5)
        assert 0 <= rs.confidence <= 1
        assert rs.confidence == 1.0


class TestSkinReport:
    def test_create_skin_report(self):
        report = SkinReport(
            regions=[],
            overall_score=65.0,
            skin_age_index=35,
            symmetry_score=88.0,
            skin_tone_uniformity=72.0,
            hot_spots={},
            recommendations=[],
        )
        assert report.overall_score == 65.0
        assert report.skin_age_index == 35
        assert report.symmetry_score == 88.0

    def test_skin_age_index_clamped_20_to_70(self):
        report = SkinReport([], 50.0, 15, 80.0, 60.0, {}, [])
        assert report.skin_age_index == 20

        report2 = SkinReport([], 50.0, 85, 80.0, 60.0, {}, [])
        assert report2.skin_age_index == 70

    def test_default_raw_frame_path(self):
        report = SkinReport([], 50.0, 30, 80.0, 60.0, {}, [])
        assert report.raw_frame_path is None


class TestExercisePlan:
    def test_create_exercise_plan(self):
        plan = ExercisePlan(
            exercise_id="puff_cheek",
            display_name="鼓腮练习",
            target_area="法令纹",
            sets=3,
            reps_per_set=15,
            hold_seconds=3,
            quality_targets={"symmetry": 0.9, "displacement": 0.05},
        )
        assert plan.sets == 3
        assert plan.reps_per_set == 15
        assert plan.hold_seconds == 3

    def test_hold_seconds_optional(self):
        plan = ExercisePlan(
            exercise_id="mouth_twist",
            display_name="扭嘴",
            target_area="法令纹",
            sets=2,
            reps_per_set=10,
            hold_seconds=None,
            quality_targets={"symmetry": 0.85},
        )
        assert plan.hold_seconds is None


class TestFaceRepData:
    def test_create_face_rep_data(self):
        rep = FaceRepData(
            max_displacement=0.06,
            symmetry_ratio=0.92,
            hold_duration_ms=3200,
            rom_score=0.85,
            timestamp_start=1.5,
            timestamp_end=2.8,
        )
        assert rep.max_displacement == 0.06
        assert rep.symmetry_ratio == 0.92
        assert rep.hold_duration_ms == 3200


class TestFaceRepGrade:
    def test_create_face_rep_grade(self):
        grade = FaceRepGrade(
            rep_number=1,
            symmetry_score=0.88,
            rom_score=0.75,
            hold_score=0.90,
            rhythm_score=None,
            overall="ok",
            alerts=["左侧幅度偏小"],
        )
        assert grade.rep_number == 1
        assert grade.overall == "ok"
        assert grade.rhythm_score is None

    def test_good_rep_no_alerts(self):
        grade = FaceRepGrade(
            rep_number=1,
            symmetry_score=0.95,
            rom_score=0.90,
            hold_score=0.95,
            rhythm_score=None,
            overall="good",
            alerts=[],
        )
        assert grade.overall == "good"
        assert len(grade.alerts) == 0
