"""Tests for the face exercise recommendation engine."""

import pytest
from har_engine.face_types import SkinReport, RegionScore, ExercisePlan
from har_engine.face_recommend import recommend


def _make_report(hot_spots: dict[str, float], symmetry: float = 88.0) -> SkinReport:
    """Create a minimal SkinReport with specified hot spot scores."""
    regions = []
    default_regions = {
        "nasolabial_left": 20.0, "nasolabial_right": 20.0,
        "crow_feet_left": 20.0, "crow_feet_right": 20.0,
        "glabella": 20.0, "forehead": 20.0,
        "under_eye_left": 20.0, "under_eye_right": 20.0,
        "marionette_left": 20.0, "marionette_right": 20.0,
        "cheek_texture": 20.0, "nose_texture": 20.0,
    }
    scores = {**default_regions, **hot_spots}
    for name, score in scores.items():
        grade = "smooth" if score < 25 else "mild" if score < 45 else "moderate" if score < 70 else "pronounced"
        regions.append(RegionScore(name, score, grade, 0.8))
    return SkinReport(
        regions=regions,
        overall_score=30.0,
        skin_age_index=30,
        symmetry_score=symmetry,
        skin_tone_uniformity=75.0,
        hot_spots={k: v for k, v in scores.items() if v >= 40},
        recommendations=[],
    )


class TestRecommendations:
    def test_nasolabial_triggers_mouth_exercises(self):
        report = _make_report({"nasolabial_left": 65.0, "nasolabial_right": 60.0})
        plans = recommend(report)
        exercise_ids = {p.exercise_id for p in plans}
        assert "puff_cheek" in exercise_ids
        assert "mouth_twist" in exercise_ids

    def test_crow_feet_triggers_eye_exercises(self):
        report = _make_report({"crow_feet_left": 55.0, "crow_feet_right": 52.0})
        plans = recommend(report)
        exercise_ids = {p.exercise_id for p in plans}
        assert "eye_squint" in exercise_ids

    def test_low_scores_skip_aggressive_plans(self):
        report = _make_report({
            "nasolabial_left": 15.0, "nasolabial_right": 12.0,
            "crow_feet_left": 20.0, "crow_feet_right": 18.0,
        })
        plans = recommend(report)
        # Low scores (< 30) should produce few if any plans
        for p in plans:
            assert p.sets <= 2

    def test_high_scores_increase_volume(self):
        report = _make_report({"nasolabial_left": 80.0, "nasolabial_right": 78.0})
        plans = recommend(report)
        mouth_plans = [p for p in plans if p.exercise_id in ("puff_cheek", "mouth_twist")]
        for p in mouth_plans:
            assert p.sets >= 2

    def test_asymmetry_triggers_unilateral(self):
        report = _make_report({}, symmetry=74.0)  # below 82 threshold
        plans = recommend(report)
        exercise_ids = {p.exercise_id for p in plans}
        assert "uni_puff" in exercise_ids or "uni_smile" in exercise_ids

    def test_shallow_asymmetry_no_unilateral(self):
        report = _make_report({}, symmetry=90.0)  # good symmetry
        plans = recommend(report)
        exercise_ids = {p.exercise_id for p in plans}
        # Should not trigger uni exercises for symmetric face
        assert "uni_puff" not in exercise_ids

    def test_each_plan_has_valid_structure(self):
        report = _make_report({
            "nasolabial_left": 70.0, "nasolabial_right": 68.0,
            "crow_feet_left": 55.0, "crow_feet_right": 50.0,
            "glabella": 45.0,
        })
        plans = recommend(report)
        assert len(plans) > 0
        for p in plans:
            assert p.exercise_id
            assert p.display_name
            assert p.target_area
            assert p.sets >= 1
            assert p.reps_per_set >= 1
            assert isinstance(p.quality_targets, dict)
            assert len(p.quality_targets) > 0

    def test_deduplicates_exercises(self):
        report = _make_report({
            "nasolabial_left": 70.0, "nasolabial_right": 68.0,
            "crow_feet_left": 55.0, "crow_feet_right": 50.0,
        })
        plans = recommend(report)
        ids = [p.exercise_id for p in plans]
        assert len(ids) == len(set(ids))  # no duplicates
