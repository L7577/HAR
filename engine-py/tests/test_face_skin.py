"""Tests for static facial skin detection."""

import numpy as np
import pytest
from har_engine.types import Keypoint
from har_engine.face_types import SkinReport
from har_engine.face_skin import (
    FaceSkinAnalyzer,
    _extract_roi,
    _edge_density,
    _texture_variance,
    _grade_from_score,
)


def _make_468_kps(mapping=None):
    """Create 468 keypoints with a realistic facial layout."""
    kps = []
    for i in range(468):
        kps.append(Keypoint(x=0.0, y=0.0, z=0.0, visibility=0.0))
    # Set basic face structure — [0,1] normalized coordinates
    kps[1] = Keypoint(x=0.50, y=0.45, z=0.0, visibility=1.0)     # nose tip (center)
    kps[168] = Keypoint(x=0.50, y=0.35, z=0.0, visibility=1.0)   # mid-eyebrow
    # Mouth corners
    kps[61] = Keypoint(x=0.42, y=0.65, z=0.0, visibility=1.0)    # left corner
    kps[291] = Keypoint(x=0.58, y=0.65, z=0.0, visibility=1.0)   # right corner
    # Eye outer corners
    kps[33] = Keypoint(x=0.38, y=0.40, z=0.0, visibility=1.0)    # left outer
    kps[263] = Keypoint(x=0.62, y=0.40, z=0.0, visibility=1.0)   # right outer
    # Eye inner corners
    kps[133] = Keypoint(x=0.47, y=0.40, z=0.0, visibility=1.0)
    kps[362] = Keypoint(x=0.53, y=0.40, z=0.0, visibility=1.0)
    # Under eyes
    kps[27] = Keypoint(x=0.41, y=0.44, z=0.0, visibility=1.0)
    kps[257] = Keypoint(x=0.59, y=0.44, z=0.0, visibility=1.0)
    # Brow peaks
    kps[65] = Keypoint(x=0.44, y=0.30, z=0.0, visibility=1.0)
    kps[295] = Keypoint(x=0.56, y=0.30, z=0.0, visibility=1.0)
    # Forehead
    kps[10] = Keypoint(x=0.50, y=0.22, z=0.0, visibility=1.0)
    # Jaw contour (0-16)
    for i in range(17):
        x = 0.38 + i * 0.24 / 16
        kps[i] = Keypoint(x=float(x), y=0.78 + abs(float(x) - 0.5) * 0.3, z=0.0, visibility=1.0)
    # Cheeks
    kps[116] = Keypoint(x=0.40, y=0.55, z=0.0, visibility=1.0)
    kps[345] = Keypoint(x=0.60, y=0.55, z=0.0, visibility=1.0)
    # Nose wings (anchor for nasolabial ROI)
    kps[64] = Keypoint(x=0.47, y=0.55, z=0.0, visibility=1.0)
    kps[294] = Keypoint(x=0.53, y=0.55, z=0.0, visibility=1.0)
    # Marionette references
    kps[147] = Keypoint(x=0.45, y=0.80, z=0.0, visibility=1.0)
    kps[377] = Keypoint(x=0.55, y=0.80, z=0.0, visibility=1.0)
    if mapping:
        for idx, (x, y, z) in mapping.items():
            kps[idx] = Keypoint(x=x, y=y, z=z, visibility=1.0)
    return kps


class TestROIExtraction:
    def test_extract_nasolabial_roi(self):
        frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        kps = _make_468_kps()
        roi, _ = _extract_roi(frame, kps, "nasolabial_left")
        assert roi is not None
        assert roi.ndim == 2
        assert roi.shape[0] > 0 and roi.shape[1] > 0

    def test_extract_roi_handles_boundary(self):
        frame = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        kps = _make_468_kps()
        roi, _ = _extract_roi(frame, kps, "forehead")
        assert roi is not None

    def test_invalid_region_returns_none(self):
        frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        kps = _make_468_kps()
        roi, _ = _extract_roi(frame, kps, "nonexistent_region")
        assert roi is None


class TestEdgeDensity:
    def test_plain_surface_low_density(self):
        plain = np.full((50, 50), 128, dtype=np.uint8)
        density = _edge_density(plain)
        assert density < 10

    def test_textured_surface_high_density(self):
        # Random noise creates many edges after Canny
        textured = np.random.randint(0, 255, (50, 50), dtype=np.uint8)
        density = _edge_density(textured)
        assert density > 5


class TestTextureVariance:
    def test_uniform_surface_low_variance(self):
        uniform = np.full((50, 50), 128, dtype=np.uint8)
        var = _texture_variance(uniform)
        assert var < 1.0

    def test_varied_surface_higher_variance(self):
        varied = np.random.randint(0, 255, (50, 50), dtype=np.uint8)
        var = _texture_variance(varied)
        assert var > 1.0


class TestGrading:
    def test_smooth(self):
        assert _grade_from_score(15.0) == "smooth"

    def test_mild(self):
        assert _grade_from_score(35.0) == "mild"

    def test_moderate(self):
        assert _grade_from_score(55.0) == "moderate"

    def test_pronounced(self):
        assert _grade_from_score(80.0) == "pronounced"


class TestFaceSkinAnalyzer:
    def test_analyze_returns_report(self):
        frame = np.random.randint(0, 255, (720, 960, 3), dtype=np.uint8)
        kps = _make_468_kps()
        analyzer = FaceSkinAnalyzer()
        report = analyzer.analyze(frame, kps)
        assert isinstance(report, SkinReport)
        assert len(report.regions) == 12
        assert 0 <= report.overall_score <= 100
        assert 20 <= report.skin_age_index <= 70
        assert len(report.recommendations) >= 0

    def test_each_expected_region_present(self):
        frame = np.random.randint(0, 255, (720, 960, 3), dtype=np.uint8)
        kps = _make_468_kps()
        analyzer = FaceSkinAnalyzer()
        report = analyzer.analyze(frame, kps)
        regions_found = {r.region for r in report.regions}
        expected = {
            "nasolabial_left", "nasolabial_right",
            "crow_feet_left", "crow_feet_right",
            "glabella",
            "forehead",
            "under_eye_left", "under_eye_right",
            "marionette_left", "marionette_right",
            "cheek_texture",
            "nose_texture",
        }
        assert regions_found == expected

    def test_all_regions_have_valid_grades(self):
        frame = np.random.randint(0, 255, (720, 960, 3), dtype=np.uint8)
        kps = _make_468_kps()
        analyzer = FaceSkinAnalyzer()
        report = analyzer.analyze(frame, kps)
        valid_grades = {"smooth", "mild", "moderate", "pronounced"}
        for r in report.regions:
            assert r.grade in valid_grades
            assert 0 <= r.score <= 100

    def test_rejects_insufficient_keypoints(self):
        analyzer = FaceSkinAnalyzer()
        with pytest.raises(ValueError):
            analyzer.analyze(
                np.zeros((100, 100, 3), dtype=np.uint8),
                [Keypoint(0, 0, 0, 0)] * 100  # only 100, not 468
            )
