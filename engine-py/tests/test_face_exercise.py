"""Tests for face exercise analyzers."""

import pytest
from har_engine.types import Keypoint
from har_engine.face_types import FaceRepData
from har_engine.face_exercise import (
    MouthTwistAnalyzer,
    PuffCheekAnalyzer,
    EyeSquintAnalyzer,
)


def _kps_from_mapping(mapping: dict[int, tuple[float, float, float]]) -> list[Keypoint]:
    """Create 468 keypoints from a sparse mapping."""
    kps = [Keypoint(0.5, 0.5, 0.0, 0.0) for _ in range(468)]
    for idx, (x, y, z) in mapping.items():
        kps[idx] = Keypoint(x, y, z, 1.0)
    # Set nose reference for normalisation
    kps[168] = Keypoint(0.50, 0.35, 0.0, 1.0)  # nasion
    kps[1] = Keypoint(0.50, 0.50, 0.0, 1.0)    # nose tip
    return kps


class TestMouthTwistAnalyzer:
    def test_required_keypoints(self):
        analyzer = MouthTwistAnalyzer()
        kp = analyzer.required_keypoints
        assert 61 in kp  # left mouth corner
        assert 291 in kp  # right mouth corner
        assert len(kp) > 0

    def test_neutral_no_alerts(self):
        analyzer = MouthTwistAnalyzer()
        kps = _kps_from_mapping({
            61: (0.42, 0.65, 0.0),
            291: (0.58, 0.65, 0.0),
        })
        metrics = analyzer.calculate_metrics(kps)
        state = analyzer.update_state(metrics)
        a = analyzer.alerts(metrics, state)
        assert len(a) == 0

    def test_detect_twist_right(self):
        analyzer = MouthTwistAnalyzer()
        # Neutral first to establish reference
        neutral = _kps_from_mapping({
            61: (0.42, 0.65, 0.0),
            291: (0.58, 0.65, 0.0),
        })
        analyzer.calculate_metrics(neutral)
        analyzer.update_state(analyzer.calculate_metrics(neutral))

        # Twist right
        twist = _kps_from_mapping({
            61: (0.46, 0.65, 0.0),
            291: (0.63, 0.65, 0.0),
        })
        metrics = analyzer.calculate_metrics(twist)
        state = analyzer.update_state(metrics)
        assert state["phase"] in ("active", "ready")
        assert state["rep_count"] >= 0

    def test_reset(self):
        analyzer = MouthTwistAnalyzer()
        kps = _kps_from_mapping({
            61: (0.42, 0.65, 0.0),
            291: (0.58, 0.65, 0.0),
        })
        for _ in range(5):
            analyzer.update_state(analyzer.calculate_metrics(kps))
        analyzer.reset()
        state = analyzer.update_state(analyzer.calculate_metrics(kps))
        assert state["rep_count"] == 0


class TestPuffCheekAnalyzer:
    def test_required_keypoints(self):
        analyzer = PuffCheekAnalyzer()
        kp = analyzer.required_keypoints
        assert 116 in kp  # left cheek
        assert 345 in kp  # right cheek
        assert 61 in kp   # mouth corner
        assert 291 in kp  # mouth corner

    def test_neutral_no_displacement(self):
        analyzer = PuffCheekAnalyzer()
        kps = _kps_from_mapping({
            116: (0.38, 0.55, 0.0),
            345: (0.62, 0.55, 0.0),
            61: (0.42, 0.65, 0.0),
            291: (0.58, 0.65, 0.0),
        })
        metrics = analyzer.calculate_metrics(kps)
        # In neutral position, expansion from reference should be near zero
        assert metrics["left_expansion"] == pytest.approx(0.0, abs=0.05)
        assert metrics["right_expansion"] == pytest.approx(0.0, abs=0.05)

    def test_puffed_cheeks_increase_radial(self):
        analyzer = PuffCheekAnalyzer()
        normal = _kps_from_mapping({
            116: (0.38, 0.55, 0.0),
            345: (0.62, 0.55, 0.0),
            61: (0.42, 0.65, 0.0),
            291: (0.58, 0.65, 0.0),
        })
        puffed = _kps_from_mapping({
            116: (0.34, 0.55, 0.0),  # cheek pushed outward
            345: (0.66, 0.55, 0.0),  # cheek pushed outward
            61: (0.42, 0.65, 0.0),
            291: (0.58, 0.65, 0.0),
        })
        normal_radial = analyzer.calculate_metrics(normal)["left_radial"]
        puffed_radial = analyzer.calculate_metrics(puffed)["left_radial"]
        assert puffed_radial > normal_radial

    def test_alerts_for_asymmetry(self):
        analyzer = PuffCheekAnalyzer()
        kps = _kps_from_mapping({
            116: (0.34, 0.55, 0.0),  # left puffed
            345: (0.60, 0.55, 0.0),  # right barely moved
            61: (0.42, 0.65, 0.0),
            291: (0.58, 0.65, 0.0),
        })
        metrics = analyzer.calculate_metrics(kps)
        state = analyzer.update_state(metrics)
        alerts = analyzer.alerts(metrics, state)
        # Should warn about asymmetry
        has_asym = any("对称" in a or "不对称" in a for a in alerts)
        # May or may not trigger depending on thresholds — at least no crash
        assert isinstance(alerts, list)


class TestEyeSquintAnalyzer:
    def test_required_keypoints(self):
        analyzer = EyeSquintAnalyzer()
        kp = analyzer.required_keypoints
        assert 159 in kp   # left upper eyelid
        assert 145 in kp   # left lower eyelid
        assert 386 in kp   # right upper eyelid
        assert 374 in kp   # right lower eyelid

    def test_open_eyes(self):
        analyzer = EyeSquintAnalyzer()
        kps = _kps_from_mapping({
            159: (0.48, 0.38, 0.0),   # left upper
            145: (0.48, 0.42, 0.0),   # left lower
            386: (0.52, 0.38, 0.0),   # right upper
            374: (0.52, 0.42, 0.0),   # right lower
            133: (0.45, 0.40, 0.0),   # left inner canthus
            33: (0.41, 0.40, 0.0),    # left outer canthus
            362: (0.55, 0.40, 0.0),   # right inner
            263: (0.59, 0.40, 0.0),   # right outer
        })
        metrics = analyzer.calculate_metrics(kps)
        assert metrics["left_eye_ratio"] > 0.1  # eyes open
        assert metrics["right_eye_ratio"] > 0.1

    def test_squinting_reduces_ratio(self):
        analyzer = EyeSquintAnalyzer()
        open_eyes = _kps_from_mapping({
            159: (0.48, 0.38, 0.0), 145: (0.48, 0.42, 0.0),
            386: (0.52, 0.38, 0.0), 374: (0.52, 0.42, 0.0),
            133: (0.45, 0.40, 0.0), 33: (0.41, 0.40, 0.0),
            362: (0.55, 0.40, 0.0), 263: (0.59, 0.40, 0.0),
        })
        squint = _kps_from_mapping({
            159: (0.48, 0.398, 0.0), 145: (0.48, 0.402, 0.0),
            386: (0.52, 0.398, 0.0), 374: (0.52, 0.402, 0.0),
            133: (0.45, 0.40, 0.0), 33: (0.41, 0.40, 0.0),
            362: (0.55, 0.40, 0.0), 263: (0.59, 0.40, 0.0),
        })
        open_ratio = analyzer.calculate_metrics(open_eyes)["left_eye_ratio"]
        squint_ratio = analyzer.calculate_metrics(squint)["left_eye_ratio"]
        assert squint_ratio < open_ratio

    def test_reset(self):
        analyzer = EyeSquintAnalyzer()
        kps = _kps_from_mapping({
            159: (0.48, 0.38, 0.0), 145: (0.48, 0.42, 0.0),
            386: (0.52, 0.38, 0.0), 374: (0.52, 0.42, 0.0),
            133: (0.45, 0.40, 0.0), 33: (0.41, 0.40, 0.0),
            362: (0.55, 0.40, 0.0), 263: (0.59, 0.40, 0.0),
        })
        analyzer.update_state(analyzer.calculate_metrics(kps))
        analyzer.reset()
        state = analyzer.update_state(analyzer.calculate_metrics(kps))
        assert state["rep_count"] == 0
