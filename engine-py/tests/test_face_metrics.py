"""Tests for face geometry metrics."""

import numpy as np
import pytest
from har_engine.types import Keypoint
from har_engine.face_metrics import (
    mouth_width,
    eye_ratio,
    cheek_radial,
    mouth_corner_displacement,
    brow_height,
    normalise,
    bilateral_symmetry,
)


def _make_kp(x: float, y: float, z: float = 0.0, v: float = 1.0) -> Keypoint:
    return Keypoint(x=x, y=y, z=z, visibility=v)


def _make_468_kps(mapping: dict[int, tuple[float, float, float]]) -> list[Keypoint]:
    """Create 468 keypoints with specified positions at given indices, rest at origin."""
    kps = [_make_kp(0.0, 0.0, 0.0, 0.0) for _ in range(468)]
    for idx, (x, y, z) in mapping.items():
        kps[idx] = _make_kp(x, y, z, 1.0)
    return kps


class TestMouthWidth:
    def test_normal_face(self):
        kps = _make_468_kps({
            61: (-0.05, 0.70, 0.0),
            291: (0.05, 0.70, 0.0),
            168: (0.00, 0.35, 0.0),   # nose bridge for normalisation
            1: (0.00, 0.45, 0.0),     # nose tip
        })
        w = mouth_width(kps)
        assert 0.5 < w < 2.0

    def test_puffed_stretches_mouth(self):
        normal = _make_468_kps({
            61: (-0.05, 0.70, 0.0),
            291: (0.05, 0.70, 0.0),
            168: (0.00, 0.35, 0.0),
            1: (0.00, 0.45, 0.0),
        })
        puffed = _make_468_kps({
            61: (-0.08, 0.70, 0.0),
            291: (0.08, 0.70, 0.0),
            168: (0.00, 0.35, 0.0),
            1: (0.00, 0.45, 0.0),
        })
        assert mouth_width(puffed) > mouth_width(normal)


class TestEyeRatio:
    def test_open_eye(self):
        kps = _make_468_kps({
            133: (-0.04, 0.40, 0.0),   # left eye inner
            33: (-0.08, 0.40, 0.0),    # left eye outer
            159: (-0.06, 0.38, 0.0),   # left eye upper
            145: (-0.06, 0.42, 0.0),   # left eye lower
        })
        ratio = eye_ratio(kps, "left")
        assert ratio > 0.15

    def test_squinting_lowers_ratio(self):
        open_eye = _make_468_kps({
            133: (-0.04, 0.40, 0.0),
            33: (-0.08, 0.40, 0.0),
            159: (-0.06, 0.38, 0.0),
            145: (-0.06, 0.42, 0.0),
        })
        squint = _make_468_kps({
            133: (-0.04, 0.40, 0.0),
            33: (-0.08, 0.40, 0.0),
            159: (-0.06, 0.398, 0.0),  # upper lowered
            145: (-0.06, 0.402, 0.0),  # lower raised
        })
        assert eye_ratio(squint, "left") < eye_ratio(open_eye, "left")


class TestMouthCornerDisplacement:
    def test_rightward_twist(self):
        neutral = _make_468_kps({
            61: (-0.05, 0.70, 0.0),
            291: (0.05, 0.70, 0.0),
            168: (0.00, 0.35, 0.0),
            1: (0.00, 0.45, 0.0),
        })
        twisted = _make_468_kps({
            61: (-0.02, 0.70, 0.0),    # moved right
            291: (0.09, 0.70, 0.0),    # moved right
            168: (0.00, 0.35, 0.0),
            1: (0.00, 0.45, 0.0),
        })
        # For left corner: rightward displacement is positive
        disp = mouth_corner_displacement(twisted, neutral, "left")
        assert disp["horizontal"] > 0


class TestBrowHeight:
    def test_raised_brow_above_reference(self):
        kps = _make_468_kps({
            65: (-0.05, 0.28, 0.0),    # left brow peak (above reference)
            168: (0.00, 0.35, 0.0),    # mid-eyebrow reference
        })
        h = brow_height(kps, "left")
        assert h < 0  # y=0 is top in MediaPipe, brow above reference = negative


class TestNormalise:
    def test_normalise_produces_invariant_ratio(self):
        # Near face
        near = _make_468_kps({
            168: (0.00, 0.35, 0.0),
            1: (0.00, 0.45, 0.0),
        })
        # Far face (same angles, smaller in frame)
        far_away = _make_468_kps({
            168: (0.00, 0.35, 0.0),
            1: (0.00, 0.42, 0.0),
        })
        raw = 0.05  # some raw measurement
        n1 = normalise(near, raw)
        n2 = normalise(far_away, raw)
        # Different ref distances → different normalised values
        # Near face ref=0.1, far face ref=0.07
        assert n1 != n2  # not the same because ref distance differs


class TestBilateralSymmetry:
    def test_perfect_symmetry(self):
        kps = _make_468_kps({
            168: (0.0, 0.35, 0.0),    # nose bridge (midline reference)
            61: (-0.05, 0.70, 0.0),
            291: (0.05, 0.70, 0.0),
        })
        sym = bilateral_symmetry(kps, [(61, 291)])
        assert sym > 0.95

    def test_asymmetric_mouth(self):
        kps = _make_468_kps({
            168: (0.0, 0.35, 0.0),    # nose bridge
            61: (-0.03, 0.70, 0.0),
            291: (0.08, 0.70, 0.0),
        })
        sym = bilateral_symmetry(kps, [(61, 291)])
        assert sym < 0.85

    def test_empty_pairs_defaults_to_one(self):
        kps = _make_468_kps({})
        assert bilateral_symmetry(kps, []) == 1.0
