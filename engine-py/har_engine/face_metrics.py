"""Facial geometry measurement primitives.

All distance-based metrics are normalised against a reference distance
(nose bridge → nose tip) to make measurements invariant to camera distance
and face size.
"""

import numpy as np
from .types import Keypoint

# FaceMesh keypoint indices (MediaPipe canonical)
# Mouth
LEFT_MOUTH_CORNER = 61
RIGHT_MOUTH_CORNER = 291

# Eyes — left
LEFT_EYE_INNER = 133
LEFT_EYE_OUTER = 33
LEFT_EYE_UPPER = 159
LEFT_EYE_LOWER = 145

# Eyes — right
RIGHT_EYE_INNER = 362
RIGHT_EYE_OUTER = 263
RIGHT_EYE_UPPER = 386
RIGHT_EYE_LOWER = 374

# Eyebrows
LEFT_BROW_PEAK = 65
RIGHT_BROW_PEAK = 295
MID_EYEBROW = 168

# Nose (for normalisation)
NOSE_BRIDGE = 168  # same as mid-eyebrow — corresponds to nasion
NOSE_TIP = 1

# Cheeks
LEFT_CHEEK = 116
RIGHT_CHEEK = 345

FaceMeshFrame = list[Keypoint]


def _as_vec(kp: Keypoint) -> np.ndarray:
    return np.array([kp.x, kp.y, kp.z], dtype=np.float64)


def _ref_distance(kps: FaceMeshFrame) -> float:
    """Normalisation reference: nose bridge → nose tip."""
    a = _as_vec(kps[NOSE_BRIDGE])
    b = _as_vec(kps[NOSE_TIP])
    return float(np.linalg.norm(b - a))


def mouth_width(kps: FaceMeshFrame) -> float:
    """Horizontal distance between left and right mouth corners, normalised."""
    left = _as_vec(kps[LEFT_MOUTH_CORNER])
    right = _as_vec(kps[RIGHT_MOUTH_CORNER])
    raw = float(np.linalg.norm(right - left))
    ref = _ref_distance(kps)
    return raw / ref if ref > 1e-9 else 0.0


def eye_ratio(kps: FaceMeshFrame, side: str = "left") -> float:
    """Eye aspect ratio: (upper-lower) / (inner-outer). Lower ratio = more closed."""
    if side == "left":
        inner, outer = LEFT_EYE_INNER, LEFT_EYE_OUTER
        upper, lower = LEFT_EYE_UPPER, LEFT_EYE_LOWER
    else:
        inner, outer = RIGHT_EYE_INNER, RIGHT_EYE_OUTER
        upper, lower = RIGHT_EYE_UPPER, RIGHT_EYE_LOWER
    vertical = float(np.linalg.norm(_as_vec(kps[upper]) - _as_vec(kps[lower])))
    horizontal = float(np.linalg.norm(_as_vec(kps[inner]) - _as_vec(kps[outer])))
    return vertical / horizontal if horizontal > 1e-9 else 0.0


def cheek_radial(kps: FaceMeshFrame, side: str = "left") -> float:
    """Normalised radial distance of cheek keypoint from face centre-line."""
    idx = LEFT_CHEEK if side == "left" else RIGHT_CHEEK
    cheek = _as_vec(kps[idx])
    mid = (_as_vec(kps[NOSE_BRIDGE]) + _as_vec(kps[NOSE_TIP])) / 2.0
    raw = abs(float(cheek[0] - mid[0]))
    ref = _ref_distance(kps)
    return raw / ref if ref > 1e-9 else 0.0


def mouth_corner_displacement(
    kps: FaceMeshFrame,
    reference: FaceMeshFrame,
    side: str = "left",
) -> dict[str, float]:
    """Horizontal and vertical displacement of mouth corner from a reference frame.

    Returns normalised values. Positive horizontal = outward for each side
    (right for right corner, left for left corner — actually let's use:
    positive = toward the right side of the face for both).
    """
    idx = LEFT_MOUTH_CORNER if side == "left" else RIGHT_MOUTH_CORNER
    curr = _as_vec(kps[idx])
    prev = _as_vec(reference[idx])
    ref_d = _ref_distance(kps)
    if ref_d < 1e-9:
        return {"horizontal": 0.0, "vertical": 0.0}
    return {
        "horizontal": float(curr[0] - prev[0]) / ref_d,
        "vertical": float(curr[1] - prev[1]) / ref_d,
    }


def brow_height(kps: FaceMeshFrame, side: str = "left") -> float:
    """Normalised vertical offset of brow peak from mid-eyebrow reference.

    Negative means brow is above reference (y=0 is top in MediaPipe coordinates).
    """
    idx = LEFT_BROW_PEAK if side == "left" else RIGHT_BROW_PEAK
    brow = _as_vec(kps[idx])
    ref = _as_vec(kps[MID_EYEBROW])
    raw = float(brow[1] - ref[1])
    ref_d = _ref_distance(kps)
    return raw / ref_d if ref_d > 1e-9 else 0.0


def normalise(
    kps: FaceMeshFrame,
    raw_value: float,
    landmarks: tuple[int, int] = (NOSE_BRIDGE, NOSE_TIP),
) -> float:
    """Normalise a raw distance by a reference distance on the face."""
    a = _as_vec(kps[landmarks[0]])
    b = _as_vec(kps[landmarks[1]])
    ref = float(np.linalg.norm(b - a))
    return raw_value / ref if ref > 1e-9 else 0.0


def bilateral_symmetry(
    kps: FaceMeshFrame,
    pairs: list[tuple[int, int]],
) -> float:
    """Compute bilateral symmetry score (0-1) across keypoint pairs.

    1.0 = perfect symmetry (equal distances from face midline for each pair).
    Midline is approximated as the nose bridge x-coordinate.
    """
    if not pairs:
        return 1.0
    midline = kps[NOSE_BRIDGE].x  # use nose bridge as midline reference
    ratios = []
    for left_idx, right_idx in pairs:
        left_dist = abs(kps[left_idx].x - midline)
        right_dist = abs(kps[right_idx].x - midline)
        max_d = max(left_dist, right_dist)
        if max_d > 1e-9:
            ratios.append(min(left_dist, right_dist) / max_d)
    return float(np.mean(ratios)) if ratios else 1.0
