"""Angle calculation utilities for pose keypoints."""

import numpy as np


def vector_angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Calculate the angle ABC in degrees (angle at vertex B).

    Args:
        a: First point (e.g. hip).
        b: Vertex point (e.g. knee).
        c: Third point (e.g. ankle).

    Returns:
        Angle in degrees [0, 180].
    """
    ba = a - b
    bc = c - b
    norm_ba = np.linalg.norm(ba)
    norm_bc = np.linalg.norm(bc)
    if norm_ba < 1e-9 or norm_bc < 1e-9:
        return 180.0
    cos_angle = np.dot(ba, bc) / (norm_ba * norm_bc)
    cos_angle = float(np.clip(cos_angle, -1.0, 1.0))
    return float(np.degrees(np.arccos(cos_angle)))


def midpoint(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Return the midpoint between two points."""
    return (a + b) / 2.0


def torso_angle_from_vertical(
    mid_shoulder: np.ndarray, mid_hip: np.ndarray
) -> float:
    """Calculate torso deviation from the vertical axis.

    The torso vector goes from mid_hip to mid_shoulder.
    0 degrees means perfectly upright.

    Args:
        mid_shoulder: Midpoint of left and right shoulders.
        mid_hip: Midpoint of left and right hips.

    Returns:
        Deviation angle in degrees [0, 180].
    """
    vertical = np.array([0.0, -1.0, 0.0])  # MediaPipe: y=0 is top, y increases downward
    torso_vec = mid_shoulder - mid_hip
    norm = np.linalg.norm(torso_vec)
    if norm < 1e-9:
        return 0.0
    cos_angle = np.dot(torso_vec, vertical) / norm
    cos_angle = float(np.clip(cos_angle, -1.0, 1.0))
    return float(np.degrees(np.arccos(cos_angle)))


def knee_over_toes(
    knee: np.ndarray, ankle: np.ndarray, foot_index: np.ndarray
) -> bool:
    """Check if the knee projects forward past the toes.

    Compares the x-coordinate (horizontal position) of knee vs foot_index.
    Assumes the camera is viewing from the side.

    Args:
        knee: Knee keypoint coordinates.
        ankle: Ankle keypoint coordinates.
        foot_index: Foot index (toe) keypoint coordinates.

    Returns:
        True if knee is forward of the foot_index (poor form).
    """
    return bool(knee[0] > foot_index[0])
