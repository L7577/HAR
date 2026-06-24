"""Static facial skin analysis — wrinkle, texture, and tone detection.

Uses MediaPipe FaceMesh 468 keypoints to locate regions of interest (ROIs),
then applies gradient-based edge detection and Laplacian texture analysis
(pure numpy, no OpenCV dependency) to score each region.

12 detection zones: 10 wrinkle/texture areas + 2 symmetry inputs.
"""

import numpy as np
from .types import Keypoint
from .face_types import RegionScore, SkinReport, ExercisePlan

# ROI definitions: anchor keypoint + expansion ratios
_ROI_DEFS: dict[str, dict] = {
    "nasolabial_left":   {"anchor": 64, "expand": (0.6, 0.4)},
    "nasolabial_right":  {"anchor": 294, "expand": (0.6, 0.4)},
    "crow_feet_left":    {"anchor": 33, "expand": (0.5, 0.3)},
    "crow_feet_right":   {"anchor": 263, "expand": (0.5, 0.3)},
    "glabella":          {"anchor": 168, "expand": (0.4, 0.3)},
    "forehead":          {"anchor": 10, "expand": (1.2, 0.3)},
    "under_eye_left":    {"anchor": 27, "expand": (0.4, 0.2)},
    "under_eye_right":   {"anchor": 257, "expand": (0.4, 0.2)},
    "marionette_left":   {"anchor": 61, "expand": (0.3, 0.5)},
    "marionette_right":  {"anchor": 291, "expand": (0.3, 0.5)},
    "cheek_texture":     {"anchor": 116, "expand": (0.5, 0.4)},
    "nose_texture":      {"anchor": 1, "expand": (0.5, 0.35)},
}

_BASE_ROI_SCALE = 0.08  # fraction of image dimension for base ROI size


def _extract_roi(
    frame: np.ndarray,
    kps: list[Keypoint],
    region: str,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Extract a gray ROI from the frame based on FaceMesh anchor.

    Returns (gray_roi, None) — mask is reserved for future use.
    Returns (None, None) if region is invalid or out of bounds.
    """
    h, w = frame.shape[:2]
    roi_def = _ROI_DEFS.get(region)
    if roi_def is None:
        return None, None
    anchor_kp = kps[roi_def["anchor"]]
    if anchor_kp.visibility < 0.5:
        return None, None
    cx = int(anchor_kp.x * w)
    cy = int(anchor_kp.y * h)
    ew, eh = roi_def["expand"]
    rw = max(8, int(w * _BASE_ROI_SCALE * ew * 2))
    rh = max(8, int(h * _BASE_ROI_SCALE * eh * 2))
    x1 = max(0, cx - rw // 2)
    y1 = max(0, cy - rh // 2)
    x2 = min(w, x1 + rw)
    y2 = min(h, y1 + rh)
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None, None
    roi = frame[y1:y2, x1:x2]
    if roi.ndim == 3:
        gray = (roi[..., 0] * 0.2989 + roi[..., 1] * 0.5870 + roi[..., 2] * 0.1140).astype(np.uint8)
    else:
        gray = roi
    return gray, None


def _edge_density(gray: np.ndarray) -> float:
    """Gradient-based edge density: percentage of strong-gradient pixels."""
    if gray.size == 0:
        return 0.0
    g = gray.astype(np.float64)
    gy, gx = np.gradient(g)
    mag = np.sqrt(gx ** 2 + gy ** 2)
    strong = mag > 30.0  # gradient threshold
    return float(np.count_nonzero(strong) / gray.size * 100.0)


def _texture_variance(gray: np.ndarray) -> float:
    """Discrete Laplacian variance — higher = rougher skin texture."""
    if gray.size == 0:
        return 0.0
    g = gray.astype(np.float64)
    # Second derivatives via np.gradient
    gy, gx = np.gradient(g)
    _, gxx = np.gradient(gx)
    gyy, _ = np.gradient(gy)
    lap = gxx + gyy
    return float(lap.var())


def _brightness(gray: np.ndarray) -> float:
    """Mean brightness 0-255. Lower may indicate dark circles / pigmentation."""
    if gray.size == 0:
        return 128.0
    return float(np.mean(gray))


def _grade_from_score(score: float) -> str:
    if score < 25:
        return "smooth"
    elif score < 45:
        return "mild"
    elif score < 70:
        return "moderate"
    else:
        return "pronounced"


def _skin_age_index(scores: list[float]) -> int:
    """Rough heuristic: map average wrinkle score to skin age index."""
    if not scores:
        return 30
    avg = np.mean(scores)
    return max(20, min(70, int(avg * 0.55 + 18)))


class FaceSkinAnalyzer:
    """Analyze facial skin condition from a single RGB frame + 468 FaceMesh keypoints.

    Usage:
        analyzer = FaceSkinAnalyzer()
        report = analyzer.analyze(frame_rgb, keypoints_468)
    """

    def analyze(
        self,
        frame_rgb: np.ndarray,
        keypoints: list[Keypoint],
    ) -> SkinReport:
        """Run full 12-zone skin analysis.

        Args:
            frame_rgb: RGB image, recommended 720p+
            keypoints: 468 FaceMesh keypoints

        Returns:
            SkinReport with per-region scores, global metrics, and hot spots.
        """
        if len(keypoints) < 468:
            raise ValueError(
                f"FaceMesh requires 468 keypoints, got {len(keypoints)}"
            )

        regions: list[RegionScore] = []
        scores: dict[str, float] = {}

        for region_name in _ROI_DEFS:
            roi, _ = _extract_roi(frame_rgb, keypoints, region_name)
            if roi is None:
                score = 0.0
                confidence = 0.0
            else:
                edges = _edge_density(roi)
                texture = _texture_variance(roi)
                score = min(100.0, edges * 1.8 + texture * 0.4)
                confidence = 0.7 if roi.size > 200 else 0.4
            scores[region_name] = score
            regions.append(RegionScore(
                region=region_name,
                score=round(score, 1),
                grade=_grade_from_score(score),
                confidence=round(confidence, 2),
            ))

        # Global composite
        all_scores = [r.score for r in regions]
        overall_score = round(float(np.mean(all_scores)), 1)
        skin_age = _skin_age_index(all_scores)

        # Symmetry: compare paired left/right region scores
        paired_regions = [
            ("nasolabial_left", "nasolabial_right"),
            ("crow_feet_left", "crow_feet_right"),
            ("under_eye_left", "under_eye_right"),
            ("marionette_left", "marionette_right"),
        ]
        sym_ratios = []
        for left, right in paired_regions:
            sl = scores.get(left, 0.0)
            sr = scores.get(right, 0.0)
            m = max(sl, sr)
            sym_ratios.append(min(sl, sr) / m if m > 1e-9 else 1.0)
        symmetry_score = round(float(np.mean(sym_ratios)) * 100.0, 1)

        # Skin tone uniformity: brightness variance across zones
        bright_vals = []
        for region_name in ("forehead", "cheek_texture", "nose_texture"):
            roi, _ = _extract_roi(frame_rgb, keypoints, region_name)
            if roi is not None:
                bright_vals.append(_brightness(roi))
        tone_uniformity = round(
            100.0 - min(100.0, float(np.std(bright_vals)) * 2.5), 1
        ) if len(bright_vals) > 1 else 75.0

        # Hot spots: regions scoring above threshold
        hot_spots = {name: round(s, 1) for name, s in scores.items() if s >= 40}

        # Recommendations filled in by face_recommend.py
        recommendations: list[ExercisePlan] = []

        return SkinReport(
            regions=regions,
            overall_score=overall_score,
            skin_age_index=skin_age,
            symmetry_score=symmetry_score,
            skin_tone_uniformity=tone_uniformity,
            hot_spots=hot_spots,
            recommendations=recommendations,
        )
