# Face Analysis & Exercise Training — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a face analysis subsystem: skin/wrinkle detection → exercise recommendations → real-time rep counting and quality grading, integrated into the existing HAR platform.

**Architecture:** New Python modules under `engine-py/har_engine/` for face analysis (types, metrics, skin detection, recommendation rules, exercise pipeline, quality grading, exercise-specific analyzers). New `pose-py/har_pose/face_estimator.py` for MediaPipe FaceLandmarker. New `engine-js/har-face-engine.js` for browser real-time analysis. Frontend gets a face mode tab parallel to the existing squat mode.

**Tech Stack:** Python ≥3.12, numpy, MediaPipe FaceLandmarker (468 keypoints), OpenCV (Canny + texture analysis), pytest ≥8.0, JavaScript (browser GPU inference).

## Global Constraints

- Python ≥3.12, setuptools build, pytest ≥8.0, numpy ≥2.0
- All functions must have type annotations
- `@dataclass` for data types, follow existing `types.py` pattern
- TDD: RED → GREEN → REFACTOR, no implementation before failing test
- Docker-only environment (no local Python/Node)
- Commit format: `feat(face): description` / `test(face): description`

---

## Phase 1: Foundation + Static Detection

### Task 1: Face Data Types

**Files:**
- Create: `engine-py/har_engine/face_types.py`
- Test: `engine-py/tests/test_face_types.py`

**Interfaces:**
- Produces: `RegionScore`, `SkinReport`, `ExercisePlan`, `FaceRepData`, `FaceRepGrade`

- [ ] **Step 1: Write failing tests**

```python
# engine-py/tests/test_face_types.py
"""Tests for face analysis data types."""

import pytest
from har_engine.face_types import RegionScore, SkinReport, ExercisePlan, FaceRepData, FaceRepGrade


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

    def test_skin_age_index_range(self):
        report = SkinReport([], 50.0, 70, 80.0, 60.0, {}, [])
        assert 20 <= report.skin_age_index <= 70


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
```

- [ ] **Step 2: Run tests, verify they FAIL**

Run: `docker exec har-dev python -m pytest tests/test_face_types.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'har_engine.face_types'`

- [ ] **Step 3: Write implementation**

```python
# engine-py/har_engine/face_types.py
"""Face analysis data types."""

from dataclasses import dataclass, field


@dataclass
class RegionScore:
    """Single skin region detection result."""
    region: str              # e.g. "nasolabial_left"
    score: float             # 0-100
    grade: str               # "smooth" | "mild" | "moderate" | "pronounced"
    confidence: float        # 0-1 detection confidence

    def __post_init__(self):
        self.score = max(0.0, min(100.0, self.score))
        self.confidence = max(0.0, min(1.0, self.confidence))


@dataclass
class SkinReport:
    """Comprehensive skin analysis report."""
    regions: list[RegionScore]
    overall_score: float               # 0-100 weighted composite
    skin_age_index: int                # 20-70 estimated skin age
    symmetry_score: float              # 0-100
    skin_tone_uniformity: float        # 0-100
    hot_spots: dict[str, float]        # severity map by region name
    recommendations: list["ExercisePlan"]
    raw_frame_path: str | None = None

    def __post_init__(self):
        self.skin_age_index = max(20, min(70, self.skin_age_index))


@dataclass
class ExercisePlan:
    """A single exercise recommendation."""
    exercise_id: str
    display_name: str        # "扭嘴练习"
    target_area: str         # "法令纹"
    sets: int
    reps_per_set: int
    hold_seconds: int | None          # None for dynamic exercises
    quality_targets: dict[str, float]  # e.g. {"symmetry": 0.9}


@dataclass
class FaceRepData:
    """Single face exercise rep data."""
    max_displacement: float          # normalized max displacement
    symmetry_ratio: float            # 0-1 symmetry ratio
    hold_duration_ms: int            # hold time for static exercises
    rom_score: float                 # range-of-motion score
    timestamp_start: float
    timestamp_end: float


@dataclass
class FaceRepGrade:
    """Quality grade for one face exercise rep."""
    rep_number: int
    symmetry_score: float      # 0-1
    rom_score: float           # 0-1
    hold_score: float | None   # 0-1, None for dynamic
    rhythm_score: float | None # 0-1, None for single rep
    overall: str               # "good" | "ok" | "poor_form"
    alerts: list[str]
```

- [ ] **Step 4: Run tests, verify PASS**

Run: `docker exec har-dev python -m pytest tests/test_face_types.py -v`
Expected: 6 tests PASS

- [ ] **Step 5: Commit**

```bash
git add engine-py/har_engine/face_types.py engine-py/tests/test_face_types.py
git commit -m "feat(face): add face analysis data types"
```

---

### Task 2: Face Geometry Metrics

**Files:**
- Create: `engine-py/har_engine/face_metrics.py`
- Test: `engine-py/tests/test_face_metrics.py`
- Modify: `engine-py/har_engine/__init__.py` (optional — no exports needed yet)

**Interfaces:**
- Consumes: `FaceMeshFrame = list[Keypoint]` (468 items, Keypoint from `types.py`)
- Produces: `mouth_width()`, `eye_ratio()`, `cheek_radial()`, `mouth_corner_displacement()`, `brow_height()`, `normalise()`, `bilateral_symmetry()`

- [ ] **Step 1: Write failing tests**

```python
# engine-py/tests/test_face_metrics.py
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
    """Create 468 keypoints with specified positions at given indices."""
    kps = [_make_kp(0, 0, 0, 0)] * 468
    for idx, (x, y, z) in mapping.items():
        kps[idx] = _make_kp(x, y, z, 1.0)
    return kps


class TestMouthWidth:
    def test_normal_face(self):
        # Left mouth corner (61) at (-0.05, 0.7), right (291) at (0.05, 0.7)
        kps = _make_468_kps({
            61: (-0.05, 0.7, 0.0),
            291: (0.05, 0.7, 0.0),
        })
        w = mouth_width(kps)
        assert 0.09 < w < 0.11  # ~0.10

    def test_puffed_cheeks_stretches_mouth(self):
        kps = _make_468_kps({
            61: (-0.08, 0.7, 0.0),
            291: (0.08, 0.7, 0.0),
        })
        w = mouth_width(kps)
        assert 0.15 < w < 0.17


class TestEyeRatio:
    def test_open_eye(self):
        # Left eye: inner(33), outer(263), upper(159), lower(145)
        kps = _make_468_kps({
            33: (-0.06, 0.35, 0.0),   # inner
            263: (0.06, 0.35, 0.0),    # outer (right eye inner for simplicity)
            159: (-0.03, 0.33, 0.0),   # upper (left eye)
            145: (-0.03, 0.37, 0.0),   # lower (left eye)
        })
        ratio = eye_ratio(kps, "left")
        assert ratio > 0.15  # open eye has measurable ratio

    def test_squinting_eye(self):
        kps = _make_468_kps({
            33: (-0.06, 0.35, 0.0),
            263: (0.06, 0.35, 0.0),
            159: (-0.03, 0.35, 0.0),   # upper lowered (squinting)
            145: (-0.03, 0.36, 0.0),   # lower raised (squinting)
        })
        squint_ratio = eye_ratio(kps, "left")
        assert squint_ratio < 0.1


class TestMouthCornerDisplacement:
    def test_neutral_vs_twisted_right(self):
        neutral = _make_468_kps({
            61: (-0.05, 0.7, 0.0),
            291: (0.05, 0.7, 0.0),
            1: (0.0, 0.35, 0.0),  # nose tip for normalisation
            168: (0.0, 0.32, 0.0),  # mid-eyebrow
        })
        twisted = _make_468_kps({
            61: (-0.02, 0.7, 0.0),   # moved right
            291: (0.09, 0.7, 0.0),   # moved right
            1: (0.0, 0.35, 0.0),
            168: (0.0, 0.32, 0.0),
        })
        disp = mouth_corner_displacement(twisted, neutral, "left")
        assert disp["horizontal"] > 0  # positive = rightward


class TestBrowHeight:
    def test_raised_brow(self):
        kps = _make_468_kps({
            65: (-0.05, 0.28, 0.0),   # left brow peak (raised)
            168: (0.0, 0.35, 0.0),    # mid-eyebrow reference
        })
        h = brow_height(kps, "left")
        assert h < 0  # brow above reference → negative (y=0 is top)


class TestNormalise:
    def test_normalise_by_nose_height(self):
        # Nose bridge KP 1 (top) to 2 (bottom) = 0.05 units
        kps = _make_468_kps({
            168: (0.0, 0.32, 0.0),
            1: (0.0, 0.35, 0.0),
        })
        # Wait — nose bridge for normalisation: KP 168 (between eyebrows) to KP 2 (nose tip)
        # Actually let's use simple approach: distance between two fixed landmarks
        result = normalise(kps, 10.0, landmarks=(168, 1))
        assert result == pytest.approx(10.0 / 0.03, rel=0.3)


class TestBilateralSymmetry:
    def test_perfect_symmetry(self):
        kps = _make_468_kps({
            61: (-0.05, 0.7, 0.0),
            291: (0.05, 0.7, 0.0),
        })
        sym = bilateral_symmetry(kps, [(61, 291)])
        assert sym > 0.95

    def test_asymmetric_mouth(self):
        kps = _make_468_kps({
            61: (-0.03, 0.7, 0.0),   # left corner closer to center
            291: (0.08, 0.7, 0.0),   # right corner farther
        })
        sym = bilateral_symmetry(kps, [(61, 291)])
        assert sym < 0.85
```

- [ ] **Step 2: Run tests, verify FAIL**

Run: `docker exec har-dev python -m pytest tests/test_face_metrics.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'har_engine.face_metrics'`

- [ ] **Step 3: Write implementation**

```python
# engine-py/har_engine/face_metrics.py
"""Facial geometry measurement primitives.

All distance-based metrics are normalised against a reference distance
(nose bridge height or inter-pupillary distance) to make measurements
invariant to camera distance.
"""

import numpy as np
from .types import Keypoint

# FaceMesh keypoint indices (canonical, from MediaPipe FaceMesh spec)
# Mouth
LEFT_MOUTH_CORNER = 61
RIGHT_MOUTH_CORNER = 291
UPPER_LIP = 13
LOWER_LIP = 14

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
NOSE_BRIDGE = 168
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
    """Eye aspect ratio: (upper-lower) / (inner-outer)."""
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
    """Normalised radial distance of cheek from the face centre-line."""
    idx = LEFT_CHEEK if side == "left" else RIGHT_CHEEK
    cheek = _as_vec(kps[idx])
    mid = (_as_vec(kps[NOSE_BRIDGE]) + _as_vec(kps[NOSE_TIP])) / 2
    raw = abs(cheek[0] - mid[0])
    ref = _ref_distance(kps)
    return raw / ref if ref > 1e-9 else 0.0


def mouth_corner_displacement(
    kps: FaceMeshFrame,
    reference: FaceMeshFrame,
    side: str = "left",
) -> dict[str, float]:
    """Horizontal and vertical displacement of mouth corner from reference position."""
    idx = LEFT_MOUTH_CORNER if side == "left" else RIGHT_MOUTH_CORNER
    curr = _as_vec(kps[idx])
    prev = _as_vec(reference[idx])
    ref_d = _ref_distance(kps)
    sign = -1 if side == "left" else 1  # positive = outward for each side
    return {
        "horizontal": float((curr[0] - prev[0]) * sign) / ref_d if ref_d > 1e-9 else 0.0,
        "vertical": float(curr[1] - prev[1]) / ref_d if ref_d > 1e-9 else 0.0,
    }


def brow_height(kps: FaceMeshFrame, side: str = "left") -> float:
    """Normalised vertical offset of brow peak from mid-eyebrow reference.
    Negative means brow is above reference (y=0 is top in MediaPipe).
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

    1.0 = perfect symmetry (left/right distances from midline are equal).
    """
    if not pairs:
        return 1.0
    mid_plane = np.array([0.0, 0.0, 0.0])  # MediaPipe face is roughly centered
    ratios = []
    for left_idx, right_idx in pairs:
        left_dist = abs(kps[left_idx].x - mid_plane[0])
        right_dist = abs(kps[right_idx].x - mid_plane[0])
        max_d = max(left_dist, right_dist)
        if max_d > 1e-9:
            ratios.append(min(left_dist, right_dist) / max_d)
    return float(np.mean(ratios)) if ratios else 1.0
```

- [ ] **Step 4: Run tests, verify PASS**

Run: `docker exec har-dev python -m pytest tests/test_face_metrics.py -v`
Expected: 8 tests PASS

- [ ] **Step 5: Commit**

```bash
git add engine-py/har_engine/face_metrics.py engine-py/tests/test_face_metrics.py
git commit -m "feat(face): add facial geometry measurement primitives"
```

---

### Task 3: Face Skin Analyzer (Static Detection)

**Files:**
- Create: `engine-py/har_engine/face_skin.py`
- Test: `engine-py/tests/test_face_skin.py`

**Interfaces:**
- Consumes: `RegionScore`, `SkinReport` from `face_types.py`; `numpy`, `cv2`
- Produces: `FaceSkinAnalyzer.analyze(frame, keypoints) -> SkinReport`

- [ ] **Step 1: Write failing tests**

```python
# engine-py/tests/test_face_skin.py
"""Tests for static skin detection."""

import numpy as np
import pytest
from har_engine.types import Keypoint
from har_engine.face_types import SkinReport
from har_engine.face_skin import (
    FaceSkinAnalyzer,
    _extract_roi,
    _edge_density,
    _texture_variance,
    _brightness_score,
    _grade_from_score,
)


def _make_468_kps(mapping=None):
    """Create 468 keypoints in a realistic facial layout."""
    kps = []
    for i in range(468):
        kps.append(Keypoint(x=0.0, y=0.0, z=0.0, visibility=0.0))
    # Set basic face structure
    # Nose
    kps[1] = Keypoint(x=0.0, y=0.45, z=0.0, visibility=1.0)   # nose tip
    kps[168] = Keypoint(x=0.0, y=0.35, z=0.0, visibility=1.0) # mid-eyebrow
    # Mouth
    kps[61] = Keypoint(x=-0.06, y=0.65, z=0.0, visibility=1.0)  # left corner
    kps[291] = Keypoint(x=0.06, y=0.65, z=0.0, visibility=1.0)  # right corner
    # Eyes outer
    kps[33] = Keypoint(x=-0.09, y=0.40, z=0.0, visibility=1.0)  # left outer
    kps[263] = Keypoint(x=0.09, y=0.40, z=0.0, visibility=1.0)  # right outer
    # Eyes inner
    kps[133] = Keypoint(x=-0.03, y=0.40, z=0.0, visibility=1.0)
    kps[362] = Keypoint(x=0.03, y=0.40, z=0.0, visibility=1.0)
    # Under eyes
    kps[27] = Keypoint(x=-0.07, y=0.43, z=0.0, visibility=1.0)  # left under-eye
    kps[257] = Keypoint(x=0.07, y=0.43, z=0.0, visibility=1.0)  # right under-eye
    # Eyebrows
    kps[65] = Keypoint(x=-0.05, y=0.30, z=0.0, visibility=1.0)  # left brow peak
    kps[295] = Keypoint(x=0.05, y=0.30, z=0.0, visibility=1.0)  # right brow peak
    kps[8] = Keypoint(x=-0.04, y=0.23, z=0.0, visibility=1.0)   # left forehead
    kps[9] = Keypoint(x=-0.02, y=0.22, z=0.0, visibility=1.0)
    kps[10] = Keypoint(x=0.0, y=0.22, z=0.0, visibility=1.0)
    # Jaw contour
    for i, x in enumerate(np.linspace(-0.12, 0.12, 17)):
        kps[i] = Keypoint(x=float(x), y=0.85 + abs(float(x)) * 0.3, z=0.0, visibility=1.0)
    # Cheeks
    kps[116] = Keypoint(x=-0.08, y=0.55, z=0.0, visibility=1.0)
    kps[345] = Keypoint(x=0.08, y=0.55, z=0.0, visibility=1.0)
    # Nose area
    kps[64] = Keypoint(x=-0.03, y=0.55, z=0.0, visibility=1.0)  # left nose wing
    kps[294] = Keypoint(x=0.03, y=0.55, z=0.0, visibility=1.0)  # right nose wing
    # Marionette line references
    kps[147] = Keypoint(x=-0.04, y=0.80, z=0.0, visibility=1.0)
    kps[377] = Keypoint(x=0.04, y=0.80, z=0.0, visibility=1.0)
    if mapping:
        for idx, (x, y, z) in mapping.items():
            kps[idx] = Keypoint(x=x, y=y, z=z, visibility=1.0)
    return kps


class TestROIExtraction:
    def test_extract_nasolabial_roi(self):
        frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        kps = _make_468_kps()
        roi, mask = _extract_roi(frame, kps, "nasolabial_left")
        assert roi is not None
        assert roi.ndim == 2 or (roi.ndim == 3 and roi.shape[2] == 3)
        assert roi.shape[0] > 0 and roi.shape[1] > 0

    def test_extract_roi_handles_boundary(self):
        frame = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        kps = _make_468_kps()
        roi, mask = _extract_roi(frame, kps, "forehead")
        assert roi is not None
        # Should not crash for any region


class TestEdgeDensity:
    def test_plain_surface(self):
        plain = np.full((50, 50), 128, dtype=np.uint8)
        density = _edge_density(plain)
        assert density < 10  # almost no edges

    def test_textured_surface(self):
        textured = np.random.randint(0, 255, (50, 50), dtype=np.uint8)
        density = _edge_density(textured)
        assert density > 10  # many edges from noise


class TestGrading:
    def test_smooth_grade(self):
        assert _grade_from_score(15) == "smooth"

    def test_mild_grade(self):
        assert _grade_from_score(35) == "mild"

    def test_moderate_grade(self):
        assert _grade_from_score(55) == "moderate"

    def test_pronounced_grade(self):
        assert _grade_from_score(80) == "pronounced"


class TestFaceSkinAnalyzer:
    def test_analyze_returns_report(self):
        frame = np.random.randint(0, 255, (720, 960, 3), dtype=np.uint8)
        kps = _make_468_kps()
        analyzer = FaceSkinAnalyzer()
        report = analyzer.analyze(frame, kps)
        assert isinstance(report, SkinReport)
        assert len(report.regions) == 12  # 12 regions
        assert 0 <= report.overall_score <= 100
        assert 20 <= report.skin_age_index <= 70
        assert len(report.recommendations) >= 0

    def test_each_region_scored(self):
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
        for r in report.regions:
            assert r.grade in ("smooth", "mild", "moderate", "pronounced")
```

- [ ] **Step 2: Run tests, verify FAIL**

- [ ] **Step 3: Write implementation**

```python
# engine-py/har_engine/face_skin.py
"""Static facial skin analysis — wrinkle, texture, and tone detection."""

import numpy as np
import cv2
from .types import Keypoint
from .face_types import RegionScore, SkinReport, ExercisePlan

# FaceMesh ROI definitions: (region_name, anchor_kps, size_ratio)
# Each ROI is defined relative to specific keypoints with width/height ratios
_ROI_DEFS = {
    "nasolabial_left":   {"anchor": 64, "end": 61, "expand": (0.6, 0.4)},
    "nasolabial_right":  {"anchor": 294, "end": 291, "expand": (0.6, 0.4)},
    "crow_feet_left":    {"anchor": 33, "end": None, "expand": (0.5, 0.3)},
    "crow_feet_right":   {"anchor": 263, "end": None, "expand": (0.5, 0.3)},
    "glabella":          {"anchor": 168, "end": None, "expand": (0.4, 0.3)},
    "forehead":          {"anchor": 10, "end": None, "expand": (1.2, 0.3)},
    "under_eye_left":    {"anchor": 27, "end": None, "expand": (0.4, 0.2)},
    "under_eye_right":   {"anchor": 257, "end": None, "expand": (0.4, 0.2)},
    "marionette_left":   {"anchor": 61, "end": 147, "expand": (0.3, 0.5)},
    "marionette_right":  {"anchor": 291, "end": 377, "expand": (0.3, 0.5)},
    "cheek_texture":     {"anchor": 116, "end": None, "expand": (0.5, 0.4)},
    "nose_texture":      {"anchor": 1, "end": None, "expand": (0.5, 0.35)},
}

_REGION_SCALE = 0.08  # base ROI size as fraction of image dimensions


def _extract_roi(
    frame: np.ndarray,
    kps: list[Keypoint],
    region: str,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Extract a region of interest from the frame based on keypoint anchors.

    Returns (gray_roi, mask) or (None, None) if out of bounds.
    """
    h, w = frame.shape[:2]
    roi_def = _ROI_DEFS.get(region)
    if roi_def is None:
        return None, None
    anchor_kp = kps[roi_def["anchor"]]
    if anchor_kp.visibility < 0.5:
        return None, None
    cx = int(anchor_kp.x * w + w / 2)
    cy = int(anchor_kp.y * h + h / 2)
    ew, eh = roi_def["expand"]
    rw = max(8, int(w * _REGION_SCALE * ew * 2))
    rh = max(8, int(h * _REGION_SCALE * eh * 2))
    x1 = max(0, cx - rw // 2)
    y1 = max(0, cy - rh // 2)
    x2 = min(w, x1 + rw)
    y2 = min(h, y1 + rh)
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None, None
    roi = frame[y1:y2, x1:x2]
    gray = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY) if roi.ndim == 3 else roi
    return gray, None


def _edge_density(gray: np.ndarray) -> float:
    """Canny edge density — higher = more wrinkles/lines."""
    if gray.size == 0:
        return 0.0
    edges = cv2.Canny(gray, 30, 100)
    return float(np.count_nonzero(edges) / gray.size * 100)


def _texture_variance(gray: np.ndarray) -> float:
    """Local texture roughness via Laplacian variance."""
    if gray.size == 0:
        return 0.0
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    return float(lap.var())


def _brightness_score(gray: np.ndarray) -> float:
    """Mean brightness (0-255). Lower may indicate dark circles or pigmentation."""
    if gray.size == 0:
        return 128.0
    return float(np.mean(gray))


def _grade_from_score(score: float) -> str:
    if score < 25:
        return "smooth"
    elif score < 45:
        return "mild"
    elif score < 70:
        return "pronounced"
    else:
        return "pronounced"


def _skin_age_index(scores: list[float]) -> int:
    """Map composite score to estimated skin age index. Very rough heuristic."""
    avg = np.mean(scores) if scores else 30
    return max(20, min(70, int(avg * 0.55 + 18)))


class FaceSkinAnalyzer:
    """Analyze facial skin condition from a single frame + FaceMesh keypoints."""

    def analyze(
        self,
        frame_rgb: np.ndarray,
        keypoints: list[Keypoint],
        light_condition: str = "auto",
    ) -> SkinReport:
        if len(keypoints) < 468:
            raise ValueError(f"FaceMesh requires 468 keypoints, got {len(keypoints)}")

        regions: list[RegionScore] = []
        scores = {}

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

        # Global metrics
        all_scores = [r.score for r in regions]
        overall_score = round(float(np.mean(all_scores)), 1)
        skin_age = _skin_age_index(all_scores)

        # Symmetry: compare left/right paired regions
        paired = [
            ("nasolabial_left", "nasolabial_right"),
            ("crow_feet_left", "crow_feet_right"),
            ("under_eye_left", "under_eye_right"),
            ("marionette_left", "marionette_right"),
        ]
        sym_ratios = []
        for left, right in paired:
            sl, sr = scores.get(left, 0), scores.get(right, 0)
            m = max(sl, sr)
            if m > 1e-9:
                sym_ratios.append(min(sl, sr) / m)
            else:
                sym_ratios.append(1.0)
        symmetry_score = round(float(np.mean(sym_ratios)) * 100, 1)

        # Skin tone uniformity: brightness variance across regions
        brightness_vals = []
        for region_name in ("forehead", "cheek_texture", "nose_texture"):
            roi, _ = _extract_roi(frame_rgb, keypoints, region_name)
            if roi is not None:
                brightness_vals.append(_brightness_score(roi))
        tone_uniformity = round(
            100.0 - min(100.0, float(np.std(brightness_vals)) * 2.5), 1
        ) if len(brightness_vals) > 1 else 75.0

        # Hot spots — regions above threshold
        hot_spots = {
            name: s for name, s in scores.items() if s >= 40
        }

        # Recommendations generated separately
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
```

- [ ] **Step 4: Run tests, verify PASS**

- [ ] **Step 5: Commit**

```bash
git add engine-py/har_engine/face_skin.py engine-py/tests/test_face_skin.py
git commit -m "feat(face): add static skin detection (12 zones)"
```

---

### Task 4: Recommendation Engine

**Files:**
- Create: `engine-py/har_engine/face_recommend.py`
- Test: `engine-py/tests/test_face_recommend.py`

**Interfaces:**
- Consumes: `SkinReport` from `face_types.py`
- Produces: `recommend(report) -> list[ExercisePlan]`

- [ ] **Step 1: Write failing tests**

```python
# engine-py/tests/test_face_recommend.py
"""Tests for face exercise recommendation engine."""

import pytest
from har_engine.face_types import SkinReport, RegionScore, ExercisePlan
from har_engine.face_recommend import recommend


def _make_report(hot_spots: dict[str, float]) -> SkinReport:
    """Create a minimal SkinReport for testing recommendations."""
    regions = [
        RegionScore(name, score, "moderate", 0.8)
        for name, score in hot_spots.items()
    ]
    return SkinReport(
        regions=regions,
        overall_score=55.0,
        skin_age_index=35,
        symmetry_score=80.0,
        skin_tone_uniformity=70.0,
        hot_spots=hot_spots,
        recommendations=[],
    )


class TestRecommendations:
    def test_nasolabial_triggers_mouth_exercises(self):
        report = _make_report({"nasolabial_left": 65, "nasolabial_right": 60})
        plans = recommend(report)
        exercise_ids = {p.exercise_id for p in plans}
        assert "puff_cheek" in exercise_ids
        assert "mouth_twist" in exercise_ids
        # Should include exercises targeting 法令纹
        for p in plans:
            if p.exercise_id in ("puff_cheek", "mouth_twist", "nlf_press"):
                assert p.target_area == "法令纹"

    def test_crow_feet_triggers_eye_exercises(self):
        report = _make_report({"crow_feet_left": 55, "crow_feet_right": 52})
        plans = recommend(report)
        exercise_ids = {p.exercise_id for p in plans}
        assert "eye_squint" in exercise_ids

    def test_low_scores_no_recommendations(self):
        report = _make_report({
            "nasolabial_left": 15, "nasolabial_right": 12,
            "crow_feet_left": 20, "crow_feet_right": 18,
        })
        plans = recommend(report)
        # Low scores should not trigger aggressive exercise plans
        for p in plans:
            assert p.sets <= 2

    def test_high_scores_more_volume(self):
        report = _make_report({"nasolabial_left": 80, "nasolabial_right": 78})
        plans = recommend(report)
        for p in plans:
            if p.exercise_id in ("puff_cheek", "mouth_twist"):
                assert p.sets >= 2  # meaningful volume for pronounced issues

    def test_asymmetry_triggers_unilateral_exercises(self):
        report = SkinReport(
            regions=[],
            overall_score=40.0,
            skin_age_index=30,
            symmetry_score=75.0,  # asymmetric
            skin_tone_uniformity=70.0,
            hot_spots={},
            recommendations=[],
        )
        plans = recommend(report)
        exercise_ids = {p.exercise_id for p in plans}
        assert "uni_puff" in exercise_ids or "uni_smile" in exercise_ids

    def test_each_plan_has_valid_structure(self):
        report = _make_report({
            "nasolabial_left": 70, "nasolabial_right": 68,
            "crow_feet_left": 55, "crow_feet_right": 50,
            "glabella": 45,
        })
        plans = recommend(report)
        for p in plans:
            assert p.exercise_id
            assert p.display_name
            assert p.target_area
            assert p.sets >= 1
            assert p.reps_per_set >= 1
            assert isinstance(p.quality_targets, dict)
```

- [ ] **Step 2: Run tests, FAIL**

- [ ] **Step 3: Write implementation**

```python
# engine-py/har_engine/face_recommend.py
"""Rule-based recommendation engine: skin detection → face exercise plan."""

from .face_types import SkinReport, ExercisePlan

# Mapping: skin concern area → exercises with defaults
_RECOMMENDATIONS: dict[str, list[dict]] = {
    "法令纹": [
        {"id": "puff_cheek", "name": "鼓腮练习", "sets": 3, "reps": 15, "hold": 3,
         "targets": {"symmetry": 0.9, "displacement": 0.05}},
        {"id": "mouth_twist", "name": "扭嘴练习", "sets": 2, "reps": 10, "hold": None,
         "targets": {"symmetry": 0.85, "displacement": 0.04}},
        {"id": "nlf_press", "name": "鼻唇沟推压", "sets": 2, "reps": 20, "hold": 2,
         "targets": {"displacement": 0.03}},
    ],
    "鱼尾纹": [
        {"id": "eye_squint", "name": "眯眼放松", "sets": 3, "reps": 15, "hold": None,
         "targets": {"symmetry": 0.85, "eye_ratio_change": 0.3}},
        {"id": "eye_widen", "name": "睁眼放松", "sets": 2, "reps": 10, "hold": None,
         "targets": {"symmetry": 0.85, "eye_ratio_change": 0.2}},
    ],
    "眉间纹": [
        {"id": "brow_lift", "name": "抬眉练习", "sets": 2, "reps": 10, "hold": None,
         "targets": {"symmetry": 0.9, "brow_displacement": 0.03}},
        {"id": "glabella_relax", "name": "眉心放松", "sets": 3, "reps": 15, "hold": None,
         "targets": {"symmetry": 0.9}},
    ],
    "抬头纹": [
        {"id": "forehead_relax", "name": "额肌放松", "sets": 2, "reps": 10, "hold": None,
         "targets": {"brow_displacement": 0.03}},
    ],
    "嘴角纹": [
        {"id": "smile_lift", "name": "嘴角提拉", "sets": 3, "reps": 15, "hold": 3,
         "targets": {"symmetry": 0.85, "displacement": 0.04}},
        {"id": "lip_pout", "name": "撅嘴练习", "sets": 2, "reps": 10, "hold": None,
         "targets": {"displacement": 0.05}},
    ],
    "下颌线": [
        {"id": "chin_push", "name": "下巴前伸", "sets": 2, "reps": 10, "hold": 2,
         "targets": {"displacement": 0.05}},
        {"id": "tongue_up", "name": "舌顶上颚", "sets": 3, "reps": 15, "hold": 5,
         "targets": {"displacement": 0.03}},
    ],
    "肤色不均": [
        {"id": "puff_cheek", "name": "鼓腮练习（促循环）", "sets": 2, "reps": 20, "hold": 3,
         "targets": {"symmetry": 0.85, "displacement": 0.04}},
    ],
    "黑眼圈": [
        {"id": "eye_widen", "name": "睁眼放松", "sets": 3, "reps": 15, "hold": None,
         "targets": {"eye_ratio_change": 0.2}},
    ],
}

# Map region scores to concern areas
_REGION_TO_CONCERN = {
    "nasolabial_left": "法令纹",
    "nasolabial_right": "法令纹",
    "crow_feet_left": "鱼尾纹",
    "crow_feet_right": "鱼尾纹",
    "glabella": "眉间纹",
    "forehead": "抬头纹",
    "under_eye_left": "黑眼圈",
    "under_eye_right": "黑眼圈",
    "marionette_left": "嘴角纹",
    "marionette_right": "嘴角纹",
    "cheek_texture": "肤色不均",
    "nose_texture": "肤色不均",
}


def _severity(score: float) -> str:
    if score < 25:
        return "mild"
    elif score < 50:
        return "moderate"
    else:
        return "pronounced"


def recommend(report: SkinReport) -> list[ExercisePlan]:
    """Generate exercise recommendations from a skin report."""
    concern_scores: dict[str, list[float]] = {}
    for r in report.regions:
        concern = _REGION_TO_CONCERN.get(r.region)
        if concern:
            concern_scores.setdefault(concern, []).append(r.score)

    plans: list[ExercisePlan] = []
    seen_ids: set[str] = set()

    for concern, scores in concern_scores.items():
        max_score = max(scores) if scores else 0
        if max_score < 30:
            continue  # skip mild concerns
        severity = _severity(max_score)
        defaults = _RECOMMENDATIONS.get(concern, [])
        for ex in defaults:
            if ex["id"] in seen_ids:
                continue
            seen_ids.add(ex["id"])
            # Adjust volume by severity
            sets_adj = ex["sets"] + (1 if severity == "pronounced" else 0)
            plans.append(ExercisePlan(
                exercise_id=ex["id"],
                display_name=ex["name"],
                target_area=concern,
                sets=sets_adj,
                reps_per_set=ex["reps"],
                hold_seconds=ex["hold"],
                quality_targets=ex["targets"],
            ))

    # Asymmetry → unilateral exercises
    if report.symmetry_score < 82:
        if "uni_puff" not in seen_ids:
            plans.append(ExercisePlan(
                exercise_id="uni_puff",
                display_name="单侧鼓腮（弱侧多练）",
                target_area="面部不对称",
                sets=2,
                reps_per_set=10,
                hold_seconds=3,
                quality_targets={"symmetry": 0.85},
            ))
        if "uni_smile" not in seen_ids:
            plans.append(ExercisePlan(
                exercise_id="uni_smile",
                display_name="单侧嘴角提拉",
                target_area="面部不对称",
                sets=2,
                reps_per_set=15,
                hold_seconds=None,
                quality_targets={"symmetry": 0.85},
            ))

    return plans
```

- [ ] **Step 4: Run tests, PASS**

- [ ] **Step 5: Commit**

---

## Phase 2: Exercise Pipeline (after Phase 1 tasks pass)

(Tasks 5-8 for face_pipeline.py, face_quality.py, face_base.py, and first exercise analyzers — mouth_twist, puff_cheek, eye_squint. Same TDD pattern as Phase 1.)

---

## Phase 3: Integration (after Phase 2 tasks pass)

(Tasks 9-12 for face_estimator.py, JS port, frontend mode, and remaining 10 analyzers.)

---

## Verification Checklist

After all phases complete:

```bash
# Run all face tests
docker exec har-dev python -m pytest tests/test_face*.py tests/test_face_exercise/ -v

# Verify integration with existing tests
docker exec har-dev python -m pytest tests/ -v

# Check backend health
curl http://localhost:8000/api/health
```

