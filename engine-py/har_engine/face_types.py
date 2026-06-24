"""Face analysis data types."""

from dataclasses import dataclass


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
