"""Core data types for HAR analysis engine."""

from dataclasses import dataclass, field


@dataclass
class Keypoint:
    """A single MediaPipe keypoint with 3D coordinates and visibility."""
    x: float
    y: float
    z: float
    visibility: float

    @classmethod
    def from_list(cls, data: list[float]) -> "Keypoint":
        """Create from [x, y, z, visibility] or [x, y, z]."""
        if len(data) == 3:
            return cls(x=data[0], y=data[1], z=data[2], visibility=1.0)
        return cls(x=data[0], y=data[1], z=data[2], visibility=data[3])

    def as_array(self):
        """Return xyz as a numpy array."""
        import numpy as np
        return np.array([self.x, self.y, self.z])


# A full frame is a list of 33 keypoints
KeypointFrame = list[Keypoint]


@dataclass
class FrameResult:
    """Single-frame analysis output."""
    state: str          # standing | descending | bottom | ascending
    rep_count: int
    angles: dict[str, float]
    alerts: list[str]
    timestamp: float


@dataclass
class RepData:
    """Raw data collected during one complete rep for quality evaluation."""
    rep_number: int
    min_angles: dict[str, float]      # Minimum angles achieved during the rep
    max_torso_deviation: float        # Max torso deviation during the rep
    knee_over_toes_detected: bool     # Whether knee went past toes at any point
    frames: list[dict[str, float]]    # Angle snapshots during the rep


@dataclass
class RepGrade:
    """Quality grade for a single completed rep."""
    rep_number: int
    depth_angle: float                # Minimum knee angle achieved
    torso_deviation: float            # Maximum torso lean from vertical
    knee_over_toes: bool              # True if knee went past toes
    grade: str                        # good | shallow | poor_form
    alerts: list[str]


@dataclass
class ReportSummary:
    """Aggregate summary of an analysis session."""
    good_reps: int = 0
    shallow_reps: int = 0
    poor_form_reps: int = 0
    avg_depth: float = 0.0


@dataclass
class AnalysisReport:
    """Complete analysis report for an offline session."""
    exercise: str
    total_reps: int
    reps: list[RepGrade] = field(default_factory=list)
    angle_timeline: list[dict] = field(default_factory=list)
    summary: ReportSummary = field(default_factory=ReportSummary)
