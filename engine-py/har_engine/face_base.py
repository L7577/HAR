"""Abstract base class for face exercise analyzers."""

from abc import ABC, abstractmethod
from .types import Keypoint
from .face_types import FaceRepData, FaceRepGrade

FaceMeshFrame = list[Keypoint]


class FaceExerciseAnalyzer(ABC):
    """Abstract analyzer for a face muscle exercise.

    Subclasses define which FaceMesh keypoints they need, compute exercise-specific
    metrics, manage rep counting via the pipeline, and evaluate quality per rep.
    """

    # FaceMesh keypoint indices this exercise depends on (override in subclass).
    required_keypoints: list[int] = []

    # Quality targets (override in subclass).
    target_displacement: float = 0.05
    target_hold_ms: int | None = 3000     # None for dynamic-only exercises
    symmetry_threshold: float = 0.8

    @abstractmethod
    def calculate_metrics(
        self, keypoints: FaceMeshFrame
    ) -> dict[str, float]:
        """Compute exercise-specific metrics from 468 FaceMesh keypoints."""
        ...

    @abstractmethod
    def update_state(
        self, metrics: dict[str, float]
    ) -> dict:
        """Update internal pipeline state. Returns dict with phase, rep_count, etc."""
        ...

    @abstractmethod
    def evaluate_rep(self, rep: FaceRepData) -> FaceRepGrade:
        """Grade a completed rep across quality dimensions."""
        ...

    @abstractmethod
    def alerts(
        self, metrics: dict[str, float], state: dict
    ) -> list[str]:
        """Generate real-time coaching alerts."""
        ...

    @abstractmethod
    def reset(self) -> None:
        """Reset all internal state."""
        ...
