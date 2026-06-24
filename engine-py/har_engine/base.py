"""Abstract base class for exercise analyzers."""

from abc import ABC, abstractmethod

from .types import KeypointFrame, RepData, RepGrade


class BaseAnalyzer(ABC):
    """Abstract base for all exercise-specific analyzers.

    Each exercise (squat, pushup, pullup, etc.) implements this interface.
    The analysis pipeline calls these methods in order:
      1. calculate_angles(keypoints) -> angles dict
      2. update_state(angles, dt) -> new state string
      3. alerts(angles, state) -> list of alert messages
      4. evaluate_rep(rep_data) -> RepGrade (on rep completion)
    """

    @property
    @abstractmethod
    def required_keypoints(self) -> list[int]:
        """Return list of MediaPipe keypoint indices needed by this exercise.

        MediaPipe Pose provides 33 keypoints (0-32).
        """
        ...

    @abstractmethod
    def calculate_angles(self, keypoints: KeypointFrame) -> dict[str, float]:
        """Compute all relevant joint angles from a keypoint frame.

        Args:
            keypoints: List of 33 Keypoint objects from a single frame.

        Returns:
            Dict mapping angle names to their values in degrees.
            e.g. {"left_knee": 112.5, "right_knee": 110.2, "torso": 8.3}
        """
        ...

    @abstractmethod
    def update_state(self, angles: dict[str, float], dt: float) -> str:
        """Update the exercise state machine.

        Args:
            angles: Angle dict from calculate_angles.
            dt: Time delta since last frame in seconds.

        Returns:
            Current state: one of standing, descending, bottom, ascending.
        """
        ...

    @abstractmethod
    def evaluate_rep(self, rep: RepData) -> RepGrade:
        """Evaluate the quality of a completed rep.

        Args:
            rep: Raw data collected during one rep cycle.

        Returns:
            RepGrade with quality assessment and alerts.
        """
        ...

    @abstractmethod
    def alerts(self, angles: dict[str, float], state: str) -> list[str]:
        """Generate real-time coaching alerts based on current angles and state.

        Args:
            angles: Current angle dict.
            state: Current state machine state.

        Returns:
            List of human-readable alert strings in Chinese.
            e.g. ["蹲深一些", "腰背挺直"]
        """
        ...
