"""Analysis pipeline components: smoothing filters and state machine."""

from collections import deque
from dataclasses import dataclass, field
import numpy as np

from .types import KeypointFrame, Keypoint


class EMAFilter:
    """Exponential Moving Average filter for scalar values."""

    def __init__(self, alpha: float = 0.5):
        if not 0 < alpha <= 1:
            raise ValueError("alpha must be in (0, 1]")
        self.alpha = alpha
        self._value: float | None = None

    def update(self, value: float) -> float:
        """Feed a new value, return the smoothed value."""
        if self._value is None:
            self._value = value
            return value
        self._value = self.alpha * value + (1 - self.alpha) * self._value
        return self._value

    @property
    def value(self) -> float | None:
        return self._value

    def reset(self) -> None:
        self._value = None


class KeypointSmoother:
    """EMA smoothing for keypoint coordinates."""

    def __init__(self, alpha: float = 0.3):
        self.alpha = alpha
        self._smoothed: KeypointFrame | None = None

    def update(self, keypoints: KeypointFrame) -> KeypointFrame:
        """Return a smoothed copy of the keypoint frame."""
        if self._smoothed is None:
            self._smoothed = [
                Keypoint(k.x, k.y, k.z, k.visibility) for k in keypoints
            ]
            return self._smoothed

        result = []
        for i, kp in enumerate(keypoints):
            prev = self._smoothed[i]
            result.append(Keypoint(
                x=self.alpha * kp.x + (1 - self.alpha) * prev.x,
                y=self.alpha * kp.y + (1 - self.alpha) * prev.y,
                z=self.alpha * kp.z + (1 - self.alpha) * prev.z,
                visibility=kp.visibility,
            ))
        self._smoothed = result
        return result

    def reset(self) -> None:
        self._smoothed = None


@dataclass
class StateMachine:
    """Exercise state machine with hysteresis (debounce) for rep counting.

    States: standing -> descending -> bottom -> ascending -> standing (count++)
    """

    hysteresis_frames: int = 2
    warmup_frames: int = 10
    _state: str = "standing"
    _rep_count: int = 0
    _buffer: deque = field(default_factory=lambda: deque(maxlen=3))
    _warmup: int = field(default=0, init=False)

    def __post_init__(self):
        self._buffer = deque(maxlen=self.hysteresis_frames)

    @property
    def state(self) -> str:
        return self._state

    @property
    def rep_count(self) -> int:
        return self._rep_count

    THRESHOLD_STANDING = 125.0   # knee angle above this = standing
    THRESHOLD_BOTTOM = 100.0     # knee angle below this = bottom position

    def _next_state(self, knee_angle: float) -> str | None:
        """Determine the next state candidate based on current state and angle."""
        t_stand = self.THRESHOLD_STANDING
        t_bottom = self.THRESHOLD_BOTTOM

        if self._state == "standing":
            if knee_angle <= t_stand:
                return "descending"
        elif self._state == "descending":
            if knee_angle <= t_bottom:
                return "bottom"
            elif knee_angle >= t_stand:
                return "standing"   # reversed — didn't reach depth (shallow)
        elif self._state == "bottom":
            if knee_angle > t_bottom:
                return "ascending"
        elif self._state == "ascending":
            if knee_angle >= t_stand:
                return "standing"   # completed one full rep
            elif knee_angle <= t_bottom:
                return "bottom"     # bounced back down before standing
        return None

    def update(self, knee_angle: float) -> str:
        """Feed one knee angle value, return current state.

        State transitions require `hysteresis_frames` consecutive frames
        agreeing on the same target state before committing.
        First `warmup_frames` calls after init/reset do not count reps.
        """
        candidate = self._next_state(knee_angle)
        self._buffer.append(candidate)
        self._warmup += 1

        if len(self._buffer) == self.hysteresis_frames:
            first = self._buffer[0]
            if first is not None and all(s == first for s in self._buffer):
                if self._state == "ascending" and self._warmup > self.warmup_frames:
                    if first in ("standing", "bottom"):
                        # full rep (reached standing) or partial/pulse rep
                        # (bounced back to bottom without fully standing)
                        self._rep_count += 1
                self._state = first

        return self._state

    def reset(self) -> None:
        """Reset state machine to initial standing position."""
        self._state = "standing"
        self._rep_count = 0
        self._buffer.clear()
        self._warmup = 0
