"""Face exercise pipeline — threshold detection, hold timing, rep counting.

Unlike the body StateMachine (4-state hysteresis), face exercises use simpler
threshold-based detection with optional hold timing for static holds.
"""

from dataclasses import dataclass


@dataclass
class FacePipelineState:
    """Per-frame output of a face exercise pipeline component."""
    phase: str = "idle"            # idle|ready|active|hold|return|moving|returning
    rep_count: int = 0
    hold_frames: int = 0           # consecutive frames in target zone
    current_displacement: float = 0.0
    is_symmetric: bool = True
    rep_completed: bool = False    # True exactly on the frame a rep completes
    hold_complete: bool = False    # True once hold duration is satisfied
    is_holding: bool = False       # True while currently in the hold zone


class ThresholdDetector:
    """Detect when a scalar metric crosses a threshold and returns.

    Models face exercises like mouth twist: move laterally past threshold,
    return to center → one rep.
    """

    def __init__(self, threshold: float = 0.04, dead_zone: float = 0.01):
        if threshold <= dead_zone:
            raise ValueError("threshold must be > dead_zone")
        self.threshold = threshold
        self.dead_zone = dead_zone
        self._active = False
        self._rep_count = 0

    @property
    def rep_count(self) -> int:
        return self._rep_count

    def update(self, displacement: float) -> FacePipelineState:
        """Feed the current absolute displacement. Returns pipeline state."""
        abs_disp = abs(displacement)
        rep_done = False

        if not self._active:
            if abs_disp >= self.threshold:
                self._active = True
                phase = "active"
            else:
                phase = "ready"
        else:
            if abs_disp <= self.dead_zone:
                self._active = False
                self._rep_count += 1
                rep_done = True
                phase = "return"
            else:
                phase = "active"

        return FacePipelineState(
            phase=phase,
            rep_count=self._rep_count,
            current_displacement=abs_disp,
            rep_completed=rep_done,
        )

    def reset(self) -> None:
        self._active = False
        self._rep_count = 0


class HoldTimer:
    """Track how many consecutive frames a value stays within a target zone."""

    def __init__(
        self,
        target_min: float = 0.03,
        target_max: float = 0.08,
        min_frames: int = 15,
    ):
        self.target_min = target_min
        self.target_max = target_max
        self.min_frames = min_frames
        self._hold_frames = 0
        self._hold_done = False

    @property
    def hold_frames(self) -> int:
        return self._hold_frames

    def update(self, value: float) -> FacePipelineState:
        """Feed current value. Returns state with hold tracking."""
        in_zone = self.target_min <= value <= self.target_max

        if in_zone:
            self._hold_frames += 1
        else:
            self._hold_frames = 0
            self._hold_done = False

        is_holding = self._hold_frames >= self.min_frames
        if is_holding:
            self._hold_done = True

        return FacePipelineState(
            phase="hold" if in_zone else "ready",
            hold_frames=self._hold_frames,
            current_displacement=value,
            is_holding=is_holding,
            hold_complete=is_holding,
        )

    def reset(self) -> None:
        self._hold_frames = 0
        self._hold_done = False


class RepCounter:
    """Count full movement cycles: baseline → peak → baseline = 1 rep.

    Tracks peak displacement and detects the return phase by monitoring
    when displacement stops increasing (has peaked and is declining).
    """

    def __init__(self, min_rom: float = 0.03):
        self.min_rom = min_rom
        self._rep_count = 0
        self._moving = False
        self._returning = False
        self._peak: float = 0.0
        self._prev: float = 0.0

    @property
    def rep_count(self) -> int:
        return self._rep_count

    def update(self, value: float) -> FacePipelineState:
        """Feed current absolute displacement. Counts reps on return to baseline."""
        abs_v = abs(value)

        if not self._moving and not self._returning:
            if abs_v > self.min_rom:
                self._moving = True
                self._peak = abs_v
                self._prev = abs_v
                return FacePipelineState(
                    phase="moving", rep_count=self._rep_count,
                    current_displacement=abs_v,
                )
            return FacePipelineState(
                phase="idle", rep_count=self._rep_count,
                current_displacement=abs_v,
            )

        if self._moving:
            if abs_v > self._peak:
                self._peak = abs_v
            # Detect peak passed: value is now decreasing and we've left baseline
            if abs_v < self._prev and self._peak > self.min_rom:
                self._returning = True
                self._moving = False
            self._prev = abs_v
            if not self._returning:
                return FacePipelineState(
                    phase="moving", rep_count=self._rep_count,
                    current_displacement=abs_v,
                )

        # returning phase
        if self._returning:
            if abs_v <= self.min_rom:
                if self._peak > self.min_rom * 1.5:
                    self._rep_count += 1
                self._moving = False
                self._returning = False
                self._peak = 0.0
                self._prev = 0.0
                return FacePipelineState(
                    phase="idle", rep_count=self._rep_count,
                    current_displacement=abs_v, rep_completed=True,
                )
            return FacePipelineState(
                phase="returning", rep_count=self._rep_count,
                current_displacement=abs_v,
            )

        return FacePipelineState(
            phase="idle", rep_count=self._rep_count,
            current_displacement=abs_v,
        )

    def reset(self) -> None:
        self._rep_count = 0
        self._moving = False
        self._returning = False
        self._peak = 0.0
        self._prev = 0.0
