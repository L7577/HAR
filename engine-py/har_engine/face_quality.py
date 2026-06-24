"""Face exercise quality evaluation — symmetry, ROM, hold, rhythm."""

import statistics
from .face_types import FaceRepData, FaceRepGrade


def score_symmetry(left_displacement: float, right_displacement: float) -> float:
    """Compute symmetry score 0-1 from bilateral displacement values.

    1.0 = perfect symmetry (equal displacement both sides).
    """
    max_d = max(left_displacement, right_displacement)
    min_d = min(left_displacement, right_displacement)
    if max_d < 1e-9:
        return 1.0
    return min_d / max_d


def score_rom(actual: float, target: float) -> float:
    """Range-of-motion score: actual displacement / target displacement.

    Capped at 2.0 (you don't get extra credit for wildly overshooting).
    """
    if target <= 0:
        return 1.0
    return min(2.0, actual / target)


def score_hold(actual_ms: int, target_ms: int | None) -> float | None:
    """Hold duration score. Returns None for dynamic exercises (no hold target)."""
    if target_ms is None:
        return None
    if target_ms <= 0:
        return 1.0
    return min(2.0, actual_ms / target_ms)


def score_rhythm(intervals_ms: list[int]) -> float | None:
    """Rhythm consistency score from rep-to-rep intervals.

    Uses coefficient of variation: 1 - (stddev / mean).
    Returns None for fewer than 2 intervals.
    """
    if len(intervals_ms) < 2:
        return None
    mean = statistics.mean(intervals_ms)
    if mean < 1:
        return 1.0
    cv = statistics.stdev(intervals_ms) / mean
    raw = 1.0 - cv
    return max(0.0, min(1.0, raw))


def evaluate_rep(
    rep: FaceRepData,
    target_displacement: float = 0.05,
    target_hold_ms: int | None = 3000,
    symmetry_threshold: float = 0.8,
) -> FaceRepGrade:
    """Evaluate a single completed face exercise rep across all quality dimensions.

    Returns a FaceRepGrade with per-dimension scores, overall grade, and alerts.
    """
    sym = rep.symmetry_ratio  # already computed during rep collection
    rom = score_rom(rep.max_displacement, target_displacement)
    hold = score_hold(rep.hold_duration_ms, target_hold_ms)
    rhythm = None  # single rep, no rhythm data

    alerts: list[str] = []

    # Symmetry check
    sym_ok = sym >= symmetry_threshold
    if not sym_ok:
        alerts.append("左右不对称，注意弱侧发力")

    # ROM check
    rom_ok = rom >= 0.7
    if not rom_ok:
        alerts.append("幅度不足，动作做大一些")

    # Hold check
    hold_ok = hold is None or hold >= 0.7
    if hold is not None and hold < 0.7:
        alerts.append("保持时间不够，多坚持一会")

    # Overall grade: worst of the applicable dimensions
    grades = [("symmetry", sym, symmetry_threshold)]
    if hold is not None:
        grades.append(("hold", hold, 0.7))
    grades.append(("rom", rom, 0.7))

    worst_score = 1.0
    for _, score, threshold in grades:
        if score < threshold:
            worst_score = min(worst_score, score)

    if worst_score >= 0.9:
        overall = "good"
    elif worst_score >= 0.7:
        overall = "ok"
    else:
        overall = "poor_form"

    return FaceRepGrade(
        rep_number=rep.rep_number if hasattr(rep, 'rep_number') else 1,
        symmetry_score=round(sym, 2),
        rom_score=round(rom, 2),
        hold_score=round(hold, 2) if hold is not None else None,
        rhythm_score=round(rhythm, 2) if rhythm is not None else None,
        overall=overall,
        alerts=alerts,
    )
