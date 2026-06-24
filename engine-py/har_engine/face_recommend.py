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
_REGION_TO_CONCERN: dict[str, str] = {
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
    if score < 30:
        return "mild"
    elif score < 60:
        return "moderate"
    else:
        return "pronounced"


def recommend(report: SkinReport) -> list[ExercisePlan]:
    """Generate exercise recommendations from a skin report.

    Returns a list of ExercisePlan, each with exercise_id, display_name,
    target_area, sets, reps_per_set, hold_seconds, and quality_targets.
    """
    # Aggregate region scores into concern-level max scores
    concern_scores: dict[str, list[float]] = {}
    for r in report.regions:
        concern = _REGION_TO_CONCERN.get(r.region)
        if concern:
            concern_scores.setdefault(concern, []).append(r.score)

    plans: list[ExercisePlan] = []
    seen_ids: set[str] = set()

    for concern, scores in concern_scores.items():
        max_score = max(scores) if scores else 0.0
        if max_score < 30:
            continue
        sev = _severity(max_score)
        defaults = _RECOMMENDATIONS.get(concern, [])
        for ex in defaults:
            if ex["id"] in seen_ids:
                continue
            seen_ids.add(ex["id"])
            sets_adj = ex["sets"] + (1 if sev == "pronounced" else 0)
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
            seen_ids.add("uni_puff")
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
            seen_ids.add("uni_smile")

    return plans
