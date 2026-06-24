"""Face detection API — receives photo + keypoints, returns skin analysis."""

import base64
import io
import json
import traceback

import numpy as np
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

try:
    import cv2
except ModuleNotFoundError:
    cv2 = None

from har_engine.face_skin import FaceSkinAnalyzer
from har_engine.face_recommend import recommend
from har_engine.types import Keypoint

router = APIRouter(prefix="/api/face", tags=["face"])


class FaceDetectRequest(BaseModel):
    frame: str           # base64-encoded JPEG/PNG image
    keypoints: list[dict]  # 468 FaceMesh keypoints [{x,y,z,visibility}]


@router.post("/detect")
async def detect(request: FaceDetectRequest):
    """Run full 12-zone skin analysis on a facial photo.

    Receives a camera frame (base64) and 468 FaceMesh keypoints,
    returns a SkinReport with per-region scores and exercise recommendations.
    """
    # Decode image
    try:
        header, data = request.frame.split(",", 1) if "," in request.frame else ("", request.frame)
        img_bytes = base64.b64decode(data)
        img_arr = np.frombuffer(img_bytes, dtype=np.uint8)
        frame = cv2.imdecode(img_arr, cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("Failed to decode image")
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Image decode error: {e}")

    # Parse keypoints
    if len(request.keypoints) < 468:
        raise HTTPException(status_code=400, detail=f"Need 468 keypoints, got {len(request.keypoints)}")

    kps = []
    for k in request.keypoints:
        kps.append(Keypoint(
            x=float(k.get("x", 0)),
            y=float(k.get("y", 0)),
            z=float(k.get("z", 0)),
            visibility=float(k.get("visibility", 1.0)),
        ))

    # Diagnostic
    h, w = frame_rgb.shape[:2]
    sample_kps = [(i, kps[i].x, kps[i].y, kps[i].visibility) for i in [1,10,33,61,64,116,168,291]]
    print(f"[face-detect] img={w}x{h} kps={len(kps)}")
    for i, x, y, v in sample_kps:
        print(f"  kp[{i}]=({x:.3f},{y:.3f}) px=({int(x*w)},{int(y*h)}) vis={v}")

    # Analyze
    try:
        analyzer = FaceSkinAnalyzer()
        report = analyzer.analyze(frame_rgb, kps)

        # Attach recommendations
        plans = recommend(report)
        report.recommendations = plans

        # Serialize
        return {
            "overall_score": report.overall_score,
            "skin_age_index": report.skin_age_index,
            "symmetry_score": report.symmetry_score,
            "skin_tone_uniformity": report.skin_tone_uniformity,
            "regions": [
                {
                    "region": r.region,
                    "score": r.score,
                    "grade": r.grade,
                    "confidence": r.confidence,
                }
                for r in report.regions
            ],
            "hot_spots": report.hot_spots,
            "recommendations": [
                {
                    "exercise_id": p.exercise_id,
                    "display_name": p.display_name,
                    "target_area": p.target_area,
                    "sets": p.sets,
                    "reps_per_set": p.reps_per_set,
                    "hold_seconds": p.hold_seconds,
                    "quality_targets": p.quality_targets,
                }
                for p in report.recommendations
            ],
        }
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Analysis error: {e}")
