"""Video upload endpoint."""

import uuid
import shutil
from pathlib import Path

from fastapi import APIRouter, UploadFile, File, HTTPException

from app.config import UPLOAD_DIR, get_db
from app.tasks.worker import analyze_video_task

router = APIRouter(prefix="/api", tags=["upload"])


@router.post("/upload")
async def upload_video(
    file: UploadFile = File(...),
    exercise: str = "squat",
):
    """Upload a video for offline analysis.

    Accepts video files, saves them, and triggers Celery analysis.
    """
    # Validate file type
    allowed_types = {"video/mp4", "video/webm", "video/quicktime", "video/x-msvideo"}
    if file.content_type and file.content_type not in allowed_types:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {file.content_type}. "
                   f"Allowed: mp4, webm, mov, avi",
        )

    task_id = uuid.uuid4().hex
    ext = Path(file.filename or "video.mp4").suffix or ".mp4"
    video_path = UPLOAD_DIR / f"{task_id}{ext}"

    # Save file
    with open(video_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    # Insert initial status row so GET /api/task/{id} works immediately
    with get_db() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS reports (
                task_id TEXT PRIMARY KEY,
                exercise TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'processing',
                progress INTEGER DEFAULT 0,
                report_json TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        conn.execute(
            "INSERT INTO reports (task_id, exercise, status, progress) VALUES (?, ?, 'processing', 0)",
            (task_id, exercise),
        )
        conn.commit()

    # Trigger async analysis
    analyze_video_task.delay(
        task_id=task_id,
        video_path=str(video_path),
        exercise=exercise,
    )

    return {"task_id": task_id, "status": "processing"}
