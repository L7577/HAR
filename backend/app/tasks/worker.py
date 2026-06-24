"""Celery worker for offline video analysis tasks."""

import json
from dataclasses import asdict

from celery import Celery

from app.config import CELERY_BROKER_URL, CELERY_RESULT_BACKEND, get_db
from app.pipeline import run_offline_analysis


celery_app = Celery(
    "har_worker",
    broker=CELERY_BROKER_URL,
    backend=CELERY_RESULT_BACKEND,
)

celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="Asia/Shanghai",
    enable_utc=True,
)


def _init_db():
    """Initialize database table for storing analysis results."""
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
        conn.commit()


_init_db()


@celery_app.task(bind=True)
def analyze_video_task(self, task_id: str, video_path: str, exercise: str = "squat"):
    """Celery task: analyze a video file and store results."""
    with get_db() as conn:
        try:
            report = run_offline_analysis(video_path, exercise)

            report_json = json.dumps(asdict(report), ensure_ascii=False)
            conn.execute(
                "UPDATE reports SET status='completed', progress=100, report_json=? WHERE task_id=?",
                (report_json, task_id),
            )
            conn.commit()

            return {"task_id": task_id, "status": "completed", "total_reps": report.total_reps}

        except Exception as e:
            conn.execute(
                "UPDATE reports SET status='failed', report_json=? WHERE task_id=?",
                (json.dumps({"error": str(e)}), task_id),
            )
            conn.commit()
            raise
