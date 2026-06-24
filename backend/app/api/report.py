"""Report endpoint."""

import json

from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse

from app.config import get_db

router = APIRouter(prefix="/api", tags=["report"])


@router.get("/report/{task_id}")
async def get_report(task_id: str):
    """Get the full analysis report for a completed task."""
    with get_db() as conn:
        row = conn.execute(
            "SELECT status, report_json FROM reports WHERE task_id=?",
            (task_id,),
        ).fetchone()

    if row is None:
        raise HTTPException(status_code=404, detail="Task not found")

    status, report_json = row
    if status != "completed":
        return {"task_id": task_id, "status": status}

    return JSONResponse(content=json.loads(report_json))
