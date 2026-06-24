"""Task status endpoint."""

from fastapi import APIRouter, HTTPException

from app.config import get_db

router = APIRouter(prefix="/api", tags=["task"])


@router.get("/task/{task_id}")
async def get_task_status(task_id: str):
    """Get the status of an offline analysis task."""
    with get_db() as conn:
        row = conn.execute(
            "SELECT status, progress FROM reports WHERE task_id=?",
            (task_id,),
        ).fetchone()

    if row is None:
        raise HTTPException(status_code=404, detail="Task not found")

    return {"task_id": task_id, "status": row[0], "progress": row[1]}
