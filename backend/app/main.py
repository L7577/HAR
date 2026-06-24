"""FastAPI application entry point."""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from .config import CORS_ORIGINS


app = FastAPI(
    title="HAR Backend",
    description="Human Action Recognition — sports motion analysis API",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
async def health():
    return {"status": "ok"}


from .api import upload, task, report, face
app.include_router(upload.router)
app.include_router(task.router)
app.include_router(report.router)
app.include_router(face.router)
