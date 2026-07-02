"""
main.py — FastAPI application entry point.

Endpoints:
  POST /upload-video/        → accept video file, start background processing
  GET  /status/{task_id}     → poll task status + anomaly timestamps
  GET  /video/{task_id}      → stream the processed annotated video
  GET  /health               → liveness check
"""

import asyncio
import logging
import os
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import aiofiles
from fastapi import BackgroundTasks, FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

from config import settings
from database import close_db, connect_db, create_task_document, get_task, update_task
from models import TaskStatus, UploadResponse

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)

# Allowed video MIME types / extensions
ALLOWED_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
MAX_UPLOAD_BYTES   = 500 * 1024 * 1024  # 500 MB

# Ensure directories exist
Path(settings.upload_dir).mkdir(parents=True, exist_ok=True)
Path(settings.output_dir).mkdir(parents=True, exist_ok=True)


# ── Lifespan ──────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    await connect_db()
    yield
    await close_db()


# ── App ───────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Video Anomaly Detection API",
    description="MNAD v3 Dual-Memory Autoencoder — Unsupervised Video Anomaly Detection",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Background task ───────────────────────────────────────────────────────────

async def process_video_task(task_id: str, input_path: str, output_path: str) -> None:
    """
    Async wrapper around the synchronous video processor.
    Runs the heavy CPU/GPU work in a thread pool to avoid blocking the event loop.
    Updates MongoDB at each stage.
    """
    from video_processor import process_video

    async def _progress(msg: str) -> None:
        await update_task(task_id, progress_message=msg)

    await update_task(task_id, status="processing", progress_message="Starting analysis…")

    try:
        # Run synchronous processing in thread pool
        loop = asyncio.get_event_loop()

        # We collect progress messages and push them to DB asynchronously
        progress_messages: list[str] = []

        def sync_progress(msg: str) -> None:
            progress_messages.append(msg)
            # Schedule a DB update (fire-and-forget from the thread)
            asyncio.run_coroutine_threadsafe(
                update_task(task_id, progress_message=msg),
                loop,
            )

        anomaly_timestamps: list[str] = await loop.run_in_executor(
            None,
            lambda: process_video(
                input_path   = input_path,
                output_path  = output_path,
                weights_path = settings.weights_path,
                progress_cb  = sync_progress,
            ),
        )

        await update_task(
            task_id,
            status             = "completed",
            progress_message   = "Processing complete!",
            anomaly_timestamps = anomaly_timestamps,
            output_video_url   = output_path,
        )
        logger.info(f"✅ Task {task_id} completed — {len(anomaly_timestamps)} anomaly timestamps")

    except Exception as exc:
        logger.exception(f"❌ Task {task_id} failed: {exc}")
        await update_task(
            task_id,
            status           = "failed",
            progress_message = "Processing failed.",
            error            = str(exc),
        )
    finally:
        # Clean up the raw upload to save disk space
        try:
            if os.path.exists(input_path):
                os.remove(input_path)
        except Exception:
            pass


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/upload-video/", response_model=UploadResponse)
async def upload_video(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
):
    """
    Accept a video file, persist it to disk, create a MongoDB task document,
    and immediately kick off async background processing.
    Returns a task_id for polling.
    """
    # Validate extension
    suffix = Path(file.filename or "video.mp4").suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{suffix}'. Allowed: {ALLOWED_EXTENSIONS}",
        )

    task_id    = str(uuid.uuid4())
    safe_name  = f"{task_id}{suffix}"
    input_path = str(Path(settings.upload_dir) / safe_name)
    output_path = str(Path(settings.output_dir) / f"{task_id}_annotated.webm")

    # Stream upload to disk (chunk-by-chunk to handle large files)
    try:
        async with aiofiles.open(input_path, "wb") as out_f:
            while chunk := await file.read(1024 * 1024):  # 1 MB chunks
                await out_f.write(chunk)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to save upload: {exc}")

    # Create DB document
    await create_task_document(task_id=task_id, filename=file.filename or safe_name)

    # Launch background processing
    background_tasks.add_task(
        process_video_task, task_id, input_path, output_path
    )

    logger.info(f"📤 Uploaded '{file.filename}' → task {task_id}")
    return UploadResponse(task_id=task_id)


@app.get("/status/{task_id}", response_model=TaskStatus)
async def get_status(task_id: str):
    """Poll processing status and retrieve results when complete."""
    doc = await get_task(task_id)
    if not doc:
        raise HTTPException(status_code=404, detail=f"Task '{task_id}' not found.")

    return TaskStatus(
        task_id            = doc["task_id"],
        filename           = doc["filename"],
        status             = doc["status"],
        progress_message   = doc.get("progress_message", ""),
        anomaly_timestamps = doc.get("anomaly_timestamps", []),
        output_video_url   = doc.get("output_video_url"),
        error              = doc.get("error"),
    )


@app.get("/video/{task_id}")
async def stream_video(task_id: str):
    """Stream the processed annotated video file."""
    doc = await get_task(task_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Task not found.")
    if doc.get("status") != "completed":
        raise HTTPException(status_code=425, detail="Video processing not yet complete.")

    video_path = doc.get("output_video_url")
    if not video_path or not Path(video_path).exists():
        raise HTTPException(status_code=404, detail="Output video file not found on disk.")

    return FileResponse(
        path        = video_path,
        media_type  = "video/webm",
        filename    = f"anomaly_{task_id}.webm",
        headers     = {"Accept-Ranges": "bytes"},
    )
