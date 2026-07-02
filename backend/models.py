"""
models.py — Pydantic response schemas (compatible with Pydantic v1 and v2)
"""

from typing import List, Optional
from pydantic import BaseModel


class UploadResponse(BaseModel):
    task_id: str
    message: str = "Video uploaded. Processing started in background."


class TaskStatus(BaseModel):
    task_id:            str
    filename:           str
    status:             str                  # pending | processing | completed | failed
    progress_message:   str = ""
    anomaly_timestamps: List[str] = []
    output_video_url:   Optional[str] = None
    error:              Optional[str] = None
