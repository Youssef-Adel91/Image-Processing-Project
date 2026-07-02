"""
database.py — Async MongoDB client using Motor.
Collection: tasks
Document schema:
  {
    task_id:            str,       # UUID
    filename:           str,       # original upload filename
    status:             str,       # "pending" | "processing" | "completed" | "failed"
    progress_message:   str,       # latest human-readable status message
    anomaly_timestamps: [str],     # e.g. ["00:04", "01:23"]
    output_video_url:   str|null,  # filesystem path to processed video
    error:              str|null,  # error message if status == "failed"
    created_at:         datetime,
    updated_at:         datetime,
  }
"""

import logging
from datetime import datetime, timezone

from motor.motor_asyncio import AsyncIOMotorClient, AsyncIOMotorDatabase
import certifi

from config import settings

logger = logging.getLogger(__name__)

_client: AsyncIOMotorClient | None = None
_db:     AsyncIOMotorDatabase | None = None


async def connect_db() -> None:
    global _client, _db
    _client = AsyncIOMotorClient(settings.mongodb_uri, tlsCAFile=certifi.where())
    _db     = _client[settings.mongodb_db]
    # Ensure index on task_id for fast lookups
    await _db.tasks.create_index("task_id", unique=True)
    logger.info(f"✅ Connected to MongoDB: {settings.mongodb_db}")


async def close_db() -> None:
    global _client
    if _client:
        _client.close()
        logger.info("MongoDB connection closed.")


def _db_ref() -> AsyncIOMotorDatabase:
    if _db is None:
        raise RuntimeError("Database not connected. Call connect_db() first.")
    return _db


def _now() -> datetime:
    return datetime.now(timezone.utc)


async def create_task_document(task_id: str, filename: str) -> None:
    await _db_ref().tasks.insert_one({
        "task_id":            task_id,
        "filename":           filename,
        "status":             "pending",
        "progress_message":   "Queued for processing…",
        "anomaly_timestamps": [],
        "output_video_url":   None,
        "error":              None,
        "created_at":         _now(),
        "updated_at":         _now(),
    })


async def update_task(task_id: str, **fields) -> None:
    fields["updated_at"] = _now()
    await _db_ref().tasks.update_one(
        {"task_id": task_id},
        {"$set": fields},
    )


async def get_task(task_id: str) -> dict | None:
    doc = await _db_ref().tasks.find_one({"task_id": task_id}, {"_id": 0})
    return doc
