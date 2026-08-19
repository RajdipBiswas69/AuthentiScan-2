"""routers/video.py — POST /api/detect/video"""

from __future__ import annotations

import os

from fastapi import APIRouter, File, Form, UploadFile
from starlette.concurrency import run_in_threadpool

from config.settings import settings
from services import detection_service
from utils.error_handling import handle_detection_error
from utils.uploads import cleanup, save_upload_to_temp

router = APIRouter(tags=["video"])


@router.post("/api/detect/video")
async def detect_video(file: UploadFile = File(...), num_frames: int = Form(settings.default_video_frames)):
    path = None
    try:
        path = await save_upload_to_temp(
            file, os.path.splitext(file.filename or "")[1] or ".mp4",
            expected_kind="video",
            max_bytes=int(settings.max_video_upload_mb * 1024 * 1024),
        )
        return await run_in_threadpool(detection_service.run_video_detection, path, num_frames)
    except Exception as exc:  # noqa: BLE001
        raise handle_detection_error(exc, context="video")
    finally:
        cleanup(path)
