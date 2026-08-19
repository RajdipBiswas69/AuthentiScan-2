"""routers/audio.py — POST /api/detect/audio"""

from __future__ import annotations

import os

from fastapi import APIRouter, File, UploadFile
from starlette.concurrency import run_in_threadpool

from config.settings import settings
from services import detection_service
from utils.error_handling import handle_detection_error
from utils.uploads import cleanup, save_upload_to_temp

router = APIRouter(tags=["audio"])


@router.post("/api/detect/audio")
async def detect_audio(file: UploadFile = File(...)):
    path = None
    try:
        path = await save_upload_to_temp(
            file, os.path.splitext(file.filename or "")[1] or ".wav",
            expected_kind="audio",
            max_bytes=int(settings.max_audio_upload_mb * 1024 * 1024),
        )
        return await run_in_threadpool(detection_service.run_audio_detection, path)
    except Exception as exc:  # noqa: BLE001
        raise handle_detection_error(exc, context="audio")
    finally:
        cleanup(path)
