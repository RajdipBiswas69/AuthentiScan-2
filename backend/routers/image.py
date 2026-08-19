"""routers/image.py — POST /api/detect/image"""

from __future__ import annotations

import os

from fastapi import APIRouter, File, UploadFile
from starlette.concurrency import run_in_threadpool

from config.settings import settings
from services import detection_service
from utils.error_handling import handle_detection_error
from utils.uploads import cleanup, save_upload_to_temp

router = APIRouter(tags=["image"])


@router.post("/api/detect/image")
async def detect_image(file: UploadFile = File(...)):
    path = None
    try:
        path = await save_upload_to_temp(
            file, os.path.splitext(file.filename or "")[1] or ".jpg",
            expected_kind="image",
            max_bytes=int(settings.max_image_upload_mb * 1024 * 1024),
        )
        # Inference is synchronous/CPU-or-GPU-bound — run it off the event
        # loop so it doesn't block other requests (including /api/health)
        # for the whole duration of a detection.
        return await run_in_threadpool(detection_service.run_image_detection, path)
    except Exception as exc:  # noqa: BLE001
        raise handle_detection_error(exc, context="image")
    finally:
        cleanup(path)
