"""routers/text.py — POST /api/detect/text"""

from __future__ import annotations

from fastapi import APIRouter
from starlette.concurrency import run_in_threadpool

from schemas.requests import TextRequest
from services import detection_service
from utils.error_handling import handle_detection_error

router = APIRouter(tags=["text"])


@router.post("/api/detect/text")
async def detect_text(payload: TextRequest):
    try:
        return await run_in_threadpool(detection_service.run_text_detection, payload.text)
    except Exception as exc:  # noqa: BLE001
        raise handle_detection_error(exc, context="text")
