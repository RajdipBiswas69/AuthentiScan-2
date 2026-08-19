"""routers/health.py — engine status endpoint."""

from __future__ import annotations

from fastapi import APIRouter

from services import detection_service

router = APIRouter(tags=["health"])


@router.get("/api/health")
def health():
    return detection_service.health_status()
