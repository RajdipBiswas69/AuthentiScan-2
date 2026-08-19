"""
services/detection_service.py
-------------------------------
Business logic for every detection type. Routers stay thin (parse the
request, call a service function, return the dict) — everything about
HOW a verdict gets produced lives here.

BITMIND MIGRATION
==================
This pass replaces the previous local-model ensemble (EfficientNet/timm/
RetinaFace/transformers, all loaded via ModelManager) with the real
BitMind detection API as the ONLY detection provider. Reasons, per the
project spec:

  1. The production deployment (Render) was crashing on memory — those
     local models (multiple torch/transformers checkpoints, warmed up
     eagerly in a background thread) were the cause. BitMind now does
     the actual inference; this process just uploads the file and
     relays the result, so it stays lightweight.
  2. The UI should show BitMind's actual result — not a locally computed
     heuristic dressed up to look like one.

DetectionProvider abstraction
------------------------------
Every function below returns the SAME normalized shape regardless of
provider:

    {
        "success": true,
        "media_type": "image" | "video" | "audio",
        "verdict": "REAL" | "AI_GENERATED" | "UNCERTAIN",
        "confidence": 0.0,          # 0-100 scale
        "provider": "BitMind",
        "processing_time": 0.0,     # seconds
        "details": {...},           # only fields BitMind actually returned
        "evidence": [...],          # short, honest strings — never invented
    }

This keeps the frontend decoupled from BitMind specifically — a future
OurOwnModelProvider / C2PAProvider could be added by adding another
`_run_x_provider()` function with the same return shape, without
touching routers or (mostly) the frontend.

Audio is a deliberate exception: BitMind does not publish an audio
detection endpoint. `run_audio_detection` raises a clear, typed error
instead of silently falling back to a fake/local result — the frontend
surfaces this as "Audio analysis is currently unavailable."
"""

from __future__ import annotations

import os
import time
from typing import Any, Dict, List, Optional

from config.logging_config import get_logger
from fastapi import HTTPException
from services import bitmind_service
from services.bitmind_service import (
    BitMindAuthError,
    BitMindBadResponseError,
    BitMindConfigError,
    BitMindError,
    BitMindRateLimitError,
    BitMindTimeoutError,
    BitMindUnavailableError,
    BitMindUnsupportedMedia,
)

logger = get_logger("aura.detection_service")

PROVIDER_NAME = "BitMind"


def health_status() -> dict:
    """Lightweight health/config check — no model loading to report on
    anymore, so this just confirms the BitMind integration is configured."""
    from config.settings import settings

    return {
        "status": "ok",
        "provider": PROVIDER_NAME,
        "bitmind_configured": bool(settings.bitmind_api_key),
        "bitmind_api_url": settings.bitmind_api_url,
        "supported_media": ["image", "video"],
        "unsupported_media": {
            "audio": "BitMind does not currently offer an audio-detection endpoint.",
        },
    }


# --------------------------------------------------------------------------
# Shared helpers
# --------------------------------------------------------------------------
def _confidence_to_pct(confidence_0_to_1: float) -> float:
    """BitMind returns confidence on a 0.0-1.0 scale; the frontend's
    radial meters/bars/percent labels all expect 0-100."""
    return round(max(0.0, min(1.0, float(confidence_0_to_1))) * 100, 1)


def _verdict_label(is_ai: bool, confidence_pct: float, *, uncertain_band: float = 55.0) -> str:
    """REAL / AI_GENERATED / UNCERTAIN, per the project's normalized
    schema. BitMind's own response is binary (isAI true/false) with a
    confidence score — we surface UNCERTAIN only when that confidence
    is low enough that presenting it as a firm binary verdict would be
    misleading (never claim more certainty than the score itself implies).
    """
    if confidence_pct < uncertain_band:
        return "UNCERTAIN"
    return "AI_GENERATED" if is_ai else "REAL"


def _bitmind_error_to_http(exc: BitMindError, *, context: str) -> HTTPException:
    """Maps every BitMind-integration failure to a short, user-safe
    message. Full detail is logged server-side; secrets/internals never
    reach the client."""
    if isinstance(exc, BitMindConfigError):
        logger.error("BitMind config error in %s: %s", context, exc)
        return HTTPException(status_code=503, detail="Detection service is not configured. Please contact support.")
    if isinstance(exc, BitMindAuthError):
        logger.error("BitMind auth error in %s: %s", context, exc)
        return HTTPException(status_code=502, detail="Unable to reach the detection provider right now. Please try again.")
    if isinstance(exc, BitMindRateLimitError):
        logger.warning("BitMind rate limit in %s: %s", context, exc)
        return HTTPException(status_code=429, detail="Too many analysis requests right now — please wait a moment and try again.")
    if isinstance(exc, (BitMindTimeoutError, BitMindUnavailableError)):
        logger.warning("BitMind unavailable in %s: %s", context, exc)
        return HTTPException(status_code=503, detail="Unable to complete the analysis right now. Please try again.")
    if isinstance(exc, BitMindBadResponseError):
        logger.error("BitMind bad response in %s: %s", context, exc)
        return HTTPException(status_code=502, detail="The detection provider returned an unexpected response. Please try again.")
    logger.exception("Unhandled BitMind error in %s", context)
    return HTTPException(status_code=500, detail=f"Something went wrong while analyzing this {context}.")


# --------------------------------------------------------------------------
# Image detection — BitMind /detect-image
# --------------------------------------------------------------------------
def run_image_detection(path: str) -> Dict[str, Any]:
    t0 = time.perf_counter()
    filename = os.path.basename(path)

    try:
        result = bitmind_service.detect_image(path, filename)
    except BitMindError as exc:
        raise _bitmind_error_to_http(exc, context="image")

    elapsed = round(time.perf_counter() - t0, 3)
    confidence_pct = _confidence_to_pct(result.confidence)
    verdict = _verdict_label(result.is_ai, confidence_pct)

    evidence: List[str] = [f"BitMind AI-generation confidence: {confidence_pct:.1f}%"]
    if result.similarity is not None:
        evidence.append(f"Similarity to known synthetic samples: {round(result.similarity * 100, 1)}%")
    if result.debug and result.debug.get("contentCredentials"):
        has_creds = result.debug["contentCredentials"].get("hasCredentials")
        evidence.append(
            "Content credentials (C2PA) present" if has_creds else "No content credentials (C2PA) found"
        )

    return {
        "success": True,
        "media_type": "image",
        "verdict": verdict,
        "confidence": confidence_pct,
        "provider": PROVIDER_NAME,
        "processing_time": elapsed,
        "details": {
            "is_ai": result.is_ai,
            "similarity": result.similarity,
            "object_key": result.object_key,
        },
        "evidence": evidence,
    }


# --------------------------------------------------------------------------
# Video detection — BitMind /detect-video
# --------------------------------------------------------------------------
def run_video_detection(path: str, num_frames: Optional[int] = None) -> Dict[str, Any]:
    # `num_frames` is accepted for backward compatibility with the
    # existing /api/detect/video form field, but BitMind's video endpoint
    # doesn't take a frame count — it takes an fps sampling rate. We pass
    # nothing extra and let BitMind use its own default sampling.
    t0 = time.perf_counter()
    filename = os.path.basename(path)

    try:
        result = bitmind_service.detect_video(path, filename)
    except BitMindError as exc:
        raise _bitmind_error_to_http(exc, context="video")

    elapsed = round(time.perf_counter() - t0, 3)
    confidence_pct = _confidence_to_pct(result.confidence)
    verdict = _verdict_label(result.is_ai, confidence_pct)

    evidence: List[str] = [f"BitMind AI-generation confidence: {confidence_pct:.1f}%"]
    if result.similarity is not None:
        evidence.append(f"Similarity to known synthetic samples: {round(result.similarity * 100, 1)}%")

    return {
        "success": True,
        "media_type": "video",
        "verdict": verdict,
        "confidence": confidence_pct,
        "provider": PROVIDER_NAME,
        "processing_time": elapsed,
        "details": {
            "is_ai": result.is_ai,
            "similarity": result.similarity,
            "object_key": result.object_key,
            "thumbnail_object_key": result.thumbnail_object_key,
        },
        "evidence": evidence,
    }


# --------------------------------------------------------------------------
# Audio detection — BitMind has no audio endpoint. Fail honestly.
# --------------------------------------------------------------------------
def run_audio_detection(path: str) -> Dict[str, Any]:
    try:
        bitmind_service.detect_audio()
    except BitMindUnsupportedMedia:
        raise HTTPException(status_code=503, detail="Audio analysis is currently unavailable.")


# --------------------------------------------------------------------------
# Text detection — BitMind /detect-text (kept as an optional extra;
# not part of the image/video/audio flow but wired to BitMind for
# consistency now that no local models are loaded for it either)
# --------------------------------------------------------------------------
def run_text_detection(text: str) -> Dict[str, Any]:
    text = (text or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="No text provided.")
    if len(text) < 200:
        raise HTTPException(
            status_code=400,
            detail="Please provide at least 200 characters of text for a reliable analysis.",
        )

    t0 = time.perf_counter()
    try:
        result = bitmind_service.detect_text(text)
    except BitMindError as exc:
        raise _bitmind_error_to_http(exc, context="text")

    elapsed = round(time.perf_counter() - t0, 3)
    confidence_pct = _confidence_to_pct(result.confidence)
    verdict_map = {"ai": "AI_GENERATED", "human": "REAL", "uncertain": "UNCERTAIN"}
    verdict = verdict_map.get(result.verdict, "UNCERTAIN")

    return {
        "success": True,
        "media_type": "text",
        "verdict": verdict,
        "confidence": confidence_pct,
        "provider": PROVIDER_NAME,
        "processing_time": elapsed,
        "details": {
            "is_ai": result.is_ai,
            "raw_verdict": result.verdict,
            "word_count": len(text.split()),
        },
        "evidence": _text_evidence(result, confidence_pct),
    }


def _text_evidence(result, confidence_pct: float) -> List[str]:
    evidence = [f"BitMind AI-generation confidence: {confidence_pct:.1f}%"]
    if result.verdict == "uncertain":
        evidence.append(
            "BitMind returned an uncertain verdict — this usually means the text is in an "
            "unsupported language, is too short/generic for a reliable read, or the provider "
            "had a transient issue. Don't treat this as a firm result either way."
        )
    if result.debug and result.debug.get("processingTime") is not None:
        evidence.append(f"BitMind-side processing time: {result.debug['processingTime']}s")
    return evidence
