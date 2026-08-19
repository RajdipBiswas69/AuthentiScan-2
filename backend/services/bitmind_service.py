"""
services/bitmind_service.py
------------------------------
Thin, dedicated client for the real BitMind detection API
(https://docs.bitmind.ai). This is the ONLY place in the codebase that
talks to BitMind — everything else (routers, detection_service) goes
through the functions below, never the raw HTTP calls directly.

Endpoints implemented (per BitMind's published API reference —
docs.bitmind.ai/api-reference/api — nothing here is guessed):

    POST {BITMIND_API_URL}/detect-image   multipart "image" file  -> {isAI, confidence, similarity, objectKey}
    POST {BITMIND_API_URL}/detect-video   multipart "video" file  -> {isAI, confidence, similarity, objectKey, thumbnailObjectKey}
    POST {BITMIND_API_URL}/detect-text    JSON {"text": "..."}    -> {isAI, confidence, verdict}

BitMind does NOT currently publish an audio-detection endpoint. We do not
invent one — see detect_audio() below, which raises BitMindUnsupportedMedia
so the caller can show an honest "unavailable" message instead of faking
a result.

Responsibilities kept in this module (per the project spec):
  - authentication (Bearer token, from settings — never touches the browser)
  - request creation (multipart for image/video, JSON for text)
  - timeout + retry (simple bounded retry on transient network/5xx errors)
  - response validation (only trust fields BitMind actually documents)
  - error handling (maps BitMind/network failures to typed exceptions)

Response NORMALIZATION into the project's internal schema happens in
services/detection_service.py, not here — this module's job stops at
"call BitMind correctly and hand back exactly what it said."
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import httpx

from config.logging_config import get_logger
from config.settings import settings

logger = get_logger("aura.bitmind_service")


# --------------------------------------------------------------------------
# Exceptions — routers/detection_service map these to user-safe messages.
# --------------------------------------------------------------------------
class BitMindError(Exception):
    """Base class for all BitMind-integration failures."""


class BitMindConfigError(BitMindError):
    """BITMIND_API_KEY is missing/empty — a deploy-config problem, not a
    per-request one. Raised eagerly so it fails loudly at request time
    instead of silently returning a fake result."""


class BitMindAuthError(BitMindError):
    """BitMind rejected the API key (401/403)."""


class BitMindRateLimitError(BitMindError):
    """BitMind returned 429."""


class BitMindTimeoutError(BitMindError):
    """Request to BitMind timed out after retries."""


class BitMindUnavailableError(BitMindError):
    """BitMind returned a 5xx / was unreachable after retries."""


class BitMindBadResponseError(BitMindError):
    """BitMind returned 2xx but the body didn't contain the fields we
    actually need — we never fabricate a verdict to paper over this."""


class BitMindUnsupportedMedia(BitMindError):
    """Requested media type (currently: audio) has no BitMind endpoint."""


# --------------------------------------------------------------------------
# Result containers — exactly the fields BitMind documents. Nothing extra.
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class ImageDetectionResult:
    is_ai: bool
    confidence: float  # 0.0 - 1.0, as returned by BitMind
    similarity: Optional[float]
    object_key: Optional[str]
    debug: Optional[Dict[str, Any]] = None
    raw: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class VideoDetectionResult:
    is_ai: bool
    confidence: float
    similarity: Optional[float]
    object_key: Optional[str]
    thumbnail_object_key: Optional[str] = None
    debug: Optional[Dict[str, Any]] = None
    raw: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TextDetectionResult:
    is_ai: bool
    confidence: float
    verdict: str  # "ai" | "human" | "uncertain"
    debug: Optional[Dict[str, Any]] = None
    raw: Dict[str, Any] = field(default_factory=dict)


# --------------------------------------------------------------------------
# Internal HTTP plumbing
# --------------------------------------------------------------------------
def _auth_headers() -> Dict[str, str]:
    if not settings.bitmind_api_key:
        raise BitMindConfigError(
            "BITMIND_API_KEY is not set on the server. Add it to backend/.env "
            "(see .env.example) and restart the server."
        )
    return {"Authorization": f"Bearer {settings.bitmind_api_key}"}


def _request_with_retry(
    method: str,
    url: str,
    *,
    headers: Dict[str, str],
    json_body: Optional[Dict[str, Any]] = None,
    files: Optional[Dict[str, Any]] = None,
    data: Optional[Dict[str, Any]] = None,
) -> httpx.Response:
    """A single bounded retry loop shared by every BitMind call.

    Retries only on things that are plausibly transient (timeouts, 5xx,
    429 with backoff). 4xx client errors (bad file, bad auth) are NOT
    retried — retrying a 401 or a 415 just wastes the timeout budget.
    """
    last_exc: Optional[Exception] = None
    for attempt in range(1, settings.bitmind_max_retries + 1):
        try:
            with httpx.Client(timeout=settings.bitmind_timeout_seconds) as client:
                response = client.request(
                    method, url, headers=headers, json=json_body, files=files, data=data
                )
        except httpx.TimeoutException as exc:
            last_exc = exc
            logger.warning("BitMind request timed out (attempt %d/%d): %s",
                            attempt, settings.bitmind_max_retries, url)
            continue
        except httpx.RequestError as exc:
            last_exc = exc
            logger.warning("BitMind request network error (attempt %d/%d): %s",
                            attempt, settings.bitmind_max_retries, exc)
            continue

        if response.status_code == 429:
            last_exc = BitMindRateLimitError("BitMind rate limit hit")
            retry_after = float(response.headers.get("Retry-After", 1.0))
            if attempt < settings.bitmind_max_retries:
                time.sleep(min(retry_after, 3.0))
            continue

        if response.status_code >= 500:
            last_exc = BitMindUnavailableError(f"BitMind returned {response.status_code}")
            if attempt < settings.bitmind_max_retries:
                time.sleep(0.5 * attempt)
            continue

        # 2xx or a non-retryable 4xx — hand it straight back to the caller.
        return response

    if isinstance(last_exc, BitMindRateLimitError):
        raise last_exc
    if isinstance(last_exc, BitMindUnavailableError):
        raise last_exc
    raise BitMindTimeoutError(f"BitMind request failed after {settings.bitmind_max_retries} attempts: {url}")


def _raise_for_status(response: httpx.Response, *, context: str) -> Dict[str, Any]:
    if response.status_code == 401 or response.status_code == 403:
        raise BitMindAuthError("BitMind rejected the API key (check BITMIND_API_KEY).")
    if response.status_code == 429:
        raise BitMindRateLimitError("BitMind rate limit exceeded.")
    if response.status_code >= 500:
        raise BitMindUnavailableError(f"BitMind server error ({response.status_code}).")
    if response.status_code >= 400:
        detail = response.text[:300]
        raise BitMindBadResponseError(f"BitMind rejected the {context} request ({response.status_code}): {detail}")

    try:
        body = response.json()
    except ValueError as exc:
        raise BitMindBadResponseError(f"BitMind returned a non-JSON response for {context}.") from exc

    if not isinstance(body, dict):
        raise BitMindBadResponseError(f"BitMind returned an unexpected response shape for {context}.")

    return body


# --------------------------------------------------------------------------
# Public API — one function per BitMind endpoint the platform uses
# --------------------------------------------------------------------------
def detect_image(file_path: str, filename: str, *, debug: bool = False) -> ImageDetectionResult:
    headers = _auth_headers()
    url = f"{settings.bitmind_api_url}/detect-image"

    with open(file_path, "rb") as fh:
        files = {"image": (filename, fh, "application/octet-stream")}
        data = {"debug": "true"} if debug else None
        response = _request_with_retry("POST", url, headers=headers, files=files, data=data)

    body = _raise_for_status(response, context="image detection")

    if "isAI" not in body or "confidence" not in body:
        raise BitMindBadResponseError("BitMind image response was missing required fields (isAI/confidence).")

    return ImageDetectionResult(
        is_ai=bool(body["isAI"]),
        confidence=float(body["confidence"]),
        similarity=body.get("similarity"),
        object_key=body.get("objectKey"),
        debug=body.get("debug"),
        raw=body,
    )


def detect_video(
    file_path: str,
    filename: str,
    *,
    start_time: Optional[float] = None,
    end_time: Optional[float] = None,
    fps: Optional[int] = None,
    debug: bool = False,
) -> VideoDetectionResult:
    headers = _auth_headers()
    url = f"{settings.bitmind_api_url}/detect-video"

    data: Dict[str, Any] = {}
    if start_time is not None:
        data["startTime"] = str(start_time)
    if end_time is not None:
        data["endTime"] = str(end_time)
    if fps is not None:
        data["fps"] = str(fps)
    if debug:
        data["debug"] = "true"

    with open(file_path, "rb") as fh:
        files = {"video": (filename, fh, "application/octet-stream")}
        response = _request_with_retry(
            "POST", url, headers=headers, files=files, data=data or None
        )

    body = _raise_for_status(response, context="video detection")

    if "isAI" not in body or "confidence" not in body:
        raise BitMindBadResponseError("BitMind video response was missing required fields (isAI/confidence).")

    return VideoDetectionResult(
        is_ai=bool(body["isAI"]),
        confidence=float(body["confidence"]),
        similarity=body.get("similarity"),
        object_key=body.get("objectKey"),
        thumbnail_object_key=body.get("thumbnailObjectKey"),
        debug=body.get("debug"),
        raw=body,
    )


def detect_text(text: str, *, debug: bool = False) -> TextDetectionResult:
    headers = {**_auth_headers(), "Content-Type": "application/json"}
    url = f"{settings.bitmind_api_url}/detect-text"

    payload: Dict[str, Any] = {"text": text}
    if debug:
        payload["debug"] = True

    response = _request_with_retry("POST", url, headers=headers, json_body=payload)
    body = _raise_for_status(response, context="text detection")

    if "isAI" not in body or "confidence" not in body:
        raise BitMindBadResponseError("BitMind text response was missing required fields (isAI/confidence).")

    return TextDetectionResult(
        is_ai=bool(body["isAI"]),
        confidence=float(body["confidence"]),
        verdict=str(body.get("verdict", "uncertain")),
        debug=body.get("debug"),
        raw=body,
    )


def detect_audio(*_args, **_kwargs):
    """BitMind does not publish an audio-detection endpoint (confirmed
    against docs.bitmind.ai's API reference: only /detect-image,
    /detect-video, /detect-text, and /v1/detect exist). We refuse to
    invent one or silently substitute a local heuristic — callers should
    catch BitMindUnsupportedMedia and show an honest unavailable message.
    """
    raise BitMindUnsupportedMedia("BitMind does not currently offer an audio-detection endpoint.")
