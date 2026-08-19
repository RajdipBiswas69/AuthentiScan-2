"""
config/settings.py
--------------------
Centralized, environment-driven configuration. Previously these constants
were scattered as module-level literals inside server.py and model.py —
pulling them here means a deployment can tune ensemble size, metadata
weight, CORS, etc. via environment variables without touching code.

Every setting has the same default it had before this refactor, so
behavior is unchanged unless an env var is explicitly set.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import List

try:
    # Loads backend/.env in local dev so BITMIND_API_KEY etc. don't have to
    # be exported manually. In production (Render/Docker/etc.) real
    # environment variables are used instead and this is a no-op if no
    # .env file is present.
    from dotenv import load_dotenv

    load_dotenv(os.path.join(os.path.dirname(os.path.dirname(__file__)), ".env"))
except ImportError:
    pass


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def _env_bool(name: str, default: bool) -> bool:
    val = os.environ.get(name)
    if val is None:
        return default
    return val.strip().lower() in ("1", "true", "yes", "on")


@dataclass(frozen=True)
class Settings:
    # CORS
    allowed_origins: List[str] = field(default_factory=lambda: (
        [o.strip() for o in os.environ.get("ALLOWED_ORIGINS", "*").split(",")]
        if os.environ.get("ALLOWED_ORIGINS", "*") != "*" else ["*"]
    ))

    # Frontend static file serving
    frontend_dir: str = os.environ.get(
        "FRONTEND_DIR",
        os.path.join(os.path.dirname(os.path.dirname(__file__)), "..", "frontend"),
    )
    port: int = _env_int("PORT", 8000)

    # Image / video preview encoding
    image_preview_max_side: int = _env_int("IMAGE_PREVIEW_MAX_SIDE", 320)
    image_preview_quality: int = _env_int("IMAGE_PREVIEW_QUALITY", 70)
    default_video_frames: int = _env_int("DEFAULT_VIDEO_FRAMES", 4)
    max_video_frames: int = _env_int("MAX_VIDEO_FRAMES", 12)
    min_video_frames: int = _env_int("MIN_VIDEO_FRAMES", 2)
    max_video_duration_sec: float = _env_float("MAX_VIDEO_DURATION_SEC", 300.0)  # 5 min default —
        # audit report Section 22: a low-bitrate long video could sit under the
        # file-size cap while still being expensive to frame-sample/process;
        # this caps actual video LENGTH independent of file size

    # Ensembles (see detectors/image_detector.py and detectors/audio_detector.py
    # for the model candidate lists these sizes select from)
    image_ensemble_size: int = _env_int("IMAGE_ENSEMBLE_SIZE", 3)
    audio_ensemble_size: int = _env_int("AUDIO_ENSEMBLE_SIZE", 2)
    include_timm_ensemble_member: bool = _env_bool("INCLUDE_TIMM_ENSEMBLE_MEMBER", True)

    # Metadata forensics — hard-capped per spec: metadata NEVER determines
    # the final prediction on its own, no exceptions (the previous "hard
    # AI-tool-signature override" special case was REMOVED in the
    # production-hardening pass — see detectors/common.py's module
    # docstring). Soft/corroborating influence tops out at 10%.
    metadata_soft_weight: float = min(_env_float("METADATA_SOFT_WEIGHT", 0.1), 0.1)

    # Local fine-tuned checkpoint (see training/train_efficientnet.py). If
    # present, inference/predict.py will pick it up automatically and
    # services/detection_service.py adds it as an extra ensemble member.
    local_checkpoint_path: str = os.environ.get(
        "LOCAL_CHECKPOINT_PATH",
        os.path.join(os.path.dirname(os.path.dirname(__file__)), "training", "checkpoints", "best_model.pt"),
    )
    local_checkpoint_weight: float = _env_float("LOCAL_CHECKPOINT_WEIGHT", 1.3)  # trust it most — it's YOUR data

    # --- Upload limits (security hardening pass) ---
    # Enforced by streaming the upload in chunks and aborting the instant
    # the limit is crossed (utils/uploads.py) — NOT by reading the whole
    # file into memory first and checking its length after the fact, which
    # would defeat the point of a size limit entirely.
    max_image_upload_mb: float = _env_float("MAX_IMAGE_UPLOAD_MB", 15.0)
    max_video_upload_mb: float = _env_float("MAX_VIDEO_UPLOAD_MB", 250.0)
    max_audio_upload_mb: float = _env_float("MAX_AUDIO_UPLOAD_MB", 30.0)
    upload_chunk_size_bytes: int = _env_int("UPLOAD_CHUNK_SIZE_BYTES", 1024 * 1024)  # 1MB read chunks

    # --- Device selection (GPU support) ---
    # "auto" picks CUDA if torch.cuda.is_available(), else CPU. Force with
    # DEVICE=cpu or DEVICE=cuda if auto-detection isn't what you want.
    device_preference: str = os.environ.get("DEVICE", "auto")

    # --- Rate limiting (simple in-memory sliding window, no extra deps) ---
    rate_limit_enabled: bool = _env_bool("RATE_LIMIT_ENABLED", True)
    rate_limit_requests: int = _env_int("RATE_LIMIT_REQUESTS", 20)
    rate_limit_window_sec: int = _env_int("RATE_LIMIT_WINDOW_SEC", 60)

    # --- Result caching (in-memory, process-local, never touches disk) ---
    cache_enabled: bool = _env_bool("CACHE_ENABLED", True)
    cache_max_entries: int = _env_int("CACHE_MAX_ENTRIES", 128)

    # --- BitMind detection API (services/bitmind_service.py) ---
    # The key NEVER goes to the browser — it's read from the environment
    # on the backend only. See .env.example.
    bitmind_api_key: str = os.environ.get("BITMIND_API_KEY", "")
    bitmind_api_url: str = os.environ.get("BITMIND_API_URL", "https://api.bitmind.ai").rstrip("/")
    bitmind_timeout_seconds: float = _env_float("BITMIND_TIMEOUT_SECONDS", 30.0)
    bitmind_max_retries: int = _env_int("BITMIND_MAX_RETRIES", 3)


settings = Settings()
