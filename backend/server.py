"""
server.py
----------
AURA / AI Detection Platform — FastAPI backend entrypoint.

The API surface is UNCHANGED across every hardening pass so far — every
route, request shape, and response shape is identical to the original
hackathon build, so the existing frontend keeps working with zero changes:

  GET  /api/health
  POST /api/detect/image   (multipart file)
  POST /api/detect/video   (multipart file + num_frames form field)
  POST /api/detect/audio   (multipart file)
  POST /api/detect/text    (JSON: {"text": "..."})
  *    /                   (static frontend, mounted last)

Where things live now:
  config/settings.py        - environment-driven configuration
  config/logging_config.py  - centralized logging (internal errors go to
                               server logs, never straight into an HTTP response)
  schemas/requests.py       - Pydantic request bodies
  services/detection_service.py - business logic + classifier registration
  detectors/*.py             - the actual image/audio/text ensembles
  models/model_manager.py    - lazy, thread-safe, GPU-aware model loading
  routers/*.py                - thin FastAPI route handlers
  utils/                      - uploads (size+magic-byte validation),
                               error handling, rate limiting, device
                               selection, image encoding
  training/                   - EfficientNet-B3 fine-tuning pipeline (run
                               separately, on your own GPU)
  inference/                  - ONNX export + local-checkpoint inference

BITMIND MIGRATION — startup behavior:
  There are no local models to warm up anymore (see
  services/detection_service.py's module docstring for why) — detection
  now happens entirely via the BitMind API, called fresh per-request.
  The server has nothing heavy to load at startup, so it binds its port
  and starts answering /api/health immediately, with none of the prior
  background-thread warm-up complexity. This is also what fixed the
  Render memory crashes: no more torch/transformers checkpoints resident
  in process memory.
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from config.logging_config import get_logger
from config.settings import settings
from routers import audio, health, image, text, video
from utils.rate_limit import RateLimitMiddleware

logger = get_logger("aura.server")


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not settings.bitmind_api_key:
        logger.warning(
            "BITMIND_API_KEY is not set — detection requests will fail with a 503 until it's "
            "configured in backend/.env (see .env.example)."
        )
    else:
        logger.info("Server starting — BitMind detection provider configured at %s.", settings.bitmind_api_url)
    yield
    logger.info("Server shutting down.")


app = FastAPI(title="AURA AI Detection Platform API", version="3.0.0", lifespan=lifespan)

# CORS stays open by default so the frontend can also be hosted separately.
# Tighten via the ALLOWED_ORIGINS env var for a real deployment — this is
# flagged (not silently left open) so it isn't missed at deploy time.
if settings.allowed_origins == ["*"]:
    logger.warning(
        "CORS is open to all origins (ALLOWED_ORIGINS not set). Fine for local dev/a hackathon "
        "demo; set ALLOWED_ORIGINS to your real domain(s) before a production deployment."
    )
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Per-IP sliding-window rate limiting on the expensive /api/detect/* routes
# only (see utils/rate_limit.py) — disable with RATE_LIMIT_ENABLED=false.
app.add_middleware(RateLimitMiddleware)

app.include_router(health.router)
app.include_router(image.router)
app.include_router(video.router)
app.include_router(audio.router)
app.include_router(text.router)

# --------------------------------------------------------------------------
# Serve the static frontend from the same process (no CORS, one deploy).
# Mounted LAST so it doesn't shadow the /api/* routes above.
# --------------------------------------------------------------------------
if os.path.isdir(settings.frontend_dir):
    app.mount("/", StaticFiles(directory=settings.frontend_dir, html=True), name="frontend")
else:
    @app.get("/")
    def _no_frontend():
        return {"detail": f"Frontend directory not found at {settings.frontend_dir}. API is still available under /api/*."}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server:app", host="0.0.0.0", port=settings.port, reload=False)
