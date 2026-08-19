# AURA AI Detection Platform — backend image
#
# BitMind migration: this image no longer needs GPU drivers, CUDA, or
# multi-GB torch/transformers wheels — detection happens via the BitMind
# API (backend/services/bitmind_service.py). The image is small and the
# process is memory-light, which is what fixes the previous Render
# out-of-memory crashes.

FROM python:3.11-slim

WORKDIR /app

# System deps: none needed beyond what pip installs (no opencv/libgl,
# no ffmpeg — those were only required by the old local-model pipeline).
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY backend/requirements.txt ./backend/requirements.txt
RUN pip install --no-cache-dir -r backend/requirements.txt

COPY backend ./backend
COPY frontend ./frontend

WORKDIR /app/backend

# Render/Heroku-style platforms inject $PORT at runtime; settings.py reads
# it via the PORT env var (defaulting to 8000 locally).
ENV PORT=8000
EXPOSE 8000

# Basic container healthcheck against the lightweight /api/health route.
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -f http://localhost:${PORT}/api/health || exit 1

# Bind 0.0.0.0 and use $PORT — never hard-code the production port.
CMD ["sh", "-c", "uvicorn server:app --host 0.0.0.0 --port ${PORT}"]
