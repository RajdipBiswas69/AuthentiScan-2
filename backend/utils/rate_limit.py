"""
utils/rate_limit.py
---------------------
Simple in-memory, per-IP sliding-window rate limiter. No Redis/external
dependency — appropriate for a single-process hackathon deployment (see
config.settings.rate_limit_* for tuning; set RATE_LIMIT_ENABLED=false to
disable entirely).

Deliberately NOT applied to static frontend files or /api/health — only
to the actual detection endpoints, which are the expensive/abusable ones.
"""

from __future__ import annotations

import time
from collections import defaultdict, deque
from threading import Lock

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse

from config.settings import settings


class RateLimitMiddleware(BaseHTTPMiddleware):
    _RATE_LIMITED_PREFIX = "/api/detect/"

    def __init__(self, app):
        super().__init__(app)
        self._hits: dict[str, deque] = defaultdict(deque)
        self._lock = Lock()

    async def dispatch(self, request: Request, call_next):
        if not settings.rate_limit_enabled or not request.url.path.startswith(self._RATE_LIMITED_PREFIX):
            return await call_next(request)

        client_ip = request.client.host if request.client else "unknown"
        now = time.monotonic()
        window = settings.rate_limit_window_sec

        with self._lock:
            hits = self._hits[client_ip]
            while hits and now - hits[0] > window:
                hits.popleft()

            if len(hits) >= settings.rate_limit_requests:
                retry_after = max(1, int(window - (now - hits[0])))
                return JSONResponse(
                    status_code=429,
                    content={"detail": f"Too many requests — try again in {retry_after}s."},
                    headers={"Retry-After": str(retry_after)},
                )
            hits.append(now)

        return await call_next(request)
