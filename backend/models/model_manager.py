"""
models/model_manager.py
-------------------------
Central registry for every model this app can load — HF pipeline models,
timm checkpoints, locally-fine-tuned checkpoints, and (in the future)
ONNX models — through one uniform, lazy-loading interface.

WHY THIS EXISTS (replacing eager loading directly in each detector class):
  - Lazy loading: nothing downloads or loads until first actually needed.
    Previously, `ImageDeepfakeClassifier.__init__` eagerly loaded every
    ensemble member — meaning the whole server couldn't accept a single
    request (not even /api/health) until every model finished loading.
  - Automatic device selection: every model this manager loads goes
    through `utils.device.get_torch_device()` — GPU used automatically
    when available, no per-model hardcoding.
  - One consistent path for "swap in a custom .pt or .onnx model later
    without touching the rest of the app" (the actual ask behind
    "prepare the project so I can replace Hugging Face models with my
    own EfficientNet-B3 or ONNX model without modifying backend logic").
    New model kinds just need a loader function registered here;
    detectors/*.py don't change.
  - Thread-safe: FastAPI can serve multiple concurrent requests, and two
    requests racing to trigger the same not-yet-loaded model must not
    both pay the loading cost or end up with two separate model
    instances in memory. Double-checked locking per model name below.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

from config.logging_config import get_logger

logger = get_logger("aura.model_manager")


@dataclass
class _Entry:
    loader: Callable[[], object]
    lock: threading.Lock = field(default_factory=threading.Lock)
    instance: object = None
    load_attempted: bool = False
    load_error: Optional[str] = None
    load_time_sec: Optional[float] = None


class ModelManager:
    """Register a loader once; every caller that asks for the same name
    gets the same lazily-constructed, cached instance (or None, with the
    reason logged, if loading failed — callers decide their own fallback,
    same philosophy as the rest of this project: never crash the server
    over one unavailable model)."""

    def __init__(self):
        self._entries: dict[str, _Entry] = {}
        self._registry_lock = threading.Lock()

    def register(self, name: str, loader: Callable[[], object]) -> None:
        with self._registry_lock:
            if name in self._entries:
                return  # idempotent — re-registering the same name is a no-op, not an error
            self._entries[name] = _Entry(loader=loader)

    def get(self, name: str) -> Optional[object]:
        """Returns the loaded instance, loading it on first call. Returns
        None (never raises) if the loader fails — check `.load_error(name)`
        for why, if you need to report it."""
        entry = self._entries.get(name)
        if entry is None:
            raise KeyError(f"No model registered under name {name!r}. Call register() first.")

        if entry.load_attempted:  # fast path — no lock needed once settled
            return entry.instance

        with entry.lock:  # double-checked locking — only one thread actually loads
            if entry.load_attempted:
                return entry.instance
            t0 = time.time()
            try:
                entry.instance = entry.loader()
                entry.load_time_sec = round(time.time() - t0, 2)
                logger.info("Loaded model %r in %.2fs", name, entry.load_time_sec)
            except Exception as exc:  # noqa: BLE001 - any failure is a normal, expected outcome here
                entry.load_error = f"{type(exc).__name__}: {exc}"
                entry.instance = None
                logger.warning("Failed to load model %r: %s", name, entry.load_error)
            finally:
                entry.load_attempted = True
            return entry.instance

    def is_loaded(self, name: str) -> bool:
        entry = self._entries.get(name)
        return bool(entry and entry.load_attempted and entry.instance is not None)

    def load_error(self, name: str) -> Optional[str]:
        entry = self._entries.get(name)
        return entry.load_error if entry else None

    def status(self) -> dict:
        """Snapshot for health checks / diagnostics — does NOT trigger
        loading for anything not already loaded (a status check should be
        cheap and instant, not accidentally kick off a multi-second model
        download)."""
        out = {}
        for name, entry in self._entries.items():
            if not entry.load_attempted:
                out[name] = "not-loaded-yet"
            elif entry.instance is not None:
                out[name] = f"loaded ({entry.load_time_sec}s)"
            else:
                out[name] = f"failed: {entry.load_error}"
        return out

    def warm_up(self, names: Optional[list] = None) -> None:
        """Eagerly triggers loading for the given names (or every
        registered name). Meant to be called from a BACKGROUND thread at
        server startup (see server.py's lifespan handler) — this is what
        gives you "fast first request" without sacrificing the "server
        starts instantly and lazy-loads" property: the server can already
        accept requests while this runs, and any request that arrives
        before warm-up finishes just triggers (and correctly dedupes,
        thanks to per-entry locking) the same load itself."""
        for name in (names or list(self._entries.keys())):
            self.get(name)
