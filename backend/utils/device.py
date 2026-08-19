"""
utils/device.py
-----------------
Single source of truth for "what device should inference run on". Before
this pass, every model-loading call site independently hardcoded "cpu" or
omitted a device argument (which defaults to CPU in both `torch` and
`transformers`) — meaning the app used 100% CPU even when a CUDA GPU was
available. This is used everywhere a model gets constructed now.
"""

from __future__ import annotations

from functools import lru_cache

from config.logging_config import get_logger
from config.settings import settings

logger = get_logger("aura.device")


@lru_cache(maxsize=1)
def get_torch_device() -> str:
    """Returns "cuda" or "cpu" for use with `torch`/`timm`/torchvision
    (`.to(device)`, `map_location=device`, etc). Cached — the answer
    can't change mid-process."""
    pref = settings.device_preference.lower()
    if pref == "cpu":
        return "cpu"

    import torch
    available = torch.cuda.is_available()

    if pref == "cuda" and not available:
        logger.warning("DEVICE=cuda was requested but no CUDA GPU is available — falling back to CPU.")
        return "cpu"

    device = "cuda" if available else "cpu"
    logger.info("Device auto-detection: using %s%s", device, f" ({torch.cuda.get_device_name(0)})" if available else "")
    return device


@lru_cache(maxsize=1)
def get_hf_pipeline_device() -> int:
    """`transformers.pipeline(..., device=...)` uses a different
    convention: -1 for CPU, a non-negative int for the CUDA device index."""
    return 0 if get_torch_device() == "cuda" else -1
