"""
config/logging_config.py
--------------------------
Centralized logging setup. Used so that internal exception detail (stack
traces, library internals, file paths) goes to the server's own logs —
where whoever operates this deployment can actually debug it — instead of
into the HTTP response body, which is what routers were doing before this
pass (`raise HTTPException(..., detail=str(exc))` leaked raw exception
text straight to the client).
"""

from __future__ import annotations

import logging
import os
import sys

_LOG_LEVEL = os.environ.get("LOG_LEVEL", "INFO").upper()

logging.basicConfig(
    level=_LOG_LEVEL,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    stream=sys.stdout,
)


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)
