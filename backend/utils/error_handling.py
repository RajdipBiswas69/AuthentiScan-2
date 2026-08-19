"""
utils/error_handling.py
-------------------------
Shared "turn an exception into the right HTTPException" logic, used by
every router, so all four upload endpoints handle errors identically
instead of each having its own slightly-different try/except.

Fixes two real issues found in the security/architecture review:
  1. Raw exception text (`str(exc)`) was going straight into the HTTP
     response `detail` field — potentially leaking file paths, library
     internals, or other server-side detail to the client. Now: full
     detail is logged server-side via `logger.exception(...)`, and the
     client gets a short, generic, safe message.
  2. Corrupted/invalid uploaded files (e.g. `PIL.UnidentifiedImageError`
     when the "image" isn't actually a valid image) were falling through
     to the generic 500 handler — a genuinely bad CLIENT input was being
     reported as a SERVER error. `_CLIENT_ERROR_TYPES` below lists the
     exception types that mean "the input was bad", which now correctly
     map to 400, not 500.
"""

from __future__ import annotations

from fastapi import HTTPException

from config.logging_config import get_logger

logger = get_logger("aura.errors")

# Exception types that mean "the client gave us something we can't use",
# not "something is broken on the server" — these map to 400, everything
# else maps to 500. Imported lazily / by name where possible so this
# module doesn't need every optional library as a hard dependency.
_CLIENT_ERROR_TYPE_NAMES = {
    "UnidentifiedImageError",  # PIL — corrupted/invalid image data
    "DecompressionBombError",  # PIL — image claims an absurd pixel count
    "UnsupportedOperation",
}


def _is_client_error(exc: Exception) -> bool:
    if isinstance(exc, (ValueError, HTTPException)):
        return True
    return type(exc).__name__ in _CLIENT_ERROR_TYPE_NAMES


def handle_detection_error(exc: Exception, *, context: str) -> HTTPException:
    """Call from a router's `except Exception as exc:` block. Logs full
    detail server-side and returns a client-safe HTTPException to raise."""
    if isinstance(exc, HTTPException):
        return exc

    if _is_client_error(exc):
        logger.warning("Bad input in %s: %s: %s", context, type(exc).__name__, exc)
        return HTTPException(
            status_code=400,
            detail=f"Couldn't process this file for {context} — it may be corrupted, "
                   f"empty, or in an unsupported format.",
        )

    logger.exception("Unexpected error in %s", context)  # full traceback to server logs only
    return HTTPException(
        status_code=500,
        detail=f"Something went wrong while processing this {context} request. "
               f"This has been logged — please try again or try a different file.",
    )
