"""
utils/image_encoding.py
-------------------------
Small, dependency-light helpers for turning numpy image arrays into
data-URI strings the frontend can drop straight into an <img src=...>.

Moved out of server.py during the routers/services/config refactor.

BUG FIX: the original server.py called `_np_to_base64_png(spec_rgb)` in
the /api/detect/audio handler, but that function was never defined
anywhere in the codebase — every audio-detection request crashed with a
`NameError: name '_np_to_base64_png' is not defined` (a 500 response,
after all the actual audio analysis work had already been done). This
module defines it properly and both endpoints now use these shared
helpers instead of ad-hoc encoding.
"""

from __future__ import annotations

import base64

import cv2
import numpy as np

_IMAGE_PREVIEW_MAX_SIDE_DEFAULT = 320
_IMAGE_PREVIEW_QUALITY_DEFAULT = 70


def _resize_for_preview(img_rgb: np.ndarray, max_side: int) -> np.ndarray:
    if img_rgb is None:
        raise ValueError("Image input is empty.")
    img_rgb = np.asarray(img_rgb)
    if img_rgb.ndim == 2:
        img_rgb = cv2.cvtColor(img_rgb, cv2.COLOR_GRAY2RGB)

    h, w = img_rgb.shape[:2]
    if max(h, w) > max_side:
        scale = max_side / max(h, w)
        return cv2.resize(
            img_rgb, (max(1, int(w * scale)), max(1, int(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
    return img_rgb


def np_to_base64_jpeg(
    img_rgb: np.ndarray,
    max_side: int = _IMAGE_PREVIEW_MAX_SIDE_DEFAULT,
    quality: int = _IMAGE_PREVIEW_QUALITY_DEFAULT,
) -> str:
    """Encode a compact JPEG preview data-URI. Used for photo/frame/face
    previews, where lossy compression is an acceptable size/quality
    trade-off and keeps API payloads small."""
    resized = _resize_for_preview(img_rgb, max_side)
    ok, buf = cv2.imencode(".jpg", resized, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("Failed to encode image preview (JPEG).")
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode()


def np_to_base64_png(img_rgb: np.ndarray, max_side: int = 900) -> str:
    """Encode a lossless PNG preview data-URI. Used for the audio
    spectrogram, where JPEG's blocky compression artifacts would visibly
    distort the very frequency detail the plot exists to show."""
    resized = _resize_for_preview(img_rgb, max_side)
    ok, buf = cv2.imencode(".png", resized)
    if not ok:
        raise RuntimeError("Failed to encode image preview (PNG).")
    return "data:image/png;base64," + base64.b64encode(buf).decode()
