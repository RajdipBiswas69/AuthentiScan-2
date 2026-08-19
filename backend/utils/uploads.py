"""
utils/uploads.py
------------------
Shared "save an UploadFile to a temp path" helper used by every
file-upload router. Callers are responsible for deleting the path in a
`finally` block once they're done with it (routers do this).

SECURITY HARDENING (this pass):
  1. Size limit is enforced WHILE STREAMING, not after a full read. The
     previous version did `data = await upload.read()` with no cap at
     all — a client could upload a multi-GB file and exhaust server
     memory before any check ever ran. This version reads in bounded
     chunks and aborts the instant the configured limit is crossed, so
     memory use is bounded by `chunk_size`, never by the attacker's
     upload size.
  2. Magic-byte sniffing, not just trusting the client's Content-Type or
     filename extension (both attacker-controlled and were the only
     checks before). A handful of format signatures cover every format
     this project actually needs to accept — see `_sniff_kind`. This is
     intentionally NOT a full MIME-detection library (avoids a new heavy
     dependency); it recognizes the specific formats this app supports
     and rejects everything else.
"""

from __future__ import annotations

import os
import tempfile
from typing import Optional

from fastapi import HTTPException, UploadFile

# (kind, [(offset, signature_bytes), ...]) — first match wins. Signatures
# are checked at a fixed byte offset from the start of the file.
_SIGNATURES = [
    ("image", [(0, b"\xff\xd8\xff")]),                      # JPEG
    ("image", [(0, b"\x89PNG\r\n\x1a\n")]),                  # PNG
    ("image", [(0, b"RIFF"), (8, b"WEBP")]),                 # WEBP (RIFF container)
    ("image", [(0, b"GIF87a")]),
    ("image", [(0, b"GIF89a")]),
    ("video", [(4, b"ftyp")]),                                # MP4/MOV/M4V (ISO base media)
    ("video", [(0, b"\x1aE\xdf\xa3")]),                       # WEBM/MKV (EBML)
    ("video", [(0, b"RIFF"), (8, b"AVI ")]),                  # AVI
    ("audio", [(0, b"RIFF"), (8, b"WAVE")]),                  # WAV
    ("audio", [(0, b"ID3")]),                                 # MP3 with ID3 tag
    ("audio", [(0, b"\xff\xfb")]),                            # MP3 without ID3 (raw frame sync)
    ("audio", [(0, b"\xff\xf3")]),
    ("audio", [(0, b"\xff\xf2")]),
    ("audio", [(0, b"OggS")]),                                # OGG/OPUS
    ("audio", [(0, b"fLaC")]),                                # FLAC
]


def _sniff_kind(header: bytes) -> Optional[str]:
    for kind, checks in _SIGNATURES:
        if all(header[offset: offset + len(sig)] == sig for offset, sig in checks):
            return kind
    return None


async def save_upload_to_temp(
    upload: UploadFile,
    suffix: str,
    expected_kind: str,
    max_bytes: int,
    chunk_size: int = 1024 * 1024,
) -> str:
    """Streams `upload` to a temp file, enforcing `max_bytes` DURING the
    read (not after), and verifies the first chunk's magic bytes match
    `expected_kind` ("image" | "video" | "audio") before accepting it.

    Raises HTTPException(400) for empty/oversized/wrong-type uploads —
    never trusts client-supplied metadata (filename, Content-Type) alone
    for the actual type check.
    """
    fd, path = tempfile.mkstemp(suffix=suffix)
    total = 0
    header_checked = False
    try:
        with os.fdopen(fd, "wb") as f:
            while True:
                chunk = await upload.read(chunk_size)
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    raise HTTPException(
                        status_code=400,
                        detail=f"File too large — max {max_bytes / (1024*1024):.0f}MB for this endpoint.",
                    )
                if not header_checked:
                    header_checked = True
                    kind = _sniff_kind(chunk[:32])
                    if kind is None:
                        raise HTTPException(
                            status_code=400,
                            detail="Unrecognized file format — this doesn't look like a valid "
                                   "image, video, or audio file.",
                        )
                    if kind != expected_kind:
                        raise HTTPException(
                            status_code=400,
                            detail=f"Expected a {expected_kind} file for this endpoint, "
                                   f"but the uploaded file looks like {kind}.",
                        )
                f.write(chunk)
    except Exception:
        cleanup(path)
        raise

    if total == 0:
        cleanup(path)
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    return path


def cleanup(path) -> None:
    if path and os.path.exists(path):
        try:
            os.remove(path)
        except OSError:
            pass  # best-effort — never let cleanup failure mask the real error/response
