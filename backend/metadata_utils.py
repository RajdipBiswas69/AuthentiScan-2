"""
metadata_utils.py
-------------------
Device/camera metadata forensics for AuthentiScan (extends FR6/FR7).

Every photo a phone or camera produces carries a small "fingerprint" in
its file metadata that has nothing to do with pixels: EXIF tags written
by the camera's own firmware (Make, Model, LensModel, DateTimeOriginal,
FNumber/ISO/ExposureTime, sometimes GPS). AI image generators and most
face-swap/deepfake pipelines either strip this block entirely (a bare
re-encoded PNG/JPEG with no camera tags) or — often — leave a giveaway
behind: a Software/XMP "CreatorTool" tag naming the generation tool
itself (Stable Diffusion, Midjourney, an ElevenLabs voice export, etc).

This module is intentionally a *corroborating* signal, not a standalone
verdict:
  - HARD EVIDENCE: an AI-tool name found directly in the metadata forces
    the result toward FAKE with very high confidence — this is a
    read-the-label fact, not an inference.
  - SOFT EVIDENCE: a complete, internally-consistent camera fingerprint
    (Make + Model + DateTimeOriginal + exposure fields) nudges the result
    toward REAL. A thin or missing fingerprint nudges only slightly
    toward FAKE, because messaging apps and social platforms strip EXIF
    from real photos too — absence alone is weak evidence and the UI
    always says so.

Covers images (EXIF, always available via Pillow — FR6/FR7), video
containers (best-effort via ffprobe if present on the system, degrades
gracefully otherwise), and audio files (best-effort via mutagen tags if
installed).
"""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass, field
from typing import Dict, List, Optional

# Signatures seen in Software / Make / XMP CreatorTool / encoder tags for
# well-known AI image, video, voice, and face-swap tools. Matched as a
# case-insensitive substring against the concatenated metadata text.
AI_TOOL_SIGNATURES = [
    "stable diffusion", "midjourney", "dall-e", "dalle", "adobe firefly",
    "firefly", "leonardo.ai", "leonardo ai", "nightcafe", "dream studio",
    "dreamstudio", "runwayml", "runway ml", "craiyon", "deepai",
    "artbreeder", "playground ai", "playgroundai", "bing image creator",
    "designer.microsoft", "ideogram", "flux.1", "comfyui", "automatic1111",
    "faceswap", "deepfacelab", "reface", "wombo", "lensa", "synthesia",
    "elevenlabs", "eleven labs", "descript overdub", "resemble ai",
    "murf.ai", "play.ht", "sora", "pika labs", "kling ai", "hedra",
]

_CAMERA_FIELDS = [
    "Make", "Model", "LensModel", "DateTimeOriginal",
    "FNumber", "ISOSpeedRatings", "ExposureTime",
]


@dataclass
class MetadataSignal:
    """Output of a metadata forensics pass. `fake_score` runs 0 (strong
    evidence of a real camera/mic origin) to 1 (strong evidence of a
    synthetic/AI origin); 0.5 means neutral/no opinion."""
    available: bool
    fake_score: float = 0.5
    is_hard_evidence: bool = False
    reasons: List[str] = field(default_factory=list)
    raw_tags: Dict[str, str] = field(default_factory=dict)
    label: str = "Metadata Forensics"


def _scan_for_ai_signature(text_blob: str) -> Optional[str]:
    """Case-insensitive substring search for a known AI-tool name across
    concatenated metadata text. Returns the matched signature string, or
    None if nothing in `AI_TOOL_SIGNATURES` was found."""
    lower = text_blob.lower()
    for sig in AI_TOOL_SIGNATURES:
        if sig in lower:
            return sig
    return None


# --------------------------------------------------------------------------
# Image EXIF forensics — always available (Pillow is already a dependency)
# --------------------------------------------------------------------------
def analyze_image_metadata(path: Optional[str]) -> MetadataSignal:
    """Reads EXIF from an image file and turns it into a MetadataSignal.

    Three possible outcomes, in priority order:
      1. A known AI-tool name appears in a Software/creator tag -> hard
         evidence, fake_score near 1.0, `is_hard_evidence=True`.
      2. A reasonably complete camera fingerprint (Make/Model/exposure
         fields) is present -> soft evidence toward REAL.
      3. EXIF is missing or sparse -> inconclusive, only a slight nudge
         toward FAKE (absence of EXIF is common for genuine photos too,
         once they've passed through a messaging app or social platform).

    Never raises — a missing/unreadable file returns
    `MetadataSignal(available=False, ...)` with the reason explained.
    """
    if not path:
        return MetadataSignal(
            available=False,
            reasons=["No source file path available for metadata analysis."],
        )

    try:
        from PIL import Image, ExifTags
        img = Image.open(path)
        exif = img.getexif()
        tags: Dict[str, str] = {}
        if exif:
            for tag_id, value in exif.items():
                name = ExifTags.TAGS.get(tag_id, str(tag_id))
                tags[name] = value
            try:
                ifd = exif.get_ifd(ExifTags.IFD.Exif)
                for tag_id, value in ifd.items():
                    name = ExifTags.TAGS.get(tag_id, str(tag_id))
                    tags[name] = value
            except Exception:  # noqa: BLE001 - not every file has this IFD
                pass
    except Exception as exc:  # noqa: BLE001
        return MetadataSignal(
            available=False,
            reasons=[f"Metadata could not be read from this file ({type(exc).__name__})."],
        )

    if not tags:
        return MetadataSignal(
            available=False,
            fake_score=0.5,
            reasons=[
                "No EXIF metadata block found in this file — inconclusive on its own, "
                "since messaging apps and social platforms strip EXIF from genuine "
                "photos too."
            ],
        )

    str_tags = {k: str(v) for k, v in tags.items()}
    text_blob = " ".join(str_tags.values())
    hit = _scan_for_ai_signature(text_blob)
    if hit:
        return MetadataSignal(
            available=True,
            fake_score=0.97,
            is_hard_evidence=True,
            reasons=[
                f'Metadata directly names an AI generation tool ("{hit}") in a '
                "Software/creator tag — this is direct evidence of synthetic "
                "origin, not an inference from pixels."
            ],
            raw_tags=str_tags,
        )

    present = [f for f in _CAMERA_FIELDS if tags.get(f) not in (None, "", 0)]
    completeness = len(present) / len(_CAMERA_FIELDS)

    if completeness >= 0.5:
        cam = f"{tags.get('Make', '')} {tags.get('Model', '')}".strip()
        reasons = [
            f"Consistent camera fingerprint present ({len(present)}/{len(_CAMERA_FIELDS)} "
            f"expected fields{' — ' + cam if cam else ''}) — typical of an unedited, "
            "camera-original file."
        ]
        fake_score = max(0.12, 0.5 - completeness * 0.38)
    else:
        reasons = [
            f"Only {len(present)}/{len(_CAMERA_FIELDS)} typical camera EXIF fields are "
            "present. Partial or stripped metadata is common after re-saving, "
            "screenshotting, messaging-app compression, or AI generation — inconclusive "
            "alone, but it lowers confidence in a direct camera origin."
        ]
        fake_score = 0.58

    return MetadataSignal(available=True, fake_score=fake_score, reasons=reasons, raw_tags=str_tags)


# --------------------------------------------------------------------------
# Video container forensics — best-effort via ffprobe, degrades gracefully
# --------------------------------------------------------------------------
def analyze_video_metadata(path: Optional[str]) -> MetadataSignal:
    """Reads video container tags (via `ffprobe`, if present on the host)
    and applies the same AI-tool-signature scan as `analyze_image_metadata`.
    Degrades gracefully — no ffprobe binary, a read failure, or an empty
    tag set all return `available=False` with an explanatory reason,
    never an exception. Frame-level (pixel) analysis is unaffected either
    way; this is metadata only."""
    if not path:
        return MetadataSignal(available=False, reasons=["No source file path available."])

    if shutil.which("ffprobe") is None:
        return MetadataSignal(
            available=False,
            reasons=["ffprobe is not installed in this environment — container-metadata "
                     "forensics for video is skipped (frame-level analysis below is unaffected)."],
        )

    try:
        proc = subprocess.run(
            ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_format", path],
            capture_output=True, text=True, timeout=15,
        )
        info = json.loads(proc.stdout or "{}")
        tags = info.get("format", {}).get("tags", {}) or {}
    except Exception as exc:  # noqa: BLE001
        return MetadataSignal(
            available=False,
            reasons=[f"Video metadata could not be read ({type(exc).__name__})."],
        )

    if not tags:
        return MetadataSignal(
            available=False,
            fake_score=0.5,
            reasons=["No container metadata tags found — inconclusive on its own."],
        )

    str_tags = {k: str(v) for k, v in tags.items()}
    text_blob = " ".join(str_tags.values())
    hit = _scan_for_ai_signature(text_blob)
    if hit:
        return MetadataSignal(
            available=True,
            fake_score=0.95,
            is_hard_evidence=True,
            reasons=[f'Container metadata names an AI generation/editing tool ("{hit}") — '
                     "direct evidence of synthetic or edited origin."],
            raw_tags=str_tags,
        )

    encoder = str_tags.get("encoder", "")
    reasons = [f"Container tags present (encoder: {encoder or 'unlisted'}) — no AI-tool "
               "signature found; this check is corroborating only."]
    return MetadataSignal(available=True, fake_score=0.48, reasons=reasons, raw_tags=str_tags)


# --------------------------------------------------------------------------
# Audio file forensics — best-effort via mutagen, degrades gracefully
# --------------------------------------------------------------------------
def analyze_audio_metadata(path: Optional[str]) -> MetadataSignal:
    """Reads audio file tags (via `mutagen`, if installed) and applies the
    same AI-tool-signature scan as the image/video variants. Degrades
    gracefully if `mutagen` isn't installed or the file has no tags —
    spectral analysis elsewhere in the pipeline is unaffected."""
    if not path:
        return MetadataSignal(available=False, reasons=["No source file path available."])

    try:
        import mutagen
    except ImportError:
        return MetadataSignal(
            available=False,
            reasons=["mutagen is not installed — audio tag forensics is skipped "
                     "(spectral analysis below is unaffected)."],
        )

    try:
        f = mutagen.File(path)
        if f is None or not f.tags:
            return MetadataSignal(
                available=False, fake_score=0.5,
                reasons=["No audio tag metadata found — inconclusive on its own."],
            )
        str_tags = {str(k): str(v) for k, v in dict(f.tags).items()}
    except Exception as exc:  # noqa: BLE001
        return MetadataSignal(
            available=False,
            reasons=[f"Audio metadata could not be read ({type(exc).__name__})."],
        )

    text_blob = " ".join(str_tags.values())
    hit = _scan_for_ai_signature(text_blob)
    if hit:
        return MetadataSignal(
            available=True,
            fake_score=0.95,
            is_hard_evidence=True,
            reasons=[f'Audio tags name an AI voice-generation tool ("{hit}") — direct '
                     "evidence of synthetic origin."],
            raw_tags=str_tags,
        )

    reasons = ["Audio tags present — no AI-tool signature found; this check is "
               "corroborating only."]
    return MetadataSignal(available=True, fake_score=0.48, reasons=reasons, raw_tags=str_tags)
