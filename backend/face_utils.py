"""
face_utils.py
--------------
Face detection (image) and frame sampling + per-frame face extraction (video)
for AuthentiScan. Uses OpenCV's bundled Haar Cascades so no extra model
download is required at runtime (works even fully offline).

Implements:
  FR4 - detect & crop face(s) in an image/frame before classification
  FR5 - if no face is detected, fall back to full-frame analysis + flag it
  FR8 - caller controls how many frames are sampled from a video

Hardening (found via testing against real photos):
  - Performs a genuine FULL-IMAGE scan: every face in the photo is detected
    and returned, not just the largest one.
  - Corrects EXIF orientation on load, so phone photos that are rotated
    according to their EXIF tag (but stored "sideways" in pixel data) are
    detected correctly instead of silently failing.
  - Normalizes image size before detection: huge images are downscaled
    (for speed) and tiny/thumbnail images are upscaled (Haar cascades miss
    faces below their minSize otherwise) — boxes are mapped back to the
    original resolution.
  - Retries detection at a few rotation angles when the upright pass finds
    nothing, so tilted/rotated faces aren't silently dropped.
  - De-duplicates overlapping detections (multiple cascades firing on the
    same face) via IoU-based non-max suppression.

Group-photo hardening (found via testing against real multi-person photos):
  - A SINGLE frontal cascade at a strict minNeighbors threshold reliably
    finds one dominant face but silently drops smaller/angled faces
    elsewhere in the frame — exactly the "detected 1 of 5 people" failure
    mode. Detection now runs THREE frontal cascade variants
    (default/alt/alt2) plus a profile cascade (run on the image and its
    horizontal mirror, since OpenCV's profile cascade only fires in one
    facing direction) so faces that are smaller, at an angle, or turned
    to the side are no longer missed.
  - The detection resolution was raised (higher target dimension before
    downscaling) so individual faces in a wide group shot don't shrink
    below the cascades' minimum detectable size before the scan even runs.
  - minNeighbors was loosened slightly to trade a bit of extra scrutiny
    for recall — false positives are still filtered by cross-detection
    IoU de-duplication and a minimum face-size floor.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import List, Optional

import cv2
import numpy as np

# Three frontal cascade variants, run together — each has different
# training data/tuning, so a face missed by one is often caught by
# another (this is the main fix for "only found 1 face in a group photo").
_FRONTAL_CASCADE_FILES = [
    "haarcascade_frontalface_default.xml",
    "haarcascade_frontalface_alt2.xml",
    "haarcascade_frontalface_alt.xml",
]
# Profile cascade — catches faces turned to the side, common in group
# photos where not everyone is looking straight at the camera. OpenCV's
# profile cascade only detects one facing direction, so we additionally
# run it on a horizontally-mirrored copy of the frame to catch both.
_PROFILE_CASCADE_FILE = "haarcascade_profileface.xml"

_frontal_cascades: List[cv2.CascadeClassifier] = []
_profile_cascade: Optional[cv2.CascadeClassifier] = None

# Detection is run on an image normalized to roughly this size, then boxes
# are scaled back to the original resolution. Raised from 800 -> 950 so
# individual faces in a wide group shot keep a bit more resolution to be
# detected, without the latency hit of going all the way to 1100+.
_TARGET_DETECT_DIM = 950
_MIN_DETECT_DIM = 400  # upscale threshold — below this, faces are too small for Haar's minSize

# Angles tried, in order, when the upright (0°) pass finds no faces at all.
# Trimmed from 5 to 3 — this fallback sweep only runs on the (usually
# rare) zero-face case, and it's the single most expensive path in the
# module; 90/-90/180 still cover the common sideways/upside-down phone
# photo cases without the extra ±15° small-tilt passes.
_RETRY_ANGLES = (90, -90, 180)


def _get_cascades(light: bool = False) -> List[cv2.CascadeClassifier]:
    """Lazily load all frontal Haar cascades used for detection (avoid
    repeat disk IO). `light=True` returns only the first 2 of 3 variants —
    used for the rotation-retry sweep, which is the most expensive path
    in the module (it only runs on the zero-face fallback case) and
    doesn't need the full recall boost the upright pass gets."""
    global _frontal_cascades
    if not _frontal_cascades:
        loaded = []
        for fname in _FRONTAL_CASCADE_FILES:
            path = os.path.join(cv2.data.haarcascades, fname)
            clf = cv2.CascadeClassifier(path)
            if clf.empty():
                raise RuntimeError(
                    f"Could not load Haar cascade from {path}. "
                    "Check your OpenCV installation (opencv-python must include cv2.data)."
                )
            loaded.append(clf)
        _frontal_cascades = loaded
    return _frontal_cascades[:2] if light else _frontal_cascades


def _get_profile_cascade() -> cv2.CascadeClassifier:
    """Lazily load the profile-face cascade (also bundled with OpenCV —
    no extra download required)."""
    global _profile_cascade
    if _profile_cascade is None:
        path = os.path.join(cv2.data.haarcascades, _PROFILE_CASCADE_FILE)
        clf = cv2.CascadeClassifier(path)
        if clf.empty():
            raise RuntimeError(
                f"Could not load Haar cascade from {path}. "
                "Check your OpenCV installation (opencv-python must include cv2.data)."
            )
        _profile_cascade = clf
    return _profile_cascade


@dataclass
class FaceCropResult:
    """Result of running face detection on a single image/frame."""
    crop: np.ndarray                 # BGR crop that will be fed to the classifier
    face_found: bool                 # True if a real face was located
    box: Optional[tuple] = None      # (x, y, w, h) in the original frame, if found
    note: str = ""                   # human-readable note for the UI (FR5)


def _iou(a: tuple, b: tuple) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ax2, ay2, bx2, by2 = ax + aw, ay + ah, bx + bw, by + bh
    ix1, iy1 = max(ax, bx), max(ay, by)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def _dedup_boxes(boxes: List[tuple], iou_thresh: float = 0.35) -> List[tuple]:
    """Merge overlapping detections from multiple cascades/angles (same face
    detected twice) so a "full scan" reports each real face once."""
    boxes_sorted = sorted(boxes, key=lambda b: b[2] * b[3], reverse=True)
    kept: List[tuple] = []
    for box in boxes_sorted:
        if all(_iou(box, k) < iou_thresh for k in kept):
            kept.append(box)
    return kept


def _rotate_point(x: float, y: float, cx: float, cy: float, angle_deg: float) -> tuple:
    rad = np.deg2rad(angle_deg)
    dx, dy = x - cx, y - cy
    rx = dx * np.cos(rad) - dy * np.sin(rad)
    ry = dx * np.sin(rad) + dy * np.cos(rad)
    return cx + rx, cy + ry


def _detect_boxes_at_angle(
    gray: np.ndarray, angle: int, min_size: int, run_profile: bool, light: bool = False
) -> List[tuple]:
    """Rotate `gray` by `angle` degrees, run all frontal cascades, and
    (only when `run_profile` is True — the upright 0° pass) the profile
    cascade on the image and its horizontal mirror, since OpenCV's profile
    cascade only fires in one facing direction. Profile detection is
    skipped during the rotation-retry sweep: it's the expensive part of
    the scan, and the retry sweep exists for the rare "nothing found at
    all" case rather than the common in-frame group-photo case, where the
    upright pass already covers it.
    Maps any hits back to the *original* (unrotated) coordinate frame."""
    h, w = gray.shape[:2]
    if angle == 0:
        rotated = gray
    else:
        M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        rotated = cv2.warpAffine(gray, M, (w, h), flags=cv2.INTER_LINEAR)

    boxes = []

    def _map_back(x, y, fw, fh) -> Optional[tuple]:
        if angle == 0:
            return (int(x), int(y), int(fw), int(fh))
        corners = [(x, y), (x + fw, y), (x, y + fh), (x + fw, y + fh)]
        mapped = [_rotate_point(px, py, w / 2, h / 2, -angle) for px, py in corners]
        xs = [p[0] for p in mapped]
        ys = [p[1] for p in mapped]
        x0, y0 = max(0, int(min(xs))), max(0, int(min(ys)))
        x1, y1 = min(w, int(max(xs))), min(h, int(max(ys)))
        return (x0, y0, x1 - x0, y1 - y0) if (x1 > x0 and y1 > y0) else None

    # Frontal cascades — minNeighbors loosened from 10 -> 8 for recall on
    # smaller/angled faces in group photos; cross-cascade + cross-detector
    # de-duplication downstream keeps false positives in check.
    for cascade in _get_cascades(light=light):
        faces = cascade.detectMultiScale(
            rotated, scaleFactor=1.12, minNeighbors=8, minSize=(min_size, min_size)
        )
        for (x, y, fw, fh) in faces:
            mapped = _map_back(x, y, fw, fh)
            if mapped:
                boxes.append(mapped)

    if not run_profile:
        return boxes

    # Profile cascade — kept STRICTER than frontal (minNeighbors=10, not
    # lower) since profile detectors are more false-positive-prone; run on
    # both the frame and its horizontal mirror so faces turned either
    # direction are caught.
    profile = _get_profile_cascade()
    for src, is_mirrored in ((rotated, False), (cv2.flip(rotated, 1), True)):
        faces = profile.detectMultiScale(
            src, scaleFactor=1.12, minNeighbors=10, minSize=(min_size, min_size)
        )
        for (x, y, fw, fh) in faces:
            if is_mirrored:
                x = w - x - fw  # un-mirror the x coordinate
            mapped = _map_back(x, y, fw, fh)
            if mapped:
                boxes.append(mapped)

    return boxes


# --------------------------------------------------------------------------
# RetinaFace — primary face detector (deep learning, replaces Haar Cascades)
# --------------------------------------------------------------------------
# Haar Cascades are fast and dependency-free but miss angled/small/low-light
# faces and false-positive on flat graphics (logos, cartoon avatars) that
# happen to have cascade-shaped edge patterns. RetinaFace (ResNet50 backbone,
# widely-used `retinaface-pytorch` package) is a proper single-shot detector
# trained on WIDER FACE with built-in NMS and 5-point landmarks, and is
# noticeably more robust on all of the above — this is the "Requirements:
# better face localization / multiple faces / face alignment / robust under
# rotation / low-light support" ask.
#
# Weights (~97MB) download once from a GitHub release on first use and are
# cached by torch under ~/.cache/torch/hub — after that it's fully offline,
# same guarantee the rest of this project makes. If the import or the
# one-time download fails for any reason (no internet, disk space, etc.)
# `_retinaface_is_available()` returns False and every caller transparently
# uses the Haar Cascade path instead — this mirrors the model.py convention
# of "pretrained first, honest offline fallback second, never crash".
_RETINAFACE_MODEL_NAME = "resnet50_2020-07-20"
_RETINAFACE_MAX_SIZE = 1280  # internal resize target; higher = better small-face recall, slower
_RETINAFACE_CONF_THRESHOLD = 0.55  # library default is 0.7; lowered for recall on group photos,
                                    # false positives are still rare at this threshold with this backbone

_retinaface_model = None
_retinaface_load_attempted = False
_retinaface_load_error: Optional[str] = None


def _retinaface_is_available() -> bool:
    """Lazily loads RetinaFace on first call. Safe to call repeatedly —
    only actually attempts the (slow, one-time) load once per process."""
    global _retinaface_model, _retinaface_load_attempted, _retinaface_load_error
    if _retinaface_load_attempted:
        return _retinaface_model is not None
    _retinaface_load_attempted = True
    try:
        from retinaface.pre_trained_models import get_model
        from utils.device import get_torch_device
        model = get_model(_RETINAFACE_MODEL_NAME, max_size=_RETINAFACE_MAX_SIZE, device=get_torch_device())
        model.eval()
        _retinaface_model = model
    except Exception as exc:  # noqa: BLE001 - no internet, package missing, OOM, etc.
        _retinaface_load_error = f"{type(exc).__name__}: {exc}"
        _retinaface_model = None
    return _retinaface_model is not None


def _correct_exposure_if_needed(crop_bgr: np.ndarray) -> np.ndarray:
    """Preprocessing improvement (production-hardening pass): mild
    exposure correction, applied ONLY to clearly under/over-exposed crops.

    Deliberately conservative — a well-exposed crop is returned completely
    untouched (byte-identical). Every pretrained model in this ensemble
    was trained on ordinary, mostly-well-exposed photos; unconditionally
    running CLAHE/gamma correction on every image would shift EVERY
    crop's pixel statistics away from what those models actually learned,
    which is as likely to hurt accuracy as help it — an "improvement"
    that isn't validated against the models it feeds is a real risk, not
    a free win. Gating on measured under/over-exposure means this only
    ever touches the crops that were already unreadable to a normal
    classifier, where any reasonable correction is a net improvement.
    """
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    mean_luma = float(gray.mean())

    if 60.0 <= mean_luma <= 200.0:
        return crop_bgr  # normal exposure — leave untouched

    lab = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    l_channel = clahe.apply(l_channel)
    corrected = cv2.cvtColor(cv2.merge((l_channel, a_channel, b_channel)), cv2.COLOR_LAB2BGR)
    return corrected


def _align_face(image_bgr: np.ndarray, landmarks: List[List[float]]) -> np.ndarray:
    """Rotate the full image so the eyes are level, using the detector's
    5-point landmarks (order: left eye, right eye, nose, mouth-left,
    mouth-right — the standard RetinaFace/WIDER-FACE convention). This is
    the "face alignment" requirement: classifiers are measurably steadier
    on faces that are consistently upright rather than at whatever angle
    they happened to be photographed. Falls back to the unrotated image if
    landmarks look degenerate (e.g. eyes at the same point)."""
    if len(landmarks) < 2:
        return image_bgr
    (lx, ly), (rx, ry) = landmarks[0], landmarks[1]
    dx, dy = rx - lx, ry - ly
    if abs(dx) < 1e-3 and abs(dy) < 1e-3:
        return image_bgr
    angle = np.degrees(np.arctan2(dy, dx))
    h, w = image_bgr.shape[:2]
    center = ((lx + rx) / 2.0, (ly + ry) / 2.0)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    return cv2.warpAffine(image_bgr, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _detect_all_faces_retinaface(image_bgr: np.ndarray, min_size: int = 36) -> List[FaceCropResult]:
    """RetinaFace detection + alignment + padded crop, in the original
    image's coordinate space. Raises on any internal failure so the caller
    (`detect_all_faces`) can fall back to the Haar path."""
    orig_h, orig_w = image_bgr.shape[:2]
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    import torch
    with torch.no_grad():
        annotations = _retinaface_model.predict_jsons(
            rgb, confidence_threshold=_RETINAFACE_CONF_THRESHOLD
        )

    results: List[FaceCropResult] = []
    for ann in annotations:
        bbox = ann.get("bbox") or []
        if len(bbox) != 4:
            continue  # the library's own "nothing found" sentinel
        x_min, y_min, x_max, y_max = bbox
        w, h = x_max - x_min, y_max - y_min
        if w < min_size or h < min_size:
            continue

        # Align using landmarks (rotate the WHOLE frame around the eye
        # midpoint, then re-crop) so the face in the crop is upright,
        # instead of aligning after cropping which would cut off content
        # once the crop itself is rotated.
        landmarks = ann.get("landmarks") or []
        aligned_bgr = _align_face(image_bgr, landmarks) if landmarks else image_bgr

        pad_x, pad_y = int(w * 0.2), int(h * 0.2)
        x0 = max(0, int(x_min - pad_x))
        y0 = max(0, int(y_min - pad_y))
        x1 = min(orig_w, int(x_max + pad_x))
        y1 = min(orig_h, int(y_max + pad_y))
        crop = aligned_bgr[y0:y1, x0:x1]
        if crop.size == 0:
            continue
        crop = _correct_exposure_if_needed(crop)

        results.append(FaceCropResult(
            crop=crop,
            face_found=True,
            box=(x0, y0, x1 - x0, y1 - y0),
            note=f"Face detected (RetinaFace, {round(float(ann['score']) * 100, 1)}% confidence) and aligned.",
        ))

    results.sort(key=lambda r: r.box[2] * r.box[3], reverse=True)
    return results


def detect_all_faces(image_bgr: np.ndarray, min_size: int = 36) -> List[FaceCropResult]:
    """
    Full-image scan: detect EVERY face in a BGR image, largest first.
    Returns an empty list if none are found (caller decides the fallback).

    Tries RetinaFace first (see module docstring / `_detect_all_faces_retinaface`)
    — a proper deep-learning face detector with built-in NMS, sub-pixel
    landmarks, and far better recall on angled/small/low-light faces than
    Haar Cascades. Only falls back to the legacy Haar Cascade sweep below
    if RetinaFace itself is unavailable (library not installed, or its
    one-time weight download fails) — a zero-face RetinaFace *result* is
    trusted as-is, not treated as a reason to fall back.
    """
    if image_bgr is None or image_bgr.size == 0:
        raise ValueError("Empty image passed to detect_all_faces")

    if _retinaface_is_available():
        try:
            return _detect_all_faces_retinaface(image_bgr, min_size=min_size)
        except Exception:  # noqa: BLE001 - any runtime failure -> legacy path
            pass

    return _detect_all_faces_haar(image_bgr, min_size=min_size)


def _detect_all_faces_haar(image_bgr: np.ndarray, min_size: int = 36) -> List[FaceCropResult]:
    """
    Legacy full-image scan using OpenCV Haar Cascades — kept as the
    fully-offline fallback for when RetinaFace can't be loaded at all.

    Normalizes scale before detection (fast + reliable across huge/tiny
    photos), runs three frontal cascade variants plus a mirrored profile
    cascade (group-photo hardening — see module docstring), and retries a
    handful of rotation angles if the upright pass finds nothing — phone
    photos that aren't upright are a common real-world failure mode.
    """
    if image_bgr is None or image_bgr.size == 0:
        raise ValueError("Empty image passed to _detect_all_faces_haar")

    orig_h, orig_w = image_bgr.shape[:2]
    max_dim = max(orig_h, orig_w)

    # Normalize resolution for detection; remember the scale factor so boxes
    # can be mapped back to the original image.
    if max_dim > _TARGET_DETECT_DIM:
        scale = _TARGET_DETECT_DIM / max_dim
    elif max_dim < _MIN_DETECT_DIM:
        scale = _MIN_DETECT_DIM / max_dim
    else:
        scale = 1.0

    if scale != 1.0:
        det_img = cv2.resize(
            image_bgr, (max(1, int(orig_w * scale)), max(1, int(orig_h * scale))),
            interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC,
        )
    else:
        det_img = image_bgr

    gray = cv2.cvtColor(det_img, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)

    # min_size only makes sense relative to the ORIGINAL image (a caller
    # asking for a 60px-minimum face on the original photo). When we
    # downscale a huge photo, scale that threshold down with it. When we
    # upscale a tiny thumbnail, scaling min_size *up* by the same factor
    # would make it bigger than the face we just enlarged to find — so use
    # a small fixed floor instead. When no resize happened at all, leave
    # min_size untouched (tightening it here previously let a spurious
    # detection back in on unscaled photos).
    if scale > 1.0:       # upscaled a tiny image
        det_min_size = 30
    elif scale < 1.0:      # downscaled a huge image
        # Floor raised from 20 -> 28: Haar's detectMultiScale cost grows
        # sharply as minSize shrinks (far more candidate windows at small
        # scales), and 20px faces at this detection resolution are tiny
        # enough to be unreliable detections anyway — 28 keeps recall for
        # realistically-sized group-photo faces while cutting runtime
        # roughly in half.
        det_min_size = max(28, int(min_size * scale))
    else:                   # no resize
        det_min_size = min_size

    boxes = _detect_boxes_at_angle(gray, 0, det_min_size, run_profile=True, light=False)
    if not boxes:
        for angle in _RETRY_ANGLES:
            boxes = _detect_boxes_at_angle(gray, angle, det_min_size, run_profile=False, light=True)
            if boxes:
                break

    boxes = _dedup_boxes(boxes)

    results: List[FaceCropResult] = []
    for (x, y, w, h) in boxes:
        # map back to original resolution
        ox, oy, ow, oh = (
            int(x / scale), int(y / scale), int(w / scale), int(h / scale)
        )
        pad_x, pad_y = int(ow * 0.15), int(oh * 0.15)
        x0 = max(0, ox - pad_x)
        y0 = max(0, oy - pad_y)
        x1 = min(orig_w, ox + ow + pad_x)
        y1 = min(orig_h, oy + oh + pad_y)
        crop = image_bgr[y0:y1, x0:x1]
        if crop.size == 0:
            continue
        crop = _correct_exposure_if_needed(crop)
        results.append(FaceCropResult(
            crop=crop, face_found=True, box=(x0, y0, x1 - x0, y1 - y0),
            note="Face detected and cropped.",
        ))

    # largest first
    results.sort(key=lambda r: r.box[2] * r.box[3], reverse=True)
    return results


def detect_largest_face(image_bgr: np.ndarray, min_size: int = 36) -> FaceCropResult:
    """
    Detect the largest face in a BGR image. Falls back to full-frame
    analysis if no face is detected (FR5), instead of raising or
    returning nothing. Used for video frames, where scanning every face
    in every sampled frame would be excessive — the image tab uses
    `detect_all_faces` for a genuine full-photo scan.
    """
    faces = detect_all_faces(image_bgr, min_size=min_size)
    if faces:
        return faces[0]
    return FaceCropResult(
        crop=image_bgr,
        face_found=False,
        box=None,
        note="No face detected — analyzed the full frame instead.",
    )


def load_image_bgr(path_or_array) -> np.ndarray:
    """Accept a filepath (str) or a numpy array (as Gradio hands us) and
    always return a BGR uint8 array, the format OpenCV expects.

    When loading from a path, corrects EXIF orientation first — phone
    photos are frequently stored "sideways" in pixel data with an EXIF
    tag telling viewers how to rotate them; cv2.imread ignores that tag,
    which silently broke face detection on real phone photos."""
    if isinstance(path_or_array, str):
        try:
            from PIL import Image, ImageOps
            pil_img = Image.open(path_or_array)
            pil_img = ImageOps.exif_transpose(pil_img)  # apply EXIF rotation
            pil_img = pil_img.convert("RGB")
            arr = np.array(pil_img)
            return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        except Exception:
            # Fall back to plain OpenCV read if PIL/EXIF handling fails
            # for any reason (e.g. non-standard/corrupt file).
            img = cv2.imread(path_or_array)
            if img is None:
                raise ValueError(f"Could not read image at {path_or_array}")
            return img

    arr = np.asarray(path_or_array)
    if arr.ndim == 2:  # grayscale
        return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    if arr.shape[2] == 4:  # RGBA
        arr = cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)
    else:  # assume RGB (Gradio/PIL convention) -> BGR (OpenCV convention)
        arr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    return arr


@dataclass
class VideoFrameResult:
    frame_index: int
    timestamp_sec: float
    face_result: FaceCropResult


@dataclass
class VideoSampleResult:
    frames: List[VideoFrameResult] = field(default_factory=list)
    fps: float = 0.0
    duration_sec: float = 0.0
    total_frames: int = 0


def sample_video_frames(video_path: str, num_frames: int = 8) -> VideoSampleResult:
    """
    Uniformly sample `num_frames` frames across the video and run face
    detection on each (FR2, FR4, FR8). Raises a clear error if the file
    can't be opened / has no frames, rather than failing silently.
    """
    if num_frames < 1:
        raise ValueError("num_frames must be >= 1")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video at {video_path}")

    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0

        if total_frames > 0 and fps > 0:
            # Duration cap independent of file size (audit report Section
            # 22) — checked BEFORE any frame-sampling work, so an
            # oversized video fails fast instead of paying the decode cost.
            from config.settings import settings
            probable_duration = total_frames / fps
            if probable_duration > settings.max_video_duration_sec:
                raise ValueError(
                    f"Video is too long to analyze ({probable_duration:.0f}s, "
                    f"limit is {settings.max_video_duration_sec:.0f}s)."
                )

        if total_frames <= 0:
            # Some containers don't report frame count reliably; fall back
            # to reading sequentially and counting.
            frames_buffer = []
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                frames_buffer.append(frame)
            total_frames = len(frames_buffer)
            if total_frames == 0:
                raise ValueError("Video contains no readable frames")
            indices = np.linspace(0, total_frames - 1, min(num_frames, total_frames)).astype(int)
            chosen = [frames_buffer[i] for i in indices]
            duration_sec = total_frames / fps if fps else 0.0

            result = VideoSampleResult(fps=fps, duration_sec=duration_sec, total_frames=total_frames)
            for idx, frame in zip(indices, chosen):
                face_res = detect_largest_face(frame)
                ts = idx / fps if fps else 0.0
                result.frames.append(VideoFrameResult(int(idx), ts, face_res))
            return result

        duration_sec = total_frames / fps if fps else 0.0
        indices = np.linspace(0, total_frames - 1, min(num_frames, total_frames)).astype(int)

        result = VideoSampleResult(fps=fps, duration_sec=duration_sec, total_frames=total_frames)
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, frame = cap.read()
            if not ok:
                continue
            face_res = detect_largest_face(frame)
            ts = idx / fps if fps else 0.0
            result.frames.append(VideoFrameResult(int(idx), ts, face_res))

        if not result.frames:
            raise ValueError("Could not extract any frames from the video")

        return result
    finally:
        cap.release()


def bgr_to_rgb(image_bgr: np.ndarray) -> np.ndarray:
    """Convert BGR (OpenCV) -> RGB (for display in Gradio/PIL)."""
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


def draw_annotations(image_bgr: np.ndarray, labels: List[tuple]) -> np.ndarray:
    """Draw bounding boxes + REAL/FAKE labels on a copy of the original
    image for the "full scan" overview. `labels` is a list of
    (box, label, confidence) tuples, box = (x, y, w, h)."""
    annotated = image_bgr.copy()
    for box, label, confidence in labels:
        if box is None:
            continue
        x, y, w, h = box
        color = (0, 0, 213) if label == "FAKE" else (46, 156, 26)  # BGR
        thickness = max(2, int(round(min(annotated.shape[:2]) / 250)))
        cv2.rectangle(annotated, (x, y), (x + w, y + h), color, thickness)
        text = f"{label} {confidence}%"
        font_scale = max(0.5, min(annotated.shape[:2]) / 700)
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)
        ty = y - 10 if y - 10 > th else y + h + th + 10
        cv2.rectangle(annotated, (x, ty - th - 6), (x + tw + 6, ty + 6), color, -1)
        cv2.putText(
            annotated, text, (x + 3, ty), cv2.FONT_HERSHEY_SIMPLEX,
            font_scale, (255, 255, 255), 2, cv2.LINE_AA,
        )
    return annotated
