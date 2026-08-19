"""
model.py
---------
BACKWARD-COMPATIBILITY SHIM. This file used to contain every classifier
(image/audio/text) as ~800 lines in one module. It's now split into:

  detectors/common.py         - Verdict, weighted voting, metadata fusion
  detectors/image_detector.py - ImageDeepfakeClassifier + ensemble members
  detectors/audio_detector.py - AudioSpoofClassifier + ensemble members
  detectors/text_detector.py  - NewsTextClassifier
  models/model_manager.py     - lazy-loading, device-aware model registry

This file re-exports the same public names so any code (or notes,
scripts, or future contributions) written against the old `from model
import X` path keeps resolving without modification. New code should
import directly from `detectors.*` / `models.model_manager` instead.

ONE REAL BEHAVIOR CHANGE, called out explicitly rather than glossed
over: `ImageDeepfakeClassifier`, `AudioSpoofClassifier`, and
`NewsTextClassifier` now take a `ModelManager` as their first
constructor argument (`ImageDeepfakeClassifier(manager, ...)` instead of
`ImageDeepfakeClassifier(...)`). This is unavoidable — it's the actual
mechanism that makes lazy loading and GPU device selection work, both
explicitly requested. Old code instantiating these classes directly
(not through services/detection_service.py, which already updated) would
need that one-argument change. Every *shared* function (Verdict,
_weighted_majority_vote, apply_metadata_evidence, etc.) has an identical
signature to before.
"""

from __future__ import annotations

from detectors.audio_detector import (
    AUDIO_ENSEMBLE_SIZE,
    AUDIO_MODEL_CANDIDATES,
    AUDIO_MODEL_NAME,
    AudioSpoofClassifier,
)
from detectors.common import (
    Verdict,
    _fake_probability,
    _normalize_label,
    _sigmoid,
    _weighted_majority_vote,
    apply_metadata_evidence,
)
from detectors.image_detector import (
    IMAGE_ENSEMBLE_SIZE,
    IMAGE_INCLUDE_TIMM_MEMBER,
    IMAGE_MODEL_CANDIDATES,
    IMAGE_MODEL_NAME,
    IMAGE_MODEL_WEIGHTS,
    IMAGE_TIMM_CANDIDATES,
    ImageDeepfakeClassifier,
    _weight_for,
)
from detectors.text_detector import (
    NEWS_MODEL_NAME,
    NewsTextClassifier,
    _ATTRIBUTION_PHRASES,
    _CLICKBAIT_WORDS,
    _NEWS_LABEL_MAP,
)

__all__ = [
    "Verdict", "apply_metadata_evidence", "_weighted_majority_vote",
    "_fake_probability", "_normalize_label", "_sigmoid",
    "ImageDeepfakeClassifier", "IMAGE_MODEL_CANDIDATES", "IMAGE_MODEL_NAME",
    "IMAGE_MODEL_WEIGHTS", "IMAGE_TIMM_CANDIDATES", "IMAGE_ENSEMBLE_SIZE",
    "IMAGE_INCLUDE_TIMM_MEMBER", "_weight_for",
    "AudioSpoofClassifier", "AUDIO_MODEL_CANDIDATES", "AUDIO_MODEL_NAME", "AUDIO_ENSEMBLE_SIZE",
    "NewsTextClassifier", "NEWS_MODEL_NAME", "_NEWS_LABEL_MAP",
    "_CLICKBAIT_WORDS", "_ATTRIBUTION_PHRASES",
]
