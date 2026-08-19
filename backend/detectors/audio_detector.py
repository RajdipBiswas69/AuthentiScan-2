"""
detectors/audio_detector.py
------------------------------
Audio spoof-detection ensemble — same models/logic as before, now lazily
loaded through ModelManager with automatic GPU/CPU device selection.
"""

from __future__ import annotations

from typing import List, Optional

from detectors.common import Verdict, _fake_probability, _normalize_label, _sigmoid, _weighted_majority_vote
from models.model_manager import ModelManager
from utils.device import get_hf_pipeline_device

# Wav2Vec2-XLSR fine-tuned for deepfake/spoof audio detection (92.9%
# accuracy / 0.040 EER on ASVspoof2019 eval per its model card) as
# primary, with the previous model kept as a second, independent opinion.
AUDIO_MODEL_CANDIDATES = [
    "Gustking/wav2vec2-large-xlsr-deepfake-audio-classification",
    "MelodyMachine/Deepfake-audio-detection-V2",
]
AUDIO_MODEL_NAME = AUDIO_MODEL_CANDIDATES[0]
AUDIO_ENSEMBLE_SIZE = 2


class _AudioPipelineMember:
    def __init__(self, name: str, weight: float = 1.0):
        from transformers import pipeline
        self.name = name
        self.display_name = name.split("/")[-1]
        self.weight = weight
        self._pipe = pipeline("audio-classification", model=name, device=get_hf_pipeline_device())

    def predict(self, audio_path: str) -> List[dict]:
        return self._pipe(audio_path)


class AudioSpoofClassifier:
    def __init__(
        self,
        manager: ModelManager,
        model_names: Optional[List[str]] = None,
        ensemble_size: int = AUDIO_ENSEMBLE_SIZE,
    ):
        self._manager = manager
        self.model_names = (model_names or AUDIO_MODEL_CANDIDATES)[:ensemble_size]
        self.model_name = self.model_names[0]  # backwards-compat reference
        self._member_keys = []
        for name in self.model_names:
            key = f"audio::{name}"
            manager.register(key, lambda n=name: _AudioPipelineMember(n))
            self._member_keys.append(key)

    def warm_up(self) -> None:
        for key in self._member_keys:
            self._manager.get(key)

    def _loaded_members(self) -> List:
        members = [self._manager.get(key) for key in self._member_keys]
        return [m for m in members if m is not None]

    @property
    def is_using_pretrained(self) -> bool:
        return len(self._loaded_members()) > 0

    def classify(self, audio_path: str, features) -> Verdict:
        members = self._loaded_members()
        if members:
            try:
                fake_probs, weights, per_model_lines = [], [], []
                for member in members:
                    try:
                        preds = member.predict(audio_path)
                        fake_p = _fake_probability(preds)
                        fake_probs.append(fake_p)
                        weights.append(1.0)
                        top = max(preds, key=lambda p: p["score"])
                        per_model_lines.append(
                            f"{member.display_name}: {_normalize_label(top['label']).lower()} "
                            f"({round(top['score'] * 100, 1)}%)."
                        )
                    except Exception as exc:  # noqa: BLE001
                        per_model_lines.append(f"{member.display_name}: inference failed, excluded ({exc}).")

                if not fake_probs:
                    raise RuntimeError("every loaded model failed at inference time")

                label, confidence, _, vote_note = _weighted_majority_vote(fake_probs, weights)
                header = (
                    f"Ensembled across {len(fake_probs)} independently-trained AI models "
                    f"({vote_note}): " if len(fake_probs) > 1 else "AI model verdict: "
                ) + f"{label.lower()} ({confidence}% confidence)."

                return Verdict(
                    label=label,
                    confidence=confidence,
                    source="pretrained-model",
                    detail=f"Models: {', '.join(m.name for m in members)}",
                    reasons=[header] + per_model_lines,
                )
            except Exception as exc:  # noqa: BLE001
                return self._heuristic(features, extra=f" (inference error, used fallback: {exc})")

        return self._heuristic(features)

    def _heuristic(self, features, extra: str = "") -> Verdict:
        flatness = features.spectral_flatness
        high_ratio = features.high_freq_energy_ratio

        flatness_score = _sigmoid((0.15 - flatness) * 20)
        high_freq_score = _sigmoid((0.08 - high_ratio) * 15)

        import numpy as np
        fake_score = float(np.clip((flatness_score + high_freq_score) / 2, 0, 1))
        label = "FAKE" if fake_score >= 0.5 else "REAL"
        confidence = round((fake_score if label == "FAKE" else 1 - fake_score) * 100, 1)

        reasons = [
            f"Spectral flatness: {flatness:.3f} — "
            + ("lower than the natural-recording range." if flatness_score > 0.5 else
               "within the range typical of natural recordings."),
            f"High-frequency energy above 4kHz: {high_ratio*100:.1f}% of total — "
            + ("a thinner high-frequency tail than typical microphone audio." if high_freq_score > 0.5 else
               "consistent with typical microphone audio."),
            "This is an offline signal-processing estimate, not a trained "
            "spoof-detection model — treat it as indicative only." + extra,
        ]

        return Verdict(
            label=label,
            confidence=confidence,
            source="heuristic-fallback",
            detail=(
                "Pretrained model unavailable — used an offline spectral-statistics "
                "heuristic instead. This is a Heuristic Result, not AI-model confidence." + extra
            ),
            reasons=reasons,
        )
