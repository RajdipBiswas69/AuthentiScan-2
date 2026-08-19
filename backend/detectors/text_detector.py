"""
detectors/text_detector.py
-----------------------------
News-credibility / writing-style classifier. IMPORTANT HONESTY NOTE
(carried over unchanged): this is a fundamentally shakier problem than
the image/audio detectors — those classify manipulation artifacts in a
file (objective, verifiable); this classifies whether a claim's WRITING
STYLE resembles credible reporting, which is not the same as whether the
claim is true. Every verdict carries an explicit "style signal, not a
fact-check" caveat.

Restructured for lazy loading + device selection only — the model,
label mapping, and BOTH heuristic formulas below are unchanged from the
original model.py (verified against it line-for-line during this pass).
"""

from __future__ import annotations

import numpy as np

from detectors.common import Verdict, _sigmoid
from models.model_manager import ModelManager
from utils.device import get_hf_pipeline_device

NEWS_MODEL_NAME = "jy46604790/Fake-News-Bert-Detect"

# This checkpoint's own label convention is LABEL_0 = Fake, LABEL_1 = Real
# (per its model card) — the OPPOSITE of generic word-matching would guess.
_NEWS_LABEL_MAP = {"label_0": "FAKE", "label_1": "REAL"}

_CLICKBAIT_WORDS = [
    "shocking", "you won't believe", "secret", "exposed", "banned", "miracle",
    "doctors hate", "won't tell you", "mainstream media won't", "wake up",
    "share before", "they don't want you to know", "goes viral", "outrage",
    "slam", "destroys", "annihilates", "brutal truth", "unbelievable",
]
_ATTRIBUTION_PHRASES = [
    "according to", "reported by", "sources say", "confirmed by", "study found",
    "researchers found", "published in", "data shows", "officials said",
    "the report states", "citing", "spokesperson",
]


class _NewsPipelineMember:
    def __init__(self, name: str):
        from transformers import pipeline
        self.name = name
        self._pipe = pipeline("text-classification", model=name, device=get_hf_pipeline_device())

    def predict(self, text: str):
        return self._pipe(text[:2000], truncation=True)  # model truncates internally too


class NewsTextClassifier:
    def __init__(self, manager: ModelManager, model_name: str = NEWS_MODEL_NAME):
        self._manager = manager
        self.model_name = model_name
        self._key = f"text::{model_name}"
        manager.register(self._key, lambda: _NewsPipelineMember(model_name))

    def warm_up(self) -> None:
        self._manager.get(self._key)

    @property
    def is_using_pretrained(self) -> bool:
        return self._manager.get(self._key) is not None

    def classify(self, text: str) -> Verdict:
        text = (text or "").strip()
        if not text:
            return Verdict(
                label="REAL", confidence=0.0, source="heuristic-fallback",
                detail="No text provided.", reasons=["No text was entered to analyze."],
            )

        member = self._manager.get(self._key)
        if member is not None:
            try:
                preds = member.predict(text)
                top = preds[0] if isinstance(preds, list) else preds
                raw_label = str(top["label"]).strip().lower()
                label = _NEWS_LABEL_MAP.get(raw_label, raw_label.upper())
                score = float(top["score"])

                reasons = [
                    f"AI model classified this text as {label.lower()} with "
                    f"{round(score * 100, 1)}% probability.",
                    f"Model: {self.model_name.split('/')[-1]} (fine-tuned on labeled news articles).",
                    "This is a writing-style/pattern classifier, not a fact-checker — "
                    "it doesn't verify individual claims against real-world sources. "
                    "Treat it as one input, not a verdict on truth.",
                ]

                return Verdict(
                    label=label,
                    confidence=round(score * 100, 1),
                    source="pretrained-model",
                    detail=f"Model: {self.model_name}",
                    reasons=reasons,
                )
            except Exception as exc:  # noqa: BLE001
                return self._heuristic(text, extra=f" (inference error, used fallback: {exc})")

        return self._heuristic(text)

    def _heuristic(self, text: str, extra: str = "") -> Verdict:
        """
        Writing-style heuristic: sensational/clickbait language and a lack
        of attributable sourcing correlate (weakly) with low-credibility
        content. This does NOT verify any factual claim — it only measures
        surface writing patterns, and is explicitly labeled as such.
        """
        lower = text.lower()
        word_count = max(1, len(text.split()))

        clickbait_hits = sum(1 for phrase in _CLICKBAIT_WORDS if phrase in lower)
        attribution_hits = sum(1 for phrase in _ATTRIBUTION_PHRASES if phrase in lower)
        exclaim_ratio = text.count("!") / word_count
        caps_words = sum(1 for w in text.split() if len(w) > 3 and w.isupper())
        caps_ratio = caps_words / word_count

        clickbait_score = _sigmoid((clickbait_hits - 1) * 1.5)
        exclaim_score = _sigmoid((exclaim_ratio - 0.02) * 80)
        caps_score = _sigmoid((caps_ratio - 0.03) * 60)
        attribution_score = _sigmoid((1 - attribution_hits) * 1.2)  # fewer citations -> more "fake"

        fake_score = float(np.clip(
            0.35 * clickbait_score + 0.2 * exclaim_score + 0.2 * caps_score + 0.25 * attribution_score,
            0, 1,
        ))
        label = "FAKE" if fake_score >= 0.5 else "REAL"
        confidence = round((fake_score if label == "FAKE" else 1 - fake_score) * 100, 1)

        reasons = [
            f"Sensational/clickbait phrases found: {clickbait_hits} — "
            + ("higher than typical of straight news writing." if clickbait_hits >= 2 else
               "within the range typical of straight news writing."),
            f"Attributable sourcing phrases found (\"according to\", \"reported by\", etc.): "
            f"{attribution_hits} — "
            + ("little to no attributable sourcing detected." if attribution_hits == 0 else
               "at least some sourcing language present."),
            f"Exclamation marks: {text.count('!')} in {word_count} words, "
            f"ALL-CAPS words: {caps_words} — "
            + ("more emphatic punctuation/capitalization than typical news style."
               if (exclaim_score > 0.5 or caps_score > 0.5) else
               "punctuation and capitalization within typical news style."),
            "This measures WRITING STYLE only — it is not a fact-check and does not "
            "verify any claim in the text. A calmly-written false claim will not be "
            "caught by this heuristic, and a sensational true story could be "
            "flagged by it. Always verify independently." + extra,
        ]

        return Verdict(
            label=label,
            confidence=confidence,
            source="heuristic-fallback",
            detail=(
                "Pretrained model unavailable — used an offline writing-style heuristic "
                "instead. This is a Heuristic Result — a weak, indicative signal only, "
                "not a fact-check." + extra
            ),
            reasons=reasons,
        )
