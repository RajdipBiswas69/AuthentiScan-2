"""
detectors/image_detector.py
------------------------------
Image/video-frame classifier — production-hardening + audit-response pass.

BIGGEST CHANGE IN THIS PASS: "AI-generated" and "face-swap/deepfake" are
answered as TWO SEPARATE SCORES (ai_generated_score, deepfake_score), not
fused into one undifferentiated "fake" vote as before.

Why: the audit report (delivered before this file changed) traced the
reported bug — a genuinely AI-generated portrait reading as REAL — to
exactly this conflation. A face-swap detector looks for blend seams and
lighting inconsistency between a pasted face and its background. A fully
AI-generated portrait has no seam to find, because nothing was pasted
onto anything — it's coherent by construction. That model reasonably
votes REAL, not because it's malfunctioning, but because it's answering
a different question than the one being asked, and its confident-but-
wrong-task vote was diluting the models actually positioned to catch it.

Every model is now tagged with a `task_type` (see config/models.yaml,
the single source of truth for weight/threshold/task_type per model,
replacing the old hardcoded IMAGE_MODEL_WEIGHTS dict):
  ai_generated - verified/trained for whole-image synthetic detection
  deepfake     - verified/implied for face-swap/manipulation detection
  general      - card doesn't specify clearly enough to assign confidently
                 (contributes to BOTH task buckets, at a reduced 0.6x
                 relevance weight — see task_relevance in models.yaml)
  three_way    - natively outputs Artificial/Deepfake/Real as 3 classes;
                 feeds both task buckets directly, no discount

Per-model configurable threshold (models.yaml) is applied via a monotonic
rescale (`_apply_model_threshold`) so a model has to clear ITS OWN bar
before its probability counts as confident evidence either way — this is
how `dima806/deepfake_vs_real_image_detection`'s own documented concept-
drift warning ("I urge you to retrain... or reduce the threshold") gets
implemented: raised threshold + reduced weight, per its own author.
"""

from __future__ import annotations

import os
from typing import List, Optional

import numpy as np
import yaml

from detectors.common import Verdict, _fake_probability, _normalize_label, _sigmoid, _weighted_majority_vote, fuse_task_scores
from models.model_manager import ModelManager
from utils.device import get_hf_pipeline_device, get_torch_device

_REGISTRY_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "config", "models.yaml")


def _load_registry() -> dict:
    with open(_REGISTRY_PATH) as f:
        return yaml.safe_load(f)


def _apply_model_threshold(p_fake: float, threshold: float) -> float:
    """Monotonic rescale so a model's OWN configured threshold maps to
    0.5 (the vote-boundary `_weighted_majority_vote` checks against),
    stretching both sides proportionally. At threshold==0.5 this is a
    no-op. See module docstring for why this exists."""
    if threshold == 0.5:
        return p_fake
    threshold = min(max(threshold, 1e-3), 1 - 1e-3)
    if p_fake >= threshold:
        return 0.5 + (p_fake - threshold) / (1.0 - threshold) * 0.5
    return p_fake / threshold * 0.5


def _three_way_scores(preds: List[dict]) -> tuple:
    """For a `three_way` model's raw pipeline output, extracts
    (p_artificial, p_deepfake, p_real) by exact-then-substring label
    matching (case-insensitive) — defensive against label-string variants
    without guessing based on class index order."""
    p_artificial = p_deepfake = p_real = 0.0
    for p in preds:
        label = (p["label"] or "").strip().lower()
        if label in ("artificial", "ai", "ai-generated", "ai_generated", "synthetic"):
            p_artificial = max(p_artificial, p["score"])
        elif label == "deepfake":
            p_deepfake = max(p_deepfake, p["score"])
        elif label in ("real", "genuine", "authentic"):
            p_real = max(p_real, p["score"])
        elif "artificial" in label or "synthetic" in label:
            p_artificial = max(p_artificial, p["score"])
        elif "deepfake" in label:
            p_deepfake = max(p_deepfake, p["score"])
        elif "real" in label:
            p_real = max(p_real, p["score"])
    return p_artificial, p_deepfake, p_real


class _HFPipelineMember:
    """Wraps a standard binary `transformers.pipeline("image-classification", ...)`
    model. Loads onto the auto-detected device (GPU if available)."""

    def __init__(self, name: str, weight: float, task_type: str, threshold: float = 0.5):
        from transformers import pipeline
        self.name = name
        self.display_name = name.split("/")[-1]
        self.weight = weight
        self.task_type = task_type
        self.threshold = threshold
        self.caveat: Optional[str] = None
        self._pipe = pipeline("image-classification", model=name, device=get_hf_pipeline_device())

    def predict(self, pil_img) -> List[dict]:
        return self._pipe(pil_img)

    def predict_batch(self, pil_imgs: List) -> List[List[dict]]:
        if not pil_imgs:
            return []
        if len(pil_imgs) == 1:
            return [self._pipe(pil_imgs[0])]
        return self._pipe(pil_imgs, batch_size=min(8, len(pil_imgs)))


class _ThreeWayPipelineMember(_HFPipelineMember):
    """Same loading/interface as `_HFPipelineMember` — the difference is
    entirely in how `image_detector`'s ensemble logic reads its output
    (see `_three_way_scores` above), not in how it's loaded."""
    pass


class _EfficientNetTimmMember:
    """Loads a `timm`-based EfficientNet binary checkpoint published as a
    raw state_dict on the HF Hub. Same predict/predict_batch interface as
    `_HFPipelineMember`."""

    def __init__(self, repo: str, filename: str, arch: str, weight: float,
                 task_type: str, threshold: float = 0.5, caveat: Optional[str] = None):
        import timm
        import torch
        import torch.nn as nn
        from huggingface_hub import hf_hub_download

        self.name = f"local/timm/{repo}"
        self.display_name = repo.split("/")[-1]
        self.weight = weight
        self.task_type = task_type
        self.threshold = threshold
        self.caveat = caveat
        self._torch = torch
        self._device = get_torch_device()

        class _Detector(nn.Module):
            def __init__(self, backbone_name: str):
                super().__init__()
                self.backbone = timm.create_model(backbone_name, pretrained=False, num_classes=0)
                self.classifier = nn.Sequential(
                    nn.Linear(self.backbone.num_features, 256),
                    nn.ReLU(),
                    nn.Dropout(0.4),
                    nn.Linear(256, 1),
                    nn.Sigmoid(),
                )

            def forward(self, x):
                return self.classifier(self.backbone(x))

        ckpt_path = hf_hub_download(repo_id=repo, filename=filename)
        self._model = _Detector(arch)
        self._model.load_state_dict(torch.load(ckpt_path, map_location=self._device))
        self._model.eval()
        self._model.to(self._device)

        from torchvision import transforms
        self._transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

    def predict(self, pil_img) -> List[dict]:
        return self.predict_batch([pil_img])[0]

    def predict_batch(self, pil_imgs: List) -> List[List[dict]]:
        if not pil_imgs:
            return []
        batch = self._torch.stack([self._transform(img) for img in pil_imgs]).to(self._device)
        with self._torch.no_grad():
            p_real_batch = self._model(batch).squeeze(-1).tolist()
        if isinstance(p_real_batch, float):
            p_real_batch = [p_real_batch]
        return [[{"label": "REAL", "score": p}, {"label": "FAKE", "score": 1.0 - p}] for p in p_real_batch]


class ImageDeepfakeClassifier:
    """Lazily loads every enabled model from config/models.yaml through a
    `ModelManager`, then at inference time computes TWO separate task
    scores (ai_generated_score, deepfake_score) and fuses them into a
    4-way classification via `fuse_task_scores`. See module docstring."""

    def __init__(self, manager: ModelManager, registry: Optional[dict] = None):
        self._manager = manager
        self._registry = registry or _load_registry()
        self._member_keys: List[str] = []
        self._extra_members: List = []  # e.g. a local fine-tuned checkpoint added via add_member()

        for entry in self._registry["models"]:
            if not entry.get("enabled", True):
                continue
            key = f"image::{entry['name']}"
            self._member_keys.append(key)
            kind = entry["kind"]
            if kind == "hf_pipeline":
                manager.register(key, lambda e=entry: _HFPipelineMember(
                    e["name"], e["weight"], e["task_type"], e.get("threshold", 0.5),
                ))
            elif kind == "hf_pipeline_3way":
                manager.register(key, lambda e=entry: _ThreeWayPipelineMember(
                    e["name"], e["weight"], e["task_type"], e.get("threshold", 0.5),
                ))
            elif kind == "timm_checkpoint":
                manager.register(key, lambda e=entry: _EfficientNetTimmMember(
                    e["hf_repo"], e["hf_filename"], e["arch"], e["weight"],
                    e["task_type"], e.get("threshold", 0.5), e.get("note"),
                ))
            else:
                raise ValueError(f"Unknown model kind in models.yaml: {kind!r} for {entry['name']}")

        tr = self._registry.get("task_relevance", {})
        self._general_relevance = tr.get("general_model_in_either_task", 0.6)
        self._three_way_relevance = tr.get("three_way_model_in_either_task", 1.0)

    def add_member(self, member) -> None:
        """Registers an already-constructed member (e.g. a locally
        fine-tuned checkpoint from inference/predict.py). Defaults to
        task_type="ai_generated" if the member doesn't set one — a
        checkpoint YOU trained is presumed to target whatever you trained
        it for; override `member.task_type` before calling this if it's
        actually a deepfake/face-swap model."""
        if not hasattr(member, "task_type"):
            member.task_type = "ai_generated"
        if not hasattr(member, "threshold"):
            member.threshold = 0.5
        self._extra_members.append(member)

    def warm_up(self) -> None:
        for key in self._member_keys:
            self._manager.get(key)

    def _loaded_members(self) -> List:
        members = [self._manager.get(key) for key in self._member_keys]
        return [m for m in members if m is not None] + self._extra_members

    @property
    def is_using_pretrained(self) -> bool:
        return len(self._loaded_members()) > 0 if self._any_attempted() else False

    def _any_attempted(self) -> bool:
        return any(self._manager.is_loaded(key) or self._manager.load_error(key) for key in self._member_keys) \
            or bool(self._extra_members)

    @property
    def model_name(self) -> str:
        members = self._loaded_members()
        return members[0].name if members else "none-loaded"

    def classify(self, face_crop_bgr: np.ndarray) -> Verdict:
        return self.classify_batch([face_crop_bgr])[0]

    def classify_batch(self, face_crops_bgr: List[np.ndarray]) -> List[Verdict]:
        if not face_crops_bgr:
            return []

        members = self._loaded_members()
        if not members:
            return [self._heuristic(c) for c in face_crops_bgr]

        try:
            from PIL import Image
            import cv2

            pil_imgs = [Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB)) for c in face_crops_bgr]
            n = len(face_crops_bgr)

            # Per-crop, per-task-bucket accumulation.
            ai_probs = [[] for _ in range(n)]
            ai_weights = [[] for _ in range(n)]
            df_probs = [[] for _ in range(n)]
            df_weights = [[] for _ in range(n)]
            per_crop_lines = [[] for _ in range(n)]
            per_crop_caveats = [[] for _ in range(n)]

            for member in members:
                try:
                    batch_preds = member.predict_batch(pil_imgs)
                except Exception as exc:  # noqa: BLE001 - drop this model for the whole batch, keep the rest
                    for i in range(n):
                        per_crop_lines[i].append(f"{member.display_name}: inference failed, excluded ({exc}).")
                    continue

                for i, preds in enumerate(batch_preds):
                    if member.task_type == "three_way":
                        p_art, p_df, p_real = _three_way_scores(preds)
                        ai_probs[i].append(p_art)
                        ai_weights[i].append(member.weight * self._three_way_relevance)
                        df_probs[i].append(p_df)
                        df_weights[i].append(member.weight * self._three_way_relevance)
                        top_label = max([("Artificial", p_art), ("Deepfake", p_df), ("Real", p_real)], key=lambda t: t[1])[0]
                        per_crop_lines[i].append(f"{member.display_name} (3-way): {top_label.lower()}.")
                    else:
                        fake_p = _apply_model_threshold(_fake_probability(preds), member.threshold)
                        top = max(preds, key=lambda p: p["score"])
                        per_crop_lines[i].append(
                            f"{member.display_name}: {_normalize_label(top['label']).lower()} "
                            f"({round(top['score'] * 100, 1)}%)."
                        )
                        if member.task_type == "ai_generated":
                            ai_probs[i].append(fake_p)
                            ai_weights[i].append(member.weight)
                        elif member.task_type == "deepfake":
                            df_probs[i].append(fake_p)
                            df_weights[i].append(member.weight)
                        else:  # "general" — uncertain scope, counts toward both at reduced relevance
                            ai_probs[i].append(fake_p)
                            ai_weights[i].append(member.weight * self._general_relevance)
                            df_probs[i].append(fake_p)
                            df_weights[i].append(member.weight * self._general_relevance)

                    if member.caveat:
                        per_crop_caveats[i].append(member.caveat)

            verdicts = []
            for i in range(n):
                if not ai_probs[i] and not df_probs[i]:
                    verdicts.append(self._heuristic(
                        face_crops_bgr[i], extra=" (every ensemble member failed on this crop)"
                    ))
                    continue

                ai_score = _weighted_majority_vote(ai_probs[i], ai_weights[i])[2] if ai_probs[i] else 0.0
                df_score = _weighted_majority_vote(df_probs[i], df_weights[i])[2] if df_probs[i] else 0.0
                classification, confidence, label = fuse_task_scores(ai_score, df_score)

                header = (
                    f"AI-generated score: {round(ai_score*100,1)}%, deepfake score: {round(df_score*100,1)}% "
                    f"-> {classification} ({confidence}% confidence), across {len(members)} models."
                )
                verdicts.append(Verdict(
                    label=label,
                    confidence=confidence,
                    source="pretrained-model",
                    detail=f"Models: {', '.join(m.name for m in members)}",
                    reasons=[header] + per_crop_lines[i] + per_crop_caveats[i],
                    ai_generated_score=round(ai_score, 4),
                    deepfake_score=round(df_score, 4),
                    classification=classification,
                ))
            return verdicts
        except Exception as exc:  # noqa: BLE001 - fall back if something outside the per-model loop breaks
            return [self._heuristic(c, extra=f" (inference error, used fallback: {exc})") for c in face_crops_bgr]

    def _heuristic(self, face_crop_bgr: np.ndarray, extra: str = "") -> Verdict:
        """Frequency-domain heuristic fallback. Can't distinguish
        AI-generated from deepfake (it's a generic spectral-artifact
        signal), so it reports classification=None — the API surfaces
        this as "UNCERTAIN, heuristic-only" rather than guessing a task."""
        import cv2

        gray = cv2.cvtColor(face_crop_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gray = cv2.resize(gray, (256, 256))

        f = np.fft.fft2(gray)
        fshift = np.fft.fftshift(f)
        magnitude = np.abs(fshift)

        h, w = magnitude.shape
        cy, cx = h // 2, w // 2
        radius_low = min(h, w) // 6
        radius_high = min(h, w) // 2
        yy, xx = np.ogrid[:h, :w]
        dist = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)

        low_band = magnitude[dist <= radius_low].sum()
        high_band = magnitude[(dist > radius_low) & (dist <= radius_high)].sum()
        total = low_band + high_band + 1e-9
        high_ratio = high_band / total

        baseline = 0.42
        dead_zone = 0.05
        raw_deviation = high_ratio - baseline
        deviation = 0.0 if abs(raw_deviation) <= dead_zone else raw_deviation - np.sign(raw_deviation) * dead_zone
        fake_score = _sigmoid(deviation * 10)

        label = "FAKE" if fake_score >= 0.58 else "REAL"
        raw_confidence = fake_score if label == "FAKE" else 1 - fake_score
        confidence = round(min(raw_confidence, 0.78) * 100, 1)

        direction = "above" if deviation > 0 else "at or below"
        reasons = [
            f"High-frequency energy ratio: {high_ratio:.2f} — {direction} the "
            f"{baseline:.2f} baseline typical of authentic camera photos.",
            "GAN/diffusion generators often leave subtle periodic artifacts "
            "in this frequency band that real camera sensor noise doesn't.",
            "This heuristic cannot distinguish AI-generated from face-swap "
            "deepfake — it's a generic spectral-artifact signal only." + extra,
        ]

        return Verdict(
            label=label,
            confidence=confidence,
            source="heuristic-fallback",
            detail=(
                "Pretrained model unavailable — used an offline frequency-analysis "
                "heuristic instead. This is a Heuristic Result, not AI-model confidence." + extra
            ),
            reasons=reasons,
            classification="UNCERTAIN" if label == "FAKE" else "REAL",
        )
