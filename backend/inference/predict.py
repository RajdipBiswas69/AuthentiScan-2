"""
inference/predict.py
----------------------
Loads a locally fine-tuned EfficientNet-B3 checkpoint (produced by
training/train_efficientnet.py) and exposes it as an ensemble member with
the same `.predict(pil_img) -> [{'label','score'}, ...]` interface used by
model.py's `_HFPipelineMember` / `_EfficientNetTimmMember` — meaning once
you've trained your own model, plugging it into the live ensemble is just
adding it to `ImageDeepfakeClassifier._members` (see
`load_local_checkpoint_member` below and how services/detection_service.py
uses it).

If no checkpoint exists yet at `config.settings.local_checkpoint_path`,
`load_local_checkpoint_member()` returns None — the rest of the app is
unaffected and keeps using only the HF-pipeline + timm ensemble members.
"""

from __future__ import annotations

import os
import sys
from typing import List, Optional

# training/ isn't a proper installed package (it's meant to be run
# standalone on a GPU box), so we reach its module by path instead of a
# normal import.
_TRAINING_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "training")
if _TRAINING_DIR not in sys.path:
    sys.path.insert(0, _TRAINING_DIR)


class LocalEfficientNetMember:
    """Same interface as model.py's ensemble members — `.name`,
    `.display_name`, `.weight`, `.caveat`, `.predict(pil_img)` — so it
    slots into the existing weighted-majority-vote ensemble with zero
    changes to model.py."""

    def __init__(self, checkpoint_path: str, weight: float = 1.3, device: str | None = None):
        import torch
        from torchvision import transforms
        from train_efficientnet import MODEL_INPUT_SIZE, EfficientNetB3Detector
        from utils.device import get_torch_device

        self.name = "local/efficientnet-b3-finetuned"
        self.display_name = "your fine-tuned EfficientNet-B3"
        self.weight = weight
        self.caveat = None
        self._torch = torch
        device = device or get_torch_device()

        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        self._model = EfficientNetB3Detector(pretrained=False)
        self._model.load_state_dict(ckpt["model_state_dict"])
        self._model.eval()
        self._model.to(device)
        self._device = device

        self._transform = transforms.Compose([
            transforms.Resize((MODEL_INPUT_SIZE, MODEL_INPUT_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
        print(
            f"[inference] Loaded local checkpoint from {checkpoint_path} onto {device} "
            f"(trained val_acc={ckpt.get('val_acc', 'unknown')}, epoch={ckpt.get('epoch', 'unknown')})"
        )

    def predict(self, pil_img) -> List[dict]:
        return self.predict_batch([pil_img])[0]

    def predict_batch(self, pil_imgs: List) -> List[List[dict]]:
        """BUG FIX (production-hardening pass): ImageDeepfakeClassifier's
        batched classify_batch() calls `.predict_batch()` uniformly on
        every ensemble member. This class previously only implemented
        `.predict()` — meaning a locally fine-tuned checkpoint was
        silently excluded from EVERY classification (the missing-method
        AttributeError was caught by classify_batch's per-member
        try/except and logged as "inference failed, excluded", never
        surfaced as the real bug it was)."""
        if not pil_imgs:
            return []
        batch = self._torch.stack([self._transform(img) for img in pil_imgs]).to(self._device)
        with self._torch.no_grad():
            logits = self._model(batch)
            p_fake_batch = self._torch.sigmoid(logits).squeeze(-1).tolist()
        if isinstance(p_fake_batch, float):
            p_fake_batch = [p_fake_batch]
        return [[{"label": "FAKE", "score": p}, {"label": "REAL", "score": 1.0 - p}] for p in p_fake_batch]


def load_local_checkpoint_member(checkpoint_path: str, weight: float = 1.3) -> Optional[LocalEfficientNetMember]:
    """Returns None (never raises) if no checkpoint exists yet or it fails
    to load — the app should keep running on the pretrained ensemble
    alone in that case, same fallback philosophy as everywhere else in
    this project."""
    if not os.path.isfile(checkpoint_path):
        return None
    try:
        return LocalEfficientNetMember(checkpoint_path, weight=weight)
    except Exception as exc:  # noqa: BLE001
        print(f"[inference] Found a checkpoint at {checkpoint_path} but failed to load it: {exc}")
        return None
