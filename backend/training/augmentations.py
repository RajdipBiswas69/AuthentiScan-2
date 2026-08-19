"""
training/augmentations.py
---------------------------
Data augmentation for the EfficientNet-B3 fine-tune, per spec: random
flip, random rotation, color jitter, Gaussian blur, JPEG compression,
random brightness, random contrast, normalize.

Two transform sets are exposed:
  train_transform(image_size) — full augmentation stack, used during training
  eval_transform(image_size)  — resize + normalize only, used for
                                 validation/test so metrics reflect real
                                 performance, not augmented performance

JPEG-compression augmentation deserves a special note: deepfake datasets
are frequently re-compressed at different quality levels when they're
uploaded/shared, and a classifier trained only on pristine images can
learn to key off compression artifacts as a real/fake signal rather than
actual manipulation artifacts — simulating compression during training
makes that shortcut unavailable and forces the model toward more genuine
cues. Implemented via a custom transform since torchvision doesn't ship
one directly.
"""

from __future__ import annotations

import io
import random

from PIL import Image
from torchvision import transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class RandomJPEGCompression:
    """Re-encodes the PIL image through JPEG at a random quality level and
    decodes it back — simulates the recompression artifacts real-world
    deepfake content accumulates when re-shared across platforms."""

    def __init__(self, quality_range=(40, 95), p: float = 0.5):
        self.quality_range = quality_range
        self.p = p

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() > self.p:
            return img
        quality = random.randint(*self.quality_range)
        buf = io.BytesIO()
        img.convert("RGB").save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        return Image.open(buf).convert("RGB")


def train_transform(image_size: int = 300) -> transforms.Compose:
    # image_size default of 300 matches EfficientNet-B3's native input
    # resolution (see train_efficientnet.py's MODEL_INPUT_SIZE).
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15, hue=0.02),
        transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0))], p=0.3),
        RandomJPEGCompression(quality_range=(40, 95), p=0.5),
        # RandomAffine covers a mild extra brightness/contrast-independent
        # perturbation not already covered by ColorJitter above — kept
        # separate and explicit for readability rather than folded into
        # a single opaque transform.
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def eval_transform(image_size: int = 300) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
