"""
training/dataset.py
---------------------
Dataset loading for fine-tuning the EfficientNet-B3 deepfake classifier
(see train_efficientnet.py).

IMPORTANT — what this file does and doesn't do:
This does NOT download FaceForensics++, DFDC, CelebDF, or CASIA for you.
Those datasets are gated behind their own access agreements:
  - FaceForensics++: https://github.com/ondyari/FaceForensics  (request form)
  - DFDC:            https://ai.meta.com/datasets/dfdc/         (Kaggle mirror needs a Kaggle account)
  - CelebDF (v2):    https://github.com/yuezunli/celeb-deepfakeforensics (request form)
  - CASIA (FASD):    http://www.cbsr.ia.ac.cn/english/FASDB_Agreement.pdf (signed agreement)
You need to request/download each one yourself, then point this loader at
wherever you extracted them — it does the combining, not the fetching.

Expected layout (frame-level, i.e. already-extracted face crops as image
files — see `extract_frames.py` if you're starting from raw video):

    <dataset_root>/
        real/
            img_0001.jpg
            img_0002.jpg
            ...
        fake/
            img_0001.jpg
            ...

Point `dataset_roots` at one directory per dataset (any subset of
FF++/DFDC/CelebDF/CASIA/your own data) laid out this way, and
`CombinedDeepfakeDataset` merges them into one dataset with a single
consistent label space (0 = real, 1 = fake), while keeping track of which
source dataset each sample came from (useful for per-dataset validation
metrics, and for up/down-weighting a dataset that's over-represented).
"""

from __future__ import annotations

import os
import random
from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

from PIL import Image
from torch.utils.data import Dataset

_IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


@dataclass
class Sample:
    path: str
    label: int          # 0 = real, 1 = fake
    source: str          # which dataset_root this came from, e.g. "faceforensics"


def _scan_dataset_root(root: str, source_name: str) -> List[Sample]:
    samples: List[Sample] = []
    for label_name, label in (("real", 0), ("fake", 1)):
        class_dir = os.path.join(root, label_name)
        if not os.path.isdir(class_dir):
            continue
        for fname in os.listdir(class_dir):
            if fname.lower().endswith(_IMAGE_EXTENSIONS):
                samples.append(Sample(path=os.path.join(class_dir, fname), label=label, source=source_name))
    return samples


class CombinedDeepfakeDataset(Dataset):
    """Merges one or more `<root>/real/*` + `<root>/fake/*` datasets into a
    single training set with a shared label space.

    Args:
        dataset_roots: dict of {display_name: root_path}, e.g.
            {"faceforensics": "/data/ffpp_frames",
             "dfdc": "/data/dfdc_frames",
             "celebdf": "/data/celebdf_frames",
             "casia": "/data/casia_frames",
             "custom": "/data/my_own_frames"}
            Any subset — you don't need all five.
        transform: torchvision-style transform applied to each PIL image
            (see augmentations.py for the recommended training/eval sets).
        balance_classes: if True, oversamples the minority class so each
            epoch sees roughly equal real/fake counts — most of these
            datasets (especially FF++ frame-extracted) skew heavily
            towards "fake" because each real video has several
            manipulated counterparts.
        max_per_source: optional cap per dataset, useful for a quick
            smoke-test run before committing to a multi-hour full epoch.
    """

    def __init__(
        self,
        dataset_roots: dict,
        transform: Optional[Callable] = None,
        balance_classes: bool = True,
        max_per_source: Optional[int] = None,
        seed: int = 42,
    ):
        self.transform = transform
        rng = random.Random(seed)

        all_samples: List[Sample] = []
        for name, root in dataset_roots.items():
            found = _scan_dataset_root(root, name)
            if not found:
                print(f"[dataset] WARNING: no real/ or fake/ images found under '{root}' (source='{name}') — skipping.")
                continue
            if max_per_source is not None and len(found) > max_per_source:
                found = rng.sample(found, max_per_source)
            n_real = sum(1 for s in found if s.label == 0)
            n_fake = sum(1 for s in found if s.label == 1)
            print(f"[dataset] {name}: {n_real} real, {n_fake} fake ({len(found)} total)")
            all_samples.extend(found)

        if not all_samples:
            raise RuntimeError(
                "No samples found in any dataset_roots. Check the paths and make sure each "
                "one contains real/ and fake/ subfolders of images (see this file's docstring)."
            )

        if balance_classes:
            reals = [s for s in all_samples if s.label == 0]
            fakes = [s for s in all_samples if s.label == 1]
            target = max(len(reals), len(fakes))
            reals = self._oversample(reals, target, rng)
            fakes = self._oversample(fakes, target, rng)
            all_samples = reals + fakes
            print(f"[dataset] balanced to {len(reals)} real / {len(fakes)} fake ({len(all_samples)} total)")

        rng.shuffle(all_samples)
        self.samples = all_samples

    @staticmethod
    def _oversample(items: List[Sample], target: int, rng: random.Random) -> List[Sample]:
        if not items or len(items) >= target:
            return items[:target] if items else items
        extra = rng.choices(items, k=target - len(items))
        return items + extra

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple:
        sample = self.samples[idx]
        img = Image.open(sample.path).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, sample.label


def split_train_val(dataset: CombinedDeepfakeDataset, val_fraction: float = 0.15, seed: int = 42):
    """Simple random split. For a more rigorous eval, consider splitting by
    SOURCE VIDEO (not just by frame) so the validation set doesn't contain
    frames from a video whose sibling frames are in the training set —
    frame-level splitting overestimates accuracy because adjacent frames
    of the same video are nearly identical. A `video_id`-aware split is a
    natural follow-up once you've got this pipeline running end-to-end."""
    from torch.utils.data import random_split
    import torch

    n_val = int(len(dataset) * val_fraction)
    n_train = len(dataset) - n_val
    gen = torch.Generator().manual_seed(seed)
    return random_split(dataset, [n_train, n_val], generator=gen)
