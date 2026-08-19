"""
training/train_efficientnet.py
--------------------------------
Fine-tunes an EfficientNet-B3 (ImageNet-pretrained, via `timm`) for binary
real-vs-fake image classification.

THIS SCRIPT DOES NOT RUN AS PART OF THE HACKATHON DEMO. It's meant to be
run separately, by you, on a machine with a GPU, once you've downloaded
at least one of FaceForensics++ / DFDC / CelebDF / CASIA (or your own
labeled real/fake image data) — see training/dataset.py's docstring for
where to request access to each.

Usage:
    python train_efficientnet.py \\
        --data faceforensics=/data/ffpp_frames dfdc=/data/dfdc_frames \\
        --epochs 15 --batch-size 32 --lr 3e-4

What this implements, per the production-upgrade spec:
  - Binary classification, real vs fake
  - PyTorch + timm, transfer learning from ImageNet weights (NOT trained
    from scratch — the backbone starts from `efficientnet_b3` ImageNet
    weights and only the head + top blocks need to adapt)
  - Mixed precision (torch.cuda.amp) for ~2x speedup / lower memory on
    any CUDA GPU that supports it
  - Early stopping on validation loss
  - Best-model checkpointing (by validation accuracy)
  - Exports to training/checkpoints/best_model.pt when done — the
    inference/ module and services/detection_service.py will pick this
    checkpoint up automatically and add it to the ensemble the next time
    the backend starts (see config/settings.py's `local_checkpoint_path`)
"""

from __future__ import annotations

import argparse
import os
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from augmentations import eval_transform, train_transform
from dataset import CombinedDeepfakeDataset, split_train_val

CHECKPOINT_DIR = os.path.join(os.path.dirname(__file__), "checkpoints")
MODEL_INPUT_SIZE = 300  # EfficientNet-B3's native resolution


class EfficientNetB3Detector(nn.Module):
    """EfficientNet-B3 backbone (ImageNet-pretrained) + a small binary
    classification head. Kept as a standalone module (rather than
    `timm.create_model(..., num_classes=2)` directly) so the exact same
    class definition can be reused, unmodified, by inference/predict.py
    and inference/onnx_export.py — the architecture only needs to be
    declared once."""

    def __init__(self, pretrained: bool = True, dropout: float = 0.3):
        super().__init__()
        import timm
        self.backbone = timm.create_model("efficientnet_b3", pretrained=pretrained, num_classes=0)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(self.backbone.num_features, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout / 2),
            nn.Linear(256, 1),  # single logit — BCEWithLogitsLoss, sigmoid at inference
        )

    def forward(self, x):
        feats = self.backbone(x)
        return self.head(feats).squeeze(-1)  # (batch,) logits


def parse_args():
    p = argparse.ArgumentParser(description="Fine-tune EfficientNet-B3 for deepfake detection")
    p.add_argument(
        "--data", nargs="+", required=True,
        help="One or more name=path pairs, e.g. --data faceforensics=/data/ffpp dfdc=/data/dfdc",
    )
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--val-fraction", type=float, default=0.15)
    p.add_argument("--max-per-source", type=int, default=None, help="cap samples per dataset (smoke-test runs)")
    p.add_argument("--patience", type=int, default=4, help="early-stopping patience, in epochs")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--freeze-backbone-epochs", type=int, default=2,
                    help="train only the head for this many epochs before unfreezing the backbone "
                         "— standard transfer-learning warm-up, avoids destroying the pretrained "
                         "features with large early gradients from a randomly-initialized head")
    return p.parse_args()


def _set_backbone_trainable(model: EfficientNetB3Detector, trainable: bool) -> None:
    for param in model.backbone.parameters():
        param.requires_grad = trainable


def evaluate(model, loader, device, criterion) -> tuple:
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True).float()
            logits = model(images)
            loss = criterion(logits, labels)
            total_loss += loss.item() * images.size(0)
            preds = (torch.sigmoid(logits) >= 0.5).float()
            correct += (preds == labels).sum().item()
            total += images.size(0)
    return total_loss / max(total, 1), correct / max(total, 1)


def main():
    args = parse_args()
    dataset_roots = {}
    for pair in args.data:
        if "=" not in pair:
            raise ValueError(f"--data entries must be name=path, got: {pair!r}")
        name, path = pair.split("=", 1)
        dataset_roots[name] = path

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        print(
            "[train] WARNING: no CUDA GPU detected — this will be extremely slow "
            "(potentially days) on CPU for a real dataset. Consider Colab/Kaggle/a cloud GPU instance."
        )

    print("[train] Loading datasets...")
    full_train_ds = CombinedDeepfakeDataset(
        dataset_roots, transform=train_transform(MODEL_INPUT_SIZE),
        balance_classes=True, max_per_source=args.max_per_source,
    )
    # Build a second view of the same underlying samples with eval-time
    # (non-augmented) transforms for the validation split.
    full_eval_ds = CombinedDeepfakeDataset(
        dataset_roots, transform=eval_transform(MODEL_INPUT_SIZE),
        balance_classes=False, max_per_source=args.max_per_source,
    )
    train_subset, _ = split_train_val(full_train_ds, args.val_fraction)
    _, val_subset = split_train_val(full_eval_ds, args.val_fraction)

    train_loader = DataLoader(
        train_subset, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_subset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=(device.type == "cuda"),
    )

    model = EfficientNetB3Detector(pretrained=True).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))  # mixed precision

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    best_val_acc = -1.0  # -1, not 0.0 — a genuine 0.0% first epoch must still be saved as "best so far"
    epochs_without_improvement = 0
    checkpoint_saved = False

    for epoch in range(1, args.epochs + 1):
        _set_backbone_trainable(model, trainable=(epoch > args.freeze_backbone_epochs))
        if epoch == args.freeze_backbone_epochs + 1:
            print(f"[train] epoch {epoch}: unfreezing backbone")

        model.train()
        t0 = time.time()
        running_loss = 0.0
        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True).float()

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(images)
                loss = criterion(logits, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running_loss += loss.item() * images.size(0)

        train_loss = running_loss / max(len(train_subset), 1)
        val_loss, val_acc = evaluate(model, val_loader, device, criterion)
        scheduler.step(val_loss)
        elapsed = time.time() - t0

        print(
            f"[train] epoch {epoch}/{args.epochs} — "
            f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} val_acc={val_acc:.4f} "
            f"({elapsed:.1f}s)"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            epochs_without_improvement = 0
            ckpt_path = os.path.join(CHECKPOINT_DIR, "best_model.pt")
            torch.save({
                "model_state_dict": model.state_dict(),
                "val_acc": val_acc,
                "val_loss": val_loss,
                "epoch": epoch,
                "arch": "efficientnet_b3",
            }, ckpt_path)
            checkpoint_saved = True
            print(f"[train] new best (val_acc={val_acc:.4f}) — saved to {ckpt_path}")
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                print(f"[train] early stopping — no improvement for {args.patience} epochs")
                break

    print(f"[train] done. best val_acc={best_val_acc:.4f}.")
    if checkpoint_saved:
        print(f"[train] Checkpoint: {CHECKPOINT_DIR}/best_model.pt")
        print("[train] Next: run `python ../inference/onnx_export.py` to produce best_model.onnx, "
              "or just restart the backend — services/detection_service.py picks up best_model.pt automatically.")
    else:
        print("[train] WARNING: no checkpoint was saved (validation accuracy never improved) — "
              "nothing to export or deploy. Check your data and try more epochs.")


if __name__ == "__main__":
    main()
