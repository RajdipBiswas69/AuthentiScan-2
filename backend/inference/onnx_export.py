"""
inference/onnx_export.py
--------------------------
Exports a trained checkpoint (training/checkpoints/best_model.pt) to ONNX
for faster / more portable CPU inference (e.g. via onnxruntime, without
needing the full PyTorch+timm stack at serve time).

Usage:
    python onnx_export.py                     # uses the default checkpoint path
    python onnx_export.py --checkpoint /path/to/best_model.pt --out /path/to/best_model.onnx

Verifies the export by comparing PyTorch vs ONNX Runtime output on a
random input tensor before declaring success — an export that "succeeds"
but produces different numbers than the source model is a silent
correctness bug, not a success.
"""

from __future__ import annotations

import argparse
import os
import sys

_TRAINING_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "training")
if _TRAINING_DIR not in sys.path:
    sys.path.insert(0, _TRAINING_DIR)


def parse_args():
    p = argparse.ArgumentParser(description="Export a fine-tuned EfficientNet-B3 checkpoint to ONNX")
    default_ckpt = os.path.join(_TRAINING_DIR, "checkpoints", "best_model.pt")
    default_out = os.path.join(_TRAINING_DIR, "checkpoints", "best_model.onnx")
    p.add_argument("--checkpoint", default=default_ckpt)
    p.add_argument("--out", default=default_out)
    p.add_argument("--opset", type=int, default=17)
    return p.parse_args()


def main():
    args = parse_args()
    if not os.path.isfile(args.checkpoint):
        raise FileNotFoundError(
            f"No checkpoint at {args.checkpoint} — run train_efficientnet.py first."
        )

    import torch
    from train_efficientnet import MODEL_INPUT_SIZE, EfficientNetB3Detector

    print(f"[onnx_export] Loading {args.checkpoint} ...")
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = EfficientNetB3Detector(pretrained=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    dummy_input = torch.randn(1, 3, MODEL_INPUT_SIZE, MODEL_INPUT_SIZE)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    print(f"[onnx_export] Exporting to {args.out} (opset {args.opset}) ...")
    torch.onnx.export(
        model,
        dummy_input,
        args.out,
        input_names=["input"],
        output_names=["logit"],
        dynamic_axes={"input": {0: "batch"}, "logit": {0: "batch"}},
        opset_version=args.opset,
        dynamo=False,  # the newer dynamo-based exporter needs the extra `onnxscript` package;
                        # the classic TorchScript-based exporter has no extra dependency and is
                        # more broadly compatible across torch versions
    )

    print("[onnx_export] Verifying PyTorch vs ONNX Runtime outputs match ...")
    with torch.no_grad():
        torch_out = model(dummy_input).numpy()

    try:
        import onnxruntime as ort
    except ImportError:
        print(
            "[onnx_export] WARNING: onnxruntime isn't installed, so the export could not be "
            "numerically verified (the .onnx file was still written). Run "
            "`pip install onnxruntime` and re-run this script to verify."
        )
        return

    sess = ort.InferenceSession(args.out, providers=["CPUExecutionProvider"])
    onnx_out = sess.run(None, {"input": dummy_input.numpy()})[0]

    import numpy as np
    max_diff = float(np.abs(torch_out - onnx_out).max())
    if max_diff > 1e-3:
        raise RuntimeError(
            f"ONNX export verification FAILED — max output difference {max_diff:.6f} "
            f"exceeds tolerance. Do not deploy this .onnx file."
        )
    print(f"[onnx_export] Verified — max output difference {max_diff:.2e} (well within tolerance). Done: {args.out}")


if __name__ == "__main__":
    main()
