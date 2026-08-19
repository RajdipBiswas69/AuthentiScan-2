# EfficientNet-B3 fine-tuning pipeline

This is **not** run automatically — it's for you to run separately, on a
machine with a GPU, once you have at least one labeled real/fake image
dataset. It was built and syntax/logic-tested with a synthetic dataset in
the environment that produced it, but never trained on real data or a
real GPU — you're the first real run.

## 1. Get a dataset

None of these can be auto-downloaded (all require you to request access
under their own terms):

| Dataset | Where to request |
|---|---|
| FaceForensics++ | https://github.com/ondyari/FaceForensics (request form) |
| DFDC | https://ai.meta.com/datasets/dfdc/ (or the Kaggle mirror, needs a Kaggle account) |
| CelebDF v2 | https://github.com/yuezunli/celeb-deepfakeforensics (request form) |
| CASIA (FASD) | http://www.cbsr.ia.ac.cn/english/FASDB_Agreement.pdf (signed agreement) |

Or just use your own labeled images — that's fully supported too.

## 2. Extract frames + faces (if you're starting from video)

This pipeline expects **already-extracted still images**, laid out as:

```
<dataset_root>/
    real/
        img_0001.jpg
        ...
    fake/
        img_0001.jpg
        ...
```

If your dataset is raw video (FaceForensics++/DFDC/CelebDF all are), run
each video through `face_utils.sample_video_frames()` (already in
`backend/face_utils.py` — same RetinaFace-based extractor the live app
uses) to pull out aligned face crops, and sort them into `real/`/`fake/`
by the dataset's own labels. A short script to batch this is intentionally
not included here since the "how many frames per video" / "how to dedupe
near-identical adjacent frames" tradeoffs are genuinely dataset-specific
decisions worth making deliberately rather than defaulting silently.

## 3. Install training dependencies

```bash
pip install -r ../requirements.txt
```

(`torch`, `torchvision`, and `timm` cover everything needed; the rest of
`requirements.txt` is for the live backend and won't hurt to have installed
alongside.)

## 4. Run a smoke test first

Before committing to a multi-hour run, sanity-check the pipeline end-to-end
on a tiny slice of your data:

```bash
python train_efficientnet.py \
    --data mydata=/path/to/dataset_root \
    --epochs 2 --batch-size 8 --max-per-source 200
```

If this finishes without errors and you see `val_acc` numbers printed per
epoch, the pipeline is wired up correctly — increase `--epochs` and drop
`--max-per-source` for the real run.

## 5. Real training run

```bash
python train_efficientnet.py \
    --data faceforensics=/data/ffpp_frames dfdc=/data/dfdc_frames celebdf=/data/celebdf_frames \
    --epochs 15 --batch-size 32 --lr 3e-4 --patience 4
```

Multiple `--data name=path` pairs are merged into one balanced training set
(see `dataset.py`). Progress, per-epoch validation accuracy, and early
stopping are all logged to stdout. The best checkpoint (by validation
accuracy) is saved to `checkpoints/best_model.pt`.

**Note on the validation split**: `dataset.py`'s `split_train_val` splits
randomly *by frame*. If your frames were extracted from videos, adjacent
frames of the same video are nearly identical — a random split will leak
near-duplicates between train and validation, inflating the reported
`val_acc`. For a rigorous number, split by `video_id` instead before frames
ever reach this loader. The pipeline works either way; the reported
accuracy just won't be trustworthy until you do this.

## 6. Deploy the result

Nothing else to do — restart the backend (`uvicorn server:app`) and
`services/detection_service.py` picks up `checkpoints/best_model.pt`
automatically (see `config/settings.py`'s `local_checkpoint_path`) and
folds it into the live ensemble as a high-trust member (it's the only
model actually trained on your data).

Optionally, export to ONNX for lighter-weight CPU serving:

```bash
python ../inference/onnx_export.py
```

This also numerically verifies the export (PyTorch vs ONNX Runtime output
on a test tensor) before declaring success.
