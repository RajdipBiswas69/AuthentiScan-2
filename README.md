# AURA — AI Forensic Intelligence Platform

## BitMind migration (current state — read this first)

The detection backend was migrated from a local model ensemble (torch/
transformers/timm, loaded in-process) to the real **BitMind API**
(`https://api.bitmind.ai`) as the sole detection provider. This was done
for two reasons: (1) the local models were the cause of the Render
production memory crashes, and (2) the goal is to show BitMind's actual
result, not a local approximation of one.

| | |
|---|---|
| Image detection | `POST /api/detect/image` → `services/bitmind_service.detect_image()` → BitMind `/detect-image` |
| Video detection | `POST /api/detect/video` → `services/bitmind_service.detect_video()` → BitMind `/detect-video` |
| Audio detection | `POST /api/detect/audio` → returns `503 "Audio analysis is currently unavailable."` — **BitMind has no audio endpoint**, confirmed against `docs.bitmind.ai`; nothing here is faked |
| Text detection | `POST /api/detect/text` → BitMind `/detect-text` (kept for completeness; not part of the core image/video/audio flow) |

All four normalize into the same internal shape:

```json
{
  "success": true,
  "media_type": "image",
  "verdict": "REAL | AI_GENERATED | UNCERTAIN",
  "confidence": 0.0,
  "provider": "BitMind",
  "processing_time": 0.0,
  "details": {},
  "evidence": []
}
```

`verdict` is `UNCERTAIN` whenever BitMind's own confidence is below 55%
— the UI never presents a low-confidence score as a firm binary verdict.

**Old local-model code** (`detectors/`, `models/`, `training/`,
`inference/`) is still in the repo but no longer imported by
`server.py`/`services/detection_service.py` — nothing in it loads at
runtime, so it costs zero memory in production. It's left in place in
case you want to wire it back in later as a second `DetectionProvider`
(see `services/bitmind_service.py`'s module docstring for the intended
extension point). The previous heavy `requirements.txt` is preserved as
`backend/requirements-legacy-local-models.txt.bak`.

### What was tested vs. what wasn't

Tested end-to-end in the environment that built this: the server boots
instantly (`/api/health` responds immediately, no warm-up delay), the
`.env`-driven config loads the BitMind key correctly, `/api/detect/audio`
returns the exact `503` message from the spec, and `/api/detect/image`
correctly builds the multipart request and Bearer header — confirmed via
the exact HTTP request being sent (visible in the server logs).

**Not tested**: a real 200-level round trip against `api.bitmind.ai` — the
sandbox this was built in blocks that host at the network level (`x-deny-
reason: host_not_allowed`), so the actual JSON BitMind returns for a real
file was never seen here. Run one real request from your own deployment
(no such restriction there) before treating this as done. Also worth
double-checking: the provided API key has a `key:secret`-shaped value
(`bitmind-xxxx:xxxxxxxx`) — confirm in the BitMind dashboard that this is
meant to be sent whole as a Bearer token (as implemented) and not split
into two separate credentials.

---

## Production upgrade — what changed and why (historical — pre-BitMind)

This section documents the accuracy/architecture upgrade on top of the
original hackathon build. Every change below follows the same rule: **do
not break the existing API or UI** — `server.py`'s routes, request shapes,
and response shapes are byte-for-byte identical to before, so the frontend
needed zero changes.

| Area | Before | After | Why |
|---|---|---|---|
| Face detection | OpenCV Haar Cascades (multi-cascade sweep) | **RetinaFace** (deep learning, `retinaface-pytorch`) as primary, Haar Cascades kept only as a fully-offline fallback if RetinaFace can't load | Haar Cascades miss angled/small/low-light faces and false-positive on flat graphics; RetinaFace is a proper trained detector with built-in NMS, 5-point landmarks, and materially better recall. Landmarks are also used for face alignment (see below) |
| Face alignment | none | Faces are rotated level using RetinaFace's eye landmarks before cropping | Classifiers are steadier on consistently-upright faces than on faces at whatever angle they were photographed |
| Image ensemble | 2 face-swap-only ViT/SigLIP models, flat average, 0.5 threshold | 3-5 models incl. a **general** real-vs-AI-generated detector (`Organika/sdxl-detector`, not face-swap-specific) + an EfficientNet-B4 checkpoint, combined with **weighted majority voting** (harder threshold to reach FAKE when models disagree) | Face-swap-only detectors false-positive on ordinary phone-camera photos (this was the original bug report — a real photo was shown as fake). A flat average lets one miscalibrated model flip the verdict; majority voting requires broader agreement |
| Offline heuristic fallback | flat FFT-ratio threshold at 0.5, uncapped confidence | Dead-zone around the real-photo baseline, 0.58 threshold, confidence capped at 78% | This crude signal-processing fallback (used only when no pretrained model can load) was itself flagging normal real-photo variance as FAKE with false confidence |
| Audio model | `MelodyMachine/Deepfake-audio-detection-V2` only | **Wav2Vec2-XLSR fine-tuned for spoof detection** (`Gustking/...`, ~93% accuracy on ASVspoof2019) as primary, old model kept as a second ensemble opinion, same weighted-vote logic | Per spec: "use Wav2Vec2 or another pretrained audio model"; ensembling two independently-trained models is steadier than one |
| Metadata weight | soft-blended at 20% | **hard-capped at 10%** | Per spec: "Metadata should NEVER determine the final prediction... Maximum weight: 10%" |
| **Bug fix** | `/api/detect/audio` called `_np_to_base64_png(...)`, which was **never defined anywhere in the codebase** — every audio-detection request crashed with a 500 `NameError` | Defined properly in `utils/image_encoding.py`, verified end-to-end | Found while restructuring; this endpoint was broken before any of the above changes |
| Backend structure | one ~400-line `server.py` with all logic inline | `routers/` (thin HTTP handlers) → `services/detection_service.py` (business logic) → `model.py`/`face_utils.py`/etc. (classifiers), plus `config/settings.py` (env-driven settings), `schemas/` (Pydantic request bodies), `utils/` (shared helpers) | Per spec: organize into routers/services/models/utils/config without breaking existing APIs |
| Training pipeline | none — inference-only | `training/` — EfficientNet-B3 fine-tuning script (transfer learning from ImageNet, mixed precision, early stopping, best-checkpoint saving) + a multi-dataset loader for FaceForensics++/DFDC/CelebDF/CASIA/your own data | Per spec — see `training/README.md`. **Not run as part of this delivery**: needs a GPU and gated dataset access neither of which were available while building this |
| Local checkpoint deployment | n/a | If you train your own model (`training/`), it's auto-detected at startup and folded into the live ensemble as the highest-trust member — no code changes needed | So training and deploying your own fine-tune is a restart, not a re-integration project |
| ONNX export | n/a | `inference/onnx_export.py` — exports + numerically verifies (PyTorch vs ONNX Runtime output comparison) before declaring success | Per spec: "Support best_model.pt, best_model.onnx" |

### What was actually tested vs. what wasn't

Everything above the "Training pipeline" row was tested end-to-end in the
environment that built it: RetinaFace ran real inference, the full FastAPI
app was exercised through every route (`/api/health`, `/api/detect/image`,
`/api/detect/video`, `/api/detect/audio`, `/api/detect/text`) with real
file uploads, and the audio-endpoint bug fix was confirmed by reproducing
the crash and then confirming it's gone. The HF-hosted ensemble models
(image and audio) and the EfficientNet-B4 checkpoint could **not** be
downloaded/tested in that environment (no route to huggingface.co) —
they're standard `transformers.pipeline(...)` / `hf_hub_download(...)`
calls, well within normal usage, but you should run a handful of real test
photos through them yourself before your next demo.

The training pipeline (`training/train_efficientnet.py`) **was** smoke-
tested — a full train/eval/checkpoint/early-stop loop was run against a
tiny synthetic image set with a randomly-initialized backbone (ImageNet
weight download is also blocked in that environment) — this caught and
fixed two real bugs (a missing `timm` dependency note in the smoke run,
and a checkpoint-tracking edge case where a first-epoch validation
accuracy of exactly 0.0 would never get saved). It has never been run
against real data or a real GPU — you're the first real run. The ONNX
export script was also tested end-to-end against that same synthetic
checkpoint, with an exact (0.0 difference) PyTorch-vs-ONNX-Runtime output
match.

---

A real, working full-stack AI-detection platform: the "AURA Forensics" UI
you provided, now wired to a genuine FastAPI backend instead of the
simulated/random results it shipped with. No Gradio — one FastAPI process
serves both the API and the static frontend, which is the simplest thing
to run locally and the simplest thing to deploy for a hackathon.

```
ai-detection-platform/
├── backend/
│   ├── server.py               # FastAPI entrypoint — lifespan warm-up, rate limiting, routers
│   ├── routers/                 # HTTP layer: health, image, video, audio, text
│   ├── services/
│   │   └── detection_service.py  # business logic, result caching, classifier registration
│   ├── detectors/                # image/audio/text ensembles (split out of the old model.py)
│   ├── models/
│   │   └── model_manager.py     # lazy, thread-safe, GPU-aware model registry
│   ├── config/
│   │   ├── settings.py          # environment-driven configuration
│   │   └── logging_config.py    # centralized logging (errors never leak into HTTP responses)
│   ├── schemas/requests.py      # Pydantic request bodies
│   ├── utils/                    # uploads (size+magic-byte validation), error handling,
│   │                              # rate limiting, device selection, image encoding
│   ├── model.py                  # backward-compat re-export shim (see its docstring)
│   ├── face_utils.py            # RetinaFace (primary) + Haar Cascade (fallback)
│   ├── audio_utils.py           # Mel-spectrogram + spectral features
│   ├── metadata_utils.py        # EXIF / container metadata forensics
│   ├── training/                 # EfficientNet-B3 fine-tuning pipeline (run separately)
│   ├── inference/                # ONNX export + local-checkpoint inference
│   └── requirements.txt
└── frontend/
    ├── index.html             # The AURA UI (relabeled where it overclaimed)
    ├── script.js               # Real fetch() calls — no more setTimeout fakes
    ├── style.css
    └── assets/
```

## Production-hardening pass — security, performance, architecture (no model changes)

A follow-up pass, scoped explicitly to NOT touch any AI model (all Hugging Face models stayed exactly as they were) — everything below is security, performance, and architecture. A full report of Critical/High/Medium/Low findings was produced and approved before any code changed; this is what was actually done, plus two real bugs the work itself surfaced.

| Area | What changed |
|---|---|
| **Upload size limit (Critical)** | Every upload endpoint used to `await file.read()` with no cap — a multi-GB upload could exhaust server memory. Now streamed in bounded chunks with a hard per-type limit (`MAX_IMAGE_UPLOAD_MB` etc.), aborted mid-stream the instant it's crossed. |
| **Magic-byte file validation (High)** | Filename/Content-Type are attacker-controlled and were the only checks before. Now the first chunk's actual byte signature is checked against the formats this app supports — a `.jpg` that isn't really a JPEG is rejected with a 400, not silently processed. |
| **Async blocking (Critical)** | Inference used to run synchronously inside `async def` route handlers, blocking the event loop — one in-flight detection stalled every other request, including `/api/health`. Now offloaded via `run_in_threadpool`. |
| **GPU detection (High)** | Every model-loading call site was hardcoded to CPU, even when a GPU was available. `utils/device.py` now auto-detects CUDA and every model (RetinaFace, HF pipelines, timm/local checkpoints) uses it automatically. |
| **Lazy loading (High)** | Classifiers used to load — meaning download, in the worst case — at process import time, so the server couldn't answer even `/api/health` until every model finished. `models/model_manager.py` is a thread-safe, lazy, double-checked-locking registry: the server now starts and answers instantly, with a background thread warming models up in parallel (verified: 10 concurrent threads racing for the same unloaded model triggered exactly 1 real load). |
| **Error handling (High)** | Raw exception text used to go straight into HTTP response bodies (info leak) and corrupted/invalid files incorrectly returned 500 instead of 400. `utils/error_handling.py` now logs full detail server-side and returns a safe, generic client message, with corrupted-input exception types correctly mapped to 400. |
| **Model Manager (Medium)** | `model.py` was a 791-line monolith. Split into `detectors/` (image/audio/text ensembles) + `models/model_manager.py` (the generic lazy-loading registry) — a future ONNX or `.pt` model is a new loader function registered with the manager, not a rewrite. `model.py` is kept as a backward-compat re-export shim. |
| **Batched inference (Medium)** | A multi-face group photo used to run each face through the full ensemble sequentially (N faces × M models = N×M calls). Now one call per model across all faces in the image (`classify_batch`). |
| **Metadata hard-evidence override — removed (Medium, explicit decision)** | The AI-tool-signature override that force-set a verdict to FAKE regardless of the model ensemble (bypassing the 10% weight cap) was removed. Metadata is now blended at exactly `metadata_soft_weight` (10%, hard-capped) with zero exceptions — matching the instruction verbatim rather than keeping the earlier judgment call. |
| **Heuristic-result labeling (Medium)** | The API now returns an explicit `is_heuristic` boolean per verdict. The frontend surfaces it persistently (not just a fading toast) — the confidence readout, detail line, and diagnostic chips all say "Heuristic Result" when a fallback estimate (not a real model) produced the number. |
| **In-memory result cache (Medium)** | An identical re-upload (by content hash) now returns the cached result instead of re-running the full pipeline. |
| **Rate limiting (Low)** | Simple per-IP sliding-window limiter on the `/api/detect/*` endpoints (not on static files or `/api/health`), no external dependency. |
| **Exposure-correction preprocessing (Low)** | Deliberately conservative: CLAHE-based correction is applied ONLY to crops that measure as clearly under/over-exposed. A normally-exposed crop is returned byte-identical — unconditionally "improving" every image's pixel statistics would shift them away from what the pretrained models actually learned on, which is as likely to hurt accuracy as help it. |

### Two real bugs this pass's own testing found (not hypothetical — reproduced, then fixed, then re-verified)

1. **Your locally fine-tuned checkpoint would have been silently unusable.** The batched ensemble path calls `.predict_batch()` uniformly on every member, but `LocalEfficientNetMember` (the class that lets `training/train_efficientnet.py`'s output plug into the live app) only implemented `.predict()`. The missing-method error was caught by the per-member try/except and logged as "inference failed, excluded" — meaning your own trained model, the one you'd trust most, would never have actually been used, with no visible error. Fixed and verified: single-image and batch predictions now match exactly.
2. **A `best_model.pt` could be produced without a checkpoint ever being saved.** `training/train_efficientnet.py` tracked "best validation accuracy" starting from `0.0` — if the very first epoch scored exactly `0.0%` (which happens with a randomly-initialized backbone, e.g. during a smoke test), the `>` comparison never fired and no checkpoint was ever written, while the final log line still claimed one existed. Fixed: tracking now starts from `-1`, and the final message is honest about whether a checkpoint actually exists.

---



Every "Detect" button calls a real backend endpoint and renders the
actual model/heuristic output. A few things are worth knowing before a
demo or a deploy:

- **Image**: full multi-face scan (group photos get a per-person
  breakdown), a 2-model pretrained ensemble with an offline heuristic
  fallback, plus EXIF metadata forensics. Webcam capture is a real
  `getUserMedia` feed with a genuine snapshot — not a decorative avatar.
- **Video**: samples 8 frames, runs each through the same image
  pipeline, aggregates by majority vote, shows a real per-frame gallery.
  The "Live Stream" button is intentionally inert (real RTSP ingestion is
  out of scope) and says so honestly rather than pretending.
- **Audio**: real spectral-feature extraction + classification, with a
  genuine mel-spectrogram rendered as evidence. Microphone recording uses
  a real `MediaRecorder`, not a fake toggle.
- **News/Text**: relabeled from the original mockup's "LLM Perplexity &
  Burstiness" (AI-authorship detection) to what the backend actually
  measures — clickbait/sourcing-pattern style forensics. Perplexity
  requires a real language model and wasn't in scope; showing fake
  perplexity numbers would have been worse than being upfront about what
  changed and why. This tab is explicitly weaker than the other three —
  see the caveat printed directly in its result panel.
- **Sample buttons**: Image's "Load Sample" fetches a real photo and
  analyzes it for real. Video/Audio's sample buttons are honest about not
  having a bundled sample in this build (no bundled media asset), rather
  than silently no-op'ing like the original mockup did.

## Run locally

**Prerequisites:** Python 3.10+

```bash
cd backend
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
python server.py
```

Open **http://localhost:8000** — that's it, one process serves everything.
(`server.py` auto-detects `../frontend` and mounts it; override with the
`FRONTEND_DIR` env var if you move things around.)

First run needs internet to download the pretrained models
(~2 image models + 1 audio model + 1 text model from Hugging Face). If
there's no internet, or a model is gated, every classifier transparently
falls back to its offline heuristic — the app still works, and the UI
labels which path produced each result rather than hiding it.

## Deploying for a hackathon

Any host that runs a Python web service works — pick whichever is fastest
for your judging window:

- **Render / Railway / Fly.io**: point the service at `backend/`,
  build command `pip install -r requirements.txt`, start command
  `uvicorn server:app --host 0.0.0.0 --port $PORT`.
- **Hugging Face Spaces (Docker SDK)**: add a `Dockerfile` in `backend/`
  that installs `requirements.txt` and runs the same `uvicorn` command —
  HF Spaces gives you free GPU-less hosting, which is enough for these
  model sizes.
- **A single VM (hackathon-provided cloud credits)**: `git clone`, install
  requirements, run behind `tmux`/`systemd` — no reverse proxy or CORS
  config needed since it's one process on one port.

Set `ALLOWED_ORIGINS` (comma-separated) if you ever split the frontend
onto a different domain than the API; it defaults to `*` for the
single-process setup above, where CORS doesn't come up at all.

## Honesty / privacy notes carried over from the original project

- Nothing uploaded is stored: every request writes to a temp file for the
  duration of that request only, deleted in a `finally` block win or lose.
- Every verdict states its `source` (`pretrained-model` vs
  `heuristic-fallback`) and its actual `reasons` — the "why this result"
  data is real, not decorative.
- The heuristics (frequency-domain analysis for images, spectral
  statistics for audio, writing-style patterns for text) are intentionally
  simple, offline-safe fallbacks — labeled as low-confidence and
  indicative-only wherever they're the active path, both in the API
  response and in the UI.

## What's not implemented (be upfront about this if asked in judging)

- No frame-count slider for video (hardcoded to 8 sampled frames) — easy
  to add, just wasn't wired to a UI control in this pass.
- No auth / rate limiting — fine for a hackathon demo, not for a public
  deploy with real traffic.
- Text credibility is a writing-style signal, explicitly not a
  fact-checker — see the caveat in that tab.
