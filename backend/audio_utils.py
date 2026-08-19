"""
audio_utils.py
---------------
Audio loading + mel-spectrogram generation for AuthentiScan (FR3, FR6).
Also exposes a few lightweight spectral features used by the offline
heuristic fallback classifier in model.py when no pretrained spoof
model can be loaded (FR7).
"""

from __future__ import annotations

from dataclasses import dataclass

import io
import numpy as np
import librosa
import librosa.display
import matplotlib

matplotlib.use("Agg")  # headless rendering — required for server/Spaces use
import matplotlib.pyplot as plt


SAMPLE_RATE = 16000  # standard rate for speech spoof-detection models


@dataclass
class AudioFeatures:
    y: np.ndarray                 # waveform
    sr: int                       # sample rate
    duration_sec: float
    mel_spec_db: np.ndarray       # log-mel spectrogram (for the classifier / heuristic)
    spectral_flatness: float      # mean spectral flatness (0=tonal, 1=noise-like)
    spectral_centroid: float      # mean spectral centroid (Hz)
    zero_crossing_rate: float
    high_freq_energy_ratio: float # fraction of energy above 4kHz — synthetic
                                   # speech vocoders often leave a distinctive
                                   # high-frequency signature here


def load_audio(path: str, sr: int = SAMPLE_RATE) -> tuple[np.ndarray, int]:
    """Load an audio file (wav/mp3/etc.) as mono float32 at `sr` Hz."""
    y, sr = librosa.load(path, sr=sr, mono=True)
    if y.size == 0:
        raise ValueError(f"Audio file at {path} contains no samples")
    return y, sr


def extract_features(path: str, sr: int = SAMPLE_RATE) -> AudioFeatures:
    """Load audio and compute a mel-spectrogram plus scalar features used
    by both the real classifier (as input) and the heuristic fallback."""
    y, sr = load_audio(path, sr=sr)
    duration_sec = float(len(y) / sr)

    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128, fmax=sr // 2)
    mel_db = librosa.power_to_db(mel, ref=np.max)

    flatness = float(np.mean(librosa.feature.spectral_flatness(y=y)))
    centroid = float(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)))
    zcr = float(np.mean(librosa.feature.zero_crossing_rate(y)))

    stft = np.abs(librosa.stft(y))
    freqs = librosa.fft_frequencies(sr=sr)
    high_mask = freqs >= 4000
    total_energy = float(np.sum(stft ** 2)) + 1e-9
    high_energy = float(np.sum(stft[high_mask, :] ** 2))
    high_freq_ratio = high_energy / total_energy

    return AudioFeatures(
        y=y,
        sr=sr,
        duration_sec=duration_sec,
        mel_spec_db=mel_db,
        spectral_flatness=flatness,
        spectral_centroid=centroid,
        zero_crossing_rate=zcr,
        high_freq_energy_ratio=high_freq_ratio,
    )


def render_spectrogram_image(features: AudioFeatures) -> np.ndarray:
    """Render the mel-spectrogram as an RGB image array for display in the
    UI (FR6 — visual evidence for audio verdicts)."""
    fig, ax = plt.subplots(figsize=(6, 3.2), dpi=150)
    img = librosa.display.specshow(
        features.mel_spec_db,
        sr=features.sr,
        x_axis="time",
        y_axis="mel",
        fmax=features.sr // 2,
        ax=ax,
        cmap="magma",
    )
    ax.set_title("Mel-spectrogram (evidence used for verdict)")
    fig.colorbar(img, ax=ax, format="%+2.0f dB")
    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    buf.seek(0)

    # Decode PNG bytes back into an RGB numpy array (keeps this module
    # dependency-light — no extra PIL round trip required by callers).
    import matplotlib.image as mpimg

    buf.seek(0)
    arr = mpimg.imread(buf, format="png")
    if arr.dtype != np.uint8:
        arr = (arr * 255).astype(np.uint8)
    if arr.shape[-1] == 4:
        arr = arr[:, :, :3]
    return arr
