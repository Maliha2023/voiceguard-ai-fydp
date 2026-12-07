"""
Exact model architectures and feature extraction definitions from Phase-1/thesis.ipynb.

When TensorFlow, Librosa, and NumPy are installed and exported .keras/.h5 weights
exist in backend/models/, this module runs genuine model inference.
"""

from __future__ import annotations

import os
from typing import Any

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
HYBRID_WEIGHT_CANDIDATES = ("hybrid_cnn_lstm.keras", "hybrid_cnn_lstm.h5", "hybrid_model_big.keras")
BASELINE_WEIGHT_CANDIDATES = ("baseline_cnn.keras", "baseline_cnn.h5", "cnn_model.keras")


def check_ml_environment() -> dict[str, Any]:
    """Inspect available Python ML dependencies and saved Keras weight files."""
    libs: dict[str, str | None] = {}
    for mod_name in ("tensorflow", "librosa", "numpy", "soundfile"):
        try:
            mod = __import__(mod_name)
            libs[mod_name] = getattr(mod, "__version__", "installed")
        except ImportError:
            libs[mod_name] = None

    os.makedirs(MODEL_DIR, exist_ok=True)
    hybrid_path = next(
        (os.path.join(MODEL_DIR, name) for name in HYBRID_WEIGHT_CANDIDATES if os.path.isfile(os.path.join(MODEL_DIR, name))),
        None,
    )
    baseline_path = next(
        (os.path.join(MODEL_DIR, name) for name in BASELINE_WEIGHT_CANDIDATES if os.path.isfile(os.path.join(MODEL_DIR, name))),
        None,
    )

    deps_ready = all(libs[k] is not None for k in ("tensorflow", "librosa", "numpy"))
    live_ready = deps_ready and (hybrid_path is not None or baseline_path is not None)

    return {
        "libraries": libs,
        "deps_ready": deps_ready,
        "hybrid_weights": os.path.basename(hybrid_path) if hybrid_path else None,
        "baseline_weights": os.path.basename(baseline_path) if baseline_path else None,
        "hybrid_path": hybrid_path,
        "baseline_path": baseline_path,
        "live_ready": live_ready,
    }


def build_cnn_baseline(input_shape=(40, 200, 1)):
    """Exact Baseline 2D CNN architecture from Phase-1/thesis.ipynb (Cell 16)."""
    from tensorflow.keras import layers, models

    model = models.Sequential([
        layers.Conv2D(32, (3, 3), activation="relu", input_shape=input_shape),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model


def build_cnn_lstm_v2(input_shape=(40, 200, 1)):
    """Exact regularized Hybrid CNN-LSTM architecture from Phase-1/thesis.ipynb (Cell 24)."""
    from tensorflow.keras import layers, models

    inputs = layers.Input(shape=input_shape)
    x = layers.Conv2D(32, (3, 3), activation="relu")(inputs)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.2)(x)
    x = layers.Conv2D(64, (3, 3), activation="relu")(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.2)(x)

    shape = x.shape
    x = layers.Reshape((shape[1], shape[2] * shape[3]))(x)

    x = layers.LSTM(64, return_sequences=False, dropout=0.3)(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)

    model = models.Model(inputs, outputs)
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model


def extract_features_librosa(filepath: str, sr: int = 16000, n_mfcc: int = 40, max_len: int = 200):
    """Exact feature extraction from Phase-1/thesis.ipynb (Cell 12)."""
    import librosa
    import numpy as np

    audio, loaded_sr = librosa.load(filepath, sr=sr)
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=n_mfcc)
    mel_spec = librosa.feature.melspectrogram(y=audio, sr=sr, n_mels=n_mfcc)
    mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)

    def pad_trunc(feat):
        if feat.shape[1] < max_len:
            return np.pad(feat, ((0, 0), (0, max_len - feat.shape[1])), mode="constant")
        return feat[:, :max_len]

    return audio, loaded_sr, pad_trunc(mfcc), pad_trunc(mel_spec_db)
