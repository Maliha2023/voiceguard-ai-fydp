"""
VoiceGuard AI — Flask Backend API & Static Frontend Host.
Connects the VoiceGuard AI frontend with the Phase-I Audio Deepfake Detection pipeline (thesis.ipynb).
"""

from __future__ import annotations

import os
import sys
import tempfile
import time
from typing import Any

from urllib.parse import quote

from flask import Flask, Response, jsonify, request, send_from_directory
from werkzeug.utils import secure_filename

from audio_utils import (
    compute_spectrogram_grid,
    compute_waveform_bars,
    downsample_matrix_to_grid,
    read_flac_header,
    read_wav_samples,
    synthesize_demo_wav,
)
from thesis_pipeline import check_ml_environment, extract_features_librosa

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FRONTEND_DIR = os.path.abspath(os.path.join(BASE_DIR, "..", "frontend"))
FYDP_ROOT_DIR = os.path.abspath(os.path.join(BASE_DIR, "..", ".."))

REPORT_FILES = {
    "uiux-pdf": ("UI_UX_Design_Report_Audio_Deepfake_Detection.pdf", "application/pdf"),
    "uiux-docx": ("UI_UX_Design_Report_Audio_Deepfake_Detection.docx", "application/vnd.openxmlformats-officedocument.wordprocessingml.document"),
    "uiux-pptx": ("UI_UX_Presentation_Audio_Deepfake_Detection_v2.pptx", "application/vnd.openxmlformats-officedocument.presentationml.presentation"),
    "guidebook-pdf": ("FYDP_Guidebook_v2.1.pdf", "application/pdf"),
    "p1-report": ("Phase-1/Phase-I Progress Report [Audio Deepfake Detection].docx", "application/vnd.openxmlformats-officedocument.wordprocessingml.document"),
    "p1-slides": ("Phase-1/Phase-I Evaluation Slide [Audio Deepfake Detection].pptx", "application/vnd.openxmlformats-officedocument.presentationml.presentation"),
    "p1-notebook": ("Phase-1/thesis.ipynb", "application/x-ipynb+json"),
    "p1-dataset-pdf": ("Phase-1/Why This Dataset.pdf", "application/pdf"),
    "p2-report-docx": ("Phase-2/Updated FYDP Tamplate for [Summer 2025].docx", "application/vnd.openxmlformats-officedocument.wordprocessingml.document"),
    "p2-report-pdf": ("Phase-2/Updated FYDP Tamplate for [Summer 2025].docx.pdf", "application/pdf"),
    "p2-slides-pptx": ("Phase-2/Final-Defense Slide Template-PPT.pptx", "application/vnd.openxmlformats-officedocument.presentationml.presentation"),
    "p2-slides-pdf": ("Phase-2/Final-Defense Slide Template.pdf", "application/pdf"),
}

PHASE_DELIVERABLE_CATALOG = [
    {
        "phase_id": "title",
        "phase_name": "Title Defense",
        "folder": "Title",
        "description": "Proposal approval, problem identification & title defense deliverables (20 Marks).",
        "items": [],
    },
    {
        "phase_id": "phase1",
        "phase_name": "Phase-I (Completed)",
        "folder": "Phase-1",
        "description": "Progress report, evaluation slides, ASVspoof 2019 LA rationale & Keras notebook (30 Marks).",
        "items": [
            {"key": "p1-report", "title": "Phase-I Progress Report", "tag": "Report · DOCX"},
            {"key": "p1-slides", "title": "Phase-I Evaluation Slides", "tag": "Slides · PPTX"},
            {"key": "p1-notebook", "title": "Model Training Notebook (thesis.ipynb)", "tag": "Code · IPYNB"},
            {"key": "p1-dataset-pdf", "title": "Why This Dataset (ASVspoof 2019 LA)", "tag": "Doc · PDF"},
        ],
    },
    {
        "phase_id": "phase2",
        "phase_name": "Phase-II (Templates & Final Defense)",
        "folder": "Phase-2",
        "description": "Final thesis book templates and Final Defense presentation templates (50 Marks).",
        "items": [
            {"key": "p2-report-docx", "title": "Final FYDP Thesis Template", "tag": "Template · DOCX"},
            {"key": "p2-slides-pptx", "title": "Final-Defense Slide Template", "tag": "Slides · PPTX"},
        ],
    },
]

BATCH_PRESET_ROWS = [
    {"filename": "LA_E_1000147.flac", "source": "Neural TTS (A10) · Prototype Preset", "duration_sec": 3.24, "confidence": 96.8, "verdict": "SPOOF", "mode": "preset"},
    {"filename": "LA_E_2847102.flac", "source": "Human Speaker · Prototype Preset", "duration_sec": 2.80, "confidence": 98.2, "verdict": "BONAFIDE", "mode": "preset"},
    {"filename": "LA_E_3091824.flac", "source": "Voice Conversion (A14) · Prototype Preset", "duration_sec": 4.12, "confidence": 94.1, "verdict": "SPOOF", "mode": "preset"},
    {"filename": "LA_E_4112098.flac", "source": "Human Speaker · Prototype Preset", "duration_sec": 3.05, "confidence": 97.5, "verdict": "BONAFIDE", "mode": "preset"},
    {"filename": "LA_E_5290411.flac", "source": "Waveform Gen (A07) · Prototype Preset", "duration_sec": 2.45, "confidence": 95.6, "verdict": "SPOOF", "mode": "preset"},
    {"filename": "LA_E_6038192.flac", "source": "Human Speaker · Prototype Preset", "duration_sec": 3.60, "confidence": 99.1, "verdict": "BONAFIDE", "mode": "preset"},
]

app = Flask(__name__, static_folder=FRONTEND_DIR, static_url_path="")
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024  # 25 MB upload limit

# Exact Figma preset waveform & 6x20 Mel-Spectrogram patterns (from Figma node 10:43 / 18:67)
FIGMA_SPOOF_WAVEFORM = [
    16, 28, 46, 36, 56, 62, 42, 24, 50, 60, 44, 30, 20,
    54, 64, 46, 28, 38, 58, 48, 26, 20, 52, 62, 54, 34,
    22, 46, 56, 38, 18, 32, 54, 60, 40, 26, 48, 54, 36, 22, 40, 52, 30, 18,
]
FIGMA_SPOOF_GRID = [
    [0, 4, 3, 2, 1, 0, 0, 4, 3, 2, 1, 0, 0, 4, 3, 2, 1, 0, 0, 4],
    [2, 1, 0, 0, 4, 3, 2, 1, 0, 0, 4, 3, 2, 1, 0, 0, 4, 3, 2, 1],
    [0, 4, 3, 2, 1, 0, 0, 4, 3, 2, 1, 0, 0, 4, 3, 2, 1, 0, 0, 4],
    [2, 1, 0, 0, 4, 3, 5, 4, 3, 2, 5, 5, 5, 1, 0, 0, 4, 3, 2, 1],
    [0, 4, 3, 2, 1, 0, 2, 5, 5, 5, 4, 3, 2, 4, 3, 2, 1, 0, 0, 4],
    [2, 1, 0, 0, 4, 3, 5, 4, 3, 2, 5, 5, 5, 1, 0, 0, 4, 3, 2, 1],
]
FIGMA_BONAFIDE_WAVEFORM = [
    18, 26, 38, 44, 52, 46, 34, 24, 42, 54, 48, 32, 22,
    28, 44, 50, 38, 26, 36, 48, 40, 28, 22, 38, 52, 44,
    30, 24, 40, 50, 36, 22, 30, 46, 48, 34, 24, 36, 42, 28, 22, 30, 24, 18,
]
FIGMA_BONAFIDE_GRID = [
    [0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 0],
    [1, 1, 2, 2, 1, 1, 2, 2, 1, 1, 2, 1, 1, 2, 2, 1, 1, 2, 1, 0],
    [1, 2, 3, 2, 2, 1, 3, 3, 2, 1, 2, 2, 1, 2, 3, 2, 1, 2, 2, 1],
    [2, 3, 3, 3, 2, 2, 3, 3, 3, 2, 3, 2, 2, 3, 3, 2, 2, 3, 2, 1],
    [2, 2, 3, 2, 3, 2, 2, 3, 2, 3, 2, 3, 2, 2, 3, 3, 2, 2, 3, 2],
    [1, 2, 2, 3, 2, 1, 2, 2, 3, 2, 2, 2, 3, 2, 2, 2, 2, 1, 2, 1],
]

DEMO_SAMPLES = {
    "spoof_demo": {
        "id": "spoof_demo",
        "filename": "LA_E_1000147.flac",
        "label": "Synthetic TTS (ASVspoof Demo)",
        "sample_rate": 16000,
        "duration_sec": 3.24,
        "verdict": "SPOOF",
        "spoof_probability": 96.8,
        "sigmoid": 0.9682,
        "baseline_score": 89.4,
        "waveform_bars": FIGMA_SPOOF_WAVEFORM,
        "anomaly_range": [13, 25],
        "mel_grid": FIGMA_SPOOF_GRID,
        "mfcc_grid": [
            [1, 3, 2, 2, 1, 1, 2, 3, 2, 1, 2, 2, 1, 3, 2, 2, 1, 1, 2, 3],
            [2, 2, 1, 1, 3, 2, 3, 2, 1, 2, 4, 3, 3, 2, 1, 1, 3, 2, 2, 2],
            [1, 3, 2, 2, 2, 1, 3, 4, 3, 2, 4, 4, 3, 3, 2, 2, 2, 1, 2, 3],
            [2, 2, 1, 1, 3, 3, 4, 4, 3, 3, 5, 5, 4, 2, 1, 2, 3, 3, 2, 2],
            [1, 3, 2, 2, 2, 2, 3, 5, 4, 4, 4, 3, 3, 3, 2, 2, 2, 1, 2, 3],
            [2, 2, 1, 1, 3, 3, 4, 4, 3, 3, 4, 4, 4, 2, 1, 1, 3, 2, 2, 2],
        ],
        "wav_kind": "spoof",
    },
    "bonafide_demo": {
        "id": "bonafide_demo",
        "filename": "LA_T_1138215.flac",
        "label": "Human Speaker (ASVspoof Bonafide)",
        "sample_rate": 16000,
        "duration_sec": 3.45,
        "verdict": "BONAFIDE",
        "spoof_probability": 4.2,
        "sigmoid": 0.0421,
        "baseline_score": 11.6,
        "waveform_bars": FIGMA_BONAFIDE_WAVEFORM,
        "anomaly_range": None,
        "mel_grid": FIGMA_BONAFIDE_GRID,
        "mfcc_grid": [
            [0, 1, 1, 0, 1, 0, 1, 1, 0, 1, 1, 0, 1, 1, 0, 0, 1, 1, 0, 0],
            [1, 2, 2, 1, 1, 2, 2, 1, 1, 2, 2, 1, 1, 2, 1, 1, 2, 1, 1, 1],
            [2, 2, 3, 2, 2, 2, 3, 2, 2, 2, 3, 2, 2, 2, 2, 2, 2, 2, 2, 1],
            [2, 3, 3, 3, 2, 2, 3, 3, 2, 3, 3, 2, 2, 3, 3, 2, 2, 3, 2, 2],
            [2, 2, 3, 2, 3, 2, 3, 2, 2, 3, 2, 3, 2, 2, 3, 3, 2, 2, 3, 2],
            [1, 2, 2, 3, 2, 2, 2, 2, 3, 2, 2, 2, 3, 2, 2, 2, 2, 2, 2, 1],
        ],
        "wav_kind": "bonafide",
    },
}

# Lazy-loaded Keras models cache
_LOADED_MODELS: dict[str, Any] = {}


def _get_keras_models(env: dict[str, Any]) -> dict[str, Any]:
    if not env["live_ready"]:
        return {}
    import tensorflow as tf

    for key, path_key in (("hybrid", "hybrid_path"), ("baseline", "baseline_path")):
        path = env.get(path_key)
        if path and key not in _LOADED_MODELS:
            _LOADED_MODELS[key] = tf.keras.models.load_model(path)
    return _LOADED_MODELS


@app.route("/")
def serve_index():
    return send_from_directory(FRONTEND_DIR, "index.html")


@app.route("/api/health", methods=["GET"])
def api_health():
    env = check_ml_environment()
    return jsonify({
        "status": "ok",
        "python_version": sys.version.split()[0],
        "inference_mode": "live_keras_model" if env["live_ready"] else "demo_simulation",
        "libraries": env["libraries"],
        "models_found": {
            "hybrid_cnn_lstm": env["hybrid_weights"],
            "baseline_cnn": env["baseline_weights"],
        },
        "notice": (
            "Live TensorFlow/Keras models loaded from backend/models/."
            if env["live_ready"]
            else "Demo Simulation Mode (no .keras weights / TF in Python "
            + sys.version.split()[0]
            + "; real WAV parsing & Goertzel spectrum active)."
        ),
    })


@app.route("/api/benchmarks", methods=["GET"])
def api_benchmarks():
    """Return exact verified Phase-I notebook metrics alongside Phase-II evaluation plan."""
    return jsonify({
        "dataset": {
            "name": "ASVspoof 2019 Logical Access (LA)",
            "sample_rate_hz": 16000,
            "format": ".flac (lossless)",
            "total_train_utterances": 25380,
            "bonafide_count": 2580,
            "spoof_count": 22800,
            "balanced_1k": "1,000 Bonafide + 1,000 Spoof",
            "balanced_10k": "10,000 Bonafide (audiomentations) + 10,000 Spoof",
            "split": "70% Train / 15% Validation / 15% Test (Stratified)",
            "input_tensor_shape": [40, 200, 1],
            "augmentation": [
                "AddGaussianNoise (0.001 - 0.015, p=0.5)",
                "PitchShift (-2 to +2 semitones, p=0.5)",
                "TimeStretch (0.9x - 1.1x, p=0.3)",
            ],
        },
        "kpi_strip": [
            {
                "title": "Hybrid CNN-LSTM (10k+10k)",
                "value": "99.23%",
                "delta": "Verified in thesis.ipynb · Loss 0.0232",
                "status": "verified",
            },
            {
                "title": "Baseline 2D CNN (1k+1k)",
                "value": "94.00%",
                "delta": "Spatial Conv2D only · Loss 0.2662",
                "status": "verified",
            },
            {
                "title": "Equal Error Rate (EER)",
                "value": "Phase-II",
                "delta": "Scheduled (LA Eval · FoR · ASVspoof 2021)",
                "status": "planned",
            },
        ],
        "experiments": [
            {
                "model": "Baseline 2D CNN",
                "dataset": "1k + 1k Balanced (40-MFCC)",
                "epochs": 10,
                "regularization": "Dropout(0.3)",
                "test_accuracy": "94.00%",
                "test_loss": "0.2662",
                "source": "thesis.ipynb Cell 18",
            },
            {
                "model": "Hybrid CNN-LSTM v1",
                "dataset": "1k + 1k Balanced (40-MFCC)",
                "epochs": 10,
                "regularization": "Dropout(0.3)",
                "test_accuracy": "92.67%",
                "test_loss": "0.2542",
                "source": "thesis.ipynb Cell 21",
            },
            {
                "model": "Hybrid CNN-LSTM v2",
                "dataset": "1k + 1k Balanced (40-MFCC)",
                "epochs": 30,
                "regularization": "Dropout(0.3)",
                "test_accuracy": "92.00%",
                "test_loss": "0.4779",
                "source": "thesis.ipynb Cell 23",
            },
            {
                "model": "Hybrid CNN-LSTM v3 (Reg)",
                "dataset": "1k + 1k Balanced (40-MFCC)",
                "epochs": "30 (EarlyStop)",
                "regularization": "Conv 0.2, LSTM 0.3, Dense 0.5",
                "test_accuracy": "91.33%",
                "test_loss": "0.2553",
                "source": "thesis.ipynb Cell 25",
            },
            {
                "model": "Final Hybrid CNN-LSTM",
                "dataset": "10k + 10k Augmented",
                "epochs": "30 (EarlyStop)",
                "regularization": "Conv 0.2, LSTM 0.3, Dense 0.5",
                "test_accuracy": "99.23%",
                "test_loss": "0.0232",
                "source": "thesis.ipynb Cell 34 & 36",
            },
        ],
        "architecture_stages": [
            {
                "step": "1. Acoustic Feature Extraction",
                "code": "librosa.load(sr=16000) -> 40 MFCC & 40-band power_to_db Mel-Spec -> pad/trunc(200)",
                "shape": "(40, 200, 1)",
            },
            {
                "step": "2. Spatial Spectral Blocks",
                "code": "Conv2D(32, 3x3, relu) -> MaxPool(2x2) -> Dropout(0.2) -> Conv2D(64, 3x3, relu) -> MaxPool(2x2) -> Dropout(0.2)",
                "shape": "(8, 48, 64)",
            },
            {
                "step": "3. Temporal Sequence & Verdict",
                "code": "Reshape -> LSTM(64, dropout=0.3) -> Dense(64, relu) -> Dropout(0.5) -> Dense(1, sigmoid)",
                "shape": "p in [0, 1]",
            },
        ],
        "phase2_roadmap": [
            {"task": "EER, ROC-AUC & 2x2 Confusion Matrix", "eta": "01-27", "status": "Planned"},
            {"task": "40-MFCC vs. 40-band Mel-Spectrogram Ablation", "eta": "02-27", "status": "Planned"},
            {"task": "ASVspoof 2019 LA Eval Unseen Attack Testing", "eta": "03-27", "status": "Planned"},
            {"task": "Fake-or-Real (FoR) & ASVspoof 2021 Cross-Dataset", "eta": "04-27", "status": "Planned"},
        ],
    })


@app.route("/api/samples", methods=["GET"])
def api_samples():
    items = [
        {
            "id": s["id"],
            "filename": s["filename"],
            "label": s["label"],
            "duration_sec": s["duration_sec"],
            "sample_rate": s["sample_rate"],
            "audio_url": f"/api/samples/{s['id']}/audio",
        }
        for s in DEMO_SAMPLES.values()
    ]
    return jsonify({"samples": items})


@app.route("/api/samples/<sample_id>/audio", methods=["GET"])
def api_sample_audio(sample_id: str):
    sample = DEMO_SAMPLES.get(sample_id)
    if not sample:
        return jsonify({"error": "Unknown sample_id"}), 404
    wav_bytes = synthesize_demo_wav(kind=sample["wav_kind"], duration_sec=sample["duration_sec"], sr=16000)
    return Response(wav_bytes, mimetype="audio/wav")


@app.route("/api/analyze", methods=["POST"])
def api_analyze():
    t0 = time.perf_counter()
    env = check_ml_environment()
    payload = request.get_json(silent=True) if request.is_json else {}
    feature_type = (request.form.get("feature_type") or (payload or {}).get("feature_type")) or "mel"
    selected_model = (request.form.get("model") or (payload or {}).get("model")) or "hybrid"

    # Case A: Built-in sample preset analysis
    if request.is_json or (not request.files and request.form.get("sample_id")):
        sample_id = (payload or {}).get("sample_id") or request.form.get("sample_id") or "spoof_demo"
        sample = DEMO_SAMPLES.get(sample_id)
        if not sample:
            return jsonify({"error": f"Unknown sample_id: {sample_id}"}), 400

        # If live Keras models ARE present, run actual inference on synthesized audio!
        if env["live_ready"]:
            wav_bytes = synthesize_demo_wav(kind=sample["wav_kind"], duration_sec=sample["duration_sec"], sr=16000)
            res, code = _analyze_bytes(sample["filename"], wav_bytes, feature_type, selected_model, env, t0)
            if code == 200:
                res["audio_url"] = f"/api/samples/{sample_id}/audio"
            return jsonify(res), code

        latency_ms = max(12, int((time.perf_counter() - t0) * 1000) or 42)
        grid = sample["mfcc_grid"] if feature_type == "mfcc" else sample["mel_grid"]
        use_baseline = selected_model == "baseline"
        display_prob = sample["baseline_score"] if use_baseline else sample["spoof_probability"]
        display_sigmoid = round(display_prob / 100.0, 4) if use_baseline else sample["sigmoid"]
        return jsonify({
            "filename": sample["filename"],
            "sample_rate": sample["sample_rate"],
            "duration_sec": sample["duration_sec"],
            "model_name": "Baseline 2D CNN" if use_baseline else "Hybrid CNN-LSTM",
            "feature_type": feature_type,
            "input_shape": [40, 200, 1],
            "verdict": sample["verdict"],
            "spoof_probability": display_prob,
            "bonafide_probability": round(100.0 - display_prob, 1),
            "sigmoid": display_sigmoid,
            "baseline_score": sample["baseline_score"],
            "latency_ms": 28 if use_baseline else (42 if sample_id == "spoof_demo" else latency_ms),
            "waveform_bars": sample["waveform_bars"],
            "anomaly_range": sample["anomaly_range"],
            "spectrogram_grid": grid,
            "inference_mode": "demo_simulation",
            "audio_url": f"/api/samples/{sample_id}/audio",
            "mode_notice": "Demo Simulation: Showing Figma/notebook preset values because exported .keras weights are not yet in backend/models/.",
        })

    # Case B: Uploaded audio file (.wav or .flac)
    if "audio" not in request.files:
        return jsonify({"error": "No 'audio' file provided in request."}), 400

    file_storage = request.files["audio"]
    filename = secure_filename(file_storage.filename or "")
    if not filename:
        return jsonify({"error": "Uploaded file has an empty filename."}), 400

    ext = os.path.splitext(filename)[1].lower()
    if ext not in (".wav", ".flac"):
        return jsonify({"error": "Unsupported audio format. Please upload a .wav or .flac file (16 kHz recommended)."}), 400

    raw_bytes = file_storage.read()
    if not raw_bytes:
        return jsonify({"error": "Uploaded file is empty."}), 400

    res, code = _analyze_bytes(filename, raw_bytes, feature_type, selected_model, env, t0)
    return jsonify(res), code


@app.route("/api/batch-presets", methods=["GET"])
def api_batch_presets():
    return jsonify({"rows": BATCH_PRESET_ROWS})


@app.route("/api/batch-analyze", methods=["POST"])
def api_batch_analyze():
    files = request.files.getlist("audio")
    if not files:
        return jsonify({"error": "No audio files uploaded for batch analysis."}), 400

    env = check_ml_environment()
    feature_type = request.form.get("feature_type") or "mel"
    selected_model = request.form.get("model") or "hybrid"
    rows = []

    for fs in files[:20]:
        t0 = time.perf_counter()
        fname = secure_filename(fs.filename or "")
        if not fname:
            continue
        ext = os.path.splitext(fname)[1].lower()
        if ext not in (".wav", ".flac"):
            rows.append({
                "filename": fname,
                "source": "Unsupported Format",
                "duration_sec": 0.0,
                "confidence": 0.0,
                "verdict": "ERROR",
                "mode": "error",
            })
            continue
        raw_bytes = fs.read()
        res, code = _analyze_bytes(fname, raw_bytes, feature_type, selected_model, env, t0)
        if code != 200:
            rows.append({
                "filename": fname,
                "source": res.get("error", "Parse Error"),
                "duration_sec": 0.0,
                "confidence": 0.0,
                "verdict": "ERROR",
                "mode": "error",
            })
            continue
        prob = res["spoof_probability"] if res["verdict"] == "SPOOF" else round(100.0 - res["spoof_probability"], 1)
        rows.append({
            "filename": res["filename"],
            "source": f"Uploaded {ext.upper().lstrip('.')} ({res['sample_rate']} Hz)",
            "duration_sec": res["duration_sec"],
            "confidence": prob,
            "verdict": res["verdict"],
            "mode": res["inference_mode"],
        })

    return jsonify({"rows": rows, "inference_mode": "live_keras_model" if env["live_ready"] else "demo_simulation"})


def _format_size(num_bytes: int) -> str:
    if num_bytes >= 1024 * 1024:
        return f"{num_bytes / (1024 * 1024):.1f} MB"
    return f"{max(1, round(num_bytes / 1024))} KB"


@app.route("/api/deliverables", methods=["GET"])
def api_deliverables():
    """Return structured deliverables across Title, Phase-1, Phase-2, and UI/UX."""
    phases = []
    for phase in PHASE_DELIVERABLE_CATALOG:
        resolved_items = []
        if phase["phase_id"] == "title":
            title_dir = os.path.join(FYDP_ROOT_DIR, "Title")
            if os.path.isdir(title_dir):
                for fname in sorted(os.listdir(title_dir)):
                    fpath = os.path.join(title_dir, fname)
                    if os.path.isfile(fpath) and not fname.startswith(("~$", ".")):
                        ext = os.path.splitext(fname)[1].lstrip(".").upper() or "FILE"
                        resolved_items.append({
                            "key": f"title:{fname}",
                            "title": fname,
                            "tag": f"Title · {ext}",
                            "size": _format_size(os.path.getsize(fpath)),
                            "url": f"/api/reports/title-file?name={quote(fname)}",
                        })
        else:
            for item in phase["items"]:
                rel_path, _ = REPORT_FILES[item["key"]]
                full_path = os.path.join(FYDP_ROOT_DIR, rel_path)
                if os.path.isfile(full_path):
                    resolved_items.append({
                        **item,
                        "filename": os.path.basename(full_path),
                        "size": _format_size(os.path.getsize(full_path)),
                        "url": f"/api/reports/{item['key']}",
                    })

        phases.append({
            "phase_id": phase["phase_id"],
            "phase_name": phase["phase_name"],
            "folder": phase["folder"],
            "description": phase["description"],
            "empty_note": (
                "No files found in Title/ folder yet. Add Title Defense slides/report to g:/DIU/FYDP/Title to download them here."
                if phase["phase_id"] == "title" and not resolved_items
                else None
            ),
            "items": resolved_items,
        })
    return jsonify({"phases": phases})


@app.route("/api/reports/title-file", methods=["GET"])
def api_download_title_file():
    fname = request.args.get("name", "")
    safe_name = os.path.basename(fname)
    title_dir = os.path.realpath(os.path.join(FYDP_ROOT_DIR, "Title"))
    target = os.path.realpath(os.path.join(title_dir, safe_name))
    if not safe_name or safe_name.startswith(("~$", ".")) or not target.startswith(title_dir + os.sep) or not os.path.isfile(target):
        return jsonify({"error": "Title file not found."}), 404
    return send_from_directory(title_dir, safe_name, as_attachment=True)


@app.route("/api/reports/<report_type>", methods=["GET"])
def api_download_report(report_type: str):
    spec = REPORT_FILES.get(report_type)
    if not spec:
        return jsonify({"error": "Unknown report type."}), 404
    rel_path, mimetype = spec
    full_path = os.path.realpath(os.path.join(FYDP_ROOT_DIR, rel_path))
    root_real = os.path.realpath(FYDP_ROOT_DIR)
    if not full_path.startswith(root_real + os.sep) or not os.path.isfile(full_path):
        return jsonify({"error": f"Report file not found: {rel_path}"}), 404
    return send_from_directory(os.path.dirname(full_path), os.path.basename(full_path), as_attachment=True, mimetype=mimetype)


def _analyze_bytes(filename: str, raw_bytes: bytes, feature_type: str, selected_model: str, env: dict[str, Any], t0: float) -> tuple[dict[str, Any], int]:
    ext = os.path.splitext(filename)[1].lower()

    # Path 1: Live TensorFlow/Keras + Librosa execution (when dependencies and weights exist)
    if env["live_ready"]:
        import numpy as np

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = os.path.join(tmpdir, filename)
            with open(tmp_path, "wb") as f:
                f.write(raw_bytes)
            audio, sr, mfcc, mel_db = extract_features_librosa(tmp_path, sr=16000, n_mfcc=40, max_len=200)

        duration_sec = round(len(audio) / sr, 2) if sr else 0.0
        selected_feat = mfcc if feature_type == "mfcc" else mel_db
        x_in = selected_feat[np.newaxis, ..., np.newaxis]

        models = _get_keras_models(env)
        hybrid_model = models.get("hybrid")
        baseline_model = models.get("baseline")

        use_baseline = selected_model == "baseline" and baseline_model is not None
        primary_model = baseline_model if use_baseline else (hybrid_model or baseline_model)
        sigmoid = float(primary_model.predict(x_in, verbose=0)[0][0])
        baseline_prob = round(float(baseline_model.predict(x_in, verbose=0)[0][0]) * 100.0, 1) if baseline_model else None

        spoof_prob = round(sigmoid * 100.0, 1)
        verdict = "SPOOF" if sigmoid >= 0.5 else "BONAFIDE"
        waveform_bars = compute_waveform_bars(audio.tolist(), n_bars=44)
        grid = downsample_matrix_to_grid(selected_feat, rows=6, cols=20)
        latency_ms = max(1, int((time.perf_counter() - t0) * 1000))

        return {
            "filename": filename,
            "sample_rate": sr,
            "duration_sec": duration_sec,
            "model_name": "Baseline 2D CNN" if use_baseline else ("Hybrid CNN-LSTM" if hybrid_model else "Baseline 2D CNN"),
            "feature_type": feature_type,
            "input_shape": [40, 200, 1],
            "verdict": verdict,
            "spoof_probability": spoof_prob,
            "bonafide_probability": round(100.0 - spoof_prob, 1),
            "sigmoid": round(sigmoid, 4),
            "baseline_score": baseline_prob,
            "latency_ms": latency_ms,
            "waveform_bars": waveform_bars,
            "anomaly_range": [14, 26] if verdict == "SPOOF" else None,
            "spectrogram_grid": grid,
            "inference_mode": "live_keras_model",
            "mode_notice": "Live Inference: Prediction computed by exported TensorFlow/Keras weights from backend/models/.",
        }, 200

    # Path 2: Pure-Python signal inspection + Demo Simulation verdict (no TF/weights locally)
    if ext == ".wav":
        try:
            samples, sr, duration_sec = read_wav_samples(raw_bytes)
        except Exception as exc:
            return {"error": f"Could not parse WAV file: {exc}"}, 400
        waveform_bars = compute_waveform_bars(samples, n_bars=44)
        grid = compute_spectrogram_grid(samples, sr, rows=6, cols=20)
        high_band_energy = sum(grid[0]) + sum(grid[1])
        low_band_energy = sum(grid[4]) + sum(grid[5]) + 1
        ratio = high_band_energy / low_band_energy
        sim_sigmoid = max(0.08, min(0.94, round(0.32 + ratio * 0.35, 4)))
        verdict = "SPOOF" if sim_sigmoid >= 0.5 else "BONAFIDE"
        notice = (
            f"Real WAV waveform & Goertzel frequency bands computed ({sr} Hz, {duration_sec}s). "
            "Verdict score is simulated because TensorFlow/Librosa and exported .keras weights are not loaded locally."
        )
    else:
        flac_info = read_flac_header(raw_bytes)
        if not flac_info:
            return {"error": "Invalid FLAC file header."}, 400
        sr, duration_sec = flac_info
        waveform_bars = FIGMA_SPOOF_WAVEFORM
        grid = FIGMA_SPOOF_GRID
        sim_sigmoid = 0.9682
        verdict = "SPOOF"
        notice = (
            f"FLAC header parsed ({sr} Hz, {duration_sec}s). Full FLAC PCM decoding & ML scoring require "
            "librosa/soundfile + exported .keras weights in backend/models/ (showing fallback preview visualization)."
        )

    latency_ms = max(8, int((time.perf_counter() - t0) * 1000))
    use_baseline = selected_model == "baseline"
    base_prob = round(max(5.0, sim_sigmoid * 100.0 - 7.4), 1)
    prob = base_prob if use_baseline else round(sim_sigmoid * 100.0, 1)
    return {
        "filename": filename,
        "sample_rate": sr,
        "duration_sec": duration_sec,
        "model_name": "Baseline 2D CNN (Simulated)" if use_baseline else "Hybrid CNN-LSTM (Simulated)",
        "feature_type": feature_type,
        "input_shape": [40, 200, 1],
        "verdict": verdict,
        "spoof_probability": prob,
        "bonafide_probability": round(100.0 - prob, 1),
        "sigmoid": round(prob / 100.0, 4),
        "baseline_score": base_prob,
        "latency_ms": latency_ms,
        "waveform_bars": waveform_bars,
        "anomaly_range": [13, 25] if verdict == "SPOOF" else None,
        "spectrogram_grid": grid,
        "inference_mode": "demo_simulation",
        "mode_notice": notice,
    }, 200


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    host = os.environ.get("HOST", "0.0.0.0" if os.environ.get("PORT") else "127.0.0.1")
    print(f"Starting VoiceGuard AI on http://{host}:{port}")
    app.run(host=host, port=port, debug=False)
