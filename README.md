<div align="center">

# 🎙️ VoiceGuard AI
### Audio Deepfake Detection: A Hybrid CNN-LSTM Architecture for Human vs. Synthetic Voice Classification

![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-Web%20API-0B0F19?style=for-the-badge&logo=flask&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow%20%2F%20Keras-Hybrid%20CNN--LSTM-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
![Dataset](https://img.shields.io/badge/Dataset-ASVspoof%202019%20LA-06B6D4?style=for-the-badge)
![DIU FYDP](https://img.shields.io/badge/DIU%20CSE-FYDP%20Research-6366F1?style=for-the-badge)

**Final Year Design Project (FYDP)** · Department of Computer Science and Engineering  
**Daffodil International University (DIU)**

[Interactive Figma Design](https://www.figma.com/design/TqjvVLotRpbsEWnS1K7tuN/Audio-Deepfake-Detection---UI-UX) · [Phase-I Notebook](Phase-1/thesis.ipynb) · [Full-Stack App Guide](voiceguard-app/README.md)

</div>

---

## 📌 Overview

**VoiceGuard AI** is a full-stack audio forensics research platform and interactive web dashboard developed for our FYDP at **Daffodil International University**. It pairs our **Phase-I TensorFlow/Keras Hybrid CNN-LSTM** acoustic classification research (`99.23%` test accuracy on balanced augmented ASVspoof 2019 LA) with an accessible, responsive web interface supporting **real-time microphone capture**, **browser tab / system audio recording**, **dual Bonafide vs. Spoof probability visualization**, and **structured FYDP phase deliverables**.

> [!NOTE]
> **Runtime Mode Transparency:** When deployed cleanly via `requirements.txt` without TensorFlow/Librosa or exported `.keras` weights in `voiceguard-app/backend/models/`, the web backend runs in **Demo Simulation Mode** — computing genuine `.wav` RMS waveforms and 6×20 Goertzel spectral bands while keeping prediction scores clearly labeled as simulated until trained `.keras` weights are attached.

---

## ✨ Key Dashboard Features

- **Real-Time & Cross-Tab Audio Capture (`Record Mic` & `Tab Audio`)**: Accessible from every view via the top header; captures raw microphone speech (echo cancellation off) or direct browser tab/system audio (`getDisplayMedia` + `MediaRecorder`), resampled in-browser to **16,000 Hz Mono 16-bit PCM WAV** with silence detection and instant playback.
- **Multi-Format Upload & Batch Scanning**: Supports `.wav`, `.flac`, `.mp3`, `.m4a`, `.ogg`, and `.webm` uploads with automatic browser-side conversion to `16 kHz Mono WAV`, plus multi-file batch inspection.
- **Dual Class Probability Breakdown**: Displays clear **Human (Bonafide) %** vs. **Synthetic (Spoof) %** metrics, a proportional two-tone split bar, sigmoid output (`Threshold: 0.50`), and Baseline 2D CNN comparison.
- **Interactive Signal Visualizations**: 44-bar RMS waveform with anomaly highlighting alongside a switchable **40-band Mel-Spectrogram / 40-MFCC** 6×20 energy heatmap.
- **Responsive Dark Forensic & Sky-Blue Light UI**: Adapts cleanly across desktops (`1440px+`), tablets (`<= 1024px` off-canvas drawer), and mobile screens (`375px+`).
- **FYDP Deliverables Hub (`Export Reports`)**: Direct downloads organized by **Title Defense**, **Phase-I**, and **Phase-II**, plus one-click Session Telemetry JSON and Batch Predictions CSV exports.

---

## 📊 Verified Phase-I Model Benchmarks (`Phase-1/thesis.ipynb`)

Evaluated on **ASVspoof 2019 Logical Access (LA)** (`16 kHz`, `(40, 200, 1)` feature tensor, stratified `70% Train / 15% Validation / 15% Test` split):

| Model Variant | Dataset Subset | Epochs | Regularization | Test Accuracy | Test Loss | Source |
| :--- | :--- | :---: | :--- | :---: | :---: | :--- |
| **Baseline 2D CNN** | 1k + 1k Balanced (40-MFCC) | 10 | `Dropout(0.3)` | **94.00%** | `0.2662` | `thesis.ipynb` Cell 18 |
| **Hybrid CNN-LSTM v1** | 1k + 1k Balanced (40-MFCC) | 10 | `Dropout(0.3)` | **92.67%** | `0.2542` | `thesis.ipynb` Cell 21 |
| **Hybrid CNN-LSTM v2** | 1k + 1k Balanced (40-MFCC) | 30 | `Dropout(0.3)` | **92.00%** | `0.4779` | `thesis.ipynb` Cell 23 |
| **Hybrid CNN-LSTM v3 (Reg)** | 1k + 1k Balanced (40-MFCC) | 30 (EarlyStop) | Conv `0.2`, LSTM `0.3`, Dense `0.5` | **91.33%** | `0.2553` | `thesis.ipynb` Cell 25 |
| **Final Hybrid CNN-LSTM** | **10k + 10k Augmented** | 30 (EarlyStop) | Conv `0.2`, LSTM `0.3`, Dense `0.5` | **99.23%** | **`0.0232`** | `thesis.ipynb` Cells 34 & 36 |

- **Data Balancing & Augmentation (`audiomentations`)**: `AddGaussianNoise (0.001–0.015, p=0.5)`, `PitchShift (±2 semitones, p=0.5)`, `TimeStretch (0.9x–1.1x, p=0.3)`.
- **Architecture Flow**: `(40, 200, 1)` → `Conv2D(32, 3x3)` + `MaxPool` + `Dropout(0.2)` → `Conv2D(64, 3x3)` + `MaxPool` + `Dropout(0.2)` → `Reshape` → `LSTM(64, dropout=0.3)` → `Dense(64, relu)` → `Dropout(0.5)` → `Dense(1, sigmoid)`.

---

## 🗂️ Repository Structure

```text
voiceguard-ai-fydp/
├── app.py                        # Root WSGI entrypoint for Render / Vercel / Gunicorn
├── requirements.txt              # Lightweight cloud web dependencies (Flask, Gunicorn)
├── Procfile                      # Process start definition for Gunicorn hosting
├── render.yaml                   # Render Blueprint specification (Python 3.12.8)
├── vercel.json                   # Vercel serverless bundle config
├── Title/                        # Title Defense folder (ready for proposal slides/docs)
├── Phase-1/                      # Phase-I notebook, progress report, slides & dataset rationale
├── Phase-2/                      # Phase-II thesis & final-defense templates
└── voiceguard-app/
    ├── README.md                 # Local execution & Kaggle weights guide
    ├── backend/
    │   ├── app.py                # Flask REST API & static frontend host
    │   ├── audio_utils.py        # Pure-Python WAV/FLAC parser, RMS bars & Goertzel heatmap
    │   ├── thesis_pipeline.py    # Notebook preprocessing & model builders
    │   ├── export_weights_kaggle.py
    │   ├── requirements.txt      # Full local ML dependencies (TensorFlow, Librosa, SoundFile)
    │   └── models/               # Drop exported .keras model weights here for live inference
    └── frontend/
        ├── index.html            # 5-screen responsive dashboard shell
        ├── styles.css            # Dark Forensic & Sky-Blue Light design tokens & breakpoints
        ├── app.js                # Audio capture (Mic/Tab WAV encoder), charts & API client
        └── assets/icons/         # Vector UI icons
```

---

## ⚙️ Backend API Endpoints

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Runtime diagnostics, dependency status, and active inference mode |
| `GET` | `/api/benchmarks` | Phase-I verified accuracies, architecture stages, and Phase-II roadmap |
| `GET` | `/api/samples` & `/api/samples/<id>/audio` | Synthesized 16 kHz spoof & bonafide demo audio streams |
| `POST` | `/api/analyze` | Single-clip inspection (JSON preset or `.wav`/`.flac` upload) returning waveform, spectrogram & `bonafide_probability` / `spoof_probability` |
| `GET` / `POST` | `/api/batch-presets` & `/api/batch-analyze` | Preset inference logs and multi-file batch scanner |
| `GET` | `/api/deliverables` & `/api/reports/<key>` | Phase deliverable catalog and secure file downloads |

---

## 🚀 Running Locally & Deploying

### 1. Run Locally (Windows / macOS / Linux)

```bash
git clone https://github.com/Maliha2023/voiceguard-ai-fydp.git
cd voiceguard-ai-fydp
pip install -r requirements.txt
python voiceguard-app/backend/app.py
```

Open **[http://127.0.0.1:5000](http://127.0.0.1:5000)** in Chrome or Edge (`127.0.0.1` grants secure-context permissions for **Record Mic** and **Tab Audio**).

### 2. Enable Real ML Inference with Kaggle Weights

1. In `Phase-1/thesis.ipynb` on Kaggle, save your trained models (see `voiceguard-app/backend/export_weights_kaggle.py`):
   ```python
   hybrid_model_big.save('/kaggle/working/hybrid_cnn_lstm.keras')
   cnn_model.save('/kaggle/working/baseline_cnn.keras')
   ```
2. Place both `.keras` files inside `voiceguard-app/backend/models/`.
3. On Python **3.10–3.12**, install ML packages and restart:
   ```bash
   pip install -r voiceguard-app/backend/requirements.txt
   python voiceguard-app/backend/app.py
   ```

### 3. Deploy Live from GitHub (Render / Vercel)

- **Render Blueprint**: Create a **New Blueprint** on Render connected to this repository (`Blueprint Path: render.yaml`).
- **Vercel**: Import this repository on Vercel (`vercel.json` and `app.py` are preconfigured).

---

## 🗺️ Phase-II Research Roadmap

- Quantitative evaluation using **Equal Error Rate (EER)**, **ROC-AUC**, and full **Confusion Matrix** on unseen attacks (**ASVspoof 2019 LA Eval**).
- Controlled **40-MFCC vs. 40-band Mel-Spectrogram** ablation study.
- **Cross-dataset** and real-world noise/codec robustness evaluation (**Fake-or-Real / FoR** and **ASVspoof 2021**).

---

## 👥 Research Team & Supervision

| Role | Name | Details |
| :--- | :--- | :--- |
| **Team Member** | **Nur E Zannat Maliha** | Student ID: `232-15-478` · Dept. of CSE, DIU |
| **Team Member** | **Marjana Sarkar** | Student ID: `232-15-395` · Dept. of CSE, DIU |
| **Supervisor** | **Md. Abbas Ali Khan** | Assistant Professor, Dept. of CSE, DIU |
| **Co-Supervisor** | **Ms. Samia Nawshin** | Assistant Professor, Dept. of CSE, DIU |
