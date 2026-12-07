# VoiceGuard AI — FYDP Full-Stack Application

Frontend and Python Flask backend for **Audio Deepfake Detection: A Hybrid CNN-LSTM Architecture for Human vs. Synthetic Voice Classification** (DIU CSE FYDP).

## Quick Start

From `g:\DIU\FYDP\voiceguard-app`:

```powershell
python backend/app.py
```

Then open [http://127.0.0.1:5000](http://127.0.0.1:5000) in your browser.

## Project Structure

- `frontend/` — Responsive Dark Forensic & Sky-Blue Light UI matching the Figma prototype (`index.html`, `styles.css`, `app.js`, `assets/icons/*.svg`).
- `backend/app.py` — Flask server serving the UI and `/api/health`, `/api/benchmarks`, `/api/samples`, and `/api/analyze`.
- `backend/thesis_pipeline.py` — Exact `extract_features` (`sr=16000`, `40` MFCC / Mel-Spectrogram, `200` frames), `build_cnn_baseline`, and `build_cnn_lstm_v2` definitions from `Phase-1/thesis.ipynb`.
- `backend/audio_utils.py` — Pure-Python `.wav` / `.flac` metadata parsing, 44-bar RMS waveform computation, and 6×20 Goertzel frequency energy matrix.
- `backend/models/` — Place your exported `.keras` / `.h5` trained model weights here.

## Connecting Live Trained Weights from Kaggle

Because `Phase-1/thesis.ipynb` trained models on Kaggle without exporting weight files locally (and Python 3.14 lacks TensorFlow/Librosa wheels), the backend starts in **Demo Simulation Mode** (while still computing real `.wav` waveforms and Goertzel frequency bands).

To switch automatically to **Live Keras Inference**:
1. Run `python backend/export_weights_kaggle.py` to view the 2-line Kaggle export snippet and save `hybrid_cnn_lstm.keras` and `baseline_cnn.keras` from your Kaggle notebook.
2. Place both `.keras` files into `backend/models/`.
3. Using Python 3.10–3.12, install `pip install -r backend/requirements.txt` and restart `python backend/app.py`.
