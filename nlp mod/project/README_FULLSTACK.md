# Automated NLP-Based Moderation of Text and Voice Chat (FastAPI + WebSockets + React)

This is a **production-style** full-stack moderation system:

- **Backend**: FastAPI + WebSockets
- **ML**: TF-IDF (1–2 grams) + LightGBM per-label models + **Platt calibration**
- **Voice**: Whisper (default) or Vosk (optional) → same moderation pipeline
- **Frontend**: React + Tailwind (Discord-like UI)

## 0) Prereqs

- Python **3.11**
- Node.js **18+**
- **ffmpeg** on PATH (required for Whisper)

## 1) Train the model (required)

Place Kaggle Jigsaw `train.csv` at:

- `project/data/train.csv`

Then:

```powershell
cd "c:\Users\0000\PyCharmMiscProject\nlp mod\project"
python -m venv .venv_fastapi
.\.venv_fastapi\Scripts\activate
pip install -r backend\requirements.txt
python -m backend.ml.train
```

Artifacts are written to `artifacts_fastapi/`:

- TF-IDF vectorizer + preprocessor
- calibrated LightGBM models
- thresholds + metrics (confusion matrix, F1, etc.)

## 2) Run backend (FastAPI)

```powershell
cd "c:\Users\0000\PyCharmMiscProject\nlp mod\project"
.\.venv_fastapi\Scripts\activate
uvicorn backend.app.main:app --reload --port 8000
```

Endpoints:

- `POST /predict`
- `POST /voice`
- `GET /metrics`
- `WS /ws`

## 3) Run frontend (React + Tailwind)

```powershell
cd "c:\Users\0000\PyCharmMiscProject\nlp mod\project\frontend"
npm install
npm run dev
```

Open `http://127.0.0.1:5173`.

## Voice notes

- **Rec** uses the browser `MediaRecorder` API and uploads audio to `/voice`.
- Whisper handles decoding/resampling via ffmpeg.
- For Vosk: set `STT_ENGINE=vosk` and provide `VOSK_MODEL_DIR` (mono WAV is required).

