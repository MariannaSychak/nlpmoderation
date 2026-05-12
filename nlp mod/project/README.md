# Automated NLP-Based Moderation of Text and Voice In-Game Chats

Course-style production layout for a **text + voice** moderation lab: **TF-IDF** features, **LightGBM** multi-label toxicity classification (Jigsaw-style labels), **NLTK** preprocessing, **OpenAI Whisper** for speech-to-text, and a **Flask** API with a **Discord-like** web UI.

## Features

- **Multi-label toxicity** (`toxic`, `severe_toxic`, `obscene`, `threat`, `insult`, `identity_hate`) with a single **0–1 severity score** (max probability across labels).
- **Moderation policy**: `< 0.3` clean/allow · `0.3–0.7` toxic/warn · `> 0.7` very toxic/block.
- **REST API**: `POST /predict` (JSON text) and `POST /voice` (multipart audio).
- **Structured logs** like: `[12:01:22] "..." -> toxic (0.8100) -> blocked` (ASCII arrows for Windows console compatibility).
- **First-run training**: if `artifacts/` is empty, the server trains a demo model on `data/sample.csv` (for full-scale work, use the Kaggle dataset in the notebook).

## Architecture

```text
project/
├── app/                 # Flask app + routing + configuration
├── models/              # TF-IDF vectorizer + LightGBM toxicity model (OOP)
├── services/            # Preprocessing, moderation orchestration, Whisper STT
├── utils/               # Logging helpers
├── static/ + templates/ # Discord-like UI + toxicity bars
├── data/                # sample.csv (Jigsaw-style schema)
├── notebooks/           # training.ipynb (full Jigsaw training template)
└── artifacts/           # created at runtime (vectorizer + model joblibs)
```

**Request flow (text)**

1. `TextPreprocessor` cleans the message.
2. `Vectorizer` applies TF-IDF.
3. `ToxicityModel.predict_proba` returns per-label probabilities.
4. `ModerationService` aggregates to a score and applies thresholds.

**Request flow (voice)**

1. `SpeechService.transcribe` runs Whisper on the uploaded audio.
2. The transcribed string goes through the same moderation pipeline as text.

## Setup

### 1) Python environment

Use Python **3.10+** (recommended **3.11**).

```powershell
cd "c:\Users\0000\PyCharmMiscProject\nlp mod\project"
python -m venv .venv
.\.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 2) Kaggle dataset (for real training)

Download the **Jigsaw Toxic Comment Classification** dataset from Kaggle and place `train.csv` somewhere on disk. The notebook expects a path like:

- `C:\data\jigsaw\train.csv` (adjust to your machine)

The bundled `data/sample.csv` is only a **small teaching subset** so the app can train quickly on first launch.

### 3) FFmpeg (required for Whisper)

Whisper relies on **ffmpeg** being available on your `PATH`.

- Windows: install ffmpeg via your package manager of choice and confirm `ffmpeg -version` works in PowerShell.

### 4) Whisper model size

Default is `tiny` (fast, coursework-friendly). Override with:

```powershell
$env:WHISPER_MODEL="base"
```

## Run the web app

From the `project` directory:

```powershell
python -m app.main
```

Open `http://127.0.0.1:8000` in a browser.

### Windows “one click” run (recommended)

If you keep getting `ModuleNotFoundError: No module named 'flask'`, you are running the **system Python** instead of the project’s `.venv`.

Use one of these:

- PowerShell:

```powershell
cd "c:\Users\0000\PyCharmMiscProject\nlp mod\project"
.\run.ps1
```

- CMD:

```bat
cd /d "c:\Users\0000\PyCharmMiscProject\nlp mod\project"
run.bat
```

### API examples

**Text**

```powershell
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d "{\"text\":\"You are amazing, great play!\"}"
```

**Voice**

```powershell
curl -X POST http://127.0.0.1:8000/voice -F "audio=@sample.wav"
```

## Notebook training (`notebooks/training.ipynb`)

The notebook demonstrates **end-to-end training** on the full Jigsaw CSV:

- identical preprocessing + TF-IDF + LightGBM multi-label setup as production code
- exports `artifacts/tfidf_vectorizer.joblib` and `artifacts/toxicity_lgbm.joblib`

After training, restart the Flask app to load the new artifacts.

## Notes on production hardening

- Replace Flask’s dev server with a production WSGI server (e.g., **gunicorn** on Linux or **waitress** on Windows).
- Add authentication/rate limits for public endpoints.
- Persist models in object storage with versioning and integrity checks.
