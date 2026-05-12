from __future__ import annotations

import os
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BACKEND_ROOT.parent

DATA_DIR = PROJECT_ROOT / "data"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts_fastapi"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_CSV = Path(os.environ.get("TRAIN_CSV", str(DATA_DIR / "train.csv")))

VECTORIZER_PATH = ARTIFACTS_DIR / "tfidf_vectorizer.joblib"
MODEL_PATH = ARTIFACTS_DIR / "toxicity_lgbm_calibrated.joblib"
THRESHOLDS_PATH = ARTIFACTS_DIR / "thresholds.json"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"
MANIFEST_PATH = ARTIFACTS_DIR / "training_manifest.json"

FORCE_RETRAIN = os.environ.get("FORCE_RETRAIN", "").strip().lower() in {"1", "true", "yes"}

LABEL_COLUMNS: tuple[str, ...] = (
    "toxic",
    "severe_toxic",
    "obscene",
    "threat",
    "insult",
    "identity_hate",
)

DEFAULT_WARN_LOW = float(os.environ.get("MOD_WARN_LOW", "0.35"))
DEFAULT_WARN_HIGH = float(os.environ.get("MOD_WARN_HIGH", "0.72"))

WHISPER_MODEL = os.environ.get("WHISPER_MODEL", "tiny")
STT_ENGINE = os.environ.get("STT_ENGINE", "whisper").lower()  # whisper|vosk
VOSK_MODEL_DIR = os.environ.get("VOSK_MODEL_DIR", "")

TTS_ENGINE = os.environ.get("TTS_ENGINE", "gtts").lower()  # gtts|none

MAX_UPLOAD_MB = int(os.environ.get("MAX_UPLOAD_MB", "25"))
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024

OPENBLAS_NUM_THREADS = os.environ.get("OPENBLAS_NUM_THREADS", "1")
MKL_NUM_THREADS = os.environ.get("MKL_NUM_THREADS", "1")
OMP_NUM_THREADS = os.environ.get("OMP_NUM_THREADS", "1")
NUMEXPR_NUM_THREADS = os.environ.get("NUMEXPR_NUM_THREADS", "1")

