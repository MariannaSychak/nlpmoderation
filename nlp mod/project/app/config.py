
from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

DATA_DIR: Path = PROJECT_ROOT / "data"
ARTIFACTS_DIR: Path = PROJECT_ROOT / "artifacts"
SAMPLE_CSV: Path = DATA_DIR / "sample.csv"
TRAIN_CSV: Path = Path(os.environ.get("TRAIN_CSV", str(DATA_DIR / "train.csv")))
LEAN_CLEANED_TRAIN_CSV: Path = DATA_DIR / "cleaned_train.csv"
TRAINING_MANIFEST_PATH: Path = ARTIFACTS_DIR / "training_manifest.json"
VECTORIZER_PATH: Path = ARTIFACTS_DIR / "tfidf_vectorizer.joblib"
MODEL_PATH: Path = ARTIFACTS_DIR / "toxicity_lgbm.joblib"
LABEL_NAMES_PATH: Path = ARTIFACTS_DIR / "label_names.json"
THRESHOLDS_PATH: Path = ARTIFACTS_DIR / "thresholds.json"
METRICS_PATH: Path = ARTIFACTS_DIR / "metrics.json"

MAX_TRAIN_ROWS: int = int(os.environ.get("MAX_TRAIN_ROWS", "60000"))

ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

TOXIC_WARN_LOW: float = float(os.environ.get("MOD_WARN_LOW", "0.35"))
TOXIC_WARN_HIGH: float = float(os.environ.get("MOD_WARN_HIGH", "0.72"))

STRICT_TRAIN_MATCH_ONLY: bool = os.environ.get("STRICT_TRAIN_MATCH_ONLY", "false").strip().lower() in (
    "1",
    "true",
    "yes",
)

WHISPER_MODEL_NAME: str = os.environ.get("WHISPER_MODEL", "tiny")

TOXIC_MODEL_NAME: str = os.environ.get("TOXIC_MODEL_NAME", "unitary/toxic-bert")
TOXIC_BLOCK_THRESHOLD: float = float(os.environ.get("TOXIC_BLOCK_THRESHOLD", "0.5"))

SECRET_KEY: str = os.environ.get("SECRET_KEY", "dev-course-secret-change-in-production")
MAX_CONTENT_LENGTH: int = int(os.environ.get("MAX_UPLOAD_MB", "25")) * 1024 * 1024

DEFAULT_LABEL_COLUMNS: tuple[str, ...] = (
    "toxic",
    "severe_toxic",
    "obscene",
    "threat",
    "insult",
    "identity_hate",
)
