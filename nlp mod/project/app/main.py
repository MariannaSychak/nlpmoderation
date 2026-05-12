
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ["PATH"] += r";C:\Users\0000\PyCharmMiscProject\ffmpeg-8.1-essentials_build\bin"

for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
from flask import Flask
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split

from app import config
from app.routes import bp as routes_bp, init_extensions
from models.toxicity_model import ToxicityModel
from models.vectorizer import Vectorizer
from services.moderation_service import ModerationService
from services.speech_service import SpeechService
from services.text_preprocessor import TextPreprocessor
from utils.logger import ModerationLogger


logger = ModerationLogger()


def _resolve_training_csv() -> Path:
    """Use only train.csv for proper model generalization."""
    if config.LEAN_CLEANED_TRAIN_CSV.is_file():
        return config.LEAN_CLEANED_TRAIN_CSV
    p = config.TRAIN_CSV
    if p.is_file():
        return p
    raise FileNotFoundError(
        f"Missing required Jigsaw `train.csv` at {config.TRAIN_CSV}. "
        "Place the Kaggle file there before starting the app."
    )


def _source_fingerprint(path: Path) -> dict:
    st = path.stat()
    return {"path": str(path.resolve()), "mtime": int(st.st_mtime), "size": int(st.st_size)}


def _read_manifest() -> dict | None:
    p = config.TRAINING_MANIFEST_PATH
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


def _artifacts_match_training_source(source: Path) -> bool:
    if not (config.MODEL_PATH.is_file() and config.VECTORIZER_PATH.is_file()):
        return False
    man = _read_manifest()
    if not man:
        return False
    fp = _source_fingerprint(source)
    try:
        same_path = Path(man.get("path", "")).resolve() == Path(fp["path"]).resolve()
    except OSError:
        same_path = False
    return (
        same_path
        and int(man.get("mtime", -1)) == fp["mtime"]
        and int(man.get("size", -1)) == fp["size"]
    )


def _prepare_balanced_frame(df: pd.DataFrame) -> pd.DataFrame:
    """
    Збалансована вибірка: приблизно порівну «будь-який токсичний лейбл» vs «усі нулі»,
    щоб модель не передбачала «завжди токсично» через перекіс класів у train.csv.
    """
    label_cols = list(config.DEFAULT_LABEL_COLUMNS)
    df = df.dropna(subset=["comment_text"]).copy()
    df["comment_text"] = df["comment_text"].astype(str)

    y_any = (df[label_cols].values > 0).any(axis=1)
    toxic_df = df[y_any]
    clean_df = df[~y_any]

    max_half = max(1, config.MAX_TRAIN_ROWS // 2)
    n = min(len(toxic_df), len(clean_df), max_half)
    if n < 30:
        cap = min(len(df), config.MAX_TRAIN_ROWS)
        return df.head(cap).reset_index(drop=True)

    toxic_s = toxic_df.sample(n=n, random_state=42)
    clean_s = clean_df.sample(n=n, random_state=42)
    out = pd.concat([toxic_s, clean_s], axis=0)
    return out.sample(frac=1.0, random_state=42).reset_index(drop=True)


def _load_training_frame(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    cols = set(df.columns)

    if {"text", "label"}.issubset(cols) and "comment_text" not in cols:
        df = df.rename(columns={"text": "comment_text"}).copy()
        df["toxic"] = df["label"].astype(int)
        df["__schema"] = "binary"
        for c in config.DEFAULT_LABEL_COLUMNS:
            if c not in df.columns:
                df[c] = 0
        return _prepare_balanced_frame(df)

    required = {"comment_text", *config.DEFAULT_LABEL_COLUMNS}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"CSV schema not supported. Expected Jigsaw columns {sorted(required)} "
            f"or binary columns ['text','label']. Missing: {sorted(missing)}"
        )
    return _prepare_balanced_frame(df)


def _choose_warn_threshold(y_true_any: np.ndarray, scores: np.ndarray) -> float:
    grid = np.linspace(0.2, 0.8, 61)
    best_t = 0.35
    best_f1 = -1.0
    for t in grid:
        pred = (scores >= t).astype(int)
        cur = f1_score(y_true_any, pred, zero_division=0)
        if cur > best_f1:
            best_f1 = cur
            best_t = float(t)
    return max(float(best_t), 0.35)


def _choose_block_threshold(y_true_any: np.ndarray, scores: np.ndarray, warn_t: float) -> float:
    grid = np.linspace(max(warn_t + 0.05, 0.45), 0.95, 51)
    best_t = max(warn_t + 0.2, 0.72)
    best_precision = -1.0
    for t in grid:
        pred = (scores >= t).astype(int)
        if pred.sum() == 0:
            continue
        precision = precision_score(y_true_any, pred, zero_division=0)
        recall = recall_score(y_true_any, pred, zero_division=0)
        if recall < 0.1:
            continue
        if precision > best_precision:
            best_precision = precision
            best_t = float(t)
    return max(float(best_t), max(warn_t + 0.05, 0.72))


def _evaluate_and_save_metrics(y_true: np.ndarray, proba: np.ndarray, warn_t: float, block_t: float) -> None:
    y_true_any = (y_true > 0).any(axis=1).astype(int)
    scores = np.max(proba, axis=1)
    y_pred_any = (scores >= warn_t).astype(int)
    cm = confusion_matrix(y_true_any, y_pred_any).tolist()
    metrics = {
        "f1_any_toxic": float(f1_score(y_true_any, y_pred_any, zero_division=0)),
        "precision_any_toxic": float(precision_score(y_true_any, y_pred_any, zero_division=0)),
        "recall_any_toxic": float(recall_score(y_true_any, y_pred_any, zero_division=0)),
        "roc_auc_any_toxic": float(roc_auc_score(y_true_any, scores)) if len(np.unique(y_true_any)) > 1 else 0.0,
        "warn_threshold": float(warn_t),
        "block_threshold": float(block_t),
        "confusion_matrix_any_toxic": cm,
    }
    config.METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")


def ensure_artifacts() -> None:
    """Навчає або перезавантажує модель, якщо немає артефактів або змінився train.csv."""
    if os.environ.get("FORCE_RETRAIN", "").strip() in ("1", "true", "yes"):
        for p in (
            config.MODEL_PATH,
            config.VECTORIZER_PATH,
            config.TRAINING_MANIFEST_PATH,
            config.THRESHOLDS_PATH,
            config.METRICS_PATH,
        ):
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass

    source = _resolve_training_csv()
    if _artifacts_match_training_source(source):
        return

    logger.info("Training model on %s (balanced, max ~%s rows) ...", source, config.MAX_TRAIN_ROWS)
    df = _load_training_frame(source)
    preprocessor = TextPreprocessor()
    corpus = [preprocessor.preprocess(t) for t in df["comment_text"].tolist()]
    if "__schema" in df.columns and (df["__schema"] == "binary").any():
        label_cols = ["toxic"]
    else:
        label_cols = list(config.DEFAULT_LABEL_COLUMNS)
    y = df[label_cols].values.astype(int)
    y_any = (y > 0).any(axis=1).astype(int)

    X_train_text, X_val_text, y_train, y_val = train_test_split(
        corpus,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y_any,
    )

    n_samples = len(X_train_text)
    max_features = 30_000 if n_samples > 4000 else 8000
    vectorizer = Vectorizer(max_features=max_features, ngram_range=(1, 2), min_df=2 if n_samples > 3000 else 1)
    X_train = vectorizer.fit_transform(X_train_text)
    X_val = vectorizer.transform(X_val_text)

    n_estimators = 500 if n_samples > 5000 else 250
    model = ToxicityModel(n_estimators=n_estimators, learning_rate=0.05, num_leaves=64, calibration_method="sigmoid")
    model.train(X_train, y_train, label_names=label_cols)
    proba_val = model.predict_proba(X_val)
    score_any = np.max(proba_val, axis=1)
    y_val_any = (y_val > 0).any(axis=1).astype(int)
    warn_t = _choose_warn_threshold(y_val_any, score_any)
    block_t = _choose_block_threshold(y_val_any, score_any, warn_t)

    vectorizer.save(config.VECTORIZER_PATH)
    model.save(config.MODEL_PATH)
    config.LABEL_NAMES_PATH.write_text(json.dumps(label_cols), encoding="utf-8")
    config.THRESHOLDS_PATH.write_text(
        json.dumps({"warn_low": float(warn_t), "warn_high": float(block_t)}, indent=2),
        encoding="utf-8",
    )
    _evaluate_and_save_metrics(y_val, proba_val, warn_t, block_t)

    fp = _source_fingerprint(source)
    fp["rows_used"] = int(len(df))
    config.TRAINING_MANIFEST_PATH.write_text(json.dumps(fp, indent=2), encoding="utf-8")

    logger.info("Saved vectorizer: %s", config.VECTORIZER_PATH)
    logger.info("Saved model: %s", config.MODEL_PATH)
    logger.info("Saved thresholds: clean<%.3f warn<=%.3f block>%.3f", warn_t, block_t, block_t)


def create_app() -> Flask:
    moderation = ModerationService(logger=logger, toxic_threshold=config.TOXIC_BLOCK_THRESHOLD)
    speech = SpeechService()

    app = Flask(
        __name__,
        template_folder=str(PROJECT_ROOT / "templates"),
        static_folder=str(PROJECT_ROOT / "static"),
    )
    app.config["SECRET_KEY"] = config.SECRET_KEY
    app.config["MAX_CONTENT_LENGTH"] = config.MAX_CONTENT_LENGTH

    init_extensions(moderation, speech)
    app.register_blueprint(routes_bp)

    return app


app = create_app()


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "8000")), debug=True)
