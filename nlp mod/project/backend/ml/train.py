from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
import joblib

from backend.app import config
from backend.ml.preprocessing import TextPreprocessor


def _fingerprint(p: Path) -> dict:
    st = p.stat()
    return {"path": str(p.resolve()), "mtime": int(st.st_mtime), "size": int(st.st_size)}


def _balanced(df: pd.DataFrame, max_rows: int = 120000) -> pd.DataFrame:
    labels = list(config.LABEL_COLUMNS)
    df = df.dropna(subset=["comment_text"]).copy()
    y_any = (df[labels].fillna(0).values > 0).any(axis=1)
    tox = df[y_any]
    clean = df[~y_any]
    half = max_rows // 2
    n = min(len(tox), len(clean), half)
    tox_s = tox.sample(n=n, random_state=42)
    clean_s = clean.sample(n=n, random_state=42)
    out = pd.concat([tox_s, clean_s], axis=0).sample(frac=1.0, random_state=42).reset_index(drop=True)
    return out


def _choose_threshold(y_true: np.ndarray, scores: np.ndarray, lo: float, hi: float) -> float:
    grid = np.linspace(lo, hi, 101)
    best_t, best_f1 = float(lo), -1.0
    for t in grid:
        pred = (scores >= t).astype(int)
        cur = f1_score(y_true, pred, zero_division=0)
        if cur > best_f1:
            best_f1, best_t = cur, float(t)
    return best_t


def train() -> None:
    if not config.TRAIN_CSV.is_file():
        raise SystemExit(f"Missing train.csv at {config.TRAIN_CSV}")

    df = pd.read_csv(config.TRAIN_CSV)
    required = {"comment_text", *config.LABEL_COLUMNS}
    missing = required - set(df.columns)
    if missing:
        raise SystemExit(f"CSV missing columns: {sorted(missing)}")

    df = _balanced(df, max_rows=int(os.environ.get("MAX_TRAIN_ROWS", "120000")))
    pre = TextPreprocessor()
    texts = [pre.preprocess(t) for t in df["comment_text"].astype(str).tolist()]
    y = df[list(config.LABEL_COLUMNS)].values.astype(int)
    y_any = (y > 0).any(axis=1).astype(int)

    X_train_txt, X_val_txt, y_train, y_val = train_test_split(
        texts, y, test_size=0.2, random_state=42, stratify=y_any
    )

    vectorizer = TfidfVectorizer(
        max_features=int(os.environ.get("MAX_FEATURES", "60000")),
        ngram_range=(1, 2),
        min_df=int(os.environ.get("MIN_DF", "2")),
        max_df=0.95,
        sublinear_tf=True,
    )
    X_train = vectorizer.fit_transform(X_train_txt)
    X_val = vectorizer.transform(X_val_txt)

    models = []
    calibrators = []
    for i, name in enumerate(config.LABEL_COLUMNS):
        target = y_train[:, i].astype(int)
        base = LGBMClassifier(
            n_estimators=int(os.environ.get("N_ESTIMATORS", "800")),
            learning_rate=float(os.environ.get("LR", "0.05")),
            num_leaves=int(os.environ.get("NUM_LEAVES", "96")),
            subsample=0.9,
            colsample_bytree=0.9,
            reg_lambda=1.0,
            class_weight="balanced",
            random_state=42 + i,
            n_jobs=-1,
            verbosity=-1,
        )
        base.fit(X_train, target)
        cal = CalibratedClassifierCV(base, method="sigmoid", cv="prefit")
        # Guard: if label is too sparse, calibration can be unstable
        try:
            cal.fit(X_val, y_val[:, i].astype(int))
            calibrators.append(cal)
        except ValueError:
            calibrators.append(None)
        models.append(base)

    # Evaluate "any toxic" score = max calibrated probs
    proba_val = []
    for i in range(len(config.LABEL_COLUMNS)):
        if calibrators[i] is not None:
            p = calibrators[i].predict_proba(X_val)[:, 1]
        else:
            p = models[i].predict_proba(X_val)[:, 1]
        proba_val.append(p)
    proba_val = np.column_stack(proba_val)
    scores_any = np.max(proba_val, axis=1)
    y_val_any = (y_val > 0).any(axis=1).astype(int)

    warn_low = max(_choose_threshold(y_val_any, scores_any, 0.2, 0.8), 0.35)
    warn_high = max(_choose_threshold(y_val_any, scores_any, warn_low + 0.05, 0.95), 0.72)

    pred_any = (scores_any >= warn_low).astype(int)
    cm = confusion_matrix(y_val_any, pred_any).tolist()
    metrics = {
        "f1_any_toxic": float(f1_score(y_val_any, pred_any, zero_division=0)),
        "precision_any_toxic": float(precision_score(y_val_any, pred_any, zero_division=0)),
        "recall_any_toxic": float(recall_score(y_val_any, pred_any, zero_division=0)),
        "roc_auc_any_toxic": float(roc_auc_score(y_val_any, scores_any)) if len(np.unique(y_val_any)) > 1 else 0.0,
        "confusion_matrix_any_toxic": cm,
    }

    config.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"vectorizer": vectorizer, "preprocessor": pre}, config.VECTORIZER_PATH)
    joblib.dump(
        {
            "label_columns": list(config.LABEL_COLUMNS),
            "models": models,
            "calibrators": calibrators,
        },
        config.MODEL_PATH,
    )
    config.THRESHOLDS_PATH.write_text(json.dumps({"warn_low": warn_low, "warn_high": warn_high}, indent=2), encoding="utf-8")
    config.METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    manifest = _fingerprint(config.TRAIN_CSV)
    manifest["rows_used"] = int(len(df))
    config.MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("Saved:", config.VECTORIZER_PATH)
    print("Saved:", config.MODEL_PATH)
    print("Thresholds:", warn_low, warn_high)
    print("Metrics:", json.dumps(metrics, indent=2))


if __name__ == "__main__":
    train()

