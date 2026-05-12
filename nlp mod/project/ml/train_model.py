from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

from app import config
from services.text_preprocessor import TextPreprocessor


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=str, default=str(config.DATA_DIR / "cleaned_train.csv"))
    args = ap.parse_args()

    path = Path(args.csv)
    if not path.is_file():
        raise SystemExit(f"Missing dataset: {path}. Run: python -m ml.prepare_dataset")

    df = pd.read_csv(path)
    if not {"text", "label"}.issubset(df.columns):
        raise SystemExit("Expected columns: text,label")

    df["text"] = df["text"].astype(str)
    y = df["label"].astype(int).values

    pre = TextPreprocessor()
    corpus = [pre.preprocess(t) for t in df["text"].tolist()]

    X_train_text, X_test_text, y_train, y_test = train_test_split(
        corpus,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    vec = TfidfVectorizer(max_features=15000, ngram_range=(1, 2), min_df=2, max_df=0.95, sublinear_tf=True)
    X_train = vec.fit_transform(X_train_text)
    X_test = vec.transform(X_test_text)

    model = LGBMClassifier(
        n_estimators=400,
        learning_rate=0.05,
        num_leaves=64,
        class_weight="balanced",
        objective="binary",
        n_jobs=-1,
        verbosity=-1,
        random_state=42,
    )
    model.fit(X_train, y_train)

    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)

    metrics = {
        "accuracy": float(accuracy_score(y_test, pred)),
        "precision": float(precision_score(y_test, pred, zero_division=0)),
        "recall": float(recall_score(y_test, pred, zero_division=0)),
        "f1": float(f1_score(y_test, pred, zero_division=0)),
        "rows": int(len(df)),
    }
    print(json.dumps(metrics, indent=2))

    config.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"vectorizer": vec, "preprocessor": pre, "schema": "binary"}, config.VECTORIZER_PATH)
    joblib.dump({"binary_model": model, "schema": "binary"}, config.MODEL_PATH)

    thresholds = {"warn_low": 0.35, "warn_high": 0.7}
    config.THRESHOLDS_PATH.write_text(json.dumps(thresholds, indent=2), encoding="utf-8")
    config.METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print("Saved:", config.VECTORIZER_PATH)
    print("Saved:", config.MODEL_PATH)


if __name__ == "__main__":
    main()

