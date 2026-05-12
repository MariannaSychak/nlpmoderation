from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np

from backend.ml.preprocessing import TextPreprocessor


class InferencePipeline:
    def __init__(
        self,
        preprocessor: TextPreprocessor,
        vectorizer,
        label_columns: List[str],
        models: list,
        calibrators: list,
        warn_low: float,
        warn_high: float,
    ) -> None:
        self._pre = preprocessor
        self._vec = vectorizer
        self._labels = label_columns
        self._models = models
        self._cal = calibrators
        self._warn_low = float(warn_low)
        self._warn_high = float(warn_high)

    @classmethod
    def from_artifacts(
        cls,
        vectorizer_path: Path,
        model_path: Path,
        thresholds_path: Path,
        fallback_warn_low: float,
        fallback_warn_high: float,
    ) -> "InferencePipeline":
        if not vectorizer_path.is_file() or not model_path.is_file():
            raise RuntimeError(
                f"Missing ML artifacts. Train first:\n"
                f"  python -m backend.ml.train\n"
                f"Expected:\n  {vectorizer_path}\n  {model_path}"
            )
        vec_payload = joblib.load(vectorizer_path)
        pre = vec_payload.get("preprocessor") or TextPreprocessor()
        vec = vec_payload["vectorizer"]

        model_payload = joblib.load(model_path)
        labels = list(model_payload["label_columns"])
        models = list(model_payload["models"])
        calibrators = list(model_payload.get("calibrators") or [None] * len(models))

        warn_low, warn_high = float(fallback_warn_low), float(fallback_warn_high)
        if thresholds_path.is_file():
            try:
                t = json.loads(thresholds_path.read_text(encoding="utf-8"))
                warn_low = float(t.get("warn_low", warn_low))
                warn_high = float(t.get("warn_high", warn_high))
            except Exception:
                pass

        return cls(pre, vec, labels, models, calibrators, warn_low, warn_high)

    def _proba(self, X) -> np.ndarray:
        probs = []
        for model, cal in zip(self._models, self._cal):
            if cal is not None:
                p = cal.predict_proba(X)[:, 1]
            else:
                p = model.predict_proba(X)[:, 1]
            probs.append(p)
        return np.column_stack(probs)

    def predict(self, text: str) -> Dict[str, Any]:
        cleaned = self._pre.preprocess(text)
        X = self._vec.transform([cleaned])
        proba = self._proba(X)[0]
        score = float(np.clip(np.max(proba), 0.0, 1.0))

        if score < self._warn_low:
            label, action = "clean", "allow"
        elif score <= self._warn_high:
            label, action = "toxic", "warn"
        else:
            label, action = "very toxic", "block"

        per_label = {self._labels[i]: float(proba[i]) for i in range(len(self._labels))}
        return {
            "text": text,
            "toxicity_score": score,
            "label": label,
            "action": action,
            "warn_low": self._warn_low,
            "warn_high": self._warn_high,
            "per_label_scores": per_label,
        }

