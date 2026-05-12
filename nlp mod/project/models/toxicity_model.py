
from __future__ import annotations

import warnings
from pathlib import Path
from typing import List, Optional, Sequence, Union

import joblib
import numpy as np
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import train_test_split


class ToxicityModel:
   

    def __init__(
        self,
        n_estimators: int = 200,
        learning_rate: float = 0.05,
        num_leaves: int = 31,
        random_state: int = 42,
        class_weight: Optional[str] = "balanced",
        calibration_method: str = "sigmoid",
    ) -> None:
        self._n_estimators = n_estimators
        self._learning_rate = learning_rate
        self._num_leaves = num_leaves
        self._random_state = random_state
        self._class_weight = class_weight
        self._calibration_method = calibration_method
        self._models: List[LGBMClassifier] = []
        self._calibrators: List[CalibratedClassifierCV | None] = []
        self._is_fitted = False
        self._label_names: List[str] = []

    @property
    def is_fitted(self) -> bool:
        return self._is_fitted

    @property
    def label_names(self) -> List[str]:
        return list(self._label_names)

    def train(self, X, y: np.ndarray, label_names: Optional[Sequence[str]] = None) -> "ToxicityModel":
        
        if y.ndim == 1:
            y = y.reshape(-1, 1)
        self._label_names = list(label_names) if label_names is not None else [f"label_{i}" for i in range(y.shape[1])]
        self._models = []
        self._calibrators = []

        for idx in range(y.shape[1]):
            target = y[:, idx].astype(int)
            model = LGBMClassifier(
                n_estimators=self._n_estimators,
                learning_rate=self._learning_rate,
                num_leaves=self._num_leaves,
                random_state=self._random_state + idx,
                class_weight=self._class_weight,
                objective="binary",
                n_jobs=-1,
                verbosity=-1,
            )

        
            if len(np.unique(target)) > 1 and len(target) >= 50:
                indices = np.arange(len(target))
                try:
                    train_idx, calib_idx = train_test_split(
                        indices,
                        test_size=0.2,
                        random_state=self._random_state + idx,
                        stratify=target,
                    )
                    model.fit(X[train_idx], target[train_idx])
                    calibrator = CalibratedClassifierCV(model, method=self._calibration_method, cv="prefit")
                    calibrator.fit(X[calib_idx], target[calib_idx])
                    self._calibrators.append(calibrator)
                except ValueError:
                    model.fit(X, target)
                    self._calibrators.append(None)
            else:
                model.fit(X, target)
                self._calibrators.append(None)

            self._models.append(model)

        self._is_fitted = True
        return self

    def predict(self, X) -> np.ndarray:
        if not self._is_fitted:
            raise RuntimeError("ToxicityModel is not fitted.")
        probs = self.predict_proba(X)
        return (probs >= 0.5).astype(int)

    def predict_proba(self, X) -> np.ndarray:
        
        if not self._is_fitted:
            raise RuntimeError("ToxicityModel is not fitted.")
        probs: List[np.ndarray] = []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=UserWarning)
            for model, calibrator in zip(self._models, self._calibrators):
                if calibrator is not None:
                    p = calibrator.predict_proba(X)[:, 1]
                else:
                    p = model.predict_proba(X)[:, 1]
                probs.append(p)
        return np.column_stack(probs)

    def save(self, path: Union[str, Path]) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "models": self._models,
                "calibrators": self._calibrators,
                "is_fitted": self._is_fitted,
                "label_names": self._label_names,
                "params": {
                    "n_estimators": self._n_estimators,
                    "learning_rate": self._learning_rate,
                    "num_leaves": self._num_leaves,
                    "random_state": self._random_state,
                    "class_weight": self._class_weight,
                    "calibration_method": self._calibration_method,
                },
            },
            path,
        )

    @classmethod
    def load(cls, path: Union[str, Path]) -> "ToxicityModel":
        path = Path(path)
        payload = joblib.load(path)
        params = payload.get("params", {})
        inst = cls(
            n_estimators=params.get("n_estimators", 200),
            learning_rate=params.get("learning_rate", 0.05),
            num_leaves=params.get("num_leaves", 31),
            random_state=params.get("random_state", 42),
            class_weight=params.get("class_weight", "balanced"),
            calibration_method=params.get("calibration_method", "sigmoid"),
        )
        inst._models = list(payload.get("models", []))
        inst._calibrators = list(payload.get("calibrators", []))
        if not inst._models and payload.get("model") is not None:
            legacy = payload["model"]
            inst._models = list(getattr(legacy, "estimators_", []))
            inst._calibrators = [None] * len(inst._models)
        inst._is_fitted = bool(payload.get("is_fitted", True))
        inst._label_names = list(payload.get("label_names", []))
        return inst
