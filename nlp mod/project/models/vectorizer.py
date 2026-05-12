
from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Optional, Union

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer


class Vectorizer:
   

    def __init__(
        self,
        max_features: int = 20_000,
        ngram_range: tuple[int, int] = (1, 2),
        min_df: int = 1,
        max_df: float = 0.95,
    ) -> None:
        self._vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            min_df=min_df,
            max_df=max_df,
            sublinear_tf=True,
        )
        self._is_fitted = False

    @property
    def is_fitted(self) -> bool:
        return self._is_fitted

    def fit(self, corpus: Iterable[str]) -> "Vectorizer":
        self._vectorizer.fit(corpus)
        self._is_fitted = True
        return self

    def transform(self, texts: Union[str, List[str], Iterable[str]]):
        if isinstance(texts, str):
            texts = [texts]
        return self._vectorizer.transform(texts)

    def fit_transform(self, corpus: Iterable[str]):
        X = self._vectorizer.fit_transform(corpus)
        self._is_fitted = True
        return X

    def save(self, path: Union[str, Path]) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"vectorizer": self._vectorizer, "is_fitted": self._is_fitted}, path)

    @classmethod
    def load(cls, path: Union[str, Path]) -> "Vectorizer":
        path = Path(path)
        payload = joblib.load(path)
        inst = cls()
        inst._vectorizer = payload["vectorizer"]
        inst._is_fitted = bool(payload.get("is_fitted", True))
        return inst
