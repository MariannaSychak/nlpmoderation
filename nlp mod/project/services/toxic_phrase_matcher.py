
from __future__ import annotations

from pathlib import Path

import pandas as pd

from app import config
from services.text_preprocessor import TextPreprocessor


class ToxicPhraseMatcher:

    def __init__(self, preprocessor: TextPreprocessor) -> None:
        self._preprocessor = preprocessor
        self._toxic_phrases: set[str] = set()

    def load_from_csv(self, csv_path: Path) -> int:
        if not csv_path.is_file():
            return 0
        df = pd.read_csv(csv_path)
        cols = set(df.columns)
        if {"text", "label"}.issubset(cols) and "comment_text" not in cols:
            df = df.rename(columns={"text": "comment_text"}).copy()
            df["toxic"] = df["label"].astype(int)
            labels = ["toxic"]
        else:
            required = {"comment_text", *config.DEFAULT_LABEL_COLUMNS}
            missing = required - cols
            if missing:
                raise ValueError(f"ToxicPhraseMatcher: CSV schema not supported, missing: {sorted(missing)}")
            labels = list(config.DEFAULT_LABEL_COLUMNS)

        toxic_mask = (df[labels].fillna(0).values > 0).any(axis=1)
        toxic_comments = df.loc[toxic_mask, "comment_text"].dropna().astype(str).tolist()

        phrases: set[str] = set()
        for text in toxic_comments:
            normalized = self._preprocessor.preprocess(text)
            if normalized:
                phrases.add(normalized)

        self._toxic_phrases = phrases
        return len(self._toxic_phrases)

    def is_known_toxic(self, raw_text: str) -> bool:
        normalized = self._preprocessor.preprocess(raw_text or "")
        if not normalized:
            return False
        return normalized in self._toxic_phrases

    @property
    def size(self) -> int:
        return len(self._toxic_phrases)

