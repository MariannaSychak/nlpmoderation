"""Model-based moderation service using a pretrained Transformer."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, Optional

import joblib

from app import config
from services.text_preprocessor import TextPreprocessor
from utils.logger import ModerationLogger


@dataclass
class ModerationResult:
    text: str
    toxicity_score: float
    label: str
    action: str
    warn_low: float
    warn_high: float
    per_label_scores: Optional[Dict[str, float]] = None

    def to_api_dict(self) -> Dict[str, Any]:
        return {
            "text": self.text,
            "toxicity_score": float(self.toxicity_score),
            "label": self.label,
            "action": self.action,
            "warn_low": float(self.warn_low),
            "warn_high": float(self.warn_high),
            "per_label_scores": self.per_label_scores or {},
        }


class _ToxicModelSingleton:
    """Loads HF model once and reuses across requests."""

    _classifier = None
    _load_error: Optional[Exception] = None

    @classmethod
    def get(cls):
        if cls._load_error is not None:
            raise RuntimeError(f"Transformer unavailable: {cls._load_error}")
        if cls._classifier is None:
            from transformers import pipeline

            try:
                cls._classifier = pipeline(
                    task="text-classification",
                    model=config.TOXIC_MODEL_NAME,
                    tokenizer=config.TOXIC_MODEL_NAME,
                    top_k=None,
                )
            except Exception as exc:  # cache failure / disk full / auth
                cls._load_error = exc
                raise
        return cls._classifier


class ModerationService:
    def __init__(
        self,
        logger: Optional[ModerationLogger] = None,
        toxic_threshold: float = config.TOXIC_BLOCK_THRESHOLD,
    ) -> None:
        self._logger = logger or ModerationLogger()
        self._threshold = float(toxic_threshold)
        self._fallback_preprocessor = TextPreprocessor()
        self._fallback_vectorizer = None
        self._fallback_model = None
        self._fallback_ready = False
        self._fallback_keywords = {
            "fuck",
            "fucker",
            "bitch",
            "idiot",
            "stupid",
            "hate you",
            "kill yourself",
            "kys",
            "retard",
            "bastard",
        }
        self._load_local_fallback()

    def _load_local_fallback(self) -> None:
        """
        Load locally trained LightGBM+TFIDF artifacts once.
        This is used when pretrained transformer is unavailable (e.g. low disk).
        """
        try:
            vec_payload = joblib.load(config.VECTORIZER_PATH)
            model_payload = joblib.load(config.MODEL_PATH)
            vectorizer = vec_payload.get("vectorizer")
            model = model_payload.get("binary_model")
            if vectorizer is not None and model is not None:
                self._fallback_vectorizer = vectorizer
                self._fallback_model = model
                self._fallback_ready = True
                self._logger.info("Loaded local LightGBM fallback model from artifacts.")
        except Exception as exc:
            self._fallback_ready = False
            self._logger.warning("Local fallback model unavailable: %s", exc)

    @staticmethod
    def _clean_text(text: str) -> str:
        t = (text or "").lower().strip()
        t = re.sub(r"\s+", " ", t)
        return t

    def _fallback_score(self, cleaned: str) -> float:
        if self._fallback_ready and self._fallback_vectorizer is not None and self._fallback_model is not None:
            try:
                processed = self._fallback_preprocessor.preprocess(cleaned)
                X = self._fallback_vectorizer.transform([processed])
                return float(self._fallback_model.predict_proba(X)[:, 1][0])
            except Exception as exc:
                self._logger.warning("Local fallback inference failed, using keywords: %s", exc)

        for kw in self._fallback_keywords:
            if kw in cleaned:
                return 0.9
        return 0.05

    @staticmethod
    def _extract_toxic_score(raw_outputs: list[dict]) -> tuple[float, Dict[str, float]]:
        """
        Normalize transformer output to a toxicity score.
        Supports labels like 'toxic', 'non-toxic', 'LABEL_0', etc.
        """
        per_label: Dict[str, float] = {}
        for item in raw_outputs:
            label = str(item.get("label", "")).lower()
            score = float(item.get("score", 0.0))
            per_label[label] = score

        for key in ("toxic", "toxicity", "label_1"):
            if key in per_label:
                return per_label[key], per_label
        for key in ("non-toxic", "non_toxic", "label_0", "clean"):
            if key in per_label:
                return 1.0 - per_label[key], per_label

        toxic_like = [v for k, v in per_label.items() if any(x in k for x in ("toxic", "insult", "hate", "obscene", "threat"))]
        if toxic_like:
            return max(toxic_like), per_label
        if per_label:
            return max(per_label.values()), per_label
        return 0.0, per_label

    def moderate(self, raw_text: str) -> ModerationResult:
        if raw_text is None or not str(raw_text).strip():
            raise ValueError("Input text is empty or invalid.")

        cleaned = self._clean_text(str(raw_text))
        score = 0.0
        per_label: Dict[str, float] = {}

        try:
            classifier = _ToxicModelSingleton.get()
            out = classifier(cleaned, truncation=True)
            raw_outputs = out[0] if out and isinstance(out[0], list) else out
            score, per_label = self._extract_toxic_score(raw_outputs)
        except Exception as exc:
            self._logger.warning("Transformer failed, using local fallback: %s", exc)
            score = self._fallback_score(cleaned)
            per_label = {"fallback_toxic_score": score}

        label = "toxic" if score >= self._threshold else "clean"
        action = "block" if score >= self._threshold else "allow"

        self._logger.info(
            '[moderation] original="%s" cleaned="%s" score=%.4f decision=%s',
            str(raw_text).replace("\n", " ")[:200],
            cleaned[:200],
            score,
            action,
        )

        return ModerationResult(
            text=str(raw_text),
            toxicity_score=float(score),
            label=label,
            action=action,
            warn_low=self._threshold,
            warn_high=self._threshold,
            per_label_scores=per_label,
        )
