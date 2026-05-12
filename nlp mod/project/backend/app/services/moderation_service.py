from __future__ import annotations

from backend.app.schemas import PredictResponse
from backend.app.services.voice_service import VoiceService
from backend.ml.inference import InferencePipeline


class ModerationService:
    def __init__(self, pipeline: InferencePipeline | None, voice_service: VoiceService) -> None:
        self._pipeline = pipeline
        self._voice = voice_service

    def _require_pipeline(self) -> InferencePipeline:
        if self._pipeline is None:
            raise RuntimeError(
                "ML artifacts not found. Train first: python -m backend.ml.train "
                "(expects data/train.csv and writes artifacts_fastapi/)."
            )
        return self._pipeline

    def moderate_text(self, text: str) -> PredictResponse:
        if text is None or not str(text).strip():
            raise ValueError("Empty text")
        out = self._require_pipeline().predict(str(text))
        return PredictResponse(**out)

    def moderate_audio_bytes(self, data: bytes, filename: str) -> PredictResponse:
        text = self._voice.transcribe_bytes(data, filename=filename)
        out = self._require_pipeline().predict(text)
        out["transcribed_text"] = text
        return PredictResponse(**out)

