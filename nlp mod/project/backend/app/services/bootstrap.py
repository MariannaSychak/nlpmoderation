from __future__ import annotations

import json

from fastapi import FastAPI

from backend.app import config
from backend.app.services.chat_service import ChatService
from backend.app.services.container import ServiceContainer, set_container
from backend.app.services.metrics_service import MetricsService
from backend.app.services.moderation_service import ModerationService
from backend.app.services.voice_service import VoiceService
from backend.ml.inference import InferencePipeline


def bootstrap_services(app: FastAPI) -> None:
    """
    Initialize singletons: ML pipeline, voice, chat.
    Training is performed by `backend/ml/train.py` (not on server start).
    """
    pipeline = None
    try:
        pipeline = InferencePipeline.from_artifacts(
            vectorizer_path=config.VECTORIZER_PATH,
            model_path=config.MODEL_PATH,
            thresholds_path=config.THRESHOLDS_PATH,
            fallback_warn_low=config.DEFAULT_WARN_LOW,
            fallback_warn_high=config.DEFAULT_WARN_HIGH,
        )
    except RuntimeError:
        # Training has not been run yet. API will respond with 503 until artifacts exist.
        pipeline = None
    voice = VoiceService(stt_engine=config.STT_ENGINE, whisper_model=config.WHISPER_MODEL)
    moderation = ModerationService(pipeline=pipeline, voice_service=voice)
    chat = ChatService()
    metrics = MetricsService(
        thresholds_path=config.THRESHOLDS_PATH,
        metrics_path=config.METRICS_PATH,
        fallback={"warn_low": config.DEFAULT_WARN_LOW, "warn_high": config.DEFAULT_WARN_HIGH},
    )

    set_container(ServiceContainer(moderation_service=moderation, voice_service=voice, chat_service=chat, metrics_service=metrics))

