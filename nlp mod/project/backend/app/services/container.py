from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from fastapi import FastAPI

from backend.app.services.chat_service import ChatService
from backend.app.services.metrics_service import MetricsService
from backend.app.services.moderation_service import ModerationService
from backend.app.services.voice_service import VoiceService


@dataclass
class ServiceContainer:
    moderation_service: ModerationService
    voice_service: VoiceService
    chat_service: ChatService
    metrics_service: MetricsService


_container: Optional[ServiceContainer] = None


def set_container(container: ServiceContainer) -> None:
    global _container
    _container = container


def get_container() -> ServiceContainer:
    if _container is None:
        raise RuntimeError("Service container not initialized.")
    return _container

