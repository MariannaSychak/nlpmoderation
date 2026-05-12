
from __future__ import annotations

import logging
import sys
from datetime import datetime
from typing import Any


class ModerationLogger:
    
    _DATE_FMT = "%H:%M:%S"

    def __init__(self, name: str = "moderation", level: int = logging.INFO) -> None:
        self._logger = logging.getLogger(name)
        self._logger.setLevel(level)
        if not self._logger.handlers:
            handler = logging.StreamHandler(sys.stdout)
            handler.setLevel(level)
            formatter = logging.Formatter("%(message)s")
            handler.setFormatter(formatter)
            self._logger.addHandler(handler)

    def log_moderation(self, text: str, label: str, score: float, action: str) -> None:
        ts = datetime.now().strftime(self._DATE_FMT)
        safe_text = text.replace("\n", " ").strip()
        if len(safe_text) > 500:
            safe_text = safe_text[:497] + "..."
        line = f'[{ts}] "{safe_text}" -> {label} ({score:.4f}) -> {action}'
        self._logger.info(line)

    def info(self, msg: str, *args: Any, **kwargs: Any) -> None:
        self._logger.info(msg, *args, **kwargs)

    def warning(self, msg: str, *args: Any, **kwargs: Any) -> None:
        self._logger.warning(msg, *args, **kwargs)

    def error(self, msg: str, *args: Any, **kwargs: Any) -> None:
        self._logger.error(msg, *args, **kwargs)


default_moderation_logger = ModerationLogger()
