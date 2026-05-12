from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

from backend.app.schemas import MetricsResponse


class MetricsService:
    def __init__(self, thresholds_path: Path, metrics_path: Path, fallback: Dict[str, float]) -> None:
        self._thresholds_path = thresholds_path
        self._metrics_path = metrics_path
        self._fallback = fallback

    def get_metrics(self) -> MetricsResponse:
        thresholds: Dict[str, float] = dict(self._fallback)
        metrics: Dict[str, Any] = {}
        if self._thresholds_path.is_file():
            try:
                thresholds.update(json.loads(self._thresholds_path.read_text(encoding="utf-8")))
            except Exception:
                pass
        if self._metrics_path.is_file():
            try:
                metrics = json.loads(self._metrics_path.read_text(encoding="utf-8"))
            except Exception:
                metrics = {}
        return MetricsResponse(thresholds=thresholds, metrics=metrics)

