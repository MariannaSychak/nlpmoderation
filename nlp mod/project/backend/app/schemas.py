from __future__ import annotations

from typing import Any, Dict, Literal, Optional

from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    text: str = Field(min_length=1, max_length=5000)


class PredictResponse(BaseModel):
    text: str
    toxicity_score: float
    label: Literal["clean", "toxic", "very toxic"]
    action: Literal["allow", "warn", "block"]
    warn_low: float
    warn_high: float
    per_label_scores: Dict[str, float] = Field(default_factory=dict)
    transcribed_text: Optional[str] = None


class MetricsResponse(BaseModel):
    thresholds: Dict[str, float] = Field(default_factory=dict)
    metrics: Dict[str, Any] = Field(default_factory=dict)


class WSClientMessage(BaseModel):
    type: Literal["text", "ping"]
    payload: Optional[Dict[str, Any]] = None


class WSServerMessage(BaseModel):
    type: Literal["history", "message", "error", "pong"]
    payload: Dict[str, Any]

