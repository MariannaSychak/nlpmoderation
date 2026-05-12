
from __future__ import annotations

import json
from typing import Any

from flask import Blueprint, jsonify, render_template, request

from app import config
from services.moderation_service import ModerationService
from services.speech_service import SpeechService
from utils.logger import ModerationLogger

bp = Blueprint("routes", __name__)

_moderation: ModerationService | None = None
_speech: SpeechService | None = None
_logger = ModerationLogger()


def init_extensions(moderation: ModerationService, speech: SpeechService) -> None:
    """Inject shared services created in the app factory."""
    global _moderation, _speech
    _moderation = moderation
    _speech = speech


@bp.get("/")
def index() -> str:
    """Serve the Discord-like chat UI."""
    return render_template("index.html")


@bp.post("/predict")
def predict() -> Any:
    
    if _moderation is None:
        return jsonify({"error": "Moderation service not initialized."}), 500
    if not request.is_json:
        return jsonify({"error": "Expected application/json body."}), 400
    data = request.get_json(silent=True) or {}
    text = data.get("text")
    if text is None:
        return jsonify({"error": "Missing 'text' field."}), 400
    try:
        result = _moderation.moderate(str(text))
        return jsonify(result.to_api_dict())
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:  # pragma: no cover
        _logger.error("predict failed: %s", exc)
        return jsonify({"error": "Internal server error during prediction."}), 500


@bp.post("/voice")
def voice() -> Any:
    
    if _moderation is None or _speech is None:
        return jsonify({"error": "Services not initialized."}), 500
    if "audio" not in request.files:
        return jsonify({"error": "Missing file field 'audio'."}), 400
    audio = request.files["audio"]
    if audio.filename == "":
        return jsonify({"error": "Empty filename for 'audio'."}), 400
    try:
        try:
            audio.stream.seek(0)
        except (AttributeError, OSError):
            pass
        transcribed = _speech.transcribe(audio.stream)
        result = _moderation.moderate(transcribed)
        payload = result.to_api_dict()
        payload["transcribed_text"] = transcribed
        return jsonify(payload)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except RuntimeError as exc:
        return jsonify({"error": str(exc)}), 422
    except Exception as exc:  # pragma: no cover
        _logger.error("voice failed: %s", exc)
        return jsonify({"error": "Internal server error during voice moderation."}), 500


@bp.get("/health")
def health() -> Any:
    return jsonify({"status": "ok"})


@bp.get("/metrics")
def metrics() -> Any:
    if not config.METRICS_PATH.is_file():
        return jsonify({"error": "Metrics not available yet. Retrain model first."}), 404
    try:
        payload = json.loads(config.METRICS_PATH.read_text(encoding="utf-8"))
        return jsonify(payload)
    except (json.JSONDecodeError, OSError):
        return jsonify({"error": "Failed to read metrics artifact."}), 500
