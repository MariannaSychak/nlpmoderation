from __future__ import annotations

import io
import json
import os
import zipfile
from pathlib import Path
from typing import Optional

import requests


class VoskService:
   

    DEFAULT_MODEL_URL = "https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip"
    DEFAULT_MODEL_DIRNAME = "vosk-model-small-en-us-0.15"

    def __init__(self, models_root: Path) -> None:
        self._models_root = models_root
        self._model_dir: Path = self._models_root / self.DEFAULT_MODEL_DIRNAME
        self._model = None

    def ensure_model(self) -> Path:
        self._models_root.mkdir(parents=True, exist_ok=True)
        if self._model_dir.is_dir():
            return self._model_dir

        resp = requests.get(self.DEFAULT_MODEL_URL, timeout=120)
        resp.raise_for_status()
        z = zipfile.ZipFile(io.BytesIO(resp.content))
        z.extractall(self._models_root)
        if not self._model_dir.is_dir():
            dirs = [p for p in self._models_root.iterdir() if p.is_dir()]
            if dirs:
                self._model_dir = dirs[0]
        return self._model_dir

    def _get_model(self):
        if self._model is None:
            from vosk import Model

            model_dir = self.ensure_model()
            self._model = Model(str(model_dir))
        return self._model

    def transcribe_wav_bytes(self, wav_bytes: bytes, sample_rate: int) -> str:
        from vosk import KaldiRecognizer

        model = self._get_model()
        rec = KaldiRecognizer(model, sample_rate)
        rec.SetWords(False)
        rec.AcceptWaveform(wav_bytes)
        j = json.loads(rec.FinalResult() or "{}")
        text = (j.get("text") or "").strip()
        if not text:
            raise RuntimeError("Empty transcription")
        return text

