from __future__ import annotations

import os
import tempfile
from pathlib import Path


class VoiceService:
    """
    Speech-to-text wrapper (Whisper or Vosk).
    """

    def __init__(self, stt_engine: str = "whisper", whisper_model: str = "tiny") -> None:
        self._engine = stt_engine
        self._whisper_model_name = whisper_model
        self._whisper_model = None

    def _get_whisper(self):
        if self._whisper_model is None:
            import whisper

            self._whisper_model = whisper.load_model(self._whisper_model_name)
        return self._whisper_model

    def transcribe_bytes(self, data: bytes, filename: str) -> str:
        if not data or len(data) < 1024:
            raise ValueError("Audio is empty or too short")

        suffix = Path(filename).suffix or ".webm"
        fd, tmp = tempfile.mkstemp(suffix=suffix)
        os.close(fd)
        try:
            Path(tmp).write_bytes(data)
            if self._engine == "vosk":
                return self._transcribe_vosk(tmp)
            return self._transcribe_whisper(tmp)
        finally:
            try:
                Path(tmp).unlink(missing_ok=True)
            except OSError:
                pass

    def _transcribe_whisper(self, path: str) -> str:
        model = self._get_whisper()
        import whisper.audio

        wav = whisper.audio.load_audio(path)
        if wav.size < whisper.audio.SAMPLE_RATE // 5:
            raise ValueError("Audio too short for transcription")
        result = model.transcribe(
            path,
            fp16=False,
            language="en",
            temperature=0.0,
            condition_on_previous_text=False,
            verbose=False,
        )
        text = (result.get("text") or "").strip()
        if not text:
            raise RuntimeError("Empty transcription")
        return text

    def _transcribe_vosk(self, path: str) -> str:
        from backend.app import config

        if not config.VOSK_MODEL_DIR:
            raise RuntimeError("VOSK_MODEL_DIR not set")
        from vosk import Model, KaldiRecognizer
        import json
        import wave

        wf = wave.open(path, "rb")
        if wf.getnchannels() != 1:
            raise RuntimeError("Vosk expects mono WAV. Please upload WAV mono.")
        model = Model(config.VOSK_MODEL_DIR)
        rec = KaldiRecognizer(model, wf.getframerate())
        rec.SetWords(True)
        out_text = []
        while True:
            data = wf.readframes(4000)
            if len(data) == 0:
                break
            if rec.AcceptWaveform(data):
                j = json.loads(rec.Result())
                if j.get("text"):
                    out_text.append(j["text"])
        j = json.loads(rec.FinalResult())
        if j.get("text"):
            out_text.append(j["text"])
        text = " ".join(out_text).strip()
        if not text:
            raise RuntimeError("Empty transcription")
        return text

