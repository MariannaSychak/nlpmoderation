"""
Speech-to-text using OpenAI Whisper (local inference).
"""
from __future__ import annotations

from pathlib import Path
from typing import BinaryIO, Optional, Union

from services.audio_processor import AudioProcessor
from services.vosk_service import VoskService


class SpeechService:
    

    def __init__(self, model_name: Optional[str] = None) -> None:
        from app import config

        self._model_name = model_name or config.WHISPER_MODEL_NAME
        self._model = None
        self._audio_processor = AudioProcessor()
        self._vosk = VoskService(models_root=config.ARTIFACTS_DIR / "vosk")

    def _get_model(self):
        if self._model is None:
            import whisper  

            self._model = whisper.load_model(self._model_name)
        return self._model

    def transcribe(self, audio_file: Union[str, Path, BinaryIO]) -> str:
        
        model = self._get_model()
        tmp_path: Optional[str] = None
        try:
            path = self._audio_processor.save_to_temp(audio_file)
            if path != str(audio_file):
                tmp_path = path
            self._audio_processor.validate_non_empty(path)

            if Path(path).suffix.lower() == ".wav":
                try:
                    import wave

                    with wave.open(path, "rb") as wf:
                        if wf.getnchannels() == 1 and wf.getsampwidth() in (2, 4):
                            sr = wf.getframerate()
                            wav_bytes = wf.readframes(wf.getnframes())
                            if len(wav_bytes) < sr * 2 // 5:
                                raise ValueError("Audio too short.")
                            return self._vosk.transcribe_wav_bytes(wav_bytes, sample_rate=sr)
                except Exception:
                    pass

            try:
                import whisper.audio

                wav = whisper.audio.load_audio(path)
                if wav.size < whisper.audio.SAMPLE_RATE // 5:
                    raise ValueError("Audio is too short for transcription.")
            except FileNotFoundError as exc:
                raise RuntimeError(
                    
                ) from exc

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
                raise RuntimeError("Transcription returned empty text.")
            return text
        except Exception as exc:  
            raise RuntimeError(f"Speech transcription failed: {exc}") from exc
        finally:
            if tmp_path and Path(tmp_path).is_file():
                try:
                    Path(tmp_path).unlink(missing_ok=True)
                except OSError:
                    pass
