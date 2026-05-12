
from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import BinaryIO, Union


class AudioProcessor:

    def save_to_temp(self, audio_file: Union[str, Path, BinaryIO]) -> str:
        if hasattr(audio_file, "read"):
            suffix = Path(getattr(audio_file, "name", "") or ".webm").suffix or ".wav"
            fd, tmp_path = tempfile.mkstemp(suffix=suffix)
            os.close(fd)
            with open(tmp_path, "wb") as out:
                chunk = audio_file.read(1024 * 1024)
                while chunk:
                    out.write(chunk)
                    chunk = audio_file.read(1024 * 1024)
            return tmp_path

        path = str(audio_file)
        if not Path(path).is_file():
            raise ValueError("Audio path does not exist.")
        return path

    def validate_non_empty(self, path: Union[str, Path], min_bytes: int = 1024) -> None:
        size = Path(path).stat().st_size
        if size < min_bytes:
            raise ValueError("Audio is empty or too short.")

