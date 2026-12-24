from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf


class AudioRecorder:
    def __init__(self, directory: Path, sample_rate: int) -> None:
        self._directory = directory
        self._sample_rate = sample_rate
        self._path: Path | None = None
        self._file: sf.SoundFile | None = None

    def start(self, session_id: str) -> str:
        self.stop()
        self._directory.mkdir(parents=True, exist_ok=True)
        self._path = self._directory / f"{session_id}.wav"
        self._file = sf.SoundFile(
            self._path,
            mode="w",
            samplerate=self._sample_rate,
            channels=1,
            subtype="PCM_16",
        )
        return str(self._path)

    def write(self, chunk: np.ndarray) -> None:
        if self._file is None:
            return
        self._file.write(chunk.reshape(-1).astype(np.float32))

    def stop(self) -> str | None:
        if self._file is not None:
            self._file.flush()
            self._file.close()
            self._file = None
        if self._path is None:
            return None
        path = str(self._path)
        self._path = None
        return path
