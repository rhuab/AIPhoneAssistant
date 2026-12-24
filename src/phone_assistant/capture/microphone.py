from __future__ import annotations

from collections.abc import Callable

import numpy as np
import sounddevice as sd


AudioCallback = Callable[[np.ndarray, float], None]


class MicrophoneCapture:
    def __init__(self, sample_rate: int, channels: int, device: int | None = None) -> None:
        self._sample_rate = sample_rate
        self._channels = channels
        self._device = device
        self._stream: sd.InputStream | None = None
        self._callback: AudioCallback | None = None

    def start(self, callback: AudioCallback) -> None:
        self.stop()
        self._callback = callback

        def _handler(indata, _frames, _time, _status) -> None:  # noqa: ANN001
            chunk = indata.copy()
            level = float(np.sqrt(np.mean(chunk**2)))
            if self._callback:
                self._callback(chunk, level)

        self._stream = sd.InputStream(
            samplerate=self._sample_rate,
            channels=self._channels,
            dtype="float32",
            device=self._device,
            callback=_handler,
        )
        self._stream.start()

    def stop(self) -> None:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None