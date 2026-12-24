from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(slots=True)
class AudioSegment:
    samples: np.ndarray
    start_frame: int
    end_frame: int


class AudioSegmenter:
    def __init__(
        self,
        sample_rate: int,
        segment_silence_ms: int,
        clause_silence_ms: int,
        partial_interval_ms: int = 0,
    ) -> None:
        self._sample_rate = sample_rate
        self._segment_silence = int(sample_rate * segment_silence_ms / 1000)
        self._clause_silence = int(sample_rate * clause_silence_ms / 1000)
        self._partial_interval = int(sample_rate * partial_interval_ms / 1000) if partial_interval_ms > 0 else 0
        self._parts: list[np.ndarray] = []
        self._buffer_len = 0
        self._silence_frames = 0
        self._start_frame = 0
        self._frame_cursor = 0
        self._had_voice = False
        self._clause_emitted = False
        self._frames_since_partial = 0

    def reset(self) -> None:
        self._parts.clear()
        self._buffer_len = 0
        self._silence_frames = 0
        self._start_frame = 0
        self._frame_cursor = 0
        self._had_voice = False
        self._clause_emitted = False
        self._frames_since_partial = 0

    def feed(self, chunk: np.ndarray) -> list[tuple[AudioSegment, bool]]:
        outputs: list[tuple[AudioSegment, bool]] = []
        flat = np.asarray(chunk, dtype=np.float32).reshape(-1)
        if flat.size == 0:
            return outputs
        self._parts.append(flat)
        self._buffer_len += int(flat.size)
        for sample in flat:
            self._frame_cursor += 1
            if abs(float(sample)) < 0.01:
                self._silence_frames += 1
            else:
                self._silence_frames = 0
                self._had_voice = True
                self._clause_emitted = False
            if self._had_voice:
                self._frames_since_partial += 1
            if (
                self._partial_interval > 0
                and self._had_voice
                and self._silence_frames < int(self._sample_rate * 0.08)
                and self._frames_since_partial >= self._partial_interval
            ):
                segment = self._snapshot()
                if segment is not None:
                    outputs.append((segment, True))
                    self._frames_since_partial = 0
            if (
                self._had_voice
                and not self._clause_emitted
                and self._silence_frames >= self._clause_silence
                and self._silence_frames < self._segment_silence
            ):
                segment = self._snapshot()
                if segment is not None:
                    outputs.append((segment, True))
                    self._clause_emitted = True
                    self._frames_since_partial = 0
            if self._had_voice and self._silence_frames >= self._segment_silence:
                segment = self._cut()
                if segment is not None:
                    outputs.append((segment, False))
        return outputs

    def _samples(self) -> np.ndarray:
        if not self._parts:
            return np.zeros(0, dtype=np.float32)
        if len(self._parts) == 1:
            return self._parts[0]
        merged = np.concatenate(self._parts)
        self._parts = [merged]
        return merged

    def _snapshot(self) -> AudioSegment | None:
        if self._buffer_len < self._sample_rate // 5:
            return None
        samples = np.array(self._samples(), dtype=np.float32, copy=True)
        return AudioSegment(samples=samples, start_frame=self._start_frame, end_frame=self._frame_cursor)

    def _cut(self) -> AudioSegment | None:
        if self._buffer_len < self._sample_rate // 5:
            return None
        samples = np.array(self._samples(), dtype=np.float32, copy=True)
        segment = AudioSegment(samples=samples, start_frame=self._start_frame, end_frame=self._frame_cursor)
        self._parts.clear()
        self._buffer_len = 0
        self._start_frame = self._frame_cursor
        self._silence_frames = 0
        self._had_voice = False
        self._clause_emitted = False
        self._frames_since_partial = 0
        return segment
