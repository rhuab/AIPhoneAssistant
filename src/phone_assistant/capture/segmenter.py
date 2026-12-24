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
        preroll_ms: int = 200,
    ) -> None:
        self._sample_rate = sample_rate
        self._segment_silence = int(sample_rate * segment_silence_ms / 1000)
        self._clause_silence = int(sample_rate * clause_silence_ms / 1000)
        self._partial_interval = int(sample_rate * partial_interval_ms / 1000) if partial_interval_ms > 0 else 0
        self._preroll_frames = int(sample_rate * preroll_ms / 1000)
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
        pending_from = 0
        for index, sample in enumerate(flat):
            self._frame_cursor += 1
            if abs(float(sample)) < 0.01:
                self._silence_frames += 1
            else:
                self._silence_frames = 0
                self._had_voice = True
                self._clause_emitted = False
            if not self._had_voice:
                continue
            if pending_from < index and self._buffer_len == 0 and self._frames_since_partial == 0:
                # Keep only a short preroll from the silence that preceded this utterance.
                self._append(flat[pending_from:index])
                self._trim_preroll()
                pending_from = index
            self._frames_since_partial += 1
            should_partial = (
                self._partial_interval > 0
                and self._silence_frames < int(self._sample_rate * 0.08)
                and self._frames_since_partial >= self._partial_interval
            )
            should_clause = (
                not self._clause_emitted
                and self._silence_frames >= self._clause_silence
                and self._silence_frames < self._segment_silence
            )
            should_cut = self._silence_frames >= self._segment_silence
            if not (should_partial or should_clause or should_cut):
                continue
            self._append(flat[pending_from : index + 1])
            pending_from = index + 1
            if should_partial:
                segment = self._snapshot()
                if segment is not None:
                    outputs.append((segment, True))
                    self._frames_since_partial = 0
            if should_clause:
                segment = self._snapshot()
                if segment is not None:
                    outputs.append((segment, True))
                    self._clause_emitted = True
                    self._frames_since_partial = 0
            if should_cut:
                segment = self._cut()
                if segment is not None:
                    outputs.append((segment, False))
        if pending_from < flat.size:
            self._append(flat[pending_from:])
            if not self._had_voice:
                self._trim_preroll()
        return outputs

    def _append(self, samples: np.ndarray) -> None:
        if samples.size == 0:
            return
        self._parts.append(np.asarray(samples, dtype=np.float32).reshape(-1))
        self._buffer_len += int(samples.size)

    def _trim_preroll(self) -> None:
        extra = self._buffer_len - self._preroll_frames
        if extra <= 0:
            return
        samples = self._samples()
        kept = np.array(samples[extra:], dtype=np.float32, copy=True)
        self._parts = [kept]
        self._buffer_len = int(kept.size)
        self._start_frame = self._frame_cursor - self._buffer_len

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
            self._reset_utterance()
            return None
        samples = np.array(self._samples(), dtype=np.float32, copy=True)
        segment = AudioSegment(samples=samples, start_frame=self._start_frame, end_frame=self._frame_cursor)
        self._reset_utterance()
        return segment

    def _reset_utterance(self) -> None:
        self._parts.clear()
        self._buffer_len = 0
        self._start_frame = self._frame_cursor
        self._silence_frames = 0
        self._had_voice = False
        self._clause_emitted = False
        self._frames_since_partial = 0
