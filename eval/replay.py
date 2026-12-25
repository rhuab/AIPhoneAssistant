from __future__ import annotations

import queue
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from phone_assistant.call.session import CallSession, _STOP
_SAMPLE_RATE = 16000
_DEFAULT_CHUNK_MS = 20


class _MonotonicClock(Protocol):
    def monotonic(self) -> float: ...
    def sleep(self, seconds: float) -> None: ...


class _RealClock:
    def monotonic(self) -> float:
        return time.monotonic()

    def sleep(self, seconds: float) -> None:
        time.sleep(seconds)


@dataclass(slots=True)
class ReplayResult:
    text: str
    first_partial_ms: float | None
    final_ms: float | None
    partial_count: int
    final_count: int
    asr_ms: float


class _ReplaySession(CallSession):
    """Eval-only: production _pipeline_loop / _new_segmenter, no mic or LLM."""

    def __init__(self, config: dict, transcriber: object, clock: _MonotonicClock) -> None:
        self._config = config
        self._audio_cfg = config["audio"]
        self._transcriber = transcriber
        self._clock = clock
        self._replay_t0 = 0.0
        self._audio_queue: queue.Queue[object] = queue.Queue()
        self._llm_queue: queue.Queue[object] = queue.Queue()
        self._pipeline_thread: threading.Thread | None = None
        self._pipeline_exc: Exception | None = None
        self._final_texts: list[str] = []
        self._first_partial_at_ms: float | None = None
        self._last_final_at_ms: float | None = None
        self.partial_count = 0
        self.final_count = 0
        self.asr_ms = 0.0

    def _replay_elapsed_ms(self) -> float:
        return (self._clock.monotonic() - self._replay_t0) * 1000.0

    def _process_segment(
        self,
        segment,
        is_clause: bool,
        llm_queue: queue.Queue[object] | None = None,
    ) -> None:
        if self._pipeline_exc is not None:
            return
        try:
            started = time.perf_counter()
            result = self._transcriber.transcribe(segment.samples, is_final=not is_clause)
            self.asr_ms += (time.perf_counter() - started) * 1000.0
        except Exception as exc:
            self._pipeline_exc = exc
            return
        if not result.text.strip():
            if not result.is_partial:
                self._last_final_at_ms = None
            return
        at_ms = self._replay_elapsed_ms()
        if result.is_partial:
            self.partial_count += 1
            if self._first_partial_at_ms is None:
                self._first_partial_at_ms = at_ms
        else:
            self.final_count += 1
            self._final_texts.append(result.text.strip())
            self._last_final_at_ms = at_ms


def _require_16k_mono(samples: np.ndarray, config: dict) -> np.ndarray:
    audio_cfg = config.get("audio", {})
    if int(audio_cfg.get("sample_rate", 0)) != _SAMPLE_RATE:
        raise ValueError(f"replay requires audio.sample_rate {_SAMPLE_RATE}")
    if int(audio_cfg.get("channels", 1)) != 1:
        raise ValueError("replay requires audio.channels 1")
    arr = np.asarray(samples)
    if arr.ndim == 2:
        if arr.shape[1] != 1:
            raise ValueError("replay requires mono samples")
        arr = arr[:, 0]
    elif arr.ndim != 1:
        raise ValueError("replay requires mono samples")
    return np.asarray(arr, dtype=np.float32).reshape(-1)


def _latency_after_mark(event_ms: float | None, mark_ms: int | None) -> float | None:
    if mark_ms is None or event_ms is None:
        return None
    delta = event_ms - float(mark_ms)
    return delta if delta >= 0 else None


def replay(
    samples: np.ndarray,
    config: dict,
    transcriber: object,
    *,
    speech_start_ms: int | None = None,
    speech_end_ms: int | None = None,
    clock: _MonotonicClock | None = None,
    chunk_ms: int = _DEFAULT_CHUNK_MS,
    _after_chunk: Callable[[queue.Queue[object]], None] | None = None,
) -> ReplayResult:
    """Feed 16 kHz mono audio through the live CallSession pipeline at real-time speed."""
    audio = _require_16k_mono(samples, config)
    audio_cfg = config["audio"]
    clock_impl = clock or _RealClock()
    session = _ReplaySession(config, transcriber, clock_impl)
    chunk_frames = max(1, int(_SAMPLE_RATE * chunk_ms / 1000))
    tail_frames = int(_SAMPLE_RATE * audio_cfg["segment_silence_ms"] / 1000)
    padded = np.concatenate([audio, np.zeros(tail_frames, dtype=np.float32)])

    segmenter = session._new_segmenter()
    session._replay_t0 = clock_impl.monotonic()
    session._pipeline_thread = threading.Thread(
        target=session._pipeline_loop,
        args=(session._audio_queue, session._llm_queue, segmenter),
        name="eval-replay-pipeline",
        daemon=True,
    )
    session._pipeline_thread.start()

    try:
        deadline = session._replay_t0
        pos = 0
        while pos < padded.size and session._pipeline_exc is None:
            chunk = padded[pos : pos + chunk_frames]
            pos += chunk.size
            deadline += chunk.size / _SAMPLE_RATE
            delay = deadline - clock_impl.monotonic()
            if delay > 0:
                clock_impl.sleep(delay)
            session._audio_queue.put(chunk)
            if _after_chunk is not None:
                _after_chunk(session._audio_queue)
    finally:
        session._audio_queue.put(_STOP)
        thread = session._pipeline_thread
        if thread is not None:
            thread.join()
        if session._pipeline_exc is not None:
            raise session._pipeline_exc

    final_at = session._last_final_at_ms
    return ReplayResult(
        text=" ".join(session._final_texts),
        first_partial_ms=_latency_after_mark(session._first_partial_at_ms, speech_start_ms),
        final_ms=_latency_after_mark(final_at, speech_end_ms),
        partial_count=session.partial_count,
        final_count=session.final_count,
        asr_ms=session.asr_ms,
    )