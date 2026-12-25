from __future__ import annotations

import numpy as np
import pytest

import eval.replay as replay_mod
from eval.replay import replay
from phone_assistant.transcription.providers.base import AsrResult


def _sync_after_chunk(q: object) -> None:
    q.join()  # type: ignore[attr-defined]


class FakeClock:
    def __init__(self) -> None:
        self._t = 0.0

    def monotonic(self) -> float:
        return self._t

    def sleep(self, seconds: float) -> None:
        self._t += seconds


def _config(**audio_overrides: object) -> dict:
    audio = {
        "sample_rate": 16000,
        "channels": 1,
        "segment_silence_ms": 600,
        "clause_silence_ms": 350,
        "partial_interval_ms": 500,
    }
    audio.update(audio_overrides)
    return {"audio": audio}


def _voice(seconds: float, level: float = 0.2) -> np.ndarray:
    return np.full(int(16000 * seconds), level, dtype=np.float32)


def _silence(seconds: float) -> np.ndarray:
    return np.zeros(int(16000 * seconds), dtype=np.float32)


def test_rejects_non_16k_or_non_mono():
    class T:
        def transcribe(self, samples: np.ndarray, is_final: bool) -> AsrResult:
            return AsrResult(text="", words=[])

    with pytest.raises(ValueError, match="sample_rate"):
        replay(_voice(0.1), _config(sample_rate=48000), T(), clock=FakeClock())
    with pytest.raises(ValueError, match="mono"):
        stereo = np.stack([_voice(0.1), _voice(0.1)], axis=1)
        replay(stereo, _config(), T(), clock=FakeClock())


def test_clause_partial_at_750ms_and_final_at_600ms_after_speech_end():
    class T:
        def transcribe(self, samples: np.ndarray, is_final: bool) -> AsrResult:
            if float(np.sqrt(np.mean(samples**2))) < 0.01:
                return AsrResult(text="", words=[])
            if is_final:
                return AsrResult(text="final", words=[], is_partial=False)
            return AsrResult(text="part", words=[], is_partial=True)

    audio = np.concatenate([_voice(0.4), _silence(0.35), _silence(0.25)])
    out = replay(
        audio,
        _config(),
        T(),
        speech_start_ms=0,
        speech_end_ms=400,
        clock=FakeClock(),
        _after_chunk=_sync_after_chunk,
    )
    assert out.partial_count == 1
    assert out.final_count == 1
    assert out.text == "final"
    assert out.first_partial_ms == pytest.approx(760.0)
    assert out.final_ms == pytest.approx(600.0)


def test_empty_transcripts_produce_no_counts_or_latency():
    class T:
        def transcribe(self, samples: np.ndarray, is_final: bool) -> AsrResult:
            return AsrResult(text="", words=[])

    audio = np.concatenate([_voice(0.3), _silence(0.7)])
    out = replay(
        audio,
        _config(),
        T(),
        speech_start_ms=0,
        speech_end_ms=300,
        clock=FakeClock(),
        _after_chunk=_sync_after_chunk,
    )
    assert out.text == ""
    assert out.partial_count == 0
    assert out.final_count == 0
    assert out.first_partial_ms is None
    assert out.final_ms is None


def test_multi_segment_final_latency_uses_last_non_empty_final():
    class T:
        finals = 0

        def transcribe(self, samples: np.ndarray, is_final: bool) -> AsrResult:
            if float(np.sqrt(np.mean(samples**2))) < 0.01:
                return AsrResult(text="", words=[])
            if not is_final:
                return AsrResult(text="p", words=[], is_partial=True)
            self.finals += 1
            if self.finals == 2:
                return AsrResult(text="", words=[], is_partial=False)
            return AsrResult(text=f"f{self.finals}", words=[], is_partial=False)

    audio = np.concatenate([_voice(0.25), _silence(0.7), _voice(0.25), _silence(0.7)])
    speech_end_ms = 1200
    out = replay(
        audio,
        _config(),
        T(),
        speech_end_ms=speech_end_ms,
        clock=FakeClock(),
        _after_chunk=_sync_after_chunk,
    )
    assert out.text == "f1"
    assert out.final_count == 1
    assert out.final_ms is None

    class T2:
        finals = 0

        def transcribe(self, samples: np.ndarray, is_final: bool) -> AsrResult:
            if float(np.sqrt(np.mean(samples**2))) < 0.01:
                return AsrResult(text="", words=[])
            if not is_final:
                return AsrResult(text="p", words=[], is_partial=True)
            self.finals += 1
            return AsrResult(text=f"f{self.finals}", words=[], is_partial=False)

    out2 = replay(
        audio,
        _config(),
        T2(),
        speech_end_ms=speech_end_ms,
        clock=FakeClock(),
        _after_chunk=_sync_after_chunk,
    )
    assert out2.text == "f1 f2"
    assert out2.final_count == 2
    assert out2.final_ms == pytest.approx(600.0)


def test_transcriber_exception_propagates():
    class Boom:
        def transcribe(self, samples: np.ndarray, is_final: bool) -> AsrResult:
            raise RuntimeError("asr failed")

    with pytest.raises(RuntimeError, match="asr failed"):
        replay(
            _voice(0.2),
            _config(),
            Boom(),
            clock=FakeClock(),
            _after_chunk=_sync_after_chunk,
        )


def test_asr_ms_sums_per_call(monkeypatch):
    step = {"t": 0.0}

    def fake_perf_counter() -> float:
        step["t"] += 0.01
        return step["t"]

    monkeypatch.setattr(replay_mod.time, "perf_counter", fake_perf_counter)

    class T:
        def transcribe(self, samples: np.ndarray, is_final: bool) -> AsrResult:
            if float(np.sqrt(np.mean(samples**2))) < 0.01:
                return AsrResult(text="", words=[])
            return AsrResult(text="x", words=[], is_partial=not is_final)

    audio = np.concatenate([_voice(0.4), _silence(0.35), _silence(0.25)])
    out = replay_mod.replay(
        audio,
        _config(),
        T(),
        clock=FakeClock(),
        _after_chunk=_sync_after_chunk,
    )
    calls = out.partial_count + out.final_count
    assert calls == 2
    assert out.asr_ms == pytest.approx(20.0)