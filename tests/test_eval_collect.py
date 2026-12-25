from __future__ import annotations

import json
import threading
from pathlib import Path

import numpy as np
import pytest
import sounddevice as sd
import soundfile as sf

from eval import collect


def _phone20_manifest_line(sample_id: str, *, audio: str | None = None) -> str:
    return json.dumps(
        {
            "id": sample_id,
            "accent": "en-IN",
            "condition": "speakerphone",
            "reference": "Can you walk me through your most recent project?",
            "audio": audio or f"{sample_id}.wav",
            "speech_start_ms": None,
            "speech_end_ms": None,
        }
    )


class _FakeStream:
    """Mimics sounddevice: ``__enter__`` starts capture; callbacks may run while stdin blocks."""

    def __init__(self, *, callback, on_start=None, **_kwargs) -> None:
        self._callback = callback
        self._on_start = on_start
        self.entered = False

    def __enter__(self):
        self.entered = True
        if self._on_start is not None:
            self._on_start(self._callback)
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        return False


def test_init_writes_manifest_without_overwrite(tmp_path: Path):
    samples = tmp_path / "phone20"
    collect.cmd_init(samples)
    manifest = samples / "manifest.jsonl"
    assert manifest.is_file()
    template_lines = [
        line for line in collect._TEMPLATE.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    assert manifest.read_text(encoding="utf-8") == collect._TEMPLATE.read_text(encoding="utf-8")
    assert len(template_lines) == 20

    with pytest.raises(ValueError, match="refusing to overwrite"):
        collect.cmd_init(samples)


def test_main_init_error_exits_cleanly(tmp_path: Path, capsys):
    samples = tmp_path / "phone20"
    collect.cmd_init(samples)
    with pytest.raises(SystemExit) as exc:
        collect.main(["--init", "--samples-dir", str(samples)])
    assert exc.value.code == 2
    assert "refusing to overwrite" in capsys.readouterr().err


def test_init_and_record_refuse_overwrite_audio(tmp_path: Path):
    samples = tmp_path / "phone20"
    collect.cmd_init(samples)
    (samples / "in02.wav").write_bytes(b"RIFF")

    def fake_stdin(_prompt: str = "") -> str:
        return "yes"

    with pytest.raises(ValueError, match="refusing to overwrite"):
        collect.cmd_record(samples, "in02", stdin=fake_stdin)


def test_record_rejects_bad_audio_name(tmp_path: Path):
    samples = tmp_path / "phone20"
    samples.mkdir(parents=True)
    bad = _phone20_manifest_line("in02", audio="other.wav")
    (samples / "manifest.jsonl").write_text(bad + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="in02.wav"):
        collect.cmd_record(samples, "in02", stdin=lambda _p="": "yes")


def test_record_saves_wav_with_mock_device(tmp_path: Path):
    samples = tmp_path / "phone20"
    samples.mkdir(parents=True)
    (samples / "manifest.jsonl").write_text(_phone20_manifest_line("in02") + "\n", encoding="utf-8")
    answers = iter(["yes", "", "", "yes"])
    stop = threading.Event()

    def fake_stdin(_prompt: str = "") -> str:
        return next(answers)

    def on_start(callback) -> None:
        def emit() -> None:
            chunk = np.zeros((800, 1), dtype=np.float32)
            callback(chunk, 800, None, None)
            stop.set()

        threading.Thread(target=emit, daemon=True).start()
        stop.wait(timeout=1.0)

    collect.cmd_record(
        samples,
        "in02",
        stdin=fake_stdin,
        input_stream_cls=lambda **kw: _FakeStream(on_start=on_start, **kw),
    )

    wav = samples / "in02.wav"
    assert wav.is_file()
    audio, rate = sf.read(wav, dtype="float32")
    assert rate == 16_000
    assert audio.size >= 800


def test_record_mono_stops_callback_at_duration_limit():
    clock = iter([0.0, 0.1, collect.MAX_DURATION_S + 1.0])
    fake_mono = lambda: next(clock, collect.MAX_DURATION_S + 1.0)
    enters = iter(["", ""])

    def on_start(callback) -> None:
        chunk = np.ones((50, 1), dtype=np.float32)
        callback(chunk, 50, None, None)
        with pytest.raises(sd.CallbackStop):
            callback(chunk, 50, None, None)

    audio = collect._record_mono(
        stdin=lambda _p="": next(enters),
        input_stream_cls=lambda **kw: _FakeStream(on_start=on_start, **kw),
        monotonic=fake_mono,
    )
    assert audio.size == 50


def test_record_discards_when_save_declined(tmp_path: Path):
    samples = tmp_path / "phone20"
    samples.mkdir(parents=True)
    (samples / "manifest.jsonl").write_text(_phone20_manifest_line("in02") + "\n", encoding="utf-8")
    answers = iter(["yes", "", "", "no"])

    def on_start(callback) -> None:
        callback(np.zeros((400, 1), dtype=np.float32), 400, None, None)

    with pytest.raises(SystemExit) as exc:
        collect.cmd_record(
            samples,
            "in02",
            stdin=lambda _p="": next(answers),
            input_stream_cls=lambda **kw: _FakeStream(on_start=on_start, **kw),
        )
    assert exc.value.code == 1
    assert not (samples / "in02.wav").exists()


def test_record_aborts_without_mic_consent(tmp_path: Path):
    samples = tmp_path / "phone20"
    samples.mkdir(parents=True)
    (samples / "manifest.jsonl").write_text(_phone20_manifest_line("in02") + "\n", encoding="utf-8")

    with pytest.raises(SystemExit) as exc:
        collect.cmd_record(samples, "in02", stdin=lambda _p="": "no")
    assert exc.value.code == 1
    assert not (samples / "in02.wav").exists()


def test_main_init_via_cli(tmp_path: Path):
    samples = tmp_path / "phone20"
    collect.main(["--init", "--samples-dir", str(samples)])
    assert (samples / "manifest.jsonl").is_file()