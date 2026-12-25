from __future__ import annotations

import json
import os
import subprocess
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

import eval.run_eval as run_eval
from eval.dataset import load_dataset
from phone_assistant.transcription.providers.base import AsrResult


@pytest.fixture(autouse=True)
def _isolated_data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("PHONE_ASSISTANT_DATA_DIR", str(tmp_path / "data"))


def _write_legacy_dataset(tmp_path: Path) -> Path:
    audio = np.ones(3200, dtype=np.float32) * 0.2
    sf.write(tmp_path / "utt.wav", audio, 16000)
    manifest = {
        "audio": "utt.wav",
        "reference": "hello world",
        "id": "utt001",
        "keywords": ["hello world"],
    }
    (tmp_path / "manifest.jsonl").write_text(json.dumps(manifest) + "\n", encoding="utf-8")
    return tmp_path


def _bind_sample_audio(samples_dir: Path, samples: list) -> None:
    for line in (samples_dir / "manifest.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        audio = row["audio"]
        sample_id = row.get("id") or row["audio"]
        for sample in samples:
            if sample.id == sample_id:
                sample.audio = audio


def _load_with_audio(samples_dir: Path, phone20: bool = False):
    samples, fingerprint = load_dataset(samples_dir, phone20=phone20)
    _bind_sample_audio(samples_dir, samples)
    return samples, fingerprint


@pytest.fixture()
def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def test_cli_validate_only_subprocess(repo_root: Path, tmp_path: Path):
    samples_dir = _write_legacy_dataset(tmp_path)
    proc = subprocess.run(
        [sys.executable, "eval/run_eval.py", "--validate-only", "--samples-dir", str(samples_dir)],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, "PHONE_ASSISTANT_DATA_DIR": str(tmp_path / "data")},
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["validate_only"] is True
    assert payload["annotated_count"] == 0


def test_legacy_offline_reports_audio_and_wer_without_text(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    samples_dir = _write_legacy_dataset(tmp_path)

    def _loader(directory: Path, phone20: bool = False):
        return _load_with_audio(directory, phone20=phone20)

    monkeypatch.setattr(run_eval, "load_dataset", _loader)
    args = Namespace(
        samples_dir=samples_dir,
        phone20=False,
        use_mock=True,
        validate_only=False,
        mode="offline",
        output=None,
        baseline=None,
        repeat=1,
        beam_size=None,
    )
    report = run_eval.run_evaluation(args)
    assert report["rows"][0]["audio"] == "utt.wav"
    assert "wer" in report["rows"][0]
    assert "text" not in report["rows"][0]


def test_repeat_includes_all_runs_in_samples(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    samples_dir = _write_legacy_dataset(tmp_path)
    monkeypatch.setattr(run_eval, "load_dataset", _load_with_audio)
    args = Namespace(
        samples_dir=samples_dir,
        phone20=False,
        use_mock=True,
        validate_only=False,
        mode="offline",
        output=None,
        baseline=None,
        repeat=2,
        beam_size=None,
    )
    report = run_eval.run_evaluation(args)
    assert len(report["samples"]) == 2


def test_output_must_be_json_suffix(tmp_path: Path):
    args = Namespace(
        samples_dir=_write_legacy_dataset(tmp_path),
        phone20=False,
        use_mock=True,
        validate_only=False,
        mode="offline",
        output=tmp_path / "manifest.jsonl",
        baseline=None,
        repeat=1,
        beam_size=None,
    )
    with pytest.raises(ValueError, match="\\.json"):
        run_eval.run_evaluation(args)


def test_baseline_checked_before_asr(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    samples_dir = _write_legacy_dataset(tmp_path)
    monkeypatch.setattr(run_eval, "load_dataset", _load_with_audio)
    bad = tmp_path / "base.json"
    bad.write_text("{}", encoding="utf-8")
    args = Namespace(
        samples_dir=samples_dir,
        phone20=False,
        use_mock=True,
        validate_only=False,
        mode="offline",
        output=None,
        baseline=bad,
        repeat=1,
        beam_size=None,
    )
    with pytest.raises(ValueError, match="mismatch"):
        run_eval.run_evaluation(args)


def test_guard_mid_transcribe_stops_service(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    class _Svc:
        active_provider = "local"
        stopped = False

        def warmup(self) -> None:
            return None

        def transcribe(self, samples, is_final: bool) -> AsrResult:
            _ = (samples, is_final)
            self.active_provider = "mock"
            return AsrResult(text="x", words=[], is_partial=False)

        def stop(self) -> None:
            self.stopped = True

    svc = _Svc()
    monkeypatch.setattr("phone_assistant.transcription.service.TranscriptionService", lambda *a, **k: svc)
    monkeypatch.setattr("phone_assistant.transcription.worker.TranscriptionWorkerSupervisor", lambda *a, **k: object())
    monkeypatch.setattr(
        run_eval,
        "load_config",
        lambda: {
            "app": {"resolved_data_dir": str(tmp_path / "data"), "local_only": True},
            "asr": {
                "provider": "local",
                "local_model": "tiny",
                "language": "en",
                "compute_type": "int8",
                "beam_size": 1,
            },
            "audio": {"sample_rate": 16000, "segment_silence_ms": 600, "clause_silence_ms": 350},
        },
    )
    monkeypatch.setattr(run_eval, "load_dataset", _load_with_audio)
    args = Namespace(
        samples_dir=_write_legacy_dataset(tmp_path),
        phone20=False,
        use_mock=False,
        validate_only=False,
        mode="offline",
        output=None,
        baseline=None,
        repeat=1,
        beam_size=None,
    )
    with pytest.raises(RuntimeError, match="mock"):
        run_eval.run_evaluation(args)
    assert svc.stopped is True


def test_mock_provider_guard_after_warmup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    class _Svc:
        active_provider = "mock"
        stopped = False

        def warmup(self) -> None:
            return None

        def transcribe(self, samples, is_final: bool) -> AsrResult:
            _ = (samples, is_final)
            return AsrResult(text="x", words=[], is_partial=False)

        def stop(self) -> None:
            self.stopped = True

    svc = _Svc()
    monkeypatch.setattr("phone_assistant.transcription.service.TranscriptionService", lambda *a, **k: svc)
    monkeypatch.setattr("phone_assistant.transcription.worker.TranscriptionWorkerSupervisor", lambda *a, **k: object())
    monkeypatch.setattr(run_eval, "load_config", lambda: {"app": {"resolved_data_dir": str(tmp_path / "data")}, "asr": {"provider": "local"}, "audio": {}})
    monkeypatch.setattr(run_eval, "load_dataset", _load_with_audio)
    args = Namespace(
        samples_dir=_write_legacy_dataset(tmp_path),
        phone20=False,
        use_mock=False,
        validate_only=False,
        mode="offline",
        output=None,
        baseline=None,
        repeat=1,
        beam_size=None,
    )
    with pytest.raises(RuntimeError, match="mock"):
        run_eval.run_evaluation(args)
    assert svc.stopped is True


def test_main_cli_writes_json_output(tmp_path: Path, capsys):
    samples_dir = _write_legacy_dataset(tmp_path)
    out = tmp_path / "out.json"
    run_eval.main(["--use-mock", "--samples-dir", str(samples_dir), "--output", str(out)])
    assert out.is_file()
    assert "overall" in json.loads(capsys.readouterr().out)