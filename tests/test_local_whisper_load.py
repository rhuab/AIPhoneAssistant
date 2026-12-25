import sys
import types
from pathlib import Path

import numpy as np
import pytest

from phone_assistant.transcription.providers.local_whisper import LocalWhisperProvider


def test_local_whisper_loads_bundled_directory_without_download(tmp_path: Path, monkeypatch):
    # Runtime must open the on-disk CTranslate2 folder and refuse a Hub download.
    model_dir = tmp_path / "large-v3-turbo"
    model_dir.mkdir()
    (model_dir / "model.bin").write_bytes(b"weights")
    captured: dict[str, object] = {}

    class _FakeWhisperModel:
        def __init__(
            self,
            model_size_or_path,
            device=None,
            compute_type=None,
            local_files_only=False,
            **kwargs,
        ):
            captured["path"] = model_size_or_path
            captured["device"] = device
            captured["compute_type"] = compute_type
            captured["local_files_only"] = local_files_only
            captured["kwargs"] = kwargs

        def transcribe(self, samples, **kwargs):
            _ = (samples, kwargs)
            return [], None

    fake_module = types.ModuleType("faster_whisper")
    fake_module.WhisperModel = _FakeWhisperModel
    monkeypatch.setitem(sys.modules, "faster_whisper", fake_module)

    provider = LocalWhisperProvider("large-v3-turbo", "en", "float16", 1, str(model_dir))
    result = provider.transcribe(np.zeros(1600, dtype=np.float32), is_final=True)

    assert result.text == ""
    assert captured["path"] == str(model_dir)
    assert captured["local_files_only"] is True
    assert "download_root" not in captured["kwargs"]


def test_local_whisper_missing_bundle_does_not_download(tmp_path: Path, monkeypatch):
    missing = tmp_path / "missing-model"
    called = {"loaded": False}

    class _FakeWhisperModel:
        def __init__(self, *args, **kwargs):
            called["loaded"] = True

    fake_module = types.ModuleType("faster_whisper")
    fake_module.WhisperModel = _FakeWhisperModel
    monkeypatch.setitem(sys.modules, "faster_whisper", fake_module)

    provider = LocalWhisperProvider("large-v3-turbo", "en", "float16", 1, str(missing))
    with pytest.raises(FileNotFoundError, match="does not download"):
        provider.transcribe(np.zeros(1600, dtype=np.float32), is_final=True)
    assert called["loaded"] is False
