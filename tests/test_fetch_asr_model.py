from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "fetch_asr_model.py"
_SPEC = importlib.util.spec_from_file_location("fetch_asr_model", _SCRIPT)
assert _SPEC is not None and _SPEC.loader is not None
fetch_asr_model = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(fetch_asr_model)


def _write_cached_model(model_dir: Path) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
    for name in fetch_asr_model._REQUIRED_FILES:
        payload = b"0" * fetch_asr_model._MIN_MODEL_BIN_BYTES if name == "model.bin" else b"{}"
        (model_dir / name).write_bytes(payload)


def test_ensure_asr_model_reuses_local_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    models = tmp_path / "models"
    dest = models / "large-v3-turbo"
    _write_cached_model(dest)
    monkeypatch.setenv("PHONE_ASSISTANT_MODELS_DIR", str(models))
    called = {"download": 0}

    def _downloader(model_name: str, path: Path) -> None:
        called["download"] += 1
        _ = (model_name, path)

    result = fetch_asr_model.ensure_asr_model("large-v3-turbo", downloader=_downloader)
    assert result == dest
    assert called["download"] == 0


def test_ensure_asr_model_downloads_when_cache_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    models = tmp_path / "models"
    monkeypatch.setenv("PHONE_ASSISTANT_MODELS_DIR", str(models))
    called = {"download": 0}

    def _downloader(model_name: str, path: Path) -> None:
        called["download"] += 1
        assert model_name == "large-v3-turbo"
        _write_cached_model(path)

    result = fetch_asr_model.ensure_asr_model("large-v3-turbo", downloader=_downloader)
    assert called["download"] == 1
    assert fetch_asr_model.is_model_cached(result)


def test_ensure_asr_model_treats_lfs_pointer_as_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    models = tmp_path / "models"
    dest = models / "large-v3-turbo"
    dest.mkdir(parents=True)
    (dest / "model.bin").write_text("version https://git-lfs.github.com/spec/v1\n", encoding="utf-8")
    monkeypatch.setenv("PHONE_ASSISTANT_MODELS_DIR", str(models))
    called = {"download": 0}

    def _downloader(model_name: str, path: Path) -> None:
        called["download"] += 1
        _ = model_name
        _write_cached_model(path)

    fetch_asr_model.ensure_asr_model("large-v3-turbo", downloader=_downloader)
    assert called["download"] == 1
    assert fetch_asr_model.is_model_cached(dest)


def test_httpx_fallback_downloads_required_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    dest = tmp_path / "large-v3-turbo"
    dest.mkdir()
    requested: list[str] = []

    class _Response:
        def __init__(self, body: bytes) -> None:
            self._body = body

        def raise_for_status(self) -> None:
            return None

        def iter_bytes(self):
            yield self._body

        def __enter__(self):
            return self

        def __exit__(self, *args) -> None:
            return None

    class _Client:
        def __init__(self, timeout=None, follow_redirects=False) -> None:
            _ = (timeout, follow_redirects)

        def __enter__(self):
            return self

        def __exit__(self, *args) -> None:
            return None

        def stream(self, method: str, url: str):
            assert method == "GET"
            requested.append(url)
            name = url.rsplit("/", 1)[-1]
            body = b"0" * fetch_asr_model._MIN_MODEL_BIN_BYTES if name == "model.bin" else b"{}"
            return _Response(body)

    monkeypatch.setattr(fetch_asr_model.httpx, "Client", _Client)
    monkeypatch.delenv("HF_ENDPOINT", raising=False)
    fetch_asr_model._download_via_httpx("mobiuslabsgmbh/faster-whisper-large-v3-turbo", dest)
    assert fetch_asr_model.is_model_cached(dest)
    assert requested[0].startswith("https://huggingface.co/")
    assert {url.rsplit("/", 1)[-1] for url in requested} == set(fetch_asr_model._REQUIRED_FILES)
