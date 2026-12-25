from __future__ import annotations

import multiprocessing as mp
import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from queue import Empty
from typing import Any

import numpy as np


@dataclass(slots=True)
class WorkerRequest:
    request_id: str
    samples: np.ndarray
    is_final: bool
    hotwords: list[str]


@dataclass(slots=True)
class WorkerResponse:
    request_id: str
    result: dict[str, Any]
    error: str | None = None


def _nvidia_package_bin_dirs() -> list[Path]:
    names = ("cublas", "cudnn", "cuda_runtime", "cuda_nvrtc")
    bases: list[Path] = []
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            bases.append(Path(meipass))
        internal = exe_dir / "_internal"
        if internal.is_dir():
            bases.append(internal)
        bases.append(exe_dir)
    else:
        bases.append(
            Path(sys.executable).resolve().parent / "Lib" / "site-packages"
        )
    dirs: list[Path] = []
    seen: set[Path] = set()
    for base in bases:
        nvidia_root = base / "nvidia"
        if not nvidia_root.is_dir():
            continue
        for name in names:
            dll_dir = nvidia_root / name / "bin"
            if dll_dir.is_dir() and dll_dir not in seen:
                seen.add(dll_dir)
                dirs.append(dll_dir)
    return dirs


def _prepare_cuda_dlls() -> None:
    if os.name != "nt":
        return
    add_dll_directory = getattr(os, "add_dll_directory", None)
    for dll_dir in _nvidia_package_bin_dirs():
        if callable(add_dll_directory):
            add_dll_directory(str(dll_dir))
        os.environ["PATH"] = str(dll_dir) + os.pathsep + os.environ.get("PATH", "")


def _worker_loop(request_queue: mp.Queue, response_queue: mp.Queue, config: dict) -> None:
    _prepare_cuda_dlls()
    from phone_assistant.shared.paths import asr_model_path
    from phone_assistant.transcription.providers.local_whisper import LocalWhisperProvider

    provider = LocalWhisperProvider(
        model_name=config["asr"]["local_model"],
        language=config["asr"]["language"],
        compute_type=config["asr"]["compute_type"],
        beam_size=config["asr"]["beam_size"],
        model_path=str(asr_model_path(config["asr"]["local_model"])),
    )
    while True:
        request = request_queue.get()
        if request is None:
            break
        try:
            _apply_request_hotwords(provider, request.hotwords)
            result = provider.transcribe(request.samples, request.is_final)
            response_queue.put(
                WorkerResponse(
                    request_id=request.request_id,
                    result={
                        "text": result.text,
                        "is_partial": result.is_partial,
                        "words": [asdict(w) for w in result.words],
                    },
                )
            )
        except Exception as exc:  # noqa: BLE001
            response_queue.put(WorkerResponse(request_id=request.request_id, result={}, error=str(exc)))


def _apply_request_hotwords(provider: object, hotwords: list[str]) -> None:
    setter = getattr(provider, "set_hotwords", None)
    if callable(setter):
        setter(hotwords)


class TranscriptionWorkerSupervisor:
    def __init__(self, config: dict) -> None:
        self._config = config
        self._request_queue: mp.Queue | None = None
        self._response_queue: mp.Queue | None = None
        self._process: mp.Process | None = None

    def start(self) -> None:
        if self._process and self._process.is_alive():
            return
        ctx = mp.get_context("spawn")
        self._request_queue = ctx.Queue()
        self._response_queue = ctx.Queue()
        self._process = ctx.Process(
            target=_worker_loop,
            args=(self._request_queue, self._response_queue, self._config),
            daemon=True,
        )
        self._process.start()

    def is_alive(self) -> bool:
        return self._process is not None and self._process.is_alive()

    def restart_if_needed(self) -> None:
        if self._process is None or not self._process.is_alive():
            self.start()

    def stop(self) -> None:
        if self._request_queue is not None:
            self._request_queue.put(None)
        if self._process is not None:
            self._process.join(timeout=2)
            if self._process.is_alive():
                self._process.terminate()
        self._process = None

    def submit(self, request: WorkerRequest) -> None:
        self.restart_if_needed()
        assert self._request_queue is not None
        self._request_queue.put(request)

    def poll(self) -> WorkerResponse | None:
        if self._response_queue is None:
            return None
        try:
            return self._response_queue.get_nowait()
        except Empty:
            return None