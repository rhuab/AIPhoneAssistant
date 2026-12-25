from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path


def _staged_exe() -> Path:
    return Path(__file__).resolve().parents[2] / "dist" / "phone-assistant" / "phone-assistant.exe"


def test_staged_exe_starts_without_crashing(tmp_path: Path):
    exe = _staged_exe()
    assert exe.is_file(), f"run scripts/deploy.ps1 first; missing {exe}"

    env = os.environ.copy()
    env["PHONE_ASSISTANT_MOCK"] = "1"
    env["QT_QPA_PLATFORM"] = "offscreen"
    env["PHONE_ASSISTANT_SKIP_WIZARD"] = "1"
    env["PHONE_ASSISTANT_DATA_DIR"] = str(tmp_path / "data")
    env.pop("PYTHONPATH", None)

    proc = subprocess.Popen(
        [str(exe)],
        env=env,
        cwd=str(exe.parent),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        time.sleep(5)
        code = proc.poll()
        assert code is None, f"staged exe exited early with code {code}"
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)