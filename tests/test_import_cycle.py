import os
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"


def test_speaker_and_confidence_import_in_fresh_interpreter():
    env = os.environ.copy()
    pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(SRC) if not pythonpath else f"{SRC}{os.pathsep}{pythonpath}"
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import phone_assistant.speaker.identifier; "
                "import phone_assistant.transcription.confidence; "
                "print('ok')"
            ),
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok"
