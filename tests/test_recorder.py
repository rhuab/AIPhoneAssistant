from pathlib import Path

import numpy as np
import soundfile as sf

from phone_assistant.capture.recorder import AudioRecorder


def test_audio_recorder_writes_wav(tmp_path: Path):
    # Streaming writes must concatenate every chunk into one WAV on stop.
    recorder = AudioRecorder(tmp_path, sample_rate=16000)
    path = recorder.start("session-1")
    recorder.write(np.ones(800, dtype=np.float32) * 0.1)
    recorder.write(np.ones(800, dtype=np.float32) * 0.2)
    stopped = recorder.stop()
    assert stopped == path
    audio, sample_rate = sf.read(path, dtype="float32")
    assert sample_rate == 16000
    assert audio.shape[0] == 1600
    assert float(np.max(audio[:800])) <= 0.11
    assert float(np.max(audio[800:])) >= 0.19


def test_audio_recorder_flushes_audio_before_stop(tmp_path: Path):
    # Long recordings are written continuously so the WAV exists before stop().
    recorder = AudioRecorder(tmp_path, sample_rate=16000)
    path = Path(recorder.start("session-long"))
    recorder.write(np.ones(1600, dtype=np.float32) * 0.2)
    recorder._file.flush()  # noqa: SLF001
    assert path.exists()
    assert path.stat().st_size > 44
    recorder.stop()
    audio, sample_rate = sf.read(path, dtype="float32")
    assert sample_rate == 16000
    assert audio.shape[0] == 1600


def test_audio_recorder_stop_without_start_returns_none(tmp_path: Path):
    # stop() is safe to call even if recording never started.
    recorder = AudioRecorder(tmp_path, sample_rate=16000)
    assert recorder.stop() is None
