import numpy as np

from phone_assistant.transcription.providers.mock import MockAsrProvider


def test_mock_asr_returns_partial_and_final():
    provider = MockAsrProvider()
    samples = np.ones(1600, dtype=np.float32) * 0.1
    partial = provider.transcribe(samples, is_final=False)
    final = provider.transcribe(samples, is_final=True)
    assert partial.is_partial
    assert not final.is_partial
    assert "salary" in final.text