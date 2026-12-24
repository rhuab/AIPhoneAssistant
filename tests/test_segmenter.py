import numpy as np

from phone_assistant.capture.segmenter import AudioSegmenter


def test_segmenter_emits_clause_then_final_after_silence():
    segmenter = AudioSegmenter(sample_rate=1000, segment_silence_ms=600, clause_silence_ms=350)
    voice = np.ones((400,), dtype=np.float32) * 0.2
    silence = np.zeros((700,), dtype=np.float32)
    assert segmenter.feed(voice) == []
    outputs = segmenter.feed(silence)
    assert len(outputs) == 2
    clause, is_clause = outputs[0]
    final, is_final_clause = outputs[1]
    assert is_clause is True
    assert is_final_clause is False
    assert clause.samples.size > 0
    assert final.samples.size >= clause.samples.size


def test_segmenter_clause_does_not_repeat_during_same_silence():
    segmenter = AudioSegmenter(sample_rate=1000, segment_silence_ms=600, clause_silence_ms=350)
    voice = np.ones((400,), dtype=np.float32) * 0.2
    clause_silence = np.zeros((350,), dtype=np.float32)
    rest_silence = np.zeros((250,), dtype=np.float32)
    assert segmenter.feed(voice) == []
    clause_outputs = segmenter.feed(clause_silence)
    assert len(clause_outputs) == 1
    assert clause_outputs[0][1] is True
    final_outputs = segmenter.feed(rest_silence)
    assert len(final_outputs) == 1
    assert final_outputs[0][1] is False


def test_segmenter_emits_partial_while_speech_continues():
    # Continuous speech should produce a replaceable partial without waiting for a pause.
    segmenter = AudioSegmenter(
        sample_rate=1000,
        segment_silence_ms=600,
        clause_silence_ms=350,
        partial_interval_ms=400,
    )
    voice = np.ones((400,), dtype=np.float32) * 0.2
    outputs = segmenter.feed(voice)
    assert len(outputs) == 1
    segment, is_clause = outputs[0]
    assert is_clause is True
    assert segment.samples.size == 400


def test_segmenter_does_not_cut_buffers_shorter_than_200ms():
    segmenter = AudioSegmenter(sample_rate=1000, segment_silence_ms=50, clause_silence_ms=30)
    voice = np.ones((40,), dtype=np.float32) * 0.2
    silence = np.zeros((50,), dtype=np.float32)
    outputs = segmenter.feed(voice) + segmenter.feed(silence)
    assert outputs == []
