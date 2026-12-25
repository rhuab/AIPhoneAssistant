import numpy as np

from eval.metrics import (
    build_eval_row,
    build_safe_report,
    compare_baseline,
    corpus_word_error_rate,
    phrase_whole_word_hits,
    recognition_miss,
    snapshot_eval_config,
    word_error_rate,
)


def test_word_error_rate_normalized():
    assert word_error_rate("Hello, world.", "hello world") == 0.0


def test_corpus_wer_aggregates_edits_over_words():
    assert corpus_word_error_rate([("a b", "a c"), ("c d e", "c d")]) == 2 / 5


def test_phrase_whole_word_not_substring_token():
    hits, total = phrase_whole_word_hits(["salary"], "salaryrange is high")
    assert total == 1
    assert hits == 0
    hits2, _ = phrase_whole_word_hits(["salary range"], "my salary range please")
    assert hits2 == 1


def test_recognition_miss_is_empty_hypothesis_only():
    assert recognition_miss("   ")
    assert recognition_miss("!!!")
    assert not recognition_miss("hello")


def test_build_eval_row_uses_edit_distance_once_and_no_transcript_in_report():
    row = build_eval_row(
        sample_id="s1",
        run=1,
        accent="us",
        condition="quiet",
        reference="one two",
        hypothesis="one three",
        keywords=[],
        duration_ms=1000.0,
        asr_ms=50.0,
    )
    assert row["keyword_hit_rate"] is None
    assert row["wer"] == 0.5
    report = build_safe_report(
        dataset_fingerprint="fp",
        mode="offline",
        provider="mock",
        config_snapshot=snapshot_eval_config({"asr": {"provider": "mock"}, "audio": {"sample_rate": 16000}}),
        warmup_ms=None,
        rows=[row],
        repeat=1,
    )
    dumped = str(report)
    assert "one two" not in dumped
    assert "one three" not in dumped
    assert report["overall"]["miss_recognition_rate"] == 0.0


def test_overall_corpus_wer_from_sum_edits_over_sum_ref_words():
    rows = [
        build_eval_row(
            sample_id="a",
            run=1,
            accent="",
            condition="",
            reference="a b",
            hypothesis="a c",
            keywords=[],
            duration_ms=1000.0,
            asr_ms=10.0,
        ),
        build_eval_row(
            sample_id="b",
            run=1,
            accent="",
            condition="",
            reference="c d e",
            hypothesis="c d",
            keywords=[],
            duration_ms=1000.0,
            asr_ms=10.0,
        ),
    ]
    report = build_safe_report(
        dataset_fingerprint="fp",
        mode="offline",
        provider="mock",
        config_snapshot={},
        warmup_ms=None,
        rows=rows,
        repeat=1,
    )
    assert report["overall"]["corpus_wer"] == 2 / 5


def test_latency_uses_numpy_percentiles():
    rows = [
        build_eval_row(
            sample_id="x",
            run=i,
            accent="",
            condition="",
            reference="hi",
            hypothesis="hi",
            keywords=[],
            duration_ms=100.0,
            asr_ms=float(i * 10),
            first_partial_ms=float(i),
            final_ms=float(i * 2),
        )
        for i in range(1, 6)
    ]
    report = build_safe_report(
        dataset_fingerprint="fp",
        mode="replay",
        provider="mock",
        config_snapshot={},
        warmup_ms=None,
        rows=rows,
        repeat=5,
    )
    lat = report["latency"]
    assert lat["asr_ms"]["n"] == 5
    assert lat["asr_ms"]["p90"] == float(np.percentile([10, 20, 30, 40, 50], 90))


def test_compare_baseline_includes_latency_p90_and_asr_ms_mean():
    def _report(*, hypothesis: str, asr_ms: float, final_ms: float) -> dict:
        row = build_eval_row(
            sample_id="s",
            run=1,
            accent="",
            condition="",
            reference="a b",
            hypothesis=hypothesis,
            keywords=[],
            duration_ms=1000.0,
            asr_ms=asr_ms,
            first_partial_ms=50.0,
            final_ms=final_ms,
        )
        return build_safe_report(
            dataset_fingerprint="fp",
            mode="offline",
            provider="mock",
            config_snapshot={},
            warmup_ms=None,
            rows=[row],
            repeat=1,
        )

    base = _report(hypothesis="a b", asr_ms=100.0, final_ms=100.0)
    newer = _report(hypothesis="a c", asr_ms=130.0, final_ms=120.0)
    delta = compare_baseline(newer, base)
    assert delta["corpus_wer"] == 0.5
    assert delta["asr_ms_mean"] == 30.0
    assert delta["final_ms_p90"] == 20.0


def test_snapshot_includes_audio_timing_keys():
    snap = snapshot_eval_config(
        {
            "asr": {"provider": "local", "beam_size": 3},
            "audio": {
                "sample_rate": 16000,
                "segment_silence_ms": 600,
                "clause_silence_ms": 350,
                "partial_interval_ms": 500,
            },
        },
        beam_size_override=4,
    )
    assert snap["beam_size"] == 4
    assert snap["audio"]["segment_silence_ms"] == 600