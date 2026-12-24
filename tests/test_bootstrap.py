from phone_assistant.bootstrap import _warmup_transcription


class _FlakyTranscription:
    def __init__(self, fail_times: int) -> None:
        self.fail_times = fail_times
        self.calls = 0
        self.stops = 0

    def warmup(self) -> None:
        self.calls += 1
        if self.calls <= self.fail_times:
            raise RuntimeError(f"warmup failed {self.calls}")

    def stop(self) -> None:
        self.stops += 1


def test_init_warmup_retries_twice_then_succeeds():
    # A failed init warmup may retry at most two more times before giving up.
    transcription = _FlakyTranscription(fail_times=2)
    results: list[tuple[bool, str]] = []
    progress: list[str] = []
    _warmup_transcription(
        transcription,  # type: ignore[arg-type]
        lambda ok, message: results.append((ok, message)),
        progress.append,
    )
    assert transcription.calls == 3
    assert transcription.stops == 2
    assert results == [(True, "")]
    assert progress == [
        "Loading ASR model… (1/3)",
        "Loading ASR model… (2/3)",
        "Loading ASR model… (3/3)",
    ]


def test_init_warmup_reports_failure_after_two_retries():
    # After the original attempt and two retries, startup reports failure so the UI can exit.
    transcription = _FlakyTranscription(fail_times=3)
    results: list[tuple[bool, str]] = []
    _warmup_transcription(
        transcription,  # type: ignore[arg-type]
        lambda ok, message: results.append((ok, message)),
    )
    assert transcription.calls == 3
    assert transcription.stops == 3
    assert len(results) == 1
    assert results[0][0] is False
    assert "after 3 attempts" in results[0][1]
    assert "warmup failed 3" in results[0][1]
