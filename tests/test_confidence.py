from phone_assistant.call.events import WordSpan
from phone_assistant.transcription.confidence import apply_confidence_markup, markup_text


def test_apply_confidence_markup_returns_words_below_threshold():
    words = [
        WordSpan("What", 0, 100, 0.9),
        WordSpan("salary", 100, 200, 0.4),
        WordSpan("range", 200, 300, 0.54),
        WordSpan("now", 300, 400, 0.55),
    ]
    assert apply_confidence_markup(words, threshold=0.55) == ["salary", "range"]


def test_markup_text_wraps_uncertain_words():
    marked = markup_text("What is your salary range?", ["salary"])
    assert marked == "What is your [salary?] range?"
    assert markup_text("clear sentence", []) == "clear sentence"
