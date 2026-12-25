from phone_assistant.call.events import SpeakerRole, TranscriptLine, WordSpan
from phone_assistant.clarification.service import ClarificationService


def test_clarification_for_low_confidence_and_salary_question():
    line = TranscriptLine(
        line_id="1",
        speaker=SpeakerRole.REMOTE,
        text_en="What is your expected salary range?",
        is_partial=False,
        words=[
            WordSpan("What", 0, 100, 0.9),
            WordSpan("salary", 100, 200, 0.4),
            WordSpan("range?", 200, 300, 0.9),
        ],
    )
    result = ClarificationService().analyze(line)
    assert result is not None
    assert "salary" in result.uncertain_text
    assert result.ask_repeat_en is not None


def test_clarification_uses_provided_threshold():
    line = TranscriptLine(
        line_id="2",
        speaker=SpeakerRole.REMOTE,
        text_en="Please continue with the next topic.",
        is_partial=False,
        words=[
            WordSpan("Please", 0, 100, 0.9),
            WordSpan("continue", 100, 200, 0.4),
            WordSpan("topic.", 200, 300, 0.9),
        ],
    )
    service = ClarificationService()
    low = service.analyze(line, threshold=0.55)
    high = service.analyze(line, threshold=0.3)
    assert low is not None
    assert "continue" in low.uncertain_text
    assert high is None


def test_clarification_matches_dollar_and_amount_keywords():
    service = ClarificationService()
    for text in ("The offer is $120k.", "Base pay is 120k.", "Please share the $ amount."):
        line = TranscriptLine(
            line_id="kw",
            speaker=SpeakerRole.REMOTE,
            text_en=text,
            is_partial=False,
            words=[WordSpan(token, 0, 50, 0.99) for token in text.split()],
        )
        result = service.analyze(line)
        assert result is not None
        assert result.ask_repeat_en == "Sorry, could you repeat that part?"


def test_clarification_salary_repeat_phrase_for_amount():
    line = TranscriptLine(
        line_id="sal",
        speaker=SpeakerRole.REMOTE,
        text_en="What salary can you accept around $120k?",
        is_partial=False,
        words=[
            WordSpan("What", 0, 50, 0.99),
            WordSpan("salary", 50, 100, 0.99),
            WordSpan("$120k?", 100, 150, 0.99),
        ],
    )
    result = ClarificationService().analyze(line)
    assert result is not None
    assert result.ask_repeat_en == "Sorry, could you repeat the salary range?"
