from phone_assistant.call.events import (
    ClarificationPayload,
    SpeakerRole,
    StatusPayload,
    SuggestionPayload,
    TranscriptLine,
    TranslationLine,
    WordSpan,
)
from phone_assistant.ui.call_window.window import CallPage


def test_start_button_turns_gray_while_recording(qtbot):
    # Start becomes disabled immediately after recording begins, and Stop ends that state.
    page = CallPage()
    qtbot.addWidget(page)
    assert page.start_button.isEnabled()
    assert not page.stop_button.isEnabled()
    page.set_recording(True)
    assert not page.start_button.isEnabled()
    assert page.stop_button.isEnabled()
    page.set_recording(False)
    assert page.start_button.isEnabled()
    assert not page.stop_button.isEnabled()


def test_start_stays_disabled_until_asr_is_ready(qtbot):
    # Call controls stay locked while the ASR model is still warming up.
    page = CallPage()
    qtbot.addWidget(page)
    page.set_ready(False)
    assert not page.start_button.isEnabled()
    assert page.status_label.text() == "Loading ASR model…"
    page.set_recording(False)
    assert not page.start_button.isEnabled()
    page.set_ready(True)
    assert page.start_button.isEnabled()
    assert page.status_label.text() == "Ready"


def test_call_page_updates_translation_and_suggestion(qtbot):
    # Translation and suggestion payloads appear on the call page.
    page = CallPage()
    qtbot.addWidget(page)
    page.handle_translation(TranslationLine(line_id="1", text_zh="测试翻译"))
    page.handle_suggestion(
        SuggestionPayload(
            question_en="Question?",
            replies_en=["Reply one"],
            keywords=["k1"],
            memory_ids=[1],
            basis_summaries=["Basis"],
        )
    )
    assert "测试翻译" in page.transcript_view.toPlainText()
    assert page.suggestion_list.count() == 1


def test_partial_is_replaced_by_final(qtbot):
    # Consecutive partials and the matching final occupy a single caption line.
    page = CallPage()
    qtbot.addWidget(page)
    page.handle_transcript(
        TranscriptLine(
            line_id="partial-1",
            speaker=SpeakerRole.REMOTE,
            text_en="What is your expected",
            is_partial=True,
        )
    )
    page.handle_transcript(
        TranscriptLine(
            line_id="partial-1",
            speaker=SpeakerRole.REMOTE,
            text_en="What is your expected salary",
            is_partial=True,
        )
    )
    page.handle_transcript(
        TranscriptLine(
            line_id="final-2",
            speaker=SpeakerRole.REMOTE,
            text_en="What is your expected salary range?",
            is_partial=False,
        )
    )
    text = page.transcript_view.toPlainText()
    assert "What is your expected salary range?" in text
    assert text.count("What is your expected") == 1


def test_html_special_characters_are_escaped(qtbot):
    # Transcript and translation HTML is escaped before it is rendered.
    page = CallPage()
    qtbot.addWidget(page)
    page.handle_transcript(
        TranscriptLine(
            line_id="1",
            speaker=SpeakerRole.REMOTE,
            text_en="<script>alert(1)</script>",
            is_partial=False,
        )
    )
    page.handle_translation(TranslationLine(line_id="1", text_zh="<b>翻译</b>"))
    html = page.transcript_view.toHtml()
    plain = page.transcript_view.toPlainText()
    assert "<script>alert(1)</script>" in plain
    assert "<b>翻译</b>" in plain
    assert "&lt;script&gt;" in html
    assert "&lt;b&gt;" in html


def test_low_confidence_underline_uses_constructor_threshold(qtbot):
    # Underlines follow the threshold passed into the call page.
    page = CallPage(confidence_threshold=0.8)
    qtbot.addWidget(page)
    page.handle_transcript(
        TranscriptLine(
            line_id="1",
            speaker=SpeakerRole.REMOTE,
            text_en="salary range",
            is_partial=False,
            words=[
                WordSpan("salary", 0, 100, 0.7),
                WordSpan("range", 100, 200, 0.95),
            ],
        )
    )
    html = page.transcript_view.toHtml()
    assert "salary" in page.transcript_view.toPlainText()
    assert "text-decoration: underline" in html
    default_page = CallPage()
    qtbot.addWidget(default_page)
    default_page.handle_transcript(
        TranscriptLine(
            line_id="1",
            speaker=SpeakerRole.REMOTE,
            text_en="salary range",
            is_partial=False,
            words=[
                WordSpan("salary", 0, 100, 0.7),
                WordSpan("range", 100, 200, 0.95),
            ],
        )
    )
    assert "text-decoration: underline" not in default_page.transcript_view.toHtml()


def test_translation_does_not_append_extra_unclear_markers(qtbot):
    # The call page shows the translation text as provided.
    page = CallPage()
    qtbot.addWidget(page)
    page.handle_translation(
        TranslationLine(line_id="1", text_zh="期望[听不清]", uncertain_tokens=["salary"])
    )
    text = page.transcript_view.toPlainText()
    assert text.count("[听不清]") == 1


def test_compact_mode_and_status_update(qtbot):
    # Compact mode hides the suggestion list and basis; status and clarification still update.
    page = CallPage()
    qtbot.addWidget(page)
    page.handle_status(
        StatusPayload(mic_level=0.2, asr_provider="local", translate_provider="ollama")
    )
    assert "asr=local" in page.status_label.text()
    page.compact_toggle.setChecked(True)
    assert page.suggestion_list.isHidden()
    assert page.basis_label.isHidden()
    page.handle_clarification(
        ClarificationPayload(
            line_id="1",
            uncertain_text="<salary>",
            candidates=["salary"],
            ask_repeat_en="Sorry, could you repeat the salary range?",
        )
    )
    assert "<salary>" in page.clarification_label.text()
