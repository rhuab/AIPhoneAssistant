# Development progress

Last updated: 2026-12-24. Current version: 0.1.0, scaffold stage.

Status words used below: done, partial, or not started. This document is the only place that records open defects and unfinished work.

## 1. Overall

The project has a full module skeleton, a single-window UI, dependency injection, configuration, packaging scripts, and basic tests, and it runs in mock mode. The live path has a blocking defect: the segmenter never produces a final segment. Several requirements are only placeholders, so the app is not ready for a real interview.

## 2. Feature status

**F1 First-run setup: partial.** The three-step flow exists inside the main window. The sound check is 3 seconds, while the requirement is 10. Voice enrollment is a placeholder. The sound check runs off the UI thread.

**F2 Live captions: partial.** Capture, segmentation, local/cloud/mock ASR, and the worker subprocess exist. Final segments are never produced, partials are not replaced, and speaker identification is a placeholder.

**F3 Live translation: partial.** Prompt and routing exist. Translation is not streamed, and the F2 defect means it is not triggered on the live path.

**F4 Reply suggestions: partial.** Memory retrieval, JSON parsing, and basis fields exist. Question detection is too crude, model names do not follow the provider, and the shorter version is not implemented.

**F5 Clarification: partial.** Detection and the repeat phrase exist. The threshold is not read from config, and the `repeat_request` hotkey has no handler.

**F6 Memory: partial.** The five-layer model, import, approval, FTS retrieval, and glossary exist. FTS updates duplicate rows, `sqlite3` is not imported, and the import layer cannot be chosen.

**F7 Call review: partial.** Key-fact extraction exists. The second-pass diff is unusable from the UI, and running review again writes duplicates.

**F8 Settings: partial.** Local-only, provider, and API key exist. The recording toggle, auto-delete, privacy notice, and a hotkey settings UI are not implemented.

**F9 Single-window shell: done.** `MainWindow` hosts setup, call, memory, review, and settings pages. Compact mode, always-on-top, and close-to-exit belong to that window.

**Packaging and install: partial.** The PyInstaller spec and Inno Setup script exist. Config paths after packaging are unverified.

**ASR evaluation: done.** `eval/run_eval.py` works, but punctuation is not normalized and the declared `jiwer` dependency is unused.

## 3. Open gaps

### P0: blocks the live path

1. **Segmenter never produces a final segment.** Cutting a clause resets the buffer, the silence counter, and `had_voice`, so the 600 ms segment threshold is never reached. The live path emits only partials, and translation, clarification, and suggestions never run (`capture/segmenter.py`). A clause should snapshot the buffer without clearing it; only the segment threshold should emit the full utterance. Add a test that speech followed by 600 ms of silence produces one `is_clause=False` segment. The per-sample Python loop should also be vectorized with numpy.
2. **Pipeline blocks the audio callback thread.** Fixed: the callback now records and enqueues; a pipeline thread runs ASR, and an LLM thread handles translation and suggestions (`call/session.py`). Stop no longer waits on the Qt thread for ASR or LLM shutdown. English partials now appear during continuous speech, and ASR is warmed up on Start.
3. **`repository.py` is missing `import sqlite3`.** An FTS query syntax error raises `NameError`.
4. **Local-only mode can still reach the cloud.** When `provider=cloud` and `local_only=true`, the primary is still the cloud. After a worker error, fallback to `asr.fallback` does not check `local_only` (`bootstrap.py`, `transcription/service.py`). Local-only should force the primary to Ollama. The `fallback` field in config is also unused.

### P1: blocks acceptance

5. After the worker dies mid-request, the parent waits the full 30 seconds and raises `TimeoutError`, and that exception reaches the audio callback. Polling should check `process.is_alive()`, restart, and resubmit. After a worker error, `active_provider` leaves `local` and never returns to the worker (`transcription/service.py`).
6. LLM timeout is checked only between chunks, so a stalled first chunk blocks until httpx's 60-second timeout. If the primary has already yielded some output and then fails, fallback concatenates both outputs (`llm/router.py`).
7. Translation and suggestion model names do not follow the active provider. When `suggest.provider=local`, the cloud model name is sent to Ollama (`translation/`, `suggestion/`).
8. The UI does not replace a partial with the final, so the same utterance appears on multiple lines. The low-confidence threshold 0.55 is hard-coded in the UI (`ui/call_window/`).
9. Transcripts and translations are concatenated into HTML without escaping (`ui/call_window/`).
10. Voice enrollment writes the placeholder vector `np.ones(8)` and never records the user's voice. The speaker feature uses the first 8 FFT bins, which carry almost no speaker information (`speaker/`, `ui/setup_wizard/`).
11. Local Whisper falls back to mock silently on init failure, and `device="cuda"` is hard-coded, so the status bar can still show `local` while fake captions are shown (`transcription/`).
12. Cloud ASR does not read the API key from keyring (`transcription/service.py`).
13. Updating a memory item does not delete the old FTS row, so the index accumulates duplicates (`memory/repository.py`).
14. The sound check defaults to 3 seconds (`ui/setup_wizard/`, `capture/sound_check.py`).
15. Translation is not streamed. The event is emitted only after the full translation is ready. `handle_translation` also appends extra `[听不清]` markers (`translation/`, `ui/call_window/`).
16. The `shorter` and `repeat_request` hotkeys emit signals that nothing handles. The `i_am_speaking` hotkey sets the speaker override, and there is no way to clear it.
17. Clarification uses the default threshold 0.55 instead of `asr.confidence_threshold`. The `\$` keyword does not match. Any keyword triggers a prompt even when every word is clear. Candidates are the original words (`clarification/`).
18. `recording.enabled=false` has no effect, and `recording.auto_delete_days` is not applied. The recording notice required by `privacy.show_recording_notice` is not shown. Every call is recorded and kept indefinitely.
19. Suggestion and translation prompts do not isolate untrusted resume, JD, or transcript text from the instructions.
20. Entering a cloud API key does not tell the user that data will be sent to a third-party provider.

### P2: experience and robustness

21. Recordings are streamed to disk as chunks arrive, so length is limited by disk space rather than RAM (`capture/recorder.py`).
22. Question detection only looks for a trailing `?` (`call/session.py`).
23. Review facts are duplicated when a sentence matches both the number rule and the date rule. The month list stops at february. The UI never passes `rerecord_samples`, so the second-pass diff is unusable. Each click of "Run review" writes another batch of suggestions (`review/`).
24. Status-bar latency is wiped by the next event (`ui/`).
25. Logs do not rotate (`shared/logging.py`).
26. Hotwords are sent to the worker, but `LocalWhisperProvider` ignores them (`transcription/providers/local_whisper.py`).
27. A large PROFILE set can fill every retrieval slot, so experience items never make it in. PROFILE should have its own quota (`memory/retrieval.py`).
28. A JD import is stored in the EXPERIENCE layer, and the UI cannot choose the layer. PDF and DOCX are not supported (`memory/importer.py`, `ui/memory_window/`).
29. `host_data_dir` in the user `config.yaml` does not take effect, because that file is read after the data directory is chosen. Development can override the directory with `PHONE_ASSISTANT_DATA_DIR`. Provider fields on the settings page are free text. Settings changes take effect only after a restart, and the UI does not say so (`settings/`).
30. Under PyInstaller, `project_root()` walks three levels up from `__file__`. Whether that matches the packaged `config/` location is unverified.
31. The UI has no entry point to delete a session, a recording, a memory item, or all data. The uninstaller does not tell the user where user data lives.
32. Startup self-check results are only shown on the first-run setup page.
33. `eval/run_eval.py` does not normalize punctuation, so punctuation differences count as errors. The `jiwer` extra is unused.

### Test coverage not yet met

Required coverage is listed in [TESTING.md](TESTING.md). Current coverage is incomplete:

- `call/`: `test_call_session_offline.py` only asserts transcript and translation events, and it calls `_process_segment` directly, so it does not exercise the segmenter.
- `capture/`: segmentation only asserts that something was emitted, and does not distinguish clause from final. Recording output and the sound-check branches are not covered.
- `speaker/`: not covered.
- `transcription/`: only the mock provider is tested.
- `translation/`, `suggestion/`, `clarification/`: partial.
- `memory/`: partial.
- `review/`: partial.
- `llm/providers/`: not covered.
- `settings/`: not covered.
- `ui/`: partial.
- `shared/`: not covered.

### Acceptance items expected to fail

- **Step 1 / A1.** Sound check is 3 seconds, and voice enrollment is a placeholder.
- **Steps 4–6 / A3 / A4.** The live segmenter never produces a final segment, so translation and suggestions never run. The pipeline also blocks the audio thread, and translation is not streamed.
- **Step 7 / A5.** The `repeat_request` hotkey is not connected to any handler.
- **Step 9 / A7.** When `suggest.provider=cloud`, local-only mode still uses the cloud as the primary.
- **Step 10 / A8.** After the worker dies mid-request, the parent waits 30 seconds, and the exception reaches the audio callback.

## 4. Milestones

### M1: live path works (next)

- Fix P0 items 1–4.
- Move the pipeline to "capture thread enqueues, ASR worker thread consumes, translation and suggestion run as async tasks".
- Replace partials by `line_id` in the UI, and escape HTML.
- Add tests for segmenter clause versus final, `local_only` making no cloud call, router timeout and fallback, and provider SSE parsing.

Exit criterion: in mock mode, drive `CallSession` end to end with synthesized audio through the real segmenter, and observe transcript partial, then transcript final, then translation, then suggestion, in that order.

### M2: acceptance criteria met

- Fix every P1 item.
- Stream translation and suggestion events.
- Real voice enrollment with a 30-second recording, and a 10-second sound check that runs off the UI thread.
- Wire the `shorter` and `repeat_request` hotkeys, and provide a way to clear "I am speaking".
- Implement the recording notice, `recording.enabled`, and `auto_delete_days`.
- Isolate resume, JD, and transcript text inside prompts.
- When a cloud API key is first entered, tell the user that data will be sent to a third-party provider.
- Bring test coverage up to the requirements in [TESTING.md](TESTING.md) for the modules those fixes touch.

Exit criterion: all 11 manual steps in section 5 of [TESTING.md](TESTING.md), and the performance targets in section 4.2, pass.

### M3: ship 1.0

- Fix P2 items. Add deletion entry points for a session, a recording, memory, and all data. Tell the user where data lives on uninstall.
- Verify config paths and the worker subprocess in a PyInstaller build. Smoke-test the installer.
- Prepare a speakerphone ASR evaluation set and reach WER of 15% or less.
- Close the remaining test-coverage gaps listed above.

### Later, unscheduled

- Vector retrieval. `MemoryItem.vector` is reserved.
- Import PDF and DOCX, and choose the memory layer at import time.
- Extract review facts with an LLM instead of regexes.
- CPU Whisper with int8 on machines without a GPU.
- Replace the speaker feature with MFCC statistics or a small speaker-embedding model.

## 5. Change log

- **Initial commit.** Project scaffold: all modules, UI, config, packaging, and basic tests.
- **Later.** Added Cursor rules: global engineering rules and testing rules.
- **2026-12-24.** Filled in `docs/` with PRD, architecture, contracts, design, security, development, testing, and progress. Switched those documents to English, rewrote tables as prose, and moved every open gap into this document.
- **2026-12-24.** Specified a single-window UI. `MainWindow` hosts setup, call, memory, review, and settings pages. Current code still uses separate windows; that gap is item 34.
- **2026-12-24.** Implemented the single-window UI. Setup, call, memory, review, and settings are pages in `MainWindow`.
