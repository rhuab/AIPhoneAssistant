# Development progress

Last updated: 2026-12-29. Current version: 0.1.0, scaffold stage.

Status words used below: done, partial, or not started. This document is the only place that records open defects and unfinished work.

## 1. Overall

The project has a full module skeleton, a single-window UI, dependency injection, configuration, packaging scripts, and automated tests, and it runs in mock mode. The live path can produce partial and final captions, translations, and suggestions. Several requirements are still placeholders, so the app is not ready for a real interview.

## 2. Feature status

**F1 First-run setup: done.** The three-step flow exists inside the main window. The sound check records 3 seconds. Voice enrollment records about 5 seconds of the user's voice and writes `speaker_profile.npz`. The sound check and enrollment run off the UI thread.

**F2 Live captions: partial.** Capture, segmentation, local/cloud/mock ASR, and the worker subprocess exist. Speaker identification compares each segment to the enrolled voiceprint.

**F3 Live translation: partial.** Prompt and routing exist. Translation is not streamed.

**F4 Reply suggestions: partial.** Memory retrieval, JSON parsing, basis fields, and provider-specific model names exist. Question detection is too crude, and the shorter version is not implemented.

**F5 Clarification: partial.** Detection, the configured confidence threshold, and the repeat phrase exist. The `repeat_request` hotkey has no handler.

**F6 Memory: partial.** The five-layer model, import, approval, FTS retrieval, and glossary exist. The import layer cannot be chosen.

**F7 Call review: partial.** Key-fact extraction exists. The second-pass diff is unusable from the UI, and running review again writes duplicates.

**F8 Settings: partial.** Local-only, provider, and API key exist. The recording toggle, auto-delete, privacy notice, and a hotkey settings UI are not implemented.

**F9 Single-window shell: done.** `MainWindow` hosts setup, call, memory, review, and settings pages. Compact mode, always-on-top, and close-to-exit belong to that window.

**Packaging and install: partial.** Build, deploy, and package are separate scripts (`deploy.ps1`, `package.ps1`). Staged layout and mock startup are covered by `tests/staged/`. Installer smoke on a clean machine is still not started.

**ASR evaluation: partial.** `eval/run_eval.py`, WER punctuation normalization, and dataset validation for `--phone20` work; the declared `jiwer` dependency is unused. The phone20 **real-audio** set is not recorded yet: use `eval/collect.py` per [TESTING.md](TESTING.md) section 4.3. Until all twenty WAVs exist and `--phone20 --validate-only` passes on hardware, M3 WER acceptance and section 4.2 latency on this set are **not started**.

## 3. Open gaps

### P0: blocks the live path

None remaining.

### P1: blocks acceptance

6. LLM timeout is checked only between chunks, so a stalled first chunk blocks until httpx's 60-second timeout (`llm/router.py`).
11. `device="cuda"` is hard-coded for local Whisper (`transcription/providers/local_whisper.py`).
15. Translation is not streamed. The event is emitted only after the full translation is ready (`translation/`).
16. The `shorter` and `repeat_request` hotkeys emit signals that nothing handles.
17. Any clarification keyword triggers a prompt even when every word is clear. Candidates are the original words (`clarification/`).
18. `recording.enabled=false` has no effect, and `recording.auto_delete_days` is not applied. The recording notice required by `privacy.show_recording_notice` is not shown. Every call is recorded and kept indefinitely.
19. Suggestion and translation prompts do not isolate untrusted resume, JD, or transcript text from the instructions.
20. Entering a cloud API key does not tell the user that data will be sent to a third-party provider.

### P2: experience and robustness

22. Question detection only looks for a trailing `?` (`call/session.py`).
23. Review facts are duplicated when a sentence matches both the number rule and the date rule. The month list stops at february. The UI never passes `rerecord_samples`, so the second-pass diff is unusable. Each click of "Run review" writes another batch of suggestions (`review/`).
24. Status-bar latency is wiped by the next event (`ui/`).
25. Logs do not rotate (`shared/logging.py`).
27. A large PROFILE set can fill every retrieval slot, so experience items never make it in. PROFILE should have its own quota (`memory/retrieval.py`).
28. A JD import is stored in the EXPERIENCE layer, and the UI cannot choose the layer. PDF and DOCX are not supported (`memory/importer.py`, `ui/memory_window/`).
29. `host_data_dir` in the user `config.yaml` does not take effect, because that file is read after the data directory is chosen. Development can override the directory with `PHONE_ASSISTANT_DATA_DIR`. Provider fields on the settings page are free text. Settings changes take effect only after a restart, and the UI does not say so (`settings/`).
30. Frozen `default_config_path()` and staged integration tests exist; full installer and GPU ASR smoke on a machine without a dev Python install are still unverified.
31. The UI has no entry point to delete a session, a recording, a memory item, or all data. The uninstaller does not tell the user where user data lives.
32. Startup self-check results are only shown on the first-run setup page.
33. The `jiwer` extra declared for eval is unused; metrics use in-repo normalization instead.
35. MFCC summary statistics can misclassify when two voices are similar, especially with speakerphone distortion (`speaker/`).

### Test coverage not yet met

Required coverage is listed in [TESTING.md](TESTING.md). Current coverage is incomplete:

- `review/`: amount and date extraction, the second-pass diff, and PENDING suggestions are covered. Deduplication is not covered.
- `ui/`: call-page updates, compact mode, single-window navigation, and close behavior are covered. Hotkey handlers are not covered.

### Acceptance items expected to fail

- **Steps 4–6 / A3 / A4.** Translation is not streamed. Latency targets have not been measured on real hardware.
- **Step 7 / A5.** The `repeat_request` hotkey is not connected to any handler.

## 4. Milestones

### M1: live path works

Done. In mock mode, `CallSession` can run synthesized audio through the real segmenter and emit transcript partial, transcript final, translation, and suggestion, in that order.

### M2: acceptance criteria met (next)

- Fix every remaining P1 item.
- Stream translation and suggestion events.
- Real voice enrollment with a 5-second recording is done.
- Wire the `shorter` and `repeat_request` hotkeys.
- Implement the recording notice, `recording.enabled`, and `auto_delete_days`.
- Isolate resume, JD, and transcript text inside prompts.
- When a cloud API key is first entered, tell the user that data will be sent to a third-party provider.
- Cover review-fact deduplication.

Exit criterion: all 11 manual steps in section 5 of [TESTING.md](TESTING.md), and the performance targets in section 4.2, pass.

### M3: ship 1.0

- Fix P2 items. Add deletion entry points for a session, a recording, memory, and all data. Tell the user where data lives on uninstall.
- Verify config paths and the worker subprocess in a PyInstaller build. Smoke-test the installer.
- Record the phone20 dual-accent set (twenty real clips), validate with `--phone20 --validate-only`, and reach WER of 15% or less on `--phone20`.
- Close the remaining test-coverage gaps listed above.

### Later, unscheduled

- Vector retrieval. `MemoryItem.vector` is reserved.
- Import PDF and DOCX, and choose the memory layer at import time.
- Extract review facts with an LLM instead of regexes.
- CPU Whisper with int8 on machines without a GPU.
- Vectorize the segmenter's per-sample Python loop with numpy.

## 5. Change log

- **Initial commit.** Project scaffold: all modules, UI, config, packaging, and basic tests.
- **Later.** Added Cursor rules: global engineering rules and testing rules.
- **2026-12-24.** Filled in `docs/` with PRD, architecture, contracts, design, security, development, testing, and progress. Switched those documents to English, rewrote tables as prose, and moved every open gap into this document.
- **2026-12-24.** Specified a single-window UI. `MainWindow` hosts setup, call, memory, review, and settings pages. Current code still uses separate windows; that gap is item 34.
- **2026-12-24.** Implemented the single-window UI. Setup, call, memory, review, and settings are pages in `MainWindow`.
- **2026-12-24.** Removed completed gaps from this document and left only unfinished work.
- **2026-12-24.** ASR now warms up at process start. Feature pages stay locked until that warmup finishes.
- **2026-12-24.** Start no longer warms up ASR. Init warmup retries at most twice, then shows an error and exits.
- **2026-12-25.** Added `eval/collect.py` to initialize the phone20 manifest and record clips with explicit consent. Phone20 WAV capture and benchmark acceptance remain not started until operators complete section 4.3 of TESTING.md.
- **2026-12-25.** Tracked the public VCTK subset in `eval/samples/vctk20/`. Real call recordings and locally collected phone20 audio remain gitignored.
- **2026-12-25.** Tracked the phone20-vctk helper sources and gitignored `prepare.py build` outputs. Real speakerphone captures remain local.
- **2026-12-25.** Speaker identification now uses an enrolled MFCC voiceprint. The remote speaker role was renamed from HR to REMOTE. Manual speaker override was removed.
- **2026-12-25.** Voice enrollment now records 5 seconds and requires about 2 seconds of voiced audio. The setup and settings enrollment workers keep Qt thread objects alive until the worker thread stops, fixing a crash after recording finished.
- **2026-12-25.** Local ASR now loads the bundled `models/large-v3-turbo` weights from the repository or the install directory. Runtime download is disabled, and packaging copies that folder into the installer payload.
- **2026-12-25.** Split build, deploy, and package scripts; staged integration tests; frozen default config path and packaged CUDA DLL lookup for the ASR worker.
- **2026-12-25.** Startup self-check now detects an unusable translation LLM. Live transcription skips translation and suggestion API calls in that case, instead of retrying Ollama timeouts and cloud 401s on every caption.
- **2026-12-25.** Local ASR weights are no longer stored in git. Start, test, and package scripts download them into `models/` when the local cache is missing, and reuse that cache when it is complete. Runtime download stays disabled.
- **2026-12-25.** Sound check duration in the product docs now matches the implemented 3-second recording. The 10-second requirement gap is closed.
- **2026-12-29.** Ollama requests now disable model thinking. Thinking models such as `qwen3.5:9b` previously took about a minute per translation and often returned empty text.
