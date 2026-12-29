# Testing strategy and acceptance standards

## 1. Test layers

**Unit tests** live in `tests/test_*.py`. They check the behavior of a single module, with every external dependency mocked. They run on every commit and must all pass.

**Integration tests** live in `tests/integration/` and `tests/staged/`. Module integration in `tests/integration/` exercises several modules together (for example `CallSession` from a segment through to events) with mock providers and a temporary SQLite file. **Staged integration** in `tests/staged/` runs after `deploy.ps1` and checks that `dist/phone-assistant/phone-assistant.exe` has the expected files and starts without crashing under mock mode. Run staged tests with `.\scripts\test.ps1 -Type Integration`.

**UI tests** live in `tests/ui/`. They check that the view updates correctly when events arrive, using pytest-qt with `QT_QPA_PLATFORM=offscreen`. They run on every commit.

**ASR evaluation** is `eval/run_eval.py`. It measures the WER of local Whisper on speakerphone audio, and is run when the model or ASR parameters change.

**Phone20 dataset collection** is optional and manual: `eval/collect.py` helps record the twenty real dual-accent clips described in section 4.3. Automated tests mock the microphone; they never touch `eval/samples/phone20/` in the repo.

**Manual acceptance** is section 5 of this document. It checks end-to-end behavior and latency on real hardware, before every release.

How to run the automated suite is in section 7 of [DEVELOPMENT.md](DEVELOPMENT.md). The standard command is `.\scripts\test.ps1`.

### 1.1 Build, deploy, and package rules

These rules apply to every test stage and to release validation:

- Always prepare the application for the stage you are testing: source install for unit tests, `deploy.ps1` for staged integration tests, `package.ps1` before installer smoke tests. `test.ps1` and `deploy.ps1` download local ASR weights when the `models/` cache is missing, and reuse that cache when it is complete. Pytest itself must not call Hugging Face.
- Use incremental deploy during local work; use `deploy.ps1 -Clean` or `-ForceBuild` when dependencies, the PyInstaller spec, or Qt/PySide6 versions change.
- Run integration tests against the staged application in `dist/phone-assistant/`, not against `py -m phone_assistant` on the developer PATH.
- Do not rely on IDE-specific environment variables or a global Qt install to make the executable run.
- Declare runtime dependencies explicitly in the PyInstaller spec and staged layout checks (Qt platform plugins, MSVC runtime, bundled config, `models/`, CUDA DLLs when `[asr]` is installed at deploy time).
- Keep **build** (PyInstaller), **deploy** (collect staged runtime files), and **package** (Inno Setup installer) as separate steps.
- Validate release builds in a clean environment before shipping.
- Do not modify the global system PATH to paper over missing DLLs; fix the deploy spec or staged copy steps instead.

| Stage | Build (compile/bundle exe) | Deploy (runtime layout) | Package (installer) |
| --- | --- | --- | --- |
| Local dev / unit tests | Editable install only | Not required | No |
| Staged integration tests | When fingerprint changes | Yes | No |
| CI (future) | Yes | Yes | As needed |
| Release | Yes | Yes | Yes |

## 2. Automated test rules

- When behavior changes, add or update tests in `tests/`, and test observable behavior at the right layer.
- Every bug fix must include a regression test that fails without the fix.
- Never call a real external API. LLM, cloud ASR, and Ollama must use `MockLLMProvider`, `MockAsrProvider`, or a monkeypatched `httpx`.
- Do not depend on a microphone, a GPU, or the network. Synthesize audio with `numpy`, or use a fixed file under `tests/fixtures/`.
- Tests must be deterministic: no wall-clock time, randomness, or execution-order dependence. Timeout logic should inject a fake provider.
- Databases and files use pytest `tmp_path`. Tests must not write to the real `%LOCALAPPDATA%`.
- Use plain `assert` and pytest style. Prefer local fixtures; put a fixture in `conftest.py` only when sharing is clearly needed.
- Do not delete tests or weaken assertions to make a run pass.

## 3. Required coverage by module

**`call/`.** Start and stop must be idempotent. Cover event order and types, partials reusing `line_id`, only finals being persisted, a REMOTE question triggering a suggestion, `request_regenerate`, a partial appearing during continuous speech, stop returning while translation is still running, Start not warming up ASR, and skipping translation/suggestion LLM calls when those services are disabled after a failed startup check.

**`capture/`.** 350 ms of silence after speech produces a clause, 600 ms produces a final segment, continuous speech emits a partial on the configured interval, and buffers under 0.2 seconds are not cut. A single coalesced chunk that contains two pauses must emit two finals. Also cover recording WAV output, the sound-check branches for low input, clipping, and pass, the enrollment recording validation branches, and the 5-second `record_enrollment` default.

**`speaker/`.** Return REMOTE when not enrolled. After enrollment, the same voice is ME and a different synthetic voice is REMOTE. A legacy `np.ones(8)` `.npy` profile is treated as not enrolled. Enrollment fails on too little voiced audio or clipping. A 5-second voiced recording can enroll. `delete_profile` removes the file.

**`transcription/`.** Cover partial and final flags, provider fallback, no cloud fallback when `local_only` is set, worker error handling, overlapping worker responses, warmup with audible final audio, warmup raising on local failure, live decode options without VAD, confidence markup, loading a bundled local model directory with `local_files_only`, and refusing to download when those weights are missing.

**ASR model fetch script.** Cover reusing a complete local cache without downloading, downloading when the cache is missing, treating a Git LFS pointer as a missing cache, and the mocked HTTP fallback writing the required files.

**`translation/`, `suggestion/`, and `clarification/`.** The prompt includes uncertain markers and memories. JSON parsing failure uses defaults. `memory_ids` come only from confirmed memory. The salary repeat phrase is produced. A disabled translation or suggestion service must not call the LLM.

**`memory/`.** Cover CRUD, FTS ranking, PROFILE first, CALL and non-confirmed items excluded, the index not duplicated after an update, and glossary hotwords.

**`review/`.** Cover amount and date fact extraction, deduplication, the second-pass diff, and suggestions staying PENDING.

**`llm/providers/`.** Cover SSE parsing, `[DONE]`, the Authorization header, HTTP errors raising, router timeout and fallback, `local_only` forbidding fallback, and Ollama `auto` model selection alongside fixed model names.

**`settings/`.** Cover deep merge, user override, `save_user_config` writing only known sections, credentials via mocked keyring, the self-check result, a warning when the bundled ASR model is missing, translation LLM unavailability when Ollama and the cloud fallback are both unusable, no cloud LLM probe when `local_only` is set, and no cloud HTTP request when the API key is missing.

**`ui/`.** Each `handle_*` updates the call page. A partial is replaced by the final. Compact mode and the status bar update. Start stays disabled until ASR is ready. `MainWindow` is the only application window. Process start keeps feature pages locked on the warmup page until `set_asr_ready(True)`. A final warmup failure shows an error and exits. Navigation switches pages. Call-page events still apply while another page is visible. Closing the main window is the application exit path. Voice enrollment records 5 seconds, and finishing enrollment on the setup or settings page must not crash the GUI.

**`shared/`.** Cover path construction and database connection settings.

## 4. Acceptance criteria

### 4.1 Functional

- **A1.** First launch must complete setup in the main window — environment check, 3-second sound check, and voice enrollment — before the call, memory, review, and settings pages are usable.
- **A2.** Imported resume and JD items all appear as `pending`. An unconfirmed item never appears in the basis of a reply.
- **A3.** Every final English line has a Chinese translation. Low-confidence words are underlined, and the translation shows `[]`.
- **A4.** After a REMOTE question, show 2–3 English replies, 3 keywords, and a basis. If no memory matches, say so.
- **A5.** A low-confidence sentence that contains salary, a date, or a number shows a clarification prompt, and the hotkey surfaces the request-to-repeat phrase.
- **A6.** Review lists key facts, and proposed memory items are `pending`.
- **A7.** With local-only on and the network down, captions and translation keep working, and no cloud request is made.
- **A8.** After the ASR worker is killed, it recovers automatically, and recording is not interrupted or lost.
- **A9.** After setup, the app uses one main window. Call, memory, review, and settings are pages in that window. Compact mode keeps the call usable. Closing the main window exits the app.

### 4.2 Performance

Measure with the phone on speaker, 20–30 cm from the laptop microphone, in a quiet room, on the target hardware: an NVIDIA GPU with at least 6 GB of VRAM. Start the clock at the end of the relevant speech event. Read latency from the status bar or from log timestamps. Measure at least 20 utterances per metric; the P90 must meet the target.

- A partial English caption appears within 0.8 seconds.
- A final English caption appears within 1 second after a pause.
- Chinese translation starts within 1 second after a final English line.
- A reply suggestion appears within 2.5 seconds after a REMOTE question ends.
- Local ASR WER, measured by `eval/run_eval.py` on speakerphone samples, is at most 15%.
- During a 60-minute call there is no crash, no UI freeze, and memory does not keep growing.

### 4.3 Phone20 ASR benchmark (real audio only)

Prepare **twenty** labeled WAV files under `eval/samples/phone20/`. Do not substitute synthetic tones or mock transcripts for acceptance of this benchmark.

**Composition**

- `en-IN`: one `clear` clip (`in01`) and nine `speakerphone` clips (`in02`–`in10`).
- `en-AU`: one `clear` clip (`au01`) and nine `speakerphone` clips (`au02`–`au10`).
- Each clip is mono 16 kHz PCM WAV, at most 30 seconds. `speakerphone` means a physical phone on speaker, 20–30 cm from the laptop microphone, in a quiet room.

**Manifest**

- Copy the template once: `py -3.12 -m eval.collect --init` (creates `manifest.jsonl` only when missing).
- For each missing WAV, record with consent: `py -3.12 -m eval.collect --id in02` (replace the id). The tool shows the `reference` script; align your speech with that text. Press Enter to start, Enter to stop (or wait for the 30 s cap). If capture stops at 30 s, press Enter once more when the tool is waiting, then confirm save.
- Edit `manifest.jsonl` only when needed: verify every `reference` against the recording, keep optional `keywords` aligned with exact normalized matching used in metrics, and set `speech_start_ms` / `speech_end_ms` manually when you need replay latency (both must be set together).

**Validation and scoring**

```text
py -3.12 -m eval.run_eval --phone20 --validate-only
py -3.12 -m eval.run_eval --phone20 --mode offline
py -3.12 -m eval.run_eval --phone20 --mode replay --repeat 3 --output eval/samples/phone20/base.json
py -3.12 -m eval.run_eval --phone20 --mode replay --repeat 3 --beam-size 3 --baseline eval/samples/phone20/base.json --output eval/samples/phone20/tuned.json
```

- `--validate-only` must pass before you treat the set as ready.
- Use `--mode offline` for WER on full utterances. Use `--mode replay` only after speech bounds are annotated; replay feeds 20 ms chunks and reports latency through the ASR result path, not the UI.
- `base.json` and `tuned.json` are two reports from the **same** phone20 corpus (`--mode replay --repeat 3` in both cases). `--baseline` checks regression between them; that comparison is **not** a separate acceptance gate from section 4.3 real-audio readiness.
- Safe JSON under `--output` is for regression comparison (`--baseline`); it does not include raw transcript text.

## 5. Manual acceptance procedure

Before every release, on real hardware, in order:

1. Complete first-time setup in the main window: environment check, 3s sound check, voice enrollment.
2. Open the Memory page, import resume/JD, and confirm extracted items.
3. Return to the Call page, start a call, play the other party's English from a phone speaker 20-30 cm from the laptop mic.
4. Verify partial English captions appear within 0.8s and finals within 1s after pauses.
5. Verify Chinese translation starts within 1s after final English line.
6. Verify English reply suggestions appear within 2.5s after the other party's questions.
7. Trigger low-confidence handling and use the repeat-request hotkey.
8. Stop call, open the Review page, and confirm the key facts list and memory suggestions on the Memory page.
9. Disable network (airplane mode) with local-only enabled; confirm subtitles continue.
10. Kill ASR worker process during call; confirm automatic recovery without stopping recording.
11. Confirm that setup, call, memory, review, and settings all stay inside the same main window, that compact mode still shows captions, and that closing the main window exits the app.

For each step, record pass or fail, measured latency, and a screenshot or log excerpt if something failed. Which acceptance items are not met yet is recorded in [ROADMAP.md](ROADMAP.md).
