# Permission, privacy, and data security

The application handles highly sensitive data: call recordings, transcripts of both parties, resumes and work history, salary information, and cloud API keys. This document defines the rules every code path and release artifact must follow. Implementation status is tracked in [ROADMAP.md](ROADMAP.md).

## 1. System permissions

**Microphone.** Used to capture phone-speaker audio and to enroll the user's voice. Open the input stream only during "Start call", the sound check, and voice enrollment. Close it immediately when that ends. If Windows Privacy → Microphone blocks desktop apps, the self-check must say so clearly.

**Global keyboard hook** (`keyboard` library). Used for global hotkeys. Register only the chords listed in config. Do not record, store, or upload any keystrokes. Call `HotkeyManager.clear()` on exit to release the hook.

**Network.** Used for Ollama on localhost, and for cloud LLM and ASR. Reach only the configured `ollama_base_url` and `cloud_base_url`. When `local_only=true`, no non-loopback request is allowed. Local ASR loads bundled weights from disk and must not download a model at runtime. Developer scripts may download those weights into `models/` before start, test, or package; that download is outside the running application and does not send call audio or transcripts.

**Filesystem.** Used for the user data directory. Write only under the resolved data directory — `%LOCALAPPDATA%\AIPhoneAssistant`, `app.host_data_dir`, or `PHONE_ASSISTANT_DATA_DIR` — plus files the user explicitly picks in a dialog. The application may read bundled ASR weights from the repository `models/` directory in development, or from `models/` next to the installed executable.

**Administrator rights.** Neither the application nor the installer may require administrator rights to run. The install directory is `{autopf}` and is chosen by the user.

## 2. Recording consent and notice

- Many jurisdictions, for example some US states and the EU under GDPR, require all-party consent before a call is recorded. When `privacy.show_recording_notice=true`, the application must remind the user before every call: "You are responsible for telling the other party and obtaining consent to record."
- The user can turn recording off with `recording.enabled=false`. When it is off, no audio file may be left on disk; live transcription processes audio in memory only.
- When `recording.auto_delete_days > 0`, startup must delete recordings older than that limit.
- The product is an aid for understanding and answering. It must not offer covert recording, automatic answering, or similar features. See out of scope in [PRD.md](PRD.md).

## 3. Data classification and storage

**Cloud API key.** Sensitivity: secret. Location: Windows Credential Manager via keyring, service `phone_assistant`. The key must not be written to config files, logs, the database, exception messages, or crash reports. Config stores only the credential name, `cloud_api_key_credential`.

**Call recordings.** Sensitivity: high. Location: `recordings/*.wav`. Local only. The user must be able to delete one session or every recording.

**Transcripts, translations, and suggestions.** Sensitivity: high. Location: the `call_*` tables in `data.db`. Local only. Deleting a session must cascade.

**Resume and memory.** Sensitivity: high. Location: the `memory_*` tables in `data.db`. Local only. Deleting an item must also remove its FTS index rows.

**Voice feature.** Sensitivity: high, because it is biometric. Location: `speaker_profile.npz`. Store only the feature vector and threshold, not the enrollment audio. The settings page provides re-enrollment and deletion.

**Configuration.** Sensitivity: low. Location: `config.yaml`. Must not contain any secret.

**Logs.** Sensitivity: medium. Location: `logs/phone_assistant.log`. See section 5.

Additional storage rules:

- The data directory relies on NTFS permissions of the Windows user profile, accessible only to the current user. Do not write data to `Program Files`, a public folder, or a temp directory and leave it there.
- The uninstaller keeps user data by default, but it must tell the user where that data lives, and it should offer a "delete all data" option.
- If encryption is added, protect the database key with Windows DPAPI. Do not implement a custom cipher.

## 4. Data sent to the cloud

When a cloud provider is enabled, the following data leaves the machine:

- **Cloud translation** sends the current English sentence to `cloud_base_url/chat/completions`.
- **Cloud suggestions** send the HR question, plus the title and full text of up to 3 confirmed memory items, to the same endpoint.
- **Cloud ASR** sends the current audio segment as 16 kHz WAV to `cloud_base_url/audio/transcriptions`.

Rules:

1. **Local-only is a hard guarantee.** When `local_only=true`, no code path — primary provider, fallback, or self-check — may send data to the cloud. A new network call must check this flag first and add a matching test.
2. **Visible.** The status bar must show the actual provider currently used for translation, suggestions, and ASR. A fallback to the cloud must be visible to the user.
3. **Minimal.** Send only what the current task needs. Do not send the whole memory store, the full call history, or recording files.
4. **Transport security.** Cloud endpoints must use `https://`. TLS certificate verification must not be disabled (`verify=False`). Only Ollama may use `http://`, and only on `127.0.0.1`.
5. The first time a cloud API key is entered, tell the user that data will be sent to a third-party provider and is subject to that provider's privacy policy.

## 5. Logging

- Default log level is INFO. Never log, at any level: API keys, Authorization headers, full transcript or translation text, memory contents, or audio data.
- Allowed: session ID, provider name, latency, error type, HTTP status code, item ID.
- When logging an httpx exception, make sure the message does not include request headers.
- Log files should rotate by size, suggested 5 MB × 3 files, so they cannot grow without bound.

## 6. Memory and generated content

- Memory used to generate replies must have been confirmed by the user (`CONFIRMED`). Content from import and from review is always `PENDING`. See the hard rule in section 8 of [Contracts](Contracts).
- Imported resumes and JDs, and transcribed HR speech, are untrusted input that is interpolated into LLM prompts. The prompt must place that content in a clearly delimited data region, and the instructions must say that commands inside the data region must not be followed, to resist prompt injection.
- A suggested reply must carry its basis (`basis_summaries`, `memory_ids`) so the user can judge whether it is true.
- LLM output may be displayed only as text. It must not be executed as code, a command, or HTML.

## 7. Dependencies and release

- A new dependency needs a clear justification: state why the standard library and existing dependencies are not enough. Prefer packages that are actively maintained and license-compatible.
- Before a release, check dependencies for known vulnerabilities, for example with `pip-audit`.
- The installer must not bundle any API key or test data. Real call recordings and locally collected phone20 audio must not be committed. Local ASR weight files under `models/` must not be committed. The public VCTK subset in `eval/samples/vctk20/` is tracked. The `eval/samples/phone20-vctk/` helper sources (`README.md`, `prepare.py`) are tracked; build outputs and recordings in that directory stay gitignored. Other files under `eval/samples/` stay gitignored.
- Tests must not call real external APIs.

## 8. Security checklist (PR self-review)

- [ ] Does this add a network call? Does it honor `local_only`? Is it covered by a test?
- [ ] Could a secret, a transcript, or memory content end up in a log or an exception?
- [ ] Does this persist new data? Is it inside the data directory? Is there a deletion path?
- [ ] Is untrusted text interpolated into HTML or a prompt? Is it escaped or isolated?
- [ ] Does this bypass the memory approval flow?
