# System architecture

This document describes the layers, module boundaries, and dependency relationships. Per-module design is in [Specs](Specs). Interfaces between modules are in [Contracts](Contracts).

## 1. Overview

A single-process PySide6 desktop application, plus an optional local ASR subprocess. All code lives under `src/phone_assistant/`, split by business capability.

```mermaid
flowchart TD
    subgraph UI["ui/ (PySide6 presentation)"]
        MW[MainWindow<br/>the only application window]
        MW --> SU[setup pages]
        MW --> CP[call page]
        MW --> MP[memory page]
        MW --> RP[review page]
        MW --> SP[settings page]
        BR[bridge.EventBridge]
        HK[hotkeys]
    end

    subgraph Core["Business layer"]
        CALL[call/ session orchestration]
        CAP[capture/ capture and segmentation]
        SPK[speaker/ speaker identification]
        ASR[transcription/ transcription]
        TR[translation/ translation]
        SUG[suggestion/ reply suggestions]
        CLA[clarification/ clarification]
        MEM[memory/ memory store]
        REV[review/ call review]
    end

    subgraph Infra["Infrastructure"]
        LLM[llm/ LLM routing and providers]
        SET[settings/ config / credentials / self-check]
        SH[shared/ paths / database / logging]
    end

    BOOT[bootstrap.py composition root] --> UI
    BOOT --> Core
    BOOT --> Infra

    MW --> CALL
    CP --> CALL
    CALL --> CAP & SPK & ASR & TR & SUG & CLA
    CALL -- CallEvent --> BR --> MW
    MW --> CP
    SUG --> MEM
    SUG --> LLM
    TR --> LLM
    REV --> CALL & MEM & ASR
    MP --> MEM
    RP --> REV
    SP --> SET
    ASR -.subprocess.-> WORKER[(ASR worker process<br/>faster-whisper)]
    MEM & CALL --> SH
    SET --> SH
```

## 2. Module responsibilities and boundaries

**`bootstrap.py`** is the composition root. It loads config, constructs every service and page, injects them into `MainWindow`, starts ASR warmup on a background thread, and returns the application bundle. Its public entry is `build_app()`. Warmup happens only at process start, retries at most twice after a failure, and exits after a final failure. Feature pages stay locked until warmup succeeds.

**`call/`** owns the call session lifecycle, pipeline orchestration, event types, and session persistence. Public API: `CallSession`, `CallStore`, and the event dataclasses.

**`capture/`** captures the microphone, cuts audio on silence, writes recordings to disk, runs the sound check, and records voice enrollment. Public API: `MicrophoneCapture`, `AudioSegmenter`, `AudioRecorder`, `run_sound_check`, `record_enrollment`.

**`speaker/`** enrolls the user's voice and decides whether a segment is the user (`ME`) or the other party (`REMOTE`). Public API: `SpeakerIdentifier`.

**`transcription/`** selects the ASR provider, handles fallback, runs the worker subprocess, and marks low-confidence words. Public API: `TranscriptionService`, `TranscriptionWorkerSupervisor`, `apply_confidence_markup`, `markup_text`.

**`translation/`** builds the English-to-Chinese prompt and calls the LLM. Public API: `TranslationService`. Startup self-check decides whether a translation LLM is usable; if it is not, live transcription skips the translation API.

**`suggestion/`** retrieves memory and generates and parses reply suggestions. Public API: `SuggestionService`.

**`clarification/`** detects low-confidence words and key facts, and produces a request-to-repeat phrase. Public API: `ClarificationService`.

**`memory/`** stores, retrieves, imports, and approves the five memory layers, and manages the glossary. Public API: `MemoryRepository`, `MemoryRetriever`, `MemoryImporter`, `MemoryApprovalService`, `GlossaryService`, and the models.

**`review/`** runs post-call review, extracts key facts, and proposes memory items. Public API: `ReviewService`, `ReviewResult`.

**`llm/`** provides the shared LLM interface, primary and fallback routing with a timeout, and the concrete providers. Public API: `LLMProvider`, `LLMMessage`, `LLMRouter`.

**`settings/`** merges and saves config, reads and writes credentials, and runs the startup self-check. Public API: `load_config`, `save_user_config`, `get_secret` / `set_secret` / `delete_secret`, `run_self_check`.

**`shared/`** holds business-agnostic utilities: paths, the SQLite connection, and logging. Public API: `connect`, `setup_logging`, and the path helpers.

**`ui/`** owns the single `MainWindow`, the setup / call / memory / review / settings pages inside it, hotkeys, and the bridge that delivers worker-thread events to Qt. Pages are ordinary widgets embedded in `MainWindow`. They are not separate top-level windows. File pickers and the exit confirmation are the only extra dialogs.

## 3. Dependency rules

Dependencies must be one-way, top to bottom:

```
ui  →  call  →  capture / speaker / transcription / translation / suggestion / clarification
                                     ↓                    ↓            ↓
review → call.store, memory      llm, memory ← suggestion
                ↓
        settings → shared
```

1. `shared/` depends on no business module. It holds generic utilities only.
2. `llm/` depends only on `httpx` and itself. It does not know about translation, suggestions, or other business features.
3. `memory/` does not depend on `call/`, `llm/`, or `ui/`.
4. Business modules do not depend on `ui/`. The business layer publishes state only through `CallEvent` callbacks. `ui/bridge.py` turns those into Qt signals. `MainWindow` dispatches those events to the call page. Switching to another page does not drop them.
5. Concrete implementations such as Ollama, OpenAI-compatible APIs, faster-whisper, keyring, and sounddevice live only in provider or adapter files. `bootstrap.py` injects them.
6. `call/events.py` is a shared data contract. `speaker/`, `clarification/`, and `transcription/confidence.py` import it. This is the only case of a lower module importing an upper package, and it may import only the plain dataclasses, never `call.session` or `call.store`.
7. Cycles are forbidden. Confirm the dependency direction before adding a module.

## 4. Runtime and threading

```mermaid
sequenceDiagram
    participant Mic as sounddevice callback thread
    participant Sess as CallSession
    participant Seg as AudioSegmenter
    participant ASR as TranscriptionService
    participant W as ASR worker process
    participant LLM as LLMRouter
    participant UI as Qt main thread

    Mic->>Sess: _on_audio_chunk(chunk, level)
    Sess->>Sess: recorder.write / enqueue chunk / status event
    Sess->>Seg: pipeline thread feeds chunk
    Seg-->>Sess: (segment, is_clause)
    Sess->>ASR: transcribe(samples, is_final)
    ASR->>W: WorkerRequest (mp.Queue)
    W-->>ASR: WorkerResponse
    Sess-->>UI: CallEvent("transcript") queued via EventBridge
    Sess->>LLM: LLM thread translates final line
    Sess-->>UI: CallEvent("translation")
    Sess->>LLM: suggest (REMOTE question)
    Sess-->>UI: CallEvent("suggestion")
```

- **Audio thread.** The `sounddevice.InputStream` callback writes the chunk to disk, throttles mic-level status, and enqueues the chunk. It does not run ASR or LLM.
- **Pipeline thread.** Coalesces queued chunks, segments speech, runs ASR, and emits English partial/final transcripts. While speech continues it emits a partial about every 500 ms. When the queue is behind, stale partials are skipped.
- **LLM thread.** Translates final lines and generates suggestions so a slow model cannot stall recording.
- **Stop.** `stop()` closes the microphone and recording immediately and hands pipeline/LLM shutdown to a background thread, so the Qt main thread stays responsive. The ASR worker stays loaded between calls.
- **Qt main thread.** `EventBridge.event_emitted` is a cross-thread signal. Qt queues the delivery, so UI updates always happen on the main thread. Call-page updates continue while another page is visible.
- **ASR subprocess.** A `multiprocessing` context using `spawn` talks over two queues, so a GPU or model crash stays out of the main process.
- **Global hotkeys.** The `keyboard` library invokes callbacks on its own hook thread.

## 5. Data and storage

Installed builds store user data under `%LOCALAPPDATA%\AIPhoneAssistant`. Development scripts set `PHONE_ASSISTANT_DATA_DIR` to the project `data` directory. `app.host_data_dir` can also override the location when the environment variable is unset.

```
AIPhoneAssistant/
├── config.yaml           # user overrides, deep-merged with config/default.yaml
├── data.db               # SQLite: call sessions, captions, suggestions, memory, FTS5 index
├── speaker_profile.npz   # the user's voice feature and threshold
├── recordings/<session_id>.wav
└── logs/phone_assistant.log
```

Local ASR weights live in the repository `models/` directory in development, and next to `phone-assistant.exe` after packaging. They are not stored in git or in the user data directory. Development scripts download them into `models/` when the local cache is missing.

`CallStore` and `MemoryRepository` share `data.db`, but each owns its own tables and neither reads the other's tables directly. `review/` goes through their public methods.

## 6. External dependencies

- **PySide6** draws the UI (`ui/`).
- **sounddevice, soundfile, and numpy** handle capture, WAV I/O, and features (`capture/`, `speaker/`).
- **faster-whisper**, an optional `[asr]` extra, runs local ASR on CUDA (`transcription/providers/local_whisper.py`). Weights come from the bundled `models/<local_model>/` directory. The application does not download them at runtime.
- **httpx** talks to Ollama, OpenAI-compatible APIs, and cloud ASR (`llm/providers/`, `transcription/providers/cloud.py`).
- **keyring** stores secrets in Windows Credential Manager (`settings/credentials.py`).
- **keyboard** registers global hotkeys (`ui/hotkeys.py`).
- **PyYAML** loads configuration (`settings/config.py`).
- **Ollama**, an external local service, runs the local LLM `qwen2.5:7b-instruct-q4_K_M` at `llm.ollama_base_url`.
