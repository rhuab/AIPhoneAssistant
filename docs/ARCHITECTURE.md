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

## 2. Public APIs and boundaries

The flowchart above names the modules. Signatures are in [Contracts](Contracts).

| Module | Public API |
| --- | --- |
| `bootstrap.py` | `build_app()` |
| `call/` | `CallSession`, `CallStore`, event dataclasses |
| `capture/` | `MicrophoneCapture`, `AudioSegmenter`, `AudioRecorder`, `run_sound_check`, `record_enrollment` |
| `speaker/` | `SpeakerIdentifier` |
| `transcription/` | `TranscriptionService`, `TranscriptionWorkerSupervisor`, `apply_confidence_markup`, `markup_text` |
| `translation/` | `TranslationService` |
| `suggestion/` | `SuggestionService` |
| `clarification/` | `ClarificationService` |
| `memory/` | `MemoryRepository`, `MemoryRetriever`, `MemoryImporter`, `MemoryApprovalService`, `GlossaryService`, models |
| `review/` | `ReviewService`, `ReviewResult` |
| `llm/` | `LLMProvider`, `LLMMessage`, `LLMRouter` |
| `settings/` | `load_config`, `save_user_config`, `get_secret` / `set_secret` / `delete_secret`, `run_self_check` |
| `shared/` | `connect`, `setup_logging`, path helpers |
| `ui/` | `MainWindow`, `EventBridge`, page widgets, `HotkeyManager` |

Boundaries that the flowchart and section 3 do not already state:

- `bootstrap.py` is the composition root. ASR warmup runs only at process start, retries at most twice after a failure, and exits after a final failure. Feature pages stay locked until warmup succeeds.
- If the startup self-check finds no usable translation LLM, live transcription skips the translation API.
- Setup, call, memory, review, and settings are child widgets of `MainWindow`. They are not separate top-level windows. File pickers and the exit confirmation are the only extra dialogs.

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
    participant Mic as Audio thread<br/>sounddevice callback
    participant Sess as CallSession
    participant Pipe as Pipeline thread
    participant ASR as TranscriptionService
    participant W as ASR worker<br/>spawn, two mp.Queues
    participant LLM as LLM thread
    participant BR as EventBridge
    participant UI as Qt main thread
    participant HK as keyboard hook thread

    Note over Mic: Writes the recording, throttles mic level, enqueues. Does not run ASR or LLM.
    Mic->>Sess: _on_audio_chunk(chunk, level)
    Sess->>Pipe: queued chunk
    Note over Pipe: Coalesce chunks, segment, transcribe. Partial captions update while speech continues. Skip stale partials when the queue is behind.
    Pipe->>ASR: transcribe(samples, is_final)
    ASR->>W: WorkerRequest
    W-->>ASR: WorkerResponse
    Note over W: GPU or model crash stays in the child process.
    Pipe->>BR: CallEvent("transcript")
    BR-->>UI: event_emitted queued onto the main thread
    Pipe->>LLM: final line / REMOTE question
    Note over LLM: Translate and suggest so a slow model cannot stall recording.
    LLM->>BR: CallEvent("translation" / "suggestion")
    BR-->>UI: event_emitted
    Note over UI: Call-page updates continue while another page is visible.
    Note over Sess,W: stop() closes the mic and recording immediately and shuts pipeline/LLM down in the background. The ASR worker stays loaded between calls.
    HK-->>UI: regenerate / shorter / repeat_request
```

## 5. Data and storage

User data directory: `%LOCALAPPDATA%\AIPhoneAssistant`. `PHONE_ASSISTANT_DATA_DIR` and, when that variable is unset, `app.host_data_dir` override the location.

```
AIPhoneAssistant/
├── config.yaml           # user overrides, deep-merged with config/default.yaml
├── data.db               # SQLite: call sessions, captions, suggestions, memory, FTS5 index
├── speaker_profile.npz   # the user's voice feature and threshold
├── recordings/<session_id>.wav
└── logs/phone_assistant.log
```

Local ASR weights: `<repo>/models/` in development; `models/` next to `phone-assistant.exe` when packaged. They are not stored in the user data directory.

`CallStore` and `MemoryRepository` share `data.db`, but each owns its own tables and neither reads the other's tables directly. `review/` goes through their public methods.

## 6. External dependencies

- **PySide6** draws the UI (`ui/`).
- **sounddevice, soundfile, and numpy** handle capture, WAV I/O, and features (`capture/`, `speaker/`).
- **faster-whisper**, an optional `[asr]` extra, runs local ASR on CUDA (`transcription/providers/local_whisper.py`). Weights load from `models/<local_model>/`.
- **httpx** talks to Ollama, OpenAI-compatible APIs, and cloud ASR (`llm/providers/`, `transcription/providers/cloud.py`).
- **keyring** stores secrets in Windows Credential Manager (`settings/credentials.py`).
- **keyboard** registers global hotkeys (`ui/hotkeys.py`).
- **PyYAML** loads configuration (`settings/config.py`).
- **Ollama**, an external local service, runs the local LLM at `llm.ollama_base_url`. `translate.local_model` and `suggest.local_model` default to `auto`, which picks an available Ollama chat model, and also accept a fixed model name.
