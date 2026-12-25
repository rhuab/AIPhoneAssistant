# AIPhoneAssistant

Windows desktop assistant for HR phone interviews: listens to phone speaker audio, transcribes English, translates to Chinese, and suggests English replies grounded in your confirmed work experience.

## Quick start (development)

```powershell
.\scripts\test.ps1
.\scripts\start.ps1
```

Mock mode (`PHONE_ASSISTANT_MOCK=1`) is used in tests to avoid GPU/model dependencies.

## Features

- PySide6 single-window desktop UI with an always-on-top call page and global hotkeys
- Local-first ASR with optional cloud fallback
- Unified LLM router for local (Ollama) and cloud OpenAI-compatible APIs
- Five-layer memory system with approval workflow
- Post-call review and ASR evaluation script

## Project layout

See the plan document for module boundaries under `src/phone_assistant/`.

Installed builds store user data in `%LOCALAPPDATA%\\AIPhoneAssistant`. Development scripts use the project `data` directory. Local ASR weights live in `models/large-v3-turbo/` and are copied into the packaged build; the app does not download them at runtime.

## Build installer

```powershell
.\scripts\build.ps1
# Optional:
# iscc packaging/installer.iss
```