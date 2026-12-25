# AIPhoneAssistant

Windows desktop assistant for HR phone interviews: listens to phone speaker audio, transcribes English, translates to Chinese, and suggests English replies grounded in your confirmed work experience.

## Quick start (development)

```powershell
.\scripts\test.ps1 -Type Unit
.\scripts\run.ps1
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

Installed builds store user data in `%LOCALAPPDATA%\\AIPhoneAssistant`. Development scripts use the project `data` directory. Local ASR weights live in `models/large-v3-turbo/` and are copied into the packaged build. They are not stored in git: start, test, and package scripts download them when the local cache is missing. The app does not download them at runtime.

## Deploy and installer

```powershell
.\scripts\deploy.ps1      # staged app: dist/phone-assistant/
.\scripts\package.ps1     # installer: dist/AIPhoneAssistant-Setup.exe (requires Inno Setup)
```