# Development environment and commands

## 1. How to run

End users install with `dist/AIPhoneAssistant-Setup.exe`, then launch the app. Developers use the scripts in section 3. Daily work runs from the source tree; release checks run against the staged folder under `dist/phone-assistant/`.

## 2. Development environment

Required:

- **Windows 11**, with Windows 10 compatible. All commands run in PowerShell.
- **Python 3.12**, invoked via the `py` launcher as `py -3.12`. Scripts hard-code `py -3.12`.

Optional:

- **NVIDIA GPU** with CUDA 12 and cuDNN 9. Local Whisper uses `device="cuda"`. Without a GPU, use mock mode or cloud ASR.
- **Ollama**, running locally on `http://127.0.0.1:11434`, for local translation and suggestions.
- **ffmpeg** on PATH. Startup checks for it; absence is only a warning.
- **Inno Setup 6**, with `iscc` on PATH, needed only to build the installer.

First-time setup:

```powershell
# If PowerShell blocks scripts, run this once (current user only)
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned

# Editable install with dev dependencies
py -3.12 -m pip install -e ".[dev]"

# Local ASR (requires a GPU)
py -3.12 -m pip install -e ".[asr]"

# ASR evaluation
py -3.12 -m pip install -e ".[eval]"

# Local LLM (skip if Ollama already has a chat model)
ollama pull qwen2.5:7b-instruct-q4_K_M
```

`translate.local_model` and `suggest.local_model` default to `auto`, which uses a loaded Ollama chat model or else an installed one. Set either key to a model name to pin a specific model.

The Whisper model `large-v3-turbo` lives in `models/large-v3-turbo/`. Those weight files are not stored in git. `.\scripts\run.ps1` (real mode), `.\scripts\test.ps1`, `.\scripts\deploy.ps1`, and `.\scripts\package.ps1` download them first. If the local directory already contains a complete cache, the download is skipped. The application itself does not download ASR weights at runtime. To fetch manually:

```powershell
py -3.12 scripts/fetch_asr_model.py
```

Set `HF_ENDPOINT` when Hugging Face must be reached through a mirror.

## 3. Commands (build, deploy, package)

Three pipeline stages are kept separate:

| Stage | Script | Output |
| --- | --- | --- |
| **Run (source)** | `.\scripts\run.ps1` | Launches `py -3.12 -m phone_assistant` after optional `pip install` |
| **Deploy (staged app)** | `.\scripts\deploy.ps1` | `dist\phone-assistant\` — `phone-assistant.exe`, Qt plugins, config, models |
| **Package (installer)** | `.\scripts\package.ps1` | `dist\AIPhoneAssistant-Setup.exe` via Inno Setup |

**Daily development**

```powershell
.\scripts\run.ps1              # fetch ASR cache if needed, self-check + real mode; uses project .\data
.\scripts\run.ps1 -Mock          # mock ASR/LLM for UI demos
.\scripts\run.ps1 -SkipInstall   # skip pip when deps are already current
```

`.\scripts\start.ps1` and `.\scripts\dev.ps1` forward to `run.ps1`. `dev.ps1` skips the self-check (same as `run.ps1 -SkipSelfCheck`).

**Tests**

```powershell
.\scripts\test.ps1 -Type Unit          # fetch ASR cache if needed, then pytest on the source tree
.\scripts\test.ps1 -Type Integration   # fetch ASR cache if needed, deploy.ps1, then tests/staged/
.\scripts\test.ps1                     # unit, then integration (default All)
```

**Deploy and release**

```powershell
.\scripts\deploy.ps1                   # incremental: PyInstaller only when the deploy fingerprint changes
.\scripts\deploy.ps1 -Clean            # remove build/ and dist/, full redeploy
.\scripts\deploy.ps1 -ForceBuild       # always run PyInstaller
.\scripts\package.ps1                  # deploy, then Inno Setup (requires iscc on PATH)
```

`.\scripts\build.ps1` forwards to `deploy.ps1`.

If `PHONE_ASSISTANT_DATA_DIR` is unset, run and test scripts point it at the project `data` directory.

Run without installing:

```powershell
py -3.12 -m phone_assistant
# or, after install, the entry point
phone-assistant
```

UI demo without a GPU or Ollama, where every ASR and LLM call uses mocks:

```powershell
$env:PHONE_ASSISTANT_MOCK = "1"
py -3.12 -m phone_assistant
```

## 4. Environment variables

- **`PHONE_ASSISTANT_MOCK`**: `1` or `0`. A value of `1` replaces LLM and ASR with mocks, forces local-only, and does not start the ASR worker.
- **`PHONE_ASSISTANT_DATA_DIR`**: absolute path of the user data directory. When set, it wins over `app.host_data_dir` and `%LOCALAPPDATA%`. Development scripts set it to the project `data` directory when it is unset.
- **`PHONE_ASSISTANT_MODELS_DIR`**: optional override for the bundled ASR models directory. When unset, development uses `<repo>/models` and a packaged build uses `models` next to the executable. The fetch script writes into this directory.
- **`HF_ENDPOINT`**: optional Hugging Face Hub base URL used by `scripts/fetch_asr_model.py`. Defaults to `https://huggingface.co`.
- **`QT_QPA_PLATFORM`**: `offscreen` runs Qt without showing the main window, for tests and CI.
- **`PHONE_ASSISTANT_SKIP_WIZARD`**: `1` skips first-run setup and opens the call page. Used by tests and local demos.
- **`LOCALAPPDATA`**: the system default. It determines the default data directory when neither `PHONE_ASSISTANT_DATA_DIR` nor `app.host_data_dir` is set.

## 5. Configuration

- Defaults live in `config/default.yaml`, which is under version control. Editing it affects every user.
- User overrides live in `config.yaml` inside the active data directory and are deep-merged with the defaults. Write only the keys you want to override. Saving from the Settings page writes this file.
- The key reference is section 9.1 of [Contracts](Contracts).

### Development overrides

These are the overrides meant for local development. They apply only to the current process or the current machine's user config. They do not change the packaged defaults.

- **`PHONE_ASSISTANT_DATA_DIR`**. Moves config, database, recordings, and logs to another directory. `scripts/dev.ps1` and `scripts/start.ps1` set this to `<project>\data` when the variable is unset. To use a different folder for one session:

```powershell
$env:PHONE_ASSISTANT_DATA_DIR = "D:\tmp\phone-assistant-data"
.\scripts\dev.ps1
```

- **`PHONE_ASSISTANT_MOCK`**. Set to `1` to run without a GPU or Ollama. ASR and LLM both use mocks, and the app stays local-only.
- **`QT_QPA_PLATFORM`**. Set to `offscreen` for tests. Do not set this for a normal desktop run.
- **`app.host_data_dir` in `config/default.yaml`**. Overrides the data directory when the environment variable is unset. Leave it `null` unless every launch from this checkout should use the same folder. A value written only in the user `config.yaml` does not take effect, because that file is read after the data directory is already chosen.
- **User `config.yaml`**. After the data directory is chosen, any key in section 9.1 of [Contracts](Contracts) can be overridden here: `local_only`, audio device and silence thresholds, ASR provider and model, translation and suggestion providers, LLM endpoints, recording, privacy notice, and hotkeys.
- **Cloud API key**. Not a config file value. Store it in Windows Credential Manager, or enter it on the Settings page.

Installed builds started from the Start menu do not set `PHONE_ASSISTANT_DATA_DIR`, so they keep using `%LOCALAPPDATA%\AIPhoneAssistant`.

Example: fully offline

```yaml
app:
  local_only: true
suggest:
  provider: local
```

Store the cloud API key in Windows Credential Manager. Nothing is written to a file:

```powershell
py -3.12 -c "from phone_assistant.settings import set_secret; set_secret('phone_assistant_cloud_api_key', input('API key: '))"
```

You can also enter it on the Settings page. To use a different cloud provider, point `llm.cloud_base_url` at any OpenAI-compatible endpoint.

## 6. Data directory

Development scripts store data in `<project>\data`. An installed app stores data in `%LOCALAPPDATA%\AIPhoneAssistant`. The commands below use the development directory. Replace it with the installed path when working on an installed build.

```powershell
# Open the development data directory
explorer ".\data"

# Follow the log
Get-Content ".\data\logs\phone_assistant.log" -Tail 50 -Wait

# Re-trigger first-run setup (delete the setup-complete marker)
Remove-Item ".\data\.setup_complete"

# Reset development data (irreversible)
Remove-Item -Recurse -Force ".\data"
```

## 7. Tests

```powershell
.\scripts\test.ps1                                        # full suite

# Manual run when dependencies are already installed
$env:PHONE_ASSISTANT_MOCK = "1"; $env:QT_QPA_PLATFORM = "offscreen"
py -3.12 -m pytest                                        # all
py -3.12 -m pytest tests/test_memory.py                   # one file
py -3.12 -m pytest -k clarification                       # filter by name
py -3.12 -m pytest tests/integration                      # integration only
py -3.12 -m pytest -x -vv                                 # stop on first failure, verbose
```

Test strategy and acceptance criteria are in [TESTING.md](TESTING.md).

## 8. Lint

`pyproject.toml` configures ruff with line length 100 and target py312, but ruff is not in the dev extra and must be installed separately:

```powershell
py -3.12 -m pip install ruff
py -3.12 -m ruff check src tests
py -3.12 -m ruff format --check src tests
```

## 9. ASR evaluation

1. Fetch the local ASR model if needed: `py -3.12 scripts/fetch_asr_model.py`. A complete `models/large-v3-turbo/` cache is reused.
2. Put labeled WAV files, 16 kHz mono, in `eval/samples/`. Real recordings stay gitignored. The public VCTK subset in `eval/samples/vctk20/` is tracked. The phone20-vctk helper sources are tracked; `prepare.py build` outputs stay gitignored.
3. Write `eval/samples/manifest.jsonl`, one object per line: `{"audio": "hr_sample.wav", "reference": "what is your expected salary range"}`.
4. Run:

```powershell
py -3.12 eval/run_eval.py                  # local Whisper
py -3.12 eval/run_eval.py --use-mock       # exercise the script path
py -3.12 eval/run_eval.py --samples-dir D:\my_samples
```

The output is JSON with `average_wer` and a row per sample.

## 10. Packaging and release

```powershell
.\scripts\deploy.ps1                        # staged folder: dist/phone-assistant/
.\scripts\package.ps1                       # installer: dist/AIPhoneAssistant-Setup.exe
```

- PyInstaller spec: `packaging/phone_assistant.spec`. Onedir, no console window. Bundles `config/default.yaml` under `_internal/config/`, PySide6 platform plugins, optional NVIDIA CUDA DLLs from the `[asr]` wheels, and hidden imports for `faster_whisper` / `ctranslate2`.
- `deploy.ps1` downloads the ASR model when the local cache is missing, runs PyInstaller when `packaging/phone_assistant.spec`, `pyproject.toml`, or `config/default.yaml` change (fingerprint in `build/deploy-fingerprint.txt`), then always copies `models/` beside the executable. Deploy fails the layout check if Qt plugins, config, or `model.bin` are missing.
- Inno Setup script: `packaging/installer.iss`. `package.ps1` requires `iscc` on PATH.
- A new release must update the version in three places: `pyproject.toml`, `src/phone_assistant/__init__.py`, and `packaging/installer.iss`.
- The build does not include Ollama. The user still has to provide the local LLM. See section 2.
- Validate release builds in a clean environment. Do not rely on IDE-specific PATH entries or Qt installs to fix missing DLLs.

## 11. Troubleshooting

**`No module named pytest`.** Dev dependencies are not installed. Run `py -3.12 -m pip install -e ".[dev]"`.

**Captions always show the same line, "What is your expected salary range?"** Mock ASR is active. Either `PHONE_ASSISTANT_MOCK=1` is set, or local Whisper failed to initialize. Check that `[asr]` is installed, CUDA is available, and `models/large-v3-turbo/model.bin` exists. If the weights are missing, run `py -3.12 scripts/fetch_asr_model.py`.

**Self-check says Ollama is unreachable.** Run `ollama serve` and confirm `llm.ollama_base_url`.

**Self-check says the translation LLM is unavailable.** Live captions still work, but Chinese translation stays off until a usable local or cloud LLM is configured and the app is restarted. Typical causes: Ollama is not running, the configured local model is missing, the cloud API key is absent, or the cloud key is rejected.

**Global hotkeys do nothing.** Another program may own the same chord. Change it in the `hotkeys` section of `config.yaml`.

**Sound check reports clipping.** Lower the phone speaker volume, or move the phone farther away. 20–30 cm is a good distance.

**`.ps1` scripts will not run.** Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.
