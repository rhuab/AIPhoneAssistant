# Local ASR models

The application loads local Whisper weights from this directory. It does not download models at runtime. The weight files are not stored in git.

## Layout

```
models/
└── large-v3-turbo/
    ├── config.json
    ├── model.bin
    ├── preprocessor_config.json
    ├── tokenizer.json
    └── vocabulary.json
```

`asr.local_model` in `config/default.yaml` must match a subdirectory name here. The default is `large-v3-turbo`.

These files are the CTranslate2 conversion `mobiuslabsgmbh/faster-whisper-large-v3-turbo`. Original Whisper weights are MIT-licensed.

Development scripts download the files before local start, tests, and packaging. If `model.bin` and the companion files are already present, the local cache is reused. You can also fetch them manually:

```powershell
py -3.12 scripts/fetch_asr_model.py
```

Set `HF_ENDPOINT` to use a Hugging Face mirror.

Development loads `models/` from the repository root. A packaged build copies this folder next to `phone-assistant.exe`.
