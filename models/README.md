# Bundled ASR models

The application loads local Whisper weights from this directory. It does not download models at runtime.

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

`model.bin` is tracked with Git LFS. After clone, run `git lfs pull` if the file is missing.

Development loads `models/` from the repository root. A packaged build copies this folder next to `phone-assistant.exe`.
