# -*- mode: python ; coding: utf-8 -*-

import sys
from pathlib import Path

project_root = Path(SPECPATH).resolve().parent


def _collect_nvidia_binaries() -> list[tuple[str, str]]:
    binaries: list[tuple[str, str]] = []
    nvidia_root = Path(sys.prefix) / "Lib" / "site-packages" / "nvidia"
    if not nvidia_root.is_dir():
        return binaries
    for package in ("cublas", "cudnn", "cuda_runtime", "cuda_nvrtc"):
        bin_dir = nvidia_root / package / "bin"
        if not bin_dir.is_dir():
            continue
        for dll in bin_dir.glob("*.dll"):
            binaries.append((str(dll), f"nvidia/{package}/bin"))
    return binaries


a = Analysis(
    [str(project_root / "src" / "phone_assistant" / "__main__.py")],
    pathex=[str(project_root / "src")],
    binaries=_collect_nvidia_binaries(),
    datas=[(str(project_root / "config" / "default.yaml"), "config")],
    hiddenimports=[
        "phone_assistant",
        "faster_whisper",
        "ctranslate2",
        "onnxruntime",
        "av",
        "tokenizers",
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="phone-assistant",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=["model.bin"],
    name="phone-assistant",
)