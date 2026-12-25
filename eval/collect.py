from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import sounddevice as sd
import soundfile as sf

from eval.dataset import MAX_DURATION_S, SAMPLE_RATE

_TEMPLATE = Path(__file__).resolve().parent / "phone20.template.jsonl"
_DEFAULT_DIR = Path("eval/samples/phone20")


def _samples_dir(arg: Path | None) -> Path:
    return (arg or _DEFAULT_DIR).resolve()


def _load_row(samples_dir: Path, sample_id: str) -> dict:
    manifest = samples_dir / "manifest.jsonl"
    if not manifest.is_file():
        raise ValueError("manifest.jsonl is missing; run with --init first")
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if str(row.get("id", "")).strip() == sample_id:
            return row
    raise ValueError(f"unknown sample id: {sample_id!r}")


def _wav_path(samples_dir: Path, sample_id: str, audio_rel: str) -> Path:
    name = str(audio_rel).strip()
    expected = f"{sample_id}.wav"
    if name != expected:
        raise ValueError(f"audio must be {expected!r}")
    rel = Path(name)
    if rel.is_absolute() or ".." in rel.parts or len(rel.parts) != 1:
        raise ValueError("audio path must be a single file name inside the sample directory")
    target = (samples_dir / rel).resolve()
    if target.parent != samples_dir:
        raise ValueError("audio path escapes sample directory")
    return target


def cmd_init(samples_dir: Path) -> None:
    samples_dir.mkdir(parents=True, exist_ok=True)
    manifest = samples_dir / "manifest.jsonl"
    if not _TEMPLATE.is_file():
        raise ValueError("phone20 template is missing")
    try:
        with manifest.open("x", encoding="utf-8") as fh:
            fh.write(_TEMPLATE.read_text(encoding="utf-8"))
    except FileExistsError as exc:
        raise ValueError(f"refusing to overwrite existing {manifest}") from exc
    print(f"Wrote {manifest}")


def _consent(prompt: str, *, stdin) -> bool:
    answer = stdin(prompt).strip().lower()
    return answer in {"y", "yes"}


def _record_mono(*, stdin, input_stream_cls=sd.InputStream, monotonic=time.monotonic) -> np.ndarray:
    stdin("Press Enter to start recording…")
    chunks: list[np.ndarray] = []
    started = monotonic()

    def callback(indata, _frames, _time, _status) -> None:  # noqa: ANN001
        if monotonic() - started >= MAX_DURATION_S:
            raise sd.CallbackStop
        chunks.append(indata.copy())

    print(
        "Recording… Press Enter to stop early (hard limit 30 s). "
        "If the stream stops at 30 s, you must still press Enter here before the save prompt."
    )
    with input_stream_cls(
        samplerate=SAMPLE_RATE, channels=1, dtype="float32", callback=callback
    ):
        stdin()

    if not chunks:
        raise ValueError("no audio captured")
    audio = np.concatenate(chunks, axis=0).reshape(-1)
    if audio.size > int(MAX_DURATION_S * SAMPLE_RATE):
        audio = audio[: int(MAX_DURATION_S * SAMPLE_RATE)]
    return audio


def cmd_record(
    samples_dir: Path,
    sample_id: str,
    *,
    stdin=input,
    input_stream_cls=sd.InputStream,
) -> None:
    row = _load_row(samples_dir, sample_id)
    wav_path = _wav_path(samples_dir, sample_id, str(row["audio"]))
    if wav_path.is_file():
        raise ValueError(f"refusing to overwrite existing audio: {wav_path.name}")

    print(f"id: {sample_id}")
    print(f"accent: {row.get('accent', '')}")
    print(f"condition: {row.get('condition', '')}")
    print(f"reference: {row.get('reference', '')}")
    print()
    print("You must have permission to record this utterance for evaluation.")
    if not _consent("Type yes to confirm and use the microphone: ", stdin=stdin):
        print("Aborted.", file=sys.stderr)
        raise SystemExit(1)

    audio = _record_mono(stdin=stdin, input_stream_cls=input_stream_cls)
    duration_s = audio.size / SAMPLE_RATE
    if not _consent(f"Save {wav_path.name} ({duration_s:.1f} s)? Type yes to write: ", stdin=stdin):
        print("Discarded without saving.", file=sys.stderr)
        raise SystemExit(1)

    try:
        with wav_path.open("xb") as handle:
            sf.write(handle, audio, SAMPLE_RATE, subtype="PCM_16", format="WAV")
    except FileExistsError as exc:
        raise ValueError(f"refusing to overwrite existing audio: {wav_path.name}") from exc
    print(f"Wrote {wav_path}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Interactive helper to record phone20 eval samples")
    p.add_argument("--init", action="store_true", help="Create manifest.jsonl from the template")
    p.add_argument("--id", dest="sample_id", metavar="ID", help="Record one manifest entry, e.g. in02")
    p.add_argument("--samples-dir", type=Path, default=None)
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    samples_dir = _samples_dir(args.samples_dir)
    if args.init and args.sample_id:
        build_parser().error("use either --init or --id, not both")
    if args.init:
        try:
            cmd_init(samples_dir)
        except ValueError as exc:
            print(str(exc), file=sys.stderr)
            raise SystemExit(2) from None
        return
    if not args.sample_id:
        build_parser().error("--id is required unless --init is set")
    try:
        cmd_record(samples_dir, str(args.sample_id).strip())
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(2) from exc


if __name__ == "__main__":
    main()