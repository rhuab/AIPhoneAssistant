from __future__ import annotations

import argparse
import json
import sys
import time
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from eval.dataset import Sample, load_dataset
from eval.metrics import build_eval_row, build_safe_report, compare_baseline, legacy_summary, snapshot_eval_config
from phone_assistant.settings.config import load_config


class _GuardedTranscriber:
    def __init__(self, inner: object, *, allow_mock: bool) -> None:
        self._inner = inner
        self._allow_mock = allow_mock

    @property
    def active_provider(self) -> str:
        return str(getattr(self._inner, "active_provider", "mock"))

    def transcribe(self, samples: np.ndarray, is_final: bool) -> Any:
        transcribe = getattr(self._inner, "transcribe")
        result = transcribe(samples, is_final)
        self._check_provider()
        return result

    def _check_provider(self) -> None:
        if not self._allow_mock and self.active_provider == "mock":
            raise RuntimeError("ASR active_provider switched to mock; refusing to score benchmark")


def _resolve_samples_dir(args: argparse.Namespace) -> Path:
    if args.samples_dir is not None:
        return args.samples_dir
    if args.phone20:
        return Path("eval/samples/phone20")
    return Path("eval/samples")


def _legacy_cli(args: argparse.Namespace) -> bool:
    return (
        not args.phone20
        and args.mode == "offline"
        and args.repeat == 1
        and not args.validate_only
        and args.output is None
        and args.baseline is None
        and args.beam_size is None
    )


def _annotated_count(samples: list[Sample]) -> int:
    return sum(
        1
        for item in samples
        if item.speech_start_ms is not None and item.speech_end_ms is not None
    )


def _validate_samples(samples: list[Sample]) -> None:
    if not samples:
        raise ValueError("dataset is empty")
    for item in samples:
        if item.samples.size == 0:
            raise ValueError(f"sample {item.id!r} has no audio")
        if not item.reference.strip():
            raise ValueError(f"sample {item.id!r} has empty reference")


def _apply_eval_config(config: dict, *, use_mock: bool, beam_size: int | None) -> dict:
    cfg = deepcopy(config)
    app = cfg.setdefault("app", {})
    asr = cfg.setdefault("asr", {})
    app["local_only"] = True
    if use_mock:
        asr["provider"] = "mock"
    else:
        asr["provider"] = "local"
        asr["fallback"] = None
    if beam_size is not None:
        asr["beam_size"] = beam_size
    return cfg


def _check_output_path(path: Path) -> None:
    if path.suffix.lower() != ".json":
        raise ValueError("--output must be a .json file path")


def _load_baseline(
    path: Path,
    *,
    dataset_fingerprint: str,
    mode: str,
    provider: str,
) -> dict[str, Any]:
    if not path.is_file():
        raise ValueError("baseline file not found")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError("baseline file is not valid JSON") from exc
    if not isinstance(data, dict):
        raise ValueError("baseline file must be a JSON object")
    for key, expected in (
        ("dataset_fingerprint", dataset_fingerprint),
        ("mode", mode),
        ("provider", provider),
    ):
        if data.get(key) != expected:
            raise ValueError(f"baseline mismatch on {key}")
    return data


def _transcribe_sample(
    sample: Sample,
    *,
    mode: str,
    config: dict,
    transcriber: _GuardedTranscriber,
) -> dict[str, Any]:
    audio = np.asarray(sample.samples, dtype=np.float32)
    if mode == "replay":
        from eval.replay import replay

        outcome = replay(
            audio,
            config,
            transcriber,
            speech_start_ms=sample.speech_start_ms,
            speech_end_ms=sample.speech_end_ms,
        )
        result = asdict(outcome)
        result["hypothesis"] = result.pop("text")
        return result
    start = time.perf_counter()
    text = str(transcriber.transcribe(audio, is_final=True).text)
    return {
        "hypothesis": text,
        "asr_ms": (time.perf_counter() - start) * 1000.0,
        "first_partial_ms": None,
        "final_ms": None,
        "partial_count": 0,
        "final_count": 0,
    }


def run_evaluation(args: argparse.Namespace) -> dict[str, Any]:
    if args.output is not None and args.baseline is not None:
        if args.output.resolve() == args.baseline.resolve():
            raise ValueError("--output and --baseline must not be the same path")
    if args.output is not None:
        _check_output_path(args.output)
    if args.beam_size is not None and args.beam_size <= 0:
        raise ValueError("--beam-size must be > 0")

    samples_dir = _resolve_samples_dir(args)
    samples, fingerprint = load_dataset(samples_dir, phone20=bool(args.phone20))
    _validate_samples(samples)

    if args.validate_only:
        return {
            "validate_only": True,
            "samples_dir": str(samples_dir),
            "dataset_fingerprint": fingerprint,
            "count": len(samples),
            "annotated_count": _annotated_count(samples),
        }

    use_mock = bool(args.use_mock)
    mode = str(args.mode)
    provider_name = "mock" if use_mock else "local"
    baseline_doc: dict[str, Any] | None = None
    if args.baseline is not None:
        baseline_doc = _load_baseline(
            args.baseline,
            dataset_fingerprint=fingerprint,
            mode=mode,
            provider=provider_name,
        )

    config = _apply_eval_config(load_config(), use_mock=use_mock, beam_size=args.beam_size)
    config_snapshot = snapshot_eval_config(config, beam_size_override=args.beam_size)

    service: Any = None
    warmup_ms: float | None = None
    all_rows: list[dict[str, Any]] = []

    try:
        if use_mock:
            from phone_assistant.transcription.providers.mock import MockAsrProvider

            inner: Any = MockAsrProvider()
        else:
            from phone_assistant.transcription.service import TranscriptionService
            from phone_assistant.transcription.worker import TranscriptionWorkerSupervisor

            worker = TranscriptionWorkerSupervisor(config)
            service = TranscriptionService(config, cloud_provider=None, worker=worker)
            inner = service
            started = time.perf_counter()
            service.warmup()
            warmup_ms = (time.perf_counter() - started) * 1000.0

        transcriber = _GuardedTranscriber(inner, allow_mock=use_mock)
        transcriber._check_provider()

        for run_idx in range(1, int(args.repeat) + 1):
            for sample in samples:
                outcome = _transcribe_sample(sample, mode=mode, config=config, transcriber=transcriber)
                all_rows.append(
                    build_eval_row(
                        sample_id=sample.id,
                        run=run_idx,
                        accent=sample.accent,
                        condition=sample.condition,
                        reference=sample.reference,
                        keywords=sample.keywords,
                        duration_ms=float(sample.duration_ms),
                        **outcome,
                    )
                )
    finally:
        if service is not None:
            service.stop()

    if _legacy_cli(args) and mode == "offline":
        first_pass = [r for r in all_rows if r["run"] == 1]
        return legacy_summary(first_pass, audio_names=[sample.audio for sample in samples])

    report = build_safe_report(
        dataset_fingerprint=fingerprint,
        mode=mode,
        provider=provider_name,
        config_snapshot=config_snapshot,
        warmup_ms=warmup_ms,
        rows=all_rows,
        repeat=int(args.repeat),
    )
    if baseline_doc is not None:
        report["baseline_delta"] = compare_baseline(report, baseline_doc)
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate ASR on labeled WAV samples (offline final or replay latency).",
        epilog="Examples: eval/run_eval.py --use-mock --samples-dir path; --phone20 --validate-only; --output report.json",
    )
    parser.add_argument("--samples-dir", type=Path, default=None, help="Dataset directory with manifest.jsonl")
    parser.add_argument("--phone20", action="store_true", help="Use eval/samples/phone20 benchmark layout")
    parser.add_argument("--use-mock", action="store_true", help="Mock ASR (no GPU worker)")
    parser.add_argument("--validate-only", action="store_true", help="Load/validate dataset only")
    parser.add_argument("--mode", choices=("offline", "replay"), default="offline")
    parser.add_argument("--output", type=Path, default=None, help="Write report JSON (must end with .json)")
    parser.add_argument("--baseline", type=Path, default=None, help="Compare to prior report before running")
    parser.add_argument("--repeat", type=int, default=1, help="Repeat full dataset N times")
    parser.add_argument("--beam-size", type=int, default=None, help="Override ASR beam size (>0)")
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.repeat < 1:
        parser.error("--repeat must be >= 1")
    try:
        report = run_evaluation(args)
    except (ValueError, RuntimeError) as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(2) from None
    text = json.dumps(report, ensure_ascii=False, indent=2)
    print(text)
    if args.output is not None:
        args.output.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()