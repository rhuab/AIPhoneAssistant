from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import soundfile as sf

from eval.metrics import phrase_whole_word_hits, tokenize_normalized

SAMPLE_RATE = 16_000
MAX_DURATION_S = 30.0
PHONE20_COUNT = 20
PHONE20_ACCENTS = frozenset({"en-IN", "en-AU"})
PHONE20_CONDITIONS = frozenset({"clear", "speakerphone"})
SAFE_ID = re.compile(r"^[A-Za-z0-9_-]+$")


@dataclass
class Sample:
    id: str
    accent: str
    condition: str
    reference: str
    keywords: list[str]
    speech_start_ms: int | None
    speech_end_ms: int | None
    samples: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float32))
    audio: str = ""

    @property
    def duration_ms(self) -> float:
        if self.samples.size == 0:
            return 0.0
        return float(self.samples.size) / SAMPLE_RATE * 1000.0


def load_dataset(directory: Path, *, phone20: bool = False) -> tuple[list[Sample], str]:
    base = directory.resolve()
    manifest = base / "manifest.jsonl"
    if not manifest.is_file():
        raise ValueError("manifest.jsonl is missing")

    samples: list[Sample] = []
    seen_ids: set[str] = set()
    pcm_digests: dict[bytes, str] = {}

    for index, row in enumerate(_read_manifest_rows(manifest), start=1):
        sample = _parse_row(row, index=index, phone20=phone20, seen_ids=seen_ids)
        audio_path = _resolve_audio_path(base, sample.audio)
        audio = _read_audio(audio_path, sample.id, phone20=phone20)
        pcm_key = np.ascontiguousarray(audio, dtype=np.float32).tobytes()
        digest = hashlib.sha256(pcm_key).digest()
        if digest in pcm_digests:
            raise ValueError(
                f"duplicate audio content for samples {pcm_digests[digest]} and {sample.id}"
            )
        pcm_digests[digest] = sample.id
        sample.samples = audio
        _validate_speech_bounds(sample)
        samples.append(sample)

    if phone20:
        _validate_phone20_composition(samples)

    return samples, _dataset_fingerprint(samples)


def _read_manifest_rows(manifest: Path) -> list[dict]:
    rows: list[dict] = []
    for line_no, line in enumerate(manifest.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"manifest.jsonl line {line_no} is not valid JSON") from exc
        if not isinstance(row, dict):
            raise ValueError(f"manifest.jsonl line {line_no} must be a JSON object")
        rows.append(row)
    if not rows:
        raise ValueError("manifest.jsonl has no samples")
    return rows


def _parse_row(row: dict, *, index: int, phone20: bool, seen_ids: set[str]) -> Sample:
    if phone20:
        for key in ("id", "accent", "condition", "reference", "audio"):
            if key not in row:
                raise ValueError(f"sample {row.get('id', index)} is missing field {key}")
        sample_id = _parse_id(row["id"])
        accent = str(row["accent"]).strip()
        condition = str(row["condition"]).strip()
        if accent not in PHONE20_ACCENTS:
            raise ValueError(f"sample {sample_id} has invalid accent")
        if condition not in PHONE20_CONDITIONS:
            raise ValueError(f"sample {sample_id} has invalid condition")
        reference = _normalize_reference(row["reference"], sample_id, strict=phone20)
    else:
        for key in ("audio", "reference"):
            if key not in row:
                raise ValueError(f"manifest entry {index} is missing field {key}")
        sample_id = _parse_id(row["id"]) if str(row.get("id", "")).strip() else f"{index:04d}"
        accent = str(row.get("accent", "")).strip()
        condition = str(row.get("condition", "")).strip()
        reference = _normalize_reference(row["reference"], sample_id, strict=False)

    if sample_id in seen_ids:
        raise ValueError(f"duplicate sample id: {sample_id}")
    seen_ids.add(sample_id)

    audio_name = _parse_audio_name(row["audio"], sample_id)
    keywords = _parse_keywords(row, reference, sample_id)
    speech_start_ms = _parse_optional_ms(row.get("speech_start_ms"), sample_id)
    speech_end_ms = _parse_optional_ms(row.get("speech_end_ms"), sample_id)

    return Sample(
        id=sample_id,
        accent=accent,
        condition=condition,
        reference=reference,
        keywords=keywords,
        speech_start_ms=speech_start_ms,
        speech_end_ms=speech_end_ms,
        audio=audio_name,
    )


def _parse_id(value: object) -> str:
    sample_id = str(value).strip()
    if not sample_id or not SAFE_ID.fullmatch(sample_id):
        raise ValueError("sample id must be a non-empty safe identifier")
    return sample_id


def _parse_audio_name(value: object, sample_id: str) -> str:
    name = str(value).strip()
    if not name or name != Path(name).name:
        raise ValueError(f"sample {sample_id} audio must be a single file name")
    if "/" in name or "\\" in name or ".." in name:
        raise ValueError(f"sample {sample_id} audio path is invalid")
    if Path(name).suffix.lower() != ".wav":
        raise ValueError(f"sample {sample_id} audio must be a WAV file")
    return name


def _normalize_reference(value: object, sample_id: str, *, strict: bool) -> str:
    if value is None:
        raise ValueError(f"sample {sample_id} reference must not be null")
    reference = str(value).strip()
    if strict and not reference:
        raise ValueError(f"sample {sample_id} has empty reference")
    if not tokenize_normalized(reference):
        raise ValueError(f"sample {sample_id} has invalid reference")
    if strict:
        return reference
    return str(value)


def _parse_keywords(row: dict, reference: str, sample_id: str) -> list[str]:
    if "keywords" not in row:
        return []
    value = row["keywords"]
    if value is None:
        raise ValueError(f"sample {sample_id} keywords must not be null")
    if not isinstance(value, list):
        raise ValueError(f"sample {sample_id} keywords must be a list")
    keywords: list[str] = []
    for item in value:
        keyword = str(item).strip()
        if not keyword:
            raise ValueError(f"sample {sample_id} has empty keyword")
        hits, total = phrase_whole_word_hits([keyword], reference)
        if hits != total:
            raise ValueError(f"sample {sample_id} has keyword not found in reference")
        keywords.append(keyword)
    return keywords


def _parse_optional_ms(value: object, sample_id: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"sample {sample_id} speech timestamps must be integers or null")
    if value < 0:
        raise ValueError(f"sample {sample_id} speech timestamp must be non-negative")
    return value


def _resolve_audio_path(base: Path, rel: str) -> Path:
    resolved = (base / Path(rel)).resolve()
    try:
        resolved.relative_to(base)
    except ValueError as exc:
        raise ValueError("audio path escapes sample directory") from exc
    if not resolved.is_file():
        raise ValueError(f"audio file not found for sample path {rel!r}")
    return resolved


def _read_audio(path: Path, sample_id: str, *, phone20: bool) -> np.ndarray:
    try:
        with sf.SoundFile(path) as handle:
            if handle.format != "WAV":
                raise ValueError(f"sample {sample_id} audio must be WAV")
            if handle.samplerate != SAMPLE_RATE:
                raise ValueError(f"sample {sample_id} audio must be {SAMPLE_RATE} Hz")
            if handle.channels != 1:
                raise ValueError(f"sample {sample_id} audio must be mono")
            if handle.frames <= 0:
                raise ValueError(f"sample {sample_id} audio is empty")
            duration_s = handle.frames / float(handle.samplerate)
            if phone20 and duration_s > MAX_DURATION_S:
                raise ValueError(f"sample {sample_id} audio exceeds {MAX_DURATION_S:g}s")
            audio = handle.read(dtype="float32", always_2d=False)
    except ValueError:
        raise
    except (OSError, RuntimeError) as exc:
        raise ValueError(f"sample {sample_id} audio is not readable") from exc

    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim == 2:
        audio = audio[:, 0]
    if audio.ndim != 1 or not np.isfinite(audio).all():
        raise ValueError(f"sample {sample_id} audio is invalid")
    return audio


def _validate_speech_bounds(sample: Sample) -> None:
    if sample.speech_start_ms is None and sample.speech_end_ms is None:
        return
    if sample.speech_start_ms is None or sample.speech_end_ms is None:
        raise ValueError(f"sample {sample.id} must set both speech_start_ms and speech_end_ms")
    max_ms = int(np.floor(sample.duration_ms))
    if sample.speech_start_ms >= sample.speech_end_ms:
        raise ValueError(f"sample {sample.id} has invalid speech time range")
    if sample.speech_start_ms > max_ms or sample.speech_end_ms > max_ms:
        raise ValueError(f"sample {sample.id} speech timestamps exceed audio duration")


def _validate_phone20_composition(samples: list[Sample]) -> None:
    if len(samples) != PHONE20_COUNT:
        raise ValueError(f"expected {PHONE20_COUNT} samples, found {len(samples)}")
    by_accent: dict[str, list[Sample]] = {accent: [] for accent in PHONE20_ACCENTS}
    for sample in samples:
        by_accent[sample.accent].append(sample)
    for accent in PHONE20_ACCENTS:
        group = by_accent[accent]
        if len(group) != 10:
            raise ValueError(f"expected 10 samples for accent {accent}, found {len(group)}")
        clear_count = sum(1 for item in group if item.condition == "clear")
        speaker_count = sum(1 for item in group if item.condition == "speakerphone")
        if clear_count != 1 or speaker_count != 9:
            raise ValueError(f"accent {accent} must have 1 clear and 9 speakerphone samples")


def _dataset_fingerprint(samples: list[Sample]) -> str:
    hasher = hashlib.sha256()
    for sample in sorted(samples, key=lambda item: item.id):
        record = {
            "id": sample.id,
            "accent": sample.accent,
            "condition": sample.condition,
            "reference": sample.reference,
            "keywords": sample.keywords,
            "speech_start_ms": sample.speech_start_ms,
            "speech_end_ms": sample.speech_end_ms,
            "audio": sample.audio,
        }
        hasher.update(json.dumps(record, sort_keys=True, separators=(",", ":")).encode("utf-8"))
        hasher.update(np.ascontiguousarray(sample.samples, dtype=np.float32).tobytes())
    return hasher.hexdigest()