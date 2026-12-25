from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from eval.dataset import PHONE20_COUNT, load_dataset
from eval.metrics import phrase_whole_word_hits

REPO = Path(__file__).resolve().parents[1]
TEMPLATE = REPO / "eval" / "phone20.template.jsonl"


def _template_rows() -> list[dict]:
    rows = []
    for line in TEMPLATE.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _write_pcm_wav(
    path: Path,
    *,
    seconds: float = 1.0,
    freq: float = 440.0,
    sample_rate: int = 16_000,
    channels: int = 1,
    subtype: str = "PCM_16",
) -> None:
    count = int(sample_rate * seconds)
    t = np.arange(count, dtype=np.float32) / sample_rate
    tone = (0.2 * np.sin(2 * np.pi * freq * t)).astype(np.float32)
    audio = tone if channels == 1 else np.column_stack([tone, tone * 0.9])
    sf.write(path, audio, sample_rate, subtype=subtype)


def materialize_phone20(
    tmp_path: Path,
    *,
    seconds: float = 1.0,
    rows: list[dict] | None = None,
) -> Path:
    root = tmp_path / "phone20"
    root.mkdir(parents=True, exist_ok=True)
    manifest_rows = [dict(row) for row in (rows or _template_rows())]
    for index, row in enumerate(manifest_rows):
        _write_pcm_wav(root / row["audio"], seconds=seconds, freq=400.0 + index, subtype="FLOAT")
    (root / "manifest.jsonl").write_text(
        "\n".join(json.dumps(row) for row in manifest_rows) + "\n",
        encoding="utf-8",
    )
    return root


def _mutated_manifest(tmp_path: Path, mutate) -> Path:
    rows = [dict(row) for row in _template_rows()]
    mutate(rows)
    return materialize_phone20(tmp_path, rows=rows)


def test_template_keywords_match_reference_whole_words():
    rows = _template_rows()
    assert len(rows) == PHONE20_COUNT
    for row in rows:
        keywords = row.get("keywords", [])
        reference = row["reference"]
        hits, total = phrase_whole_word_hits(keywords, reference)
        assert hits == total
        assert total == len(keywords)


def test_phone20_loads_template_fixture(tmp_path: Path):
    root = materialize_phone20(tmp_path)
    first, fp1 = load_dataset(root, phone20=True)
    second, fp2 = load_dataset(root, phone20=True)
    assert len(first) == PHONE20_COUNT
    assert fp1 == fp2
    for accent in ("en-IN", "en-AU"):
        group = [item for item in first if item.accent == accent]
        assert len(group) == 10
        assert sum(item.condition == "clear" for item in group) == 1
        assert sum(item.condition == "speakerphone" for item in group) == 9


def test_legacy_manifest_keeps_audio_path(tmp_path: Path):
    root = tmp_path / "legacy"
    root.mkdir()
    _write_pcm_wav(root / "a.wav", freq=300.0)
    _write_pcm_wav(root / "clip-b.wav", freq=301.0)
    (root / "manifest.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"audio": "a.wav", "reference": "first line"}),
                json.dumps({"audio": "clip-b.wav", "reference": "version 2.0 release"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    samples, _ = load_dataset(root, phone20=False)
    assert samples[0].audio == "a.wav"
    assert samples[1].audio == "clip-b.wav"
    assert samples[1].reference == "version 2.0 release"


@pytest.mark.parametrize(
    ("mutate", "pattern"),
    [
        (
            lambda rows: rows.append(
                {**rows[0], "id": "extra_sample", "audio": "extra_sample.wav"}
            ),
            "expected 20 samples",
        ),
        (lambda rows: rows.__setitem__(0, {**rows[0], "reference": "..."}), "invalid reference"),
        (lambda rows: rows.__setitem__(0, {**rows[0], "keywords": None}), "must not be null"),
        (
            lambda rows: rows.__setitem__(0, {**rows[0], "keywords": ["missing phrase"]}),
            "not found in reference",
        ),
        (
            lambda rows: rows.__setitem__(0, {**rows[0], "speech_start_ms": 500}),
            "both speech_start_ms and speech_end_ms",
        ),
        (lambda rows: rows.__setitem__(1, {**rows[1], "accent": "en-AU"}), "expected 10 samples"),
        (
            lambda rows: rows.__setitem__(2, {**rows[2], "condition": "clear"}),
            "1 clear and 9 speakerphone",
        ),
    ],
)
def test_phone20_validation(tmp_path: Path, mutate, pattern: str):
    root = _mutated_manifest(tmp_path, mutate)
    with pytest.raises(ValueError, match=pattern):
        load_dataset(root, phone20=True)


def test_phone20_rejects_speech_end_past_duration(tmp_path: Path):
    root = materialize_phone20(tmp_path, seconds=1.0)
    rows = [dict(row) for row in _template_rows()]
    rows[0]["speech_start_ms"] = 0
    rows[0]["speech_end_ms"] = 1001
    root = materialize_phone20(tmp_path / "speech", rows=rows, seconds=1.0)
    with pytest.raises(ValueError, match="exceed audio duration"):
        load_dataset(root, phone20=True)


def test_phone20_rejects_duplicate_pcm(tmp_path: Path):
    root = materialize_phone20(tmp_path)
    (root / "in02.wav").write_bytes((root / "in01.wav").read_bytes())
    with pytest.raises(ValueError, match="duplicate audio content"):
        load_dataset(root, phone20=True)


def test_fingerprint_tracks_reference_salary_word(tmp_path: Path):
    root = materialize_phone20(tmp_path)
    _, before = load_dataset(root, phone20=True)
    rows = [dict(row) for row in _template_rows()]
    rows[0]["keywords"] = ["salary"]
    mutated = materialize_phone20(tmp_path / "variant", rows=rows)
    _, after = load_dataset(mutated, phone20=True)
    assert before != after


def test_phone20_cli_mock_output_and_baseline(tmp_path: Path):
    root = materialize_phone20(tmp_path)
    baseline = tmp_path / "baseline.json"
    output = tmp_path / "repeat.json"
    base_cmd = [
        sys.executable,
        "-m",
        "eval.run_eval",
        "--phone20",
        "--samples-dir",
        str(root),
        "--use-mock",
    ]
    subprocess.run([*base_cmd, "--output", str(baseline)], cwd=REPO, check=True)
    report = json.loads(baseline.read_text(encoding="utf-8"))
    assert report["overall"]["count"] == PHONE20_COUNT
    assert set(report["by_accent"]) == {"en-IN", "en-AU"}
    assert set(report["by_condition"]) == {"clear", "speakerphone"}
    assert len(report["by_accent_condition"]) == 4

    subprocess.run(
        [*base_cmd, "--baseline", str(baseline), "--output", str(output)],
        cwd=REPO,
        check=True,
    )
    repeat = json.loads(output.read_text(encoding="utf-8"))
    delta = repeat["baseline_delta"]
    assert delta["corpus_wer"] == 0.0
    assert delta["keyword_hit_rate"] == 0.0