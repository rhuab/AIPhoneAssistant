#!/usr/bin/env python3
"""Local helper: VCTK clear sources -> phone20-vctk manifest, play list, split re-recording."""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 16_000
MAX_DUR_S = 30.0
GAP_S = 2.0
GAP_SAMPLES = int(GAP_S * SR)
PROTECT_SAMPLES = GAP_SAMPLES
PEAK_LIMIT = 0.72
PHONE_GAIN = 0.82
PAD_MS = 250
ENV_FRAME = int(0.01 * SR)
ENV_HOP = max(1, ENV_FRAME // 2)

CLEAR_IDS = ("in01", "au01")
SPEAKERPHONE_IDS = tuple(
    [f"in{i:02d}" for i in range(2, 11)] + [f"au{i:02d}" for i in range(2, 11)]
)
EXPECTED_IDS = tuple([f"in{i:02d}" for i in range(1, 11)] + [f"au{i:02d}" for i in range(1, 11)])

ATTRIBUTION = (
    "Yamagishi, Junichi; Veaux, Christophe; MacDonald, Kirsten (2019). "
    "VCTK Corpus (CC BY 4.0), https://creativecommons.org/licenses/by/4.0/ "
    "and https://doi.org/10.7488/ds/2645. "
    "play-on-phone.wav: level-normalized concatenation with 2 s gaps and 2 s lead/trail "
    "silence for phone playback only; speakerphone clips require physical re-recording."
)

ROOT = Path(__file__).resolve().parent
DEFAULT_VCTK = ROOT.parent / "vctk20"

SPLIT_MIN_NCC = 0.25
ENVELOPE_MIN_NCC = 0.20
SPLIT_ACCEPT_SCORE = 0.22
SPLIT_SOURCE_MAX_NCC = 0.92
PLAY_FILE_MAX_NCC = 0.85
SMOKE_MAX_ERR_MS = 100.0
GAP_MIN_SAMPLES = int(0.45 * GAP_SAMPLES)
GAP_MAX_SAMPLES = int(2.6 * GAP_SAMPLES)


def _fail(msg: str, code: int = 2) -> None:
    print(msg, file=sys.stderr)
    raise SystemExit(code)


def _read_manifest(path: Path) -> list[dict]:
    if not path.is_file():
        _fail(f"missing manifest: {path}")
    rows: list[dict] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            _fail(f"{path.name} line {line_no}: invalid JSON ({exc})")
        if not isinstance(row, dict):
            _fail(f"{path.name} line {line_no}: must be a JSON object")
        rows.append(row)
    if len(rows) != 20:
        _fail(f"{path.name}: expected 20 entries, found {len(rows)}")
    by_id = {str(r.get("id", "")).strip(): r for r in rows}
    missing = [sid for sid in EXPECTED_IDS if sid not in by_id]
    if missing:
        _fail(f"{path.name}: missing ids: {', '.join(missing)}")
    return [by_id[sid] for sid in EXPECTED_IDS]


def _assert_new(path: Path) -> None:
    if path.exists():
        _fail(f"refusing to overwrite existing file: {path}")


def _write_wav_exclusive(path: Path, audio: np.ndarray, *, max_dur_s: float | None = MAX_DUR_S) -> None:
    _assert_new(path)
    audio = np.ascontiguousarray(audio, dtype=np.float32)
    if audio.ndim != 1 or not np.isfinite(audio).all():
        _fail(f"invalid audio for {path.name}")
    if max_dur_s is not None and audio.size / SR > max_dur_s + 0.05:
        _fail(f"{path.name} would exceed {max_dur_s:g}s")
    with path.open("xb") as fh:
        sf.write(fh, audio, SR, subtype="PCM_16", format="WAV")


def read_mono_wav(path: Path) -> np.ndarray:
    try:
        with sf.SoundFile(path) as handle:
            channels = handle.channels
            in_sr = handle.samplerate
            audio = handle.read(dtype="float32", always_2d=True)
    except (OSError, RuntimeError) as exc:
        _fail(f"cannot read {path}: {exc}")
    audio = audio.mean(axis=1) if channels > 1 else audio[:, 0]
    audio = np.asarray(audio, dtype=np.float32)
    if not np.isfinite(audio).all() or audio.size == 0:
        _fail(f"invalid audio in {path}")
    if in_sr != SR:
        audio = _resample_linear(audio, in_sr, SR)
    return audio


def _resample_linear(audio: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return audio
    n_out = int(round(audio.size * sr_out / sr_in))
    if n_out < 1:
        _fail("audio too short after resample")
    x_in = np.linspace(0.0, 1.0, audio.size, endpoint=False)
    x_out = np.linspace(0.0, 1.0, n_out, endpoint=False)
    return np.interp(x_out, x_in, audio).astype(np.float32)


def _normalize_list(segments: list[np.ndarray]) -> list[np.ndarray]:
    rms = [float(np.sqrt(np.mean(s * s)) + 1e-9) for s in segments]
    target = float(np.median(rms))
    out: list[np.ndarray] = []
    for seg, r in zip(segments, rms):
        scaled = seg * (target / r) * PHONE_GAIN
        peak = float(np.max(np.abs(scaled)))
        if peak > PEAK_LIMIT:
            scaled = scaled * (PEAK_LIMIT / peak)
        out.append(scaled.astype(np.float32))
    return out


def _segment_energy(h: np.ndarray, m: int) -> np.ndarray:
    h2 = np.concatenate(([0.0], np.cumsum(h * h)))
    n_valid = h.size - m + 1
    return h2[m : m + n_valid] - h2[:n_valid]


def _ncc_peak(haystack: np.ndarray, needle: np.ndarray) -> tuple[int, float]:
    """Valid lag indices 0..h.size-m; peak uses |ncc| for phase inversion."""
    h = np.asarray(haystack, dtype=np.float64)
    n = np.asarray(needle, dtype=np.float64)
    m = n.size
    n_valid = h.size - m + 1
    if m < 1 or n_valid < 1:
        return 0, -1.0
    n = n - n.mean()
    n_norm = np.linalg.norm(n)
    if n_norm < 1e-9:
        return 0, -1.0
    size = 1 << (h.size + m - 1).bit_length()
    H = np.fft.rfft(h, n=size)
    N = np.fft.rfft(n[::-1], n=size)
    raw = np.fft.irfft(H * N, n=size)[m - 1 : h.size]
    if raw.size != n_valid:
        _fail("internal: cross-correlation length mismatch")
    denom = np.sqrt(_segment_energy(h, m)) * n_norm + 1e-9
    ncc = np.abs(raw / denom)
    idx = int(np.argmax(ncc))
    return idx, float(ncc[idx])


def _rms_envelope(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if x.size < ENV_FRAME:
        return np.array([float(np.sqrt(np.mean(x * x)) + 1e-9)])
    vals: list[float] = []
    for i in range(0, x.size - ENV_FRAME + 1, ENV_HOP):
        chunk = x[i : i + ENV_FRAME]
        vals.append(float(np.sqrt(np.mean(chunk * chunk)) + 1e-9))
    return np.asarray(vals, dtype=np.float64)


def _ncc_envelope_peak(haystack: np.ndarray, needle: np.ndarray) -> tuple[int, float]:
    he = _rms_envelope(haystack)
    ne = _rms_envelope(needle)
    if ne.size < 2 or he.size < ne.size:
        return 0, -1.0
    lag, peak = _ncc_peak(he, ne)
    return int(lag * ENV_HOP), peak


def _find_alignment(
    haystack: np.ndarray, needle: np.ndarray, hint: int, search_slack: int
) -> tuple[int, float, str]:
    ws = max(0, hint - search_slack)
    we = min(haystack.size, hint + needle.size + search_slack)
    if we - ws < needle.size:
        return -1, -1.0, "none"
    hwin = haystack[ws:we]

    idx, corr = _ncc_peak(hwin, needle)
    best = ws + idx
    best_corr = corr
    method = "waveform"

    if corr < SPLIT_MIN_NCC:
        env_off, env_corr = _ncc_envelope_peak(hwin, needle)
        if env_corr < ENVELOPE_MIN_NCC:
            if corr >= SPLIT_ACCEPT_SCORE:
                return best, corr, "waveform-weak"
            return -1, max(corr, env_corr), "none"
        coarse = ws + env_off
        rs = max(0, coarse - int(0.15 * SR))
        re = min(haystack.size, coarse + needle.size + int(0.15 * SR))
        if re - rs >= needle.size:
            idx2, corr2 = _ncc_peak(haystack[rs:re], needle)
            best = rs + idx2
            best_corr = max(corr2, env_corr)
        else:
            best = coarse
            best_corr = env_corr
        method = "envelope"

    if best_corr < SPLIT_ACCEPT_SCORE:
        return -1, best_corr, "none"
    return best, best_corr, method


def _peak_similarity(a: np.ndarray, b: np.ndarray) -> float:
    if a.size == 0 or b.size == 0:
        return 0.0
    short, long_ = (a, b) if a.size <= b.size else (b, a)
    _, corr = _ncc_peak(long_, short)
    return corr


def _assert_ncc_known_offsets() -> None:
    rng = np.random.default_rng(42)
    for m in (800, 3200, 11000):
        for inverted in (False, True):
            offset = int(rng.integers(4000, 18000))
            tail = int(rng.integers(8000, 16000))
            hay = rng.standard_normal(offset + m + tail)
            needle = rng.standard_normal(m)
            hay[offset : offset + m] = needle if not inverted else -needle
            hay += 0.05 * rng.standard_normal(hay.size)
            idx, corr = _ncc_peak(hay, needle)
            if idx != offset:
                _fail(f"ncc offset assertion failed: want {offset}, got {idx} (m={m})")
            if corr < 0.55:
                _fail(f"ncc correlation too low at known offset: {corr:.3f}")


def _split_output_blocked(base: Path) -> None:
    report = base / "split-report.json"
    if report.exists():
        _fail("refusing split: split-report.json already exists")
    existing = [sid for sid in SPEAKERPHONE_IDS if (base / f"{sid}.wav").is_file()]
    if existing:
        _fail(f"refusing split: speakerphone wavs already exist: {', '.join(existing)}")


def cmd_build(base: Path, vctk_dir: Path) -> None:
    base.mkdir(parents=True, exist_ok=True)
    manifest_src = vctk_dir / "manifest.jsonl"
    rows = _read_manifest(manifest_src)

    outs = [
        base / "manifest.jsonl",
        base / "play-on-phone.wav",
        base / "play-on-phone.schedule.json",
        *(base / f"{sid}.wav" for sid in CLEAR_IDS),
    ]
    existing = [p for p in outs if p.exists()]
    if existing:
        names = ", ".join(p.name for p in existing)
        _fail(f"refusing build: already exists: {names}")

    sp_rows = [r for r in rows if str(r["id"]).strip() in SPEAKERPHONE_IDS]
    sources: list[np.ndarray] = []
    for row in sp_rows:
        sid = str(row["id"]).strip()
        wav = vctk_dir / str(row["audio"]).strip()
        if not wav.is_file():
            _fail(f"source wav missing for {sid}: {wav}")
        audio = read_mono_wav(wav)
        if audio.size / SR > MAX_DUR_S:
            _fail(f"source {sid} exceeds {MAX_DUR_S:g}s")
        sources.append(audio)

    normalized = _normalize_list(sources)
    silence_gap = np.zeros(GAP_SAMPLES, dtype=np.float32)
    protect = np.zeros(PROTECT_SAMPLES, dtype=np.float32)

    timeline: list[dict] = []
    body_chunks: list[np.ndarray] = []
    cursor = PROTECT_SAMPLES

    for row, src, norm in zip(sp_rows, sources, normalized, strict=True):
        sid = str(row["id"]).strip()
        body_chunks.append(norm)
        timeline.append(
            {
                "id": sid,
                "play_start_sample": cursor,
                "play_start_s": round(cursor / SR, 4),
                "play_end_s": round((cursor + norm.size) / SR, 4),
                "source_duration_s": round(src.size / SR, 4),
                "vctk_audio": str(row["audio"]),
            }
        )
        cursor += norm.size
        if sid != SPEAKERPHONE_IDS[-1]:
            body_chunks.append(silence_gap)
            cursor += silence_gap.size

    content_end = cursor
    play_audio = np.concatenate([protect, *body_chunks, protect])
    first_play = int(timeline[0]["play_start_sample"])

    out_rows: list[dict] = []
    for row in rows:
        sid = str(row["id"]).strip()
        out = {
            "id": sid,
            "accent": row["accent"],
            "condition": "clear" if sid in CLEAR_IDS else "speakerphone",
            "reference": row["reference"],
            "audio": row["audio"],
            "speech_start_ms": None,
            "speech_end_ms": None,
            "keywords": row.get("keywords", []),
        }
        if "source_id" in row:
            out["source_id"] = row["source_id"]
        if "speaker_id" in row:
            out["speaker_id"] = row["speaker_id"]
        out_rows.append(out)

    manifest_path = base / "manifest.jsonl"
    with manifest_path.open("x", encoding="utf-8") as fh:
        for row in out_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    for sid in CLEAR_IDS:
        row = next(r for r in rows if str(r["id"]).strip() == sid)
        src = vctk_dir / str(row["audio"]).strip()
        dst = base / f"{sid}.wav"
        _assert_new(dst)
        shutil.copy2(src, dst)

    _write_wav_exclusive(base / "play-on-phone.wav", play_audio, max_dur_s=None)

    schedule = {
        "sample_rate": SR,
        "gap_s": GAP_S,
        "lead_protect_samples": PROTECT_SAMPLES,
        "trail_protect_samples": PROTECT_SAMPLES,
        "first_play_start_sample": first_play,
        "speakerphone_ids": list(SPEAKERPHONE_IDS),
        "attribution": ATTRIBUTION,
        "source_manifest": str(manifest_src.resolve()),
        "segments": timeline,
        "content_end_sample": content_end,
        "total_duration_s": round(play_audio.size / SR, 4),
    }
    sched_path = base / "play-on-phone.schedule.json"
    with sched_path.open("x", encoding="utf-8") as fh:
        json.dump(schedule, fh, ensure_ascii=False, indent=2)
        fh.write("\n")

    print(f"Wrote {manifest_path.name}, {len(CLEAR_IDS)} clear wavs, play-on-phone.wav, schedule")


def _load_schedule(base: Path) -> dict:
    path = base / "play-on-phone.schedule.json"
    if not path.is_file():
        _fail("play-on-phone.schedule.json missing; run build first")
    return json.loads(path.read_text(encoding="utf-8"))


def _plan_split(
    recording_audio: np.ndarray,
    play_audio: np.ndarray,
    schedule: dict,
    templates: dict[str, np.ndarray],
) -> list[dict]:
    segments = schedule.get("segments") or []
    if len(segments) != 18:
        _fail("schedule segments count is not 18")

    if _peak_similarity(recording_audio, play_audio) >= PLAY_FILE_MAX_NCC:
        _fail(
            "recording looks like the synthesized play file (loopback); "
            "use a mic/line capture of phone speaker playback"
        )

    first_play = int(
        schedule.get("first_play_start_sample", segments[0].get("play_start_sample", 0))
    )
    pad = int(PAD_MS * SR / 1000)
    search_slack = int(3.5 * SR)

    first_id = str(segments[0]["id"]).strip()
    lead_len = min(recording_audio.size, int(120 * SR))
    abs0, corr0, _ = _find_alignment(
        recording_audio[:lead_len], templates[first_id], hint=0, search_slack=lead_len
    )
    if abs0 < 0:
        _fail(f"cannot align first segment {first_id} (score={corr0:.3f})")

    anchor = abs0 - first_play
    if anchor < -search_slack:
        _fail("first segment aligns before plausible recording start")

    results: list[dict] = []
    prev_end = -1
    prev_id = ""

    for seg in segments:
        sid = str(seg["id"]).strip()
        needle = templates[sid]
        play_start = int(seg.get("play_start_sample", int(float(seg["play_start_s"]) * SR)))
        expected = anchor + play_start

        abs_start, score, method = _find_alignment(
            recording_audio, needle, hint=expected, search_slack=search_slack
        )
        if abs_start < 0:
            _fail(f"low confidence align for {sid} (score={score:.3f})")

        if prev_end >= 0:
            if abs_start <= prev_end - int(0.15 * needle.size):
                _fail(f"segment order failed: {sid} overlaps {prev_id}")
            gap = abs_start - prev_end
            if gap < GAP_MIN_SAMPLES or gap > GAP_MAX_SAMPLES:
                _fail(
                    f"gap between {prev_id} and {sid} out of range "
                    f"({gap / SR:.2f}s, expected ~{GAP_S}s)"
                )

        end_needle = abs_start + needle.size
        if end_needle > recording_audio.size:
            _fail(f"recording truncated before end of {sid}")

        cut_start = max(0, abs_start - pad)
        cut_end = min(recording_audio.size, abs_start + needle.size + pad)
        if (cut_end - cut_start) / SR > MAX_DUR_S:
            _fail(f"segment {sid} slice exceeds {MAX_DUR_S:g}s")

        aligned = recording_audio[abs_start : abs_start + needle.size]
        src_sim = _peak_similarity(aligned, needle)
        if src_sim >= SPLIT_SOURCE_MAX_NCC:
            _fail(
                f"segment {sid} too similar to clear VCTK source (score={src_sim:.3f}); "
                "not a speakerphone capture"
            )

        results.append(
            {
                "id": sid,
                "audio": recording_audio[cut_start:cut_end],
                "score": score,
                "method": method,
                "start_sample": cut_start,
                "align_sample": abs_start,
                "expected_sample": expected,
            }
        )
        prev_end = end_needle
        prev_id = sid

    content_end = int(schedule.get("content_end_sample", 0))
    if content_end > 0:
        need = anchor + content_end + int(0.2 * SR)
        if recording_audio.size < need:
            _fail("recording ends before scheduled content (tail not captured)")

    return results


def cmd_split(base: Path, vctk_dir: Path, recording: Path) -> None:
    rec_path = recording.resolve()
    play_path = (base / "play-on-phone.wav").resolve()
    if not play_path.is_file():
        _fail("play-on-phone.wav missing; run build first")
    if rec_path == play_path:
        _fail("recording must not be play-on-phone.wav")

    _split_output_blocked(base)

    schedule = _load_schedule(base)
    recording_audio = read_mono_wav(rec_path)
    play_audio = read_mono_wav(play_path)

    vctk_rows = _read_manifest(vctk_dir / "manifest.jsonl")
    templates: dict[str, np.ndarray] = {}
    for row in vctk_rows:
        sid = str(row["id"]).strip()
        if sid in SPEAKERPHONE_IDS:
            templates[sid] = read_mono_wav(vctk_dir / str(row["audio"]).strip())

    planned = _plan_split(recording_audio, play_audio, schedule, templates)

    for item in planned:
        _write_wav_exclusive(base / f"{item['id']}.wav", item["audio"])

    first_play = int(schedule.get("first_play_start_sample", 0))
    abs0 = planned[0]["align_sample"]
    anchor = abs0 - first_play

    report = base / "split-report.json"
    summary = {
        "recording": str(rec_path),
        "anchor_sample": anchor,
        "first_play_start_sample": first_play,
        "speech_start_ms": None,
        "speech_end_ms": None,
        "segments": [
            {
                "id": r["id"],
                "score": round(r["score"], 4),
                "method": r["method"],
                "align_sample": r["align_sample"],
                "expected_sample": r["expected_sample"],
                "error_ms": round((r["align_sample"] - r["expected_sample"]) / SR * 1000.0, 2),
                "start_sample": r["start_sample"],
                "duration_s": round(r["audio"].size / SR, 4),
            }
            for r in planned
        ],
    }
    with report.open("x", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
        fh.write("\n")

    names = ", ".join(r["id"] for r in planned)
    print(f"Wrote 18 speakerphone wavs ({names}) and split-report.json")


def _simulate_room_capture(play: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    ppm = 100e-6
    n_out = int(round(play.size * (1.0 + ppm)))
    src_ix = np.arange(play.size, dtype=np.float64)
    dst_ix = np.arange(n_out, dtype=np.float64) / (1.0 + ppm)
    y = np.interp(dst_ix, src_ix, play.astype(np.float64))
    kernel = np.array([0.12, 0.22, 0.32, 0.22, 0.12], dtype=np.float64)
    y = np.convolve(y, kernel, mode="same")
    delay = int(0.011 * SR)
    y = y + np.roll(y, delay) * 0.22
    y = np.convolve(y, np.ones(9, dtype=np.float64) / 9.0, mode="same")
    y = y * 0.38
    y += 0.018 * rng.standard_normal(y.size)
    head = np.zeros(int(1.2 * SR), dtype=np.float32)
    tail = np.zeros(int(1.0 * SR), dtype=np.float32)
    return np.concatenate([head, y.astype(np.float32), tail])


def cmd_self_test() -> None:
    _assert_ncc_known_offsets()

    with tempfile.TemporaryDirectory(prefix="phone20-vctk-test-") as tmp:
        tmp_path = Path(tmp)
        vctk = tmp_path / "vctk20"
        out = tmp_path / "phone20-vctk"
        vctk.mkdir()
        out.mkdir()

        rng = np.random.default_rng(7)
        manifest_lines: list[dict] = []
        for i, sid in enumerate(EXPECTED_IDS):
            dur = 0.55 + (i % 5) * 0.08
            n = int(dur * SR)
            audio = rng.standard_normal(n).astype(np.float32)
            audio = np.convolve(audio, np.ones(40) / 40.0, mode="same")
            wav_name = f"{sid}.wav"
            _write_pcm16(vctk / wav_name, audio)
            manifest_lines.append(
                {
                    "id": sid,
                    "accent": "en-IN" if sid.startswith("in") else "en-AU",
                    "condition": "clear",
                    "reference": f"Random probe phrase number {i + 1} for alignment testing.",
                    "audio": wav_name,
                    "speech_start_ms": None,
                    "speech_end_ms": None,
                    "keywords": ["probe"] if i == 0 else ["phrase"],
                    "source_id": f"t-{sid}",
                    "speaker_id": f"p{i % 4}",
                }
            )
        (vctk / "manifest.jsonl").write_text(
            "\n".join(json.dumps(r) for r in manifest_lines) + "\n",
            encoding="utf-8",
        )

        cmd_build(out, vctk)
        play = read_mono_wav(out / "play-on-phone.wav")
        sched = json.loads((out / "play-on-phone.schedule.json").read_text(encoding="utf-8"))
        fake = _simulate_room_capture(play, rng)
        rec_path = tmp_path / "fake-rec.wav"
        _write_pcm16(rec_path, fake)
        cmd_split(out, vctk, rec_path)

        rep = json.loads((out / "split-report.json").read_text(encoding="utf-8"))
        for seg in rep["segments"]:
            if abs(float(seg["error_ms"])) > SMOKE_MAX_ERR_MS:
                _fail(f"self-test error_ms too large for {seg['id']}: {seg['error_ms']}")

        try:
            cmd_split(out, vctk, rec_path)
        except SystemExit:
            pass
        else:
            _fail("self-test: split should refuse when outputs exist")

        try:
            cmd_split(out, vctk, out / "play-on-phone.wav")
        except SystemExit:
            pass
        else:
            _fail("self-test: split should reject play-on-phone.wav")

    print("self-test ok (temp dir only)")


def cmd_smoke_test(vctk_dir: Path) -> None:
    manifest = vctk_dir / "manifest.jsonl"
    if not manifest.is_file():
        _fail(f"smoke-test needs {manifest}")

    _assert_ncc_known_offsets()

    with tempfile.TemporaryDirectory(prefix="phone20-vctk-smoke-") as tmp:
        tmp_path = Path(tmp)
        out = tmp_path / "phone20-vctk"
        out.mkdir()
        rng = np.random.default_rng(11)

        cmd_build(out, vctk_dir)
        play = read_mono_wav(out / "play-on-phone.wav")
        fake = _simulate_room_capture(play, rng)
        rec_path = tmp_path / "room-sim.wav"
        _write_pcm16(rec_path, fake)
        cmd_split(out, vctk_dir, rec_path)

        rep = json.loads((out / "split-report.json").read_text(encoding="utf-8"))
        worst = max(abs(float(s["error_ms"])) for s in rep["segments"])
        if worst > SMOKE_MAX_ERR_MS:
            _fail(f"smoke-test worst align error {worst:.1f} ms (limit {SMOKE_MAX_ERR_MS:g} ms)")

        print(
            f"smoke-test ok: 18 segments, worst start error {worst:.1f} ms "
            f"(temp dir only, no files under phone20-vctk/)"
        )


def _write_pcm16(path: Path, audio: np.ndarray, sr: int = SR) -> None:
    audio = np.clip(audio, -1.0, 1.0)
    pcm = (audio * 32767.0).astype(np.int16)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Prepare phone20-vctk from VCTK clear sources and split phone re-recordings."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("build", help="Create manifest, two clear wavs, play-on-phone.wav + schedule")
    p_split = sub.add_parser("split", help="Slice a full re-recording into 18 speakerphone wavs")
    p_split.add_argument("recording", type=Path, help="WAV capture of full phone playback session")

    sub.add_parser("self-test", help="Synthetic random-wave tests in a temporary directory")
    sub.add_parser(
        "smoke-test",
        help="Real vctk20 speech + room sim in temp dir; checks align error < 100 ms",
    )

    args = parser.parse_args(argv)
    if args.command == "build":
        cmd_build(ROOT, DEFAULT_VCTK)
    elif args.command == "split":
        cmd_split(ROOT, DEFAULT_VCTK, args.recording)
    elif args.command == "self-test":
        cmd_self_test()
    elif args.command == "smoke-test":
        cmd_smoke_test(DEFAULT_VCTK)
    else:
        parser.error("unknown command")


if __name__ == "__main__":
    main()