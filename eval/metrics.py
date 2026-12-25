from __future__ import annotations

import re
from collections import defaultdict
from typing import Any, Mapping, Sequence

import numpy as np

_PUNCT_RE = re.compile(r"[^a-z0-9\s]+", re.ASCII)
_SPACE_RE = re.compile(r"\s+")


def normalize_english_text(text: str) -> str:
    lowered = text.lower()
    no_punct = _PUNCT_RE.sub(" ", lowered)
    return _SPACE_RE.sub(" ", no_punct).strip()


def tokenize_normalized(text: str) -> list[str]:
    normalized = normalize_english_text(text)
    return normalized.split() if normalized else []


def word_edit_distance(reference_words: Sequence[str], hypothesis_words: Sequence[str]) -> int:
    ref = list(reference_words)
    hyp = list(hypothesis_words)
    if not ref:
        return len(hyp)
    dp = [[0] * (len(hyp) + 1) for _ in range(len(ref) + 1)]
    for i in range(len(ref) + 1):
        dp[i][0] = i
    for j in range(len(hyp) + 1):
        dp[0][j] = j
    for i in range(1, len(ref) + 1):
        for j in range(1, len(hyp) + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    return dp[len(ref)][len(hyp)]


def word_error_rate(reference: str, hypothesis: str) -> float:
    ref_words = tokenize_normalized(reference)
    if not ref_words:
        return 0.0
    hyp_words = tokenize_normalized(hypothesis)
    return word_edit_distance(ref_words, hyp_words) / len(ref_words)


def corpus_word_error_rate(pairs: Sequence[tuple[str, str]]) -> float:
    total_edits = 0
    total_ref_words = 0
    for reference, hypothesis in pairs:
        ref_words = tokenize_normalized(reference)
        if not ref_words:
            continue
        hyp_words = tokenize_normalized(hypothesis)
        total_edits += word_edit_distance(ref_words, hyp_words)
        total_ref_words += len(ref_words)
    return (total_edits / total_ref_words) if total_ref_words else 0.0


def phrase_whole_word_hits(keywords: Sequence[str], hypothesis: str) -> tuple[int, int]:
    if not keywords:
        return 0, 0
    hyp_words = tokenize_normalized(hypothesis)
    hits = 0
    for phrase in keywords:
        phrase_words = tokenize_normalized(phrase)
        if not phrase_words:
            continue
        width = len(phrase_words)
        if any(hyp_words[i : i + width] == phrase_words for i in range(len(hyp_words) - width + 1)):
            hits += 1
    return hits, len(keywords)


def recognition_miss(hypothesis: str) -> bool:
    return not normalize_english_text(hypothesis)


def latency_summary(values: Sequence[float | None]) -> dict[str, float | int | None]:
    present = np.asarray([float(v) for v in values if v is not None], dtype=np.float64)
    if present.size == 0:
        return {"p50": None, "p90": None, "p95": None, "n": 0}
    return {
        "p50": float(np.percentile(present, 50)),
        "p90": float(np.percentile(present, 90)),
        "p95": float(np.percentile(present, 95)),
        "n": int(present.size),
    }


def rtf(asr_ms: float, duration_ms: float) -> float:
    if duration_ms <= 0:
        return 0.0
    return asr_ms / duration_ms


def _keyword_hit_rate(rows: Sequence[Mapping[str, Any]]) -> float | None:
    kw_hits = sum(int(r["keywords_hit"]) for r in rows)
    kw_total = sum(int(r["keywords_total"]) for r in rows)
    if kw_total == 0:
        return None
    return kw_hits / kw_total


def _metric_block(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {
            "corpus_wer": 0.0,
            "keyword_hit_rate": None,
            "miss_recognition_rate": 0.0,
            "rtf": 0.0,
            "asr_ms_mean": 0.0,
            "count": 0,
        }
    total_edits = sum(int(r["edit_distance"]) for r in rows)
    total_ref_words = sum(int(r["ref_words"]) for r in rows)
    asr_ms = sum(float(r["asr_ms"]) for r in rows)
    duration_ms = sum(float(r["duration_ms"]) for r in rows)
    miss_count = sum(1 for r in rows if r["recognition_miss"])
    return {
        "corpus_wer": (total_edits / total_ref_words) if total_ref_words else 0.0,
        "keyword_hit_rate": _keyword_hit_rate(rows),
        "miss_recognition_rate": miss_count / len(rows),
        "rtf": rtf(asr_ms, duration_ms),
        "asr_ms_mean": asr_ms / len(rows),
        "count": len(rows),
    }


def build_eval_row(
    *,
    sample_id: str,
    run: int,
    accent: str,
    condition: str,
    reference: str,
    hypothesis: str,
    keywords: Sequence[str],
    duration_ms: float,
    asr_ms: float,
    first_partial_ms: float | None = None,
    final_ms: float | None = None,
    partial_count: int = 0,
    final_count: int = 0,
) -> dict[str, Any]:
    ref_words = tokenize_normalized(reference)
    hyp_words = tokenize_normalized(hypothesis)
    edits = word_edit_distance(ref_words, hyp_words)
    hits, total = phrase_whole_word_hits(keywords, hypothesis)
    miss = recognition_miss(hypothesis)
    return {
        "id": sample_id,
        "run": run,
        "accent": accent or "unknown",
        "condition": condition or "unknown",
        "wer": (edits / len(ref_words)) if ref_words else 0.0,
        "ref_words": len(ref_words),
        "edit_distance": edits,
        "keywords_hit": hits,
        "keywords_total": total,
        "keyword_hit_rate": (hits / total) if total else None,
        "recognition_miss": miss,
        "duration_ms": duration_ms,
        "asr_ms": asr_ms,
        "rtf": rtf(asr_ms, duration_ms),
        "first_partial_ms": first_partial_ms,
        "final_ms": final_ms,
        "partial_count": partial_count,
        "final_count": final_count,
    }


def aggregate_report_rows(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    overall = _metric_block(rows)
    by_accent: dict[str, Any] = {}
    by_condition: dict[str, Any] = {}
    cross: list[dict[str, Any]] = []
    accent_groups: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    condition_groups: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    cross_groups: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        accent_groups[str(row["accent"])].append(row)
        condition_groups[str(row["condition"])].append(row)
        cross_groups[(str(row["accent"]), str(row["condition"]))].append(row)
    for accent, group in sorted(accent_groups.items()):
        by_accent[accent] = _metric_block(group)
    for condition, group in sorted(condition_groups.items()):
        by_condition[condition] = _metric_block(group)
    for (accent, condition), group in sorted(cross_groups.items()):
        block = _metric_block(group)
        cross.append({"accent": accent, "condition": condition, **block})
    latency = {
        "asr_ms": latency_summary([r.get("asr_ms") for r in rows]),
        "first_partial_ms": latency_summary([r.get("first_partial_ms") for r in rows]),
        "final_ms": latency_summary([r.get("final_ms") for r in rows]),
    }
    samples = [
        {
            "id": r["id"],
            "run": r["run"],
            "wer": r["wer"],
            "keyword_hit_rate": r["keyword_hit_rate"],
            "recognition_miss": r["recognition_miss"],
            "rtf": r["rtf"],
            "asr_ms": r["asr_ms"],
            "first_partial_ms": r.get("first_partial_ms"),
            "final_ms": r.get("final_ms"),
            "partial_count": r.get("partial_count", 0),
            "final_count": r.get("final_count", 0),
        }
        for r in rows
    ]
    return {
        "overall": overall,
        "by_accent": by_accent,
        "by_condition": by_condition,
        "by_accent_condition": cross,
        "latency": latency,
        "samples": samples,
    }


AUDIO_SNAPSHOT_KEYS = (
    "sample_rate",
    "segment_silence_ms",
    "clause_silence_ms",
    "partial_interval_ms",
)

ASR_SNAPSHOT_KEYS = (
    "provider",
    "fallback",
    "local_model",
    "language",
    "compute_type",
    "beam_size",
)


def snapshot_eval_config(config: Mapping[str, Any], *, beam_size_override: int | None = None) -> dict[str, Any]:
    asr_cfg = dict(config.get("asr") or {})
    if beam_size_override is not None:
        asr_cfg["beam_size"] = beam_size_override
    audio_cfg = dict(config.get("audio") or {})
    snapshot = {key: asr_cfg[key] for key in ASR_SNAPSHOT_KEYS if key in asr_cfg}
    snapshot["audio"] = {key: audio_cfg[key] for key in AUDIO_SNAPSHOT_KEYS if key in audio_cfg}
    return snapshot


def build_safe_report(
    *,
    dataset_fingerprint: str,
    mode: str,
    provider: str,
    config_snapshot: Mapping[str, Any],
    warmup_ms: float | None,
    rows: Sequence[Mapping[str, Any]],
    repeat: int,
) -> dict[str, Any]:
    aggregates = aggregate_report_rows(rows)
    return {
        "dataset_fingerprint": dataset_fingerprint,
        "mode": mode,
        "provider": provider,
        "repeat": repeat,
        "asr_config": dict(config_snapshot),
        "warmup_ms": warmup_ms,
        **aggregates,
    }


def _delta(cur: Mapping[str, Any], base: Mapping[str, Any], path: tuple[str, ...]) -> float | None:
    node_cur: Any = cur
    node_base: Any = base
    for key in path:
        if not isinstance(node_cur, Mapping) or not isinstance(node_base, Mapping):
            return None
        node_cur = node_cur.get(key)
        node_base = node_base.get(key)
    if node_cur is None or node_base is None:
        return None
    return float(node_cur) - float(node_base)


def compare_baseline(report: Mapping[str, Any], baseline: Mapping[str, Any]) -> dict[str, float | None]:
    for key in ("dataset_fingerprint", "mode", "provider"):
        if report.get(key) != baseline.get(key):
            raise ValueError(f"baseline mismatch on {key}")
    deltas: dict[str, float | None] = {}
    for metric in ("corpus_wer", "keyword_hit_rate", "miss_recognition_rate", "rtf", "asr_ms_mean"):
        cur = (report.get("overall") or {}).get(metric)
        base = (baseline.get("overall") or {}).get(metric)
        if cur is None or base is None:
            deltas[metric] = None
        else:
            deltas[metric] = float(cur) - float(base)
    for field in ("asr_ms", "first_partial_ms", "final_ms"):
        deltas[f"{field}_p90"] = _delta(report, baseline, ("latency", field, "p90"))
    return deltas


def legacy_summary(rows: Sequence[Mapping[str, Any]], *, audio_names: Sequence[str]) -> dict[str, Any]:
    legacy_rows = [
        {"audio": audio, "wer": float(row["wer"])}
        for audio, row in zip(audio_names, rows, strict=True)
    ]
    avg = sum(item["wer"] for item in legacy_rows) / len(legacy_rows) if legacy_rows else 0.0
    return {"average_wer": avg, "rows": legacy_rows}