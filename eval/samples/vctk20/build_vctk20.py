"""Build eval/samples/vctk20 from Edinburgh VCTK 0.92 (HTTP Range, no full ZIP download)."""
from __future__ import annotations

import hashlib
import json
import struct
import subprocess
import sys
import urllib.error
import urllib.request
import zlib
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from eval.metrics import normalize_english_text, phrase_whole_word_hits, tokenize_normalized

OUT = Path(__file__).resolve().parent
RAW = OUT / "raw"
FLAC_DIR = RAW / "flac"
TXT_DIR = RAW / "txt"

ZIP_URL = (
    "https://datashare.ed.ac.uk/server/api/core/bitstreams/"
    "535f4286-e54c-4038-838c-a02285e32cb2/content"
)
LICENSE_URL = (
    "https://datashare.ed.ac.uk/server/api/core/bitstreams/"
    "956a1688-0b59-428c-8a2f-10837433dde3/content"
)
SPEAKER_INFO_ZIP = "speaker-info.txt"
DOWNLOAD_BUDGET = 100 * 1024 * 1024
UA = "AIPhoneAssistant-vctk20-build/1.0"

IN_SPEAKERS = ("p248", "p251", "p376")
AU_SPEAKERS = ("p326", "p374")
SKIP_UTT_BELOW = 10
CANDIDATE_UTTS = list(range(20, 400, 5)) + list(range(22, 400, 7))

MANIFEST_KEYWORDS: dict[str, list[str]] = {
    "in01": ["complicated", "rainbow"],
    "in02": ["tonight", "fantastic"],
    "in03": ["eight months", "pregnant"],
    "in04": ["deputy minister", "transport"],
    "in05": ["conviction", "culpable homicide"],
    "in06": ["military action"],
    "in07": ["expected", "questions"],
    "in08": ["become", "musician"],
    "in09": ["make it", "anywhere"],
    "in10": ["borders", "background"],
    "au01": ["Aberdeen", "George"],
    "au02": ["learn", "discipline"],
    "au03": ["car", "nothing"],
    "au04": ["player", "move on"],
    "au05": ["police", "not injured"],
    "au06": ["relaxed", "future"],
    "au07": ["bright", "different"],
    "au08": ["track record", "not promising"],
    "au09": ["performance", "exactly"],
    "au10": ["caused", "derailment"],
}


class DownloadBudget:
    def __init__(self, limit: int) -> None:
        self.limit = limit
        self.used = 0

    def add(self, n: int) -> None:
        self.used += n
        if self.used > self.limit:
            raise RuntimeError(f"download budget exceeded ({self.used} > {self.limit} bytes)")


class RangeClient:
    def __init__(self, url: str, budget: DownloadBudget) -> None:
        self.url = url
        self.budget = budget
        self.size = self._probe_size()

    def _probe_size(self) -> int:
        req = urllib.request.Request(self.url, headers={"User-Agent": UA, "Range": "bytes=0-0"})
        with urllib.request.urlopen(req, timeout=120) as resp:
            self.budget.add(1)
            cr = resp.headers.get("Content-Range") or ""
            if "/" not in cr:
                raise RuntimeError("server did not return Content-Range for ZIP")
            return int(cr.split("/")[-1])

    def fetch(self, start: int, end: int) -> bytes:
        if start < 0 or end >= self.size or start > end:
            raise ValueError("invalid byte range")
        req = urllib.request.Request(
            self.url,
            headers={"User-Agent": UA, "Range": f"bytes={start}-{end}"},
        )
        with urllib.request.urlopen(req, timeout=180) as resp:
            data = resp.read()
        self.budget.add(len(data))
        return data


class VctkRangeZip:
    def __init__(self, client: RangeClient) -> None:
        self.client = client
        self.index: dict[str, tuple[int, int, int, int]] = {}
        self._load_central_directory()

    def _zip64_tail(self) -> tuple[int, int]:
        tail_len = min(250_000, self.client.size)
        tail = self.client.fetch(self.client.size - tail_len, self.client.size - 1)
        loc = tail.rfind(b"PK\x06\x07")
        if loc < 0:
            raise RuntimeError("ZIP64 locator not found")
        rel_off = struct.unpack("<Q", tail[loc + 8 : loc + 16])[0]
        z64 = self.client.fetch(rel_off, rel_off + 120)
        if z64[:4] != b"PK\x06\x06":
            raise RuntimeError("ZIP64 end record missing")
        cd_size = struct.unpack("<Q", z64[40:48])[0]
        cd_off = struct.unpack("<Q", z64[48:56])[0]
        return cd_off, cd_size

    def _load_central_directory(self) -> None:
        cd_off, cd_size = self._zip64_tail()
        data = self.client.fetch(cd_off, cd_off + cd_size - 1)
        i = 0
        while i + 46 <= len(data):
            if data[i : i + 4] != b"PK\x01\x02":
                break
            method = struct.unpack("<H", data[i + 10 : i + 12])[0]
            comp_size, uncomp_size = struct.unpack("<II", data[i + 20 : i + 28])
            fn_len, extra_len, comment_len = struct.unpack("<HHH", data[i + 28 : i + 34])
            rel_off = struct.unpack("<I", data[i + 42 : i + 46])[0]
            name = data[i + 46 : i + 46 + fn_len].decode("utf-8", errors="replace")
            extra = data[i + 46 + fn_len : i + 46 + fn_len + extra_len]
            if uncomp_size == 0xFFFFFFFF or comp_size == 0xFFFFFFFF or rel_off == 0xFFFFFFFF:
                comp_size, uncomp_size, rel_off = self._zip64_extra(extra, comp_size, uncomp_size, rel_off)
            if name.startswith("txt/") or name.startswith("wav48_silence_trimmed/") or name == SPEAKER_INFO_ZIP:
                self.index[name] = (rel_off, comp_size, uncomp_size, method)
            i += 46 + fn_len + extra_len + comment_len

    @staticmethod
    def _zip64_extra(extra: bytes, comp_size: int, uncomp_size: int, rel_off: int) -> tuple[int, int, int]:
        pos = 0
        while pos + 4 <= len(extra):
            header_id, data_size = struct.unpack("<HH", extra[pos : pos + 4])
            pos += 4
            field = extra[pos : pos + data_size]
            pos += data_size
            if header_id != 0x0001:
                continue
            read = 0
            if uncomp_size == 0xFFFFFFFF:
                uncomp_size = struct.unpack("<Q", field[read : read + 8])[0]
                read += 8
            if comp_size == 0xFFFFFFFF:
                comp_size = struct.unpack("<Q", field[read : read + 8])[0]
                read += 8
            if rel_off == 0xFFFFFFFF:
                rel_off = struct.unpack("<Q", field[read : read + 8])[0]
            break
        return comp_size, uncomp_size, rel_off

    def read(self, name: str) -> bytes:
        if name not in self.index:
            raise KeyError(name)
        rel_off, comp_size, uncomp_size, method = self.index[name]
        blob = self.client.fetch(rel_off, rel_off + comp_size + 256)
        if blob[:4] != b"PK\x03\x04":
            raise RuntimeError(f"bad local header for {name}")
        fn_len, extra_len = struct.unpack("<HH", blob[26:30])
        payload = blob[30 + fn_len + extra_len : 30 + fn_len + extra_len + comp_size]
        if method == 8:
            out = zlib.decompressobj(-15).decompress(payload)
        elif method == 0:
            out = payload
        else:
            raise RuntimeError(f"unsupported zip method {method} for {name}")
        if uncomp_size and len(out) != uncomp_size:
            # ZIP may store slightly different after FLAC; require close match for audio
            if abs(len(out) - uncomp_size) > 64:
                raise RuntimeError(f"length mismatch for {name}: {len(out)} vs {uncomp_size}")
        return out


def http_get(url: str, budget: DownloadBudget, max_bytes: int | None = None) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = resp.read(max_bytes)
    budget.add(len(data))
    return data


def flac_duration_s(data: bytes) -> float:
    if data[:4] != b"fLaC":
        raise ValueError("not FLAC")
    pos = 4
    while pos + 4 <= len(data):
        b0 = data[pos]
        last = b0 >> 7
        btype = b0 & 0x7F
        ln = int.from_bytes(data[pos + 1 : pos + 4], "big")
        pos += 4
        body = data[pos : pos + ln]
        pos += ln
        if btype == 0 and ln >= 34:
            sr = (body[10] << 12) | (body[11] << 4) | ((body[12] & 0xF0) >> 4)
            total = (
                ((body[13] & 0x0F) << 32)
                | (body[14] << 24)
                | (body[15] << 16)
                | (body[16] << 8)
                | body[17]
            )
            return total / sr if sr else 0.0
        if last:
            break
    raise ValueError("STREAMINFO missing")


def word_count(text: str) -> int:
    return len(tokenize_normalized(text))


def keywords_for(sample_id: str, reference: str) -> list[str]:
    if sample_id not in MANIFEST_KEYWORDS:
        raise KeyError(f"no manifest keywords for {sample_id}")
    keywords = list(MANIFEST_KEYWORDS[sample_id])
    for kw in keywords:
        hits, total = phrase_whole_word_hits([kw], reference)
        if hits != total:
            raise ValueError(f"keyword {kw!r} not found in reference for {sample_id}")
    return keywords


def is_likely_tongue_twister(text: str) -> bool:
    norm = normalize_english_text(text)
    if "scoop these things into three red bags" in norm:
        return True
    if norm.startswith("these take the shape of a long round arch"):
        return True
    if "please call stella" in norm:
        return True
    return False


def read_txt(zip_file: VctkRangeZip, speaker: str, utt: int) -> str:
    name = f"txt/{speaker}/{speaker}_{utt:03d}.txt"
    return zip_file.read(name).decode("utf-8").splitlines()[0].strip()


def read_flac(zip_file: VctkRangeZip, speaker: str, utt: int) -> bytes:
    name = f"wav48_silence_trimmed/{speaker}/{speaker}_{utt:03d}_mic1.flac"
    return zip_file.read(name)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ffmpeg_to_wav16k(flac_path: Path, wav_path: Path) -> None:
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(flac_path),
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        str(wav_path),
    ]
    subprocess.run(cmd, check=True)


def select_group(
    zip_file: VctkRangeZip,
    speakers: tuple[str, ...],
    accent: str,
    prefix: str,
    used_norm: set[str],
    count: int,
) -> list[dict]:
    picked: list[dict] = []
    for slot in range(count):
        speaker = speakers[slot % len(speakers)]
        for utt in CANDIDATE_UTTS:
            try:
                text = read_txt(zip_file, speaker, utt)
            except KeyError:
                continue
            if word_count(text) < 6 or word_count(text) > 20:
                continue
            if is_likely_tongue_twister(text):
                continue
            norm = normalize_english_text(text)
            if not norm or norm in used_norm:
                continue
            try:
                flac = read_flac(zip_file, speaker, utt)
            except KeyError:
                continue
            try:
                dur = flac_duration_s(flac)
            except ValueError:
                continue
            if dur < 3.0 or dur > 15.0:
                continue
            source_id = f"{speaker}_{utt:03d}"
            used_norm.add(norm)
            picked.append(
                {
                    "id": f"{prefix}{len(picked) + 1:02d}",
                    "accent": accent,
                    "condition": "clear",
                    "reference": text,
                    "speaker_id": speaker,
                    "source_id": source_id,
                    "utt": utt,
                    "duration_s": round(dur, 3),
                    "flac": flac,
                    "txt": text,
                }
            )
            break
        else:
            raise RuntimeError(f"no utterance found for {accent} slot {slot + 1} speaker {speaker}")
    if len(picked) < count:
        raise RuntimeError(f"only selected {len(picked)}/{count} for {accent}")
    return picked


def parse_speaker_info(text: str) -> dict[str, dict[str, str]]:
    rows: dict[str, dict[str, str]] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("ID"):
            continue
        parts = line.split()
        if not parts[0].startswith("p"):
            continue
        sid = parts[0]
        rows[sid] = {
            "age": parts[1] if len(parts) > 1 else "",
            "gender": parts[2] if len(parts) > 2 else "",
            "accent": parts[3] if len(parts) > 3 else "",
            "region": " ".join(parts[4:]) if len(parts) > 4 else "",
        }
    return rows


def write_manifest_from_mapping(mapping: list[dict]) -> None:
    manifest_lines: list[dict] = []
    for entry in mapping:
        sample_id = entry["id"]
        reference = entry["reference"]
        row = {
            "id": sample_id,
            "accent": entry["accent"],
            "condition": "clear",
            "reference": reference,
            "audio": entry["audio"],
            "keywords": keywords_for(sample_id, reference),
            "speech_start_ms": None,
            "speech_end_ms": None,
            "speaker_id": entry["speaker_id"],
            "source_id": entry["source_id"],
        }
        manifest_lines.append(row)
    (OUT / "manifest.jsonl").write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in manifest_lines) + "\n",
        encoding="utf-8",
    )


def refresh_manifest_only() -> None:
    mapping_path = OUT / "mapping.json"
    if not mapping_path.is_file():
        raise RuntimeError("mapping.json missing; run full build first")
    summary = json.loads(mapping_path.read_text(encoding="utf-8"))
    mapping: list[dict] = summary["mapping"]
    for entry in mapping:
        sample_id = entry["id"]
        source_id = entry["source_id"]
        txt_path = TXT_DIR / f"{source_id}.txt"
        flac_path = FLAC_DIR / f"{source_id}_mic1.flac"
        wav_path = OUT / entry["audio"]
        for path in (txt_path, flac_path, wav_path):
            if not path.is_file():
                raise RuntimeError(f"missing artifact for {sample_id}: {path.name}")
        ref = txt_path.read_text(encoding="utf-8").strip()
        if ref != entry["reference"]:
            raise RuntimeError(f"txt/reference mismatch for {sample_id}")
        sha = entry.get("sha256") or {}
        if sha.get("txt") and sha256_bytes(ref.encode("utf-8")) != sha["txt"]:
            raise RuntimeError(f"txt hash mismatch for {sample_id}")
        if sha.get("flac") and sha256_file(flac_path) != sha["flac"]:
            raise RuntimeError(f"flac hash mismatch for {sample_id}")
        if sha.get("wav") and sha256_file(wav_path) != sha["wav"]:
            raise RuntimeError(f"wav hash mismatch for {sample_id}")
    write_manifest_from_mapping(mapping)
    print(f"Refreshed manifest.jsonl for {len(mapping)} samples (no download)")


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Build or refresh eval/samples/vctk20")
    parser.add_argument(
        "--manifest-only",
        action="store_true",
        help="Rewrite manifest.jsonl from mapping.json and raw/ (no network)",
    )
    args = parser.parse_args()
    if args.manifest_only:
        refresh_manifest_only()
        return

    for d in (RAW, FLAC_DIR, TXT_DIR):
        d.mkdir(parents=True, exist_ok=True)

    budget = DownloadBudget(DOWNLOAD_BUDGET)
    license_text = http_get(LICENSE_URL, budget)
    (RAW / "license_text.txt").write_bytes(license_text)

    client = RangeClient(ZIP_URL, budget)
    zip_file = VctkRangeZip(client)
    speaker_info = zip_file.read(SPEAKER_INFO_ZIP).decode("utf-8")
    (RAW / "speaker-info.txt").write_text(speaker_info, encoding="utf-8")
    meta = parse_speaker_info(speaker_info)

    used_norm: set[str] = set()
    indian = select_group(zip_file, IN_SPEAKERS, "en-IN", "in", used_norm, 10)
    australian = select_group(zip_file, AU_SPEAKERS, "en-AU", "au", used_norm, 10)
    all_samples = indian + australian

    mapping: list[dict] = []
    manifest_lines: list[dict] = []

    for sample in all_samples:
        flac_name = f"{sample['source_id']}_mic1.flac"
        txt_name = f"{sample['source_id']}.txt"
        flac_path = FLAC_DIR / flac_name
        txt_path = TXT_DIR / txt_name
        flac_path.write_bytes(sample["flac"])
        txt_path.write_text(sample["txt"] + "\n", encoding="utf-8")
        wav_path = OUT / f"{sample['id']}.wav"
        ffmpeg_to_wav16k(flac_path, wav_path)

        sp_meta = meta.get(sample["speaker_id"], {})
        entry = {
            "id": sample["id"],
            "source_id": sample["source_id"],
            "speaker_id": sample["speaker_id"],
            "accent": sample["accent"],
            "reference": sample["reference"],
            "audio": f"{sample['id']}.wav",
            "source_duration_s": sample["duration_s"],
            "speaker_meta": sp_meta,
            "sha256": {
                "flac": sha256_bytes(sample["flac"]),
                "txt": sha256_bytes(sample["txt"].encode("utf-8")),
                "wav": sha256_file(wav_path),
            },
        }
        mapping.append(entry)
        row = {
            "id": sample["id"],
            "accent": sample["accent"],
            "condition": "clear",
            "reference": sample["reference"],
            "audio": f"{sample['id']}.wav",
            "keywords": keywords_for(sample["id"], sample["reference"]),
            "speech_start_ms": None,
            "speech_end_ms": None,
            "speaker_id": sample["speaker_id"],
            "source_id": sample["source_id"],
        }
        manifest_lines.append(row)

    manifest_path = OUT / "manifest.jsonl"
    manifest_path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in manifest_lines) + "\n",
        encoding="utf-8",
    )

    attribution = """VCTK 0.92 subset for eval/samples/vctk20
=====================================

Source: CSTR VCTK Corpus version 0.92, University of Edinburgh.
DOI: https://doi.org/10.7488/ds/2645
License: Creative Commons Attribution 4.0 International (CC BY 4.0).
Official ZIP (HTTP Range): {zip_url}

Changes:
- Selected 20 microphone-1 (mic1) utterances (en-IN / en-AU accents).
- Resampled 48 kHz FLAC to 16 kHz mono PCM16 WAV via FFmpeg.
- Trimmed silence version from wav48_silence_trimmed as distributed.

Files:
- manifest.jsonl: evaluation manifest
- in01..in10.wav, au01..au10.wav: derived audio
- raw/flac, raw/txt, raw/speaker-info.txt, raw/license_text.txt: source copies
- build_vctk20.py: reproducible builder (Range ZIP, no full archive download)
- mapping.json: per-sample ids, checksums, and metadata

Attribution (CC BY 4.0): Yamagishi, Junichi; Veaux, Christophe; MacDonald, Kirsten.
(2019). CSTR VCTK Corpus (version 0.92). Edinburgh DataShare.
""".format(zip_url=ZIP_URL)
    (RAW / "ATTRIBUTION.txt").write_text(attribution, encoding="utf-8")

    summary = {
        "zip_url": ZIP_URL,
        "download_bytes": budget.used,
        "sample_count": len(all_samples),
        "mapping": mapping,
    }
    (OUT / "mapping.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print(f"Built {len(all_samples)} samples in {OUT}")
    print(f"Downloaded {budget.used} bytes from network")


if __name__ == "__main__":
    main()