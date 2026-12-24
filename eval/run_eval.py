from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from phone_assistant.settings.config import load_config
from phone_assistant.transcription.providers.mock import MockAsrProvider


def word_error_rate(reference: str, hypothesis: str) -> float:
    ref = reference.lower().split()
    hyp = hypothesis.lower().split()
    if not ref:
        return 0.0
    # Levenshtein at word level
    dp = [[0] * (len(hyp) + 1) for _ in range(len(ref) + 1)]
    for i in range(len(ref) + 1):
        dp[i][0] = i
    for j in range(len(hyp) + 1):
        dp[0][j] = j
    for i in range(1, len(ref) + 1):
        for j in range(1, len(hyp) + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    return dp[len(ref)][len(hyp)] / len(ref)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate local ASR on labeled samples")
    parser.add_argument("--samples-dir", type=Path, default=Path("eval/samples"))
    parser.add_argument("--use-mock", action="store_true")
    args = parser.parse_args()
    config = load_config()
    provider = MockAsrProvider() if args.use_mock else None
    if provider is None:
        from phone_assistant.transcription.providers.local_whisper import LocalWhisperProvider

        provider = LocalWhisperProvider(
            model_name=config["asr"]["local_model"],
            language=config["asr"]["language"],
            compute_type=config["asr"]["compute_type"],
            beam_size=config["asr"]["beam_size"],
            models_dir=f"{config['app']['resolved_data_dir']}/models",
        )
    manifest = args.samples_dir / "manifest.jsonl"
    if not manifest.exists():
        print("No eval/samples/manifest.jsonl found. Add wav paths and reference transcripts.")
        return
    results = []
    for line in manifest.read_text(encoding="utf-8").splitlines():
        item = json.loads(line)
        audio, _ = sf.read(args.samples_dir / item["audio"], dtype="float32")
        out = provider.transcribe(np.asarray(audio), is_final=True)
        wer = word_error_rate(item["reference"], out.text)
        results.append({"audio": item["audio"], "wer": wer, "text": out.text})
    avg = sum(row["wer"] for row in results) / len(results)
    print(json.dumps({"average_wer": avg, "rows": results}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()