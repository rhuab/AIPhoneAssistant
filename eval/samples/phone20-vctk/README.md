# phone20-vctk

Local helper that turns the clear VCTK sources in neighbouring `eval/samples/vctk20/` into a Phone20-shaped **speakerphone re-recording workset**. Speakerphone WAVs must come from a real phone speaker plus a computer microphone or line capture. Clear sources and the concatenated play file must not stand in for those recordings.

## Attribution and changes

**Yamagishi, Junichi; Veaux, Christophe; MacDonald, Kirsten (2019)** — VCTK Corpus, licence [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), [10.7488/ds/2645](https://doi.org/10.7488/ds/2645).

The script in this directory only: copies the clear `in01` / `au01` clips; writes an 18-row speakerphone manifest placeholder; loudness-normalizes the 18 segments for phone playback (peak around −3 dBFS) and concatenates `play-on-phone.wav` with **2 s of guard silence before and after the content** and 2 s of silence between segments; and writes the schedule. It does not change `reference` or `keywords`.

## Recording notes (§4.3 / SECURITY)

- Play `play-on-phone.wav` on the phone **speaker**, 20–30 cm from the laptop microphone, in a quiet room. Do not treat an internal loopback or virtual cable copy of the play file as a real capture.
- Save the computer-side capture as **WAV**. The script accepts mono 16 kHz and linearly resamples other rates to 16 kHz.
- Local recording notice and consent are in `docs/SECURITY.md`.

## Commands

```text
py -3.12 eval/samples/phone20-vctk/prepare.py build
py -3.12 eval/samples/phone20-vctk/prepare.py split <recording.wav>
py -3.12 eval/samples/phone20-vctk/prepare.py self-test
py -3.12 eval/samples/phone20-vctk/prepare.py smoke-test
```

- **build**: reads `vctk20/manifest.jsonl` and writes `manifest.jsonl`, `in01.wav` / `au01.wav`, `play-on-phone.wav`, and `play-on-phone.schedule.json`. It does not write the 18 speakerphone WAVs.
- **split**: aligns the first sentence in the full capture (subtracting schedule `first_play_start_sample` for the time anchor), then fine-aligns the 18 segments. Waveform cross-correlation uses the lag window `[m−1:h.size]` and `|ncc|` so polarity inversion is tolerated. If the waveform score is below 0.25, a **10 ms RMS envelope** is used as a fallback. All 18 WAVs and `split-report.json` are written only after every check passes.
- **self-test** / **smoke-test**: **system temp directory only**. `smoke-test` uses real `vctk20` speech plus a small-room filter, echo, noise, leading/trailing silence, and about 100 ppm drift, and requires every segment start error to be **< 100 ms**. Simulated audio must not be written into `phone20-vctk/`.

Single-clip top-up: `py -3.12 -m eval.collect --samples-dir eval/samples/phone20-vctk --id in02`

Acceptance check: `py -3.12 -m eval.run_eval --phone20 --samples-dir eval/samples/phone20-vctk --validate-only`

## Split limits (no speakerphone WAV is written unless every check passes)

- Refuses to run if `split-report.json` or any speakerphone WAV already exists. Current speakerphone names are `{id}_{source_id}_speakerphone.wav`, matching `vctk20/{id}.wav`.
- Rejects: input equal to `play-on-phone.wav`; a capture too similar to the play file; a capture too similar to the clear VCTK source (digital copy); correlation that is too low; non-monotonic segment order; inter-segment gaps that drift too far from about 2 s; incomplete head or tail; any clip longer than 30 s.
- `speech_start_ms` / `speech_end_ms` stay `null` until the manifest is reviewed by hand.

## Other

- Existing outputs are never overwritten.
- Build outputs, real recordings, and this workset stay local. The public VCTK subset in `eval/samples/vctk20/` may be committed. Do not commit real recordings.
- Uses the project's existing `numpy` and `soundfile`. No new packages, no microphone open, no upload.
