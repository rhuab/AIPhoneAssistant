from __future__ import annotations

import logging
import queue
import threading
import time
import uuid
from collections.abc import Callable
from pathlib import Path

import numpy as np

from phone_assistant.call.events import (
    CallEvent,
    SpeakerRole,
    StatusPayload,
    TranscriptLine,
    TranslationLine,
    WordSpan,
)
from phone_assistant.call.store import CallStore
from phone_assistant.capture.microphone import MicrophoneCapture
from phone_assistant.capture.recorder import AudioRecorder
from phone_assistant.capture.segmenter import AudioSegmenter
from phone_assistant.clarification.service import ClarificationService
from phone_assistant.speaker.identifier import SpeakerIdentifier
from phone_assistant.suggestion.service import SuggestionService
from phone_assistant.transcription.confidence import apply_confidence_markup
from phone_assistant.transcription.service import TranscriptionService
from phone_assistant.translation.service import TranslationService

EventHandler = Callable[[CallEvent], None]
logger = logging.getLogger(__name__)
_STOP = object()
_STATUS_INTERVAL_S = 0.1
_PIPELINE_JOIN_S = 4.0
_LLM_JOIN_S = 0.3
_STOP_WAIT_S = 1.5


class CallSession:
    def __init__(
        self,
        config: dict,
        store: CallStore,
        recordings_dir: Path,
        transcription: TranscriptionService,
        translation: TranslationService,
        suggestion: SuggestionService,
        clarification: ClarificationService,
        speaker_identifier: SpeakerIdentifier,
        on_event: EventHandler,
    ) -> None:
        self._config = config
        self._store = store
        self._recordings_dir = recordings_dir
        self._transcription = transcription
        self._translation = translation
        self._suggestion = suggestion
        self._clarification = clarification
        self._speaker_identifier = speaker_identifier
        self._on_event = on_event

        self._audio_cfg = config["audio"]
        self._segmenter = self._new_segmenter()
        self._mic = MicrophoneCapture(
            sample_rate=self._audio_cfg["sample_rate"],
            channels=self._audio_cfg["channels"],
            device=self._audio_cfg.get("device"),
        )
        self._recorder = AudioRecorder(recordings_dir, self._audio_cfg["sample_rate"])
        self._session_id: str | None = None
        self._running = False
        self._audio_queue: queue.Queue[object] = queue.Queue()
        self._llm_queue: queue.Queue[object] = queue.Queue()
        self._pipeline_thread: threading.Thread | None = None
        self._llm_thread: threading.Thread | None = None
        self._shutdown_thread: threading.Thread | None = None
        self._force_speaker: SpeakerRole | None = None
        self._last_partial_id: str | None = None
        self._last_status_emit = 0.0
        self._lock = threading.Lock()
        self._asr_ready = threading.Event()
        self._asr_ready.set()

    @property
    def session_id(self) -> str | None:
        return self._session_id

    @property
    def is_running(self) -> bool:
        return self._running

    def start(self) -> str:
        self._join_shutdown(_STOP_WAIT_S)
        with self._lock:
            if self._running:
                return self._session_id or ""
            self._session_id = self._store.start_session()
            segmenter = self._new_segmenter()
            self._segmenter = segmenter
            self._last_partial_id = None
            self._last_status_emit = 0.0
            audio_queue: queue.Queue[object] = queue.Queue()
            llm_queue: queue.Queue[object] = queue.Queue()
            self._audio_queue = audio_queue
            self._llm_queue = llm_queue
            recording_path = self._recorder.start(self._session_id)
            self._running = True
            self._asr_ready.clear()
            self._pipeline_thread = threading.Thread(
                target=self._pipeline_loop,
                args=(audio_queue, llm_queue, segmenter),
                name="call-pipeline",
                daemon=True,
            )
            self._llm_thread = threading.Thread(
                target=self._llm_loop, args=(llm_queue,), name="call-llm", daemon=True
            )
            self._pipeline_thread.start()
            self._llm_thread.start()
            threading.Thread(target=self._warmup_asr, name="asr-warmup", daemon=True).start()
            try:
                self._mic.start(self._on_audio_chunk)
            except Exception:
                self._running = False
                self._asr_ready.set()
                audio_queue.put(_STOP)
                llm_queue.put(_STOP)
                self._shutdown_workers(self._pipeline_thread, self._llm_thread)
                self._pipeline_thread = None
                self._llm_thread = None
                self._recorder.stop()
                raise
            self._emit_status()
            self._on_event(CallEvent("session_started", {"session_id": self._session_id, "recording": recording_path}))
            return self._session_id

    def stop(self) -> None:
        shutdown_thread: threading.Thread | None = None
        with self._lock:
            if self._running:
                self._mic.stop()
                self._running = False
                audio_queue = self._audio_queue
                llm_queue = self._llm_queue
                pipeline = self._pipeline_thread
                llm = self._llm_thread
                self._enqueue_flush(audio_queue)
                audio_queue.put(_STOP)
                llm_queue.put(_STOP)
                recording_path = self._recorder.stop()
                if self._session_id:
                    self._store.end_session(self._session_id, recording_path)
                self._on_event(
                    CallEvent("session_stopped", {"session_id": self._session_id, "recording": recording_path})
                )
                self._pipeline_thread = None
                self._llm_thread = None
                self._shutdown_thread = threading.Thread(
                    target=self._shutdown_workers,
                    args=(pipeline, llm),
                    name="call-shutdown",
                    daemon=True,
                )
                self._shutdown_thread.start()
            shutdown_thread = self._shutdown_thread
        if shutdown_thread is not None:
            shutdown_thread.join(timeout=_STOP_WAIT_S)
        elif not self._running:
            self._stop_transcription()

    def set_speaker_override(self, role: SpeakerRole) -> None:
        self._force_speaker = role

    def clear_speaker_override(self) -> None:
        self._force_speaker = None

    def request_regenerate(self) -> None:
        if not self._session_id:
            return
        lines = self._store.list_lines(self._session_id)
        hr_lines = [line for line in lines if line["speaker"] == SpeakerRole.HR.value and not line["is_partial"]]
        if not hr_lines:
            return
        last = hr_lines[-1]["text_en"]
        self._llm_queue.put(("suggest", last))

    def wait_until_idle(self) -> None:
        self._audio_queue.join()
        self._llm_queue.join()

    def _on_audio_chunk(self, chunk, level: float) -> None:
        if not self._running:
            return
        self._recorder.write(chunk)
        now = time.monotonic()
        if now - self._last_status_emit >= _STATUS_INTERVAL_S:
            self._last_status_emit = now
            self._emit_status(mic_level=level)
        self._audio_queue.put(chunk)

    def _new_segmenter(self) -> AudioSegmenter:
        return AudioSegmenter(
            sample_rate=self._audio_cfg["sample_rate"],
            segment_silence_ms=self._audio_cfg["segment_silence_ms"],
            clause_silence_ms=self._audio_cfg["clause_silence_ms"],
            partial_interval_ms=int(self._audio_cfg.get("partial_interval_ms", 500)),
        )

    def _pipeline_loop(
        self,
        audio_queue: queue.Queue[object],
        llm_queue: queue.Queue[object],
        segmenter: AudioSegmenter,
    ) -> None:
        self._asr_ready.wait(timeout=90)
        while True:
            item = audio_queue.get()
            pending = 1
            stop_after = False
            try:
                if item is _STOP:
                    break
                chunks = [item]
                while True:
                    try:
                        nxt = audio_queue.get_nowait()
                    except queue.Empty:
                        break
                    pending += 1
                    if nxt is _STOP:
                        stop_after = True
                        break
                    chunks.append(nxt)
                audio = np.concatenate([np.asarray(chunk, dtype=np.float32).reshape(-1) for chunk in chunks])
                outputs = segmenter.feed(audio)
                # A live mic keeps a few chunks queued; only skip partials when the backlog is real.
                behind = audio_queue.qsize() > 12
                latest_partial = None
                for segment, is_clause in outputs:
                    if is_clause:
                        latest_partial = segment
                        continue
                    if latest_partial is not None and not behind:
                        self._process_segment(latest_partial, is_clause=True, llm_queue=llm_queue)
                    latest_partial = None
                    self._process_segment(segment, is_clause=False, llm_queue=llm_queue)
                if latest_partial is not None and not behind and not stop_after:
                    self._process_segment(latest_partial, is_clause=True, llm_queue=llm_queue)
            except Exception:
                logger.exception("Call pipeline failed while processing audio")
            finally:
                for _ in range(pending):
                    audio_queue.task_done()
            if stop_after:
                break

    def _llm_loop(self, llm_queue: queue.Queue[object]) -> None:
        while True:
            item = llm_queue.get()
            try:
                if item is _STOP:
                    break
                kind, payload = item  # type: ignore[misc]
                if kind == "finalize":
                    self._finalize_line(payload)
                elif kind == "suggest":
                    self._run_suggestion(str(payload))
            except Exception:
                logger.exception("Call LLM task failed")
            finally:
                llm_queue.task_done()

    def _process_segment(self, segment, is_clause: bool, llm_queue: queue.Queue[object] | None = None) -> None:
        started = time.perf_counter()
        result = self._transcription.transcribe(segment.samples, is_final=not is_clause)
        latency_ms = (time.perf_counter() - started) * 1000
        if not result.text.strip():
            return
        speaker = self._force_speaker or self._speaker_identifier.identify(segment.samples)
        words = [
            WordSpan(text=w.text, start_ms=w.start_ms, end_ms=w.end_ms, confidence=w.confidence)
            for w in result.words
        ]
        line_id = self._last_partial_id if result.is_partial and self._last_partial_id else str(uuid.uuid4())
        if result.is_partial:
            self._last_partial_id = line_id
        else:
            self._last_partial_id = None
        line = TranscriptLine(
            line_id=line_id,
            speaker=speaker,
            text_en=result.text,
            is_partial=result.is_partial,
            words=words,
        )
        if self._session_id and not line.is_partial:
            self._store.save_transcript(self._session_id, line)
        self._on_event(CallEvent("transcript", line))
        self._emit_status(asr_latency_ms=latency_ms)
        if not line.is_partial:
            (llm_queue or self._llm_queue).put(("finalize", line))

    def _finalize_line(self, line: TranscriptLine) -> None:
        uncertain_words = apply_confidence_markup(
            line.words, threshold=self._config["asr"]["confidence_threshold"]
        )
        translation_started = time.perf_counter()
        zh_text = self._translation.translate(line.text_en, uncertain_words)
        translate_latency = (time.perf_counter() - translation_started) * 1000
        translation = TranslationLine(
            line_id=line.line_id,
            text_zh=zh_text,
            uncertain_tokens=uncertain_words,
        )
        if self._session_id:
            self._store.save_translation(self._session_id, translation)
        self._on_event(CallEvent("translation", translation))
        self._emit_status(translate_latency_ms=translate_latency)

        clarification = self._clarification.analyze(
            line, threshold=self._config["asr"]["confidence_threshold"]
        )
        if clarification:
            self._on_event(CallEvent("clarification", clarification))

        if line.speaker == SpeakerRole.HR and line.text_en.strip().endswith("?"):
            self._run_suggestion(line.text_en)

    def _run_suggestion(self, question: str) -> None:
        started = time.perf_counter()
        suggestion = self._suggestion.suggest(question)
        latency = (time.perf_counter() - started) * 1000
        if self._session_id:
            self._store.save_suggestion(self._session_id, suggestion)
        self._on_event(CallEvent("suggestion", suggestion))
        self._emit_status(suggest_latency_ms=latency)

    def _emit_status(self, **kwargs) -> None:
        payload = StatusPayload(
            local_only=self._config.get("app", {}).get("local_only", False),
            asr_provider=self._transcription.active_provider,
            translate_provider=self._translation.active_provider,
            suggest_provider=self._suggestion.active_provider,
            **kwargs,
        )
        self._on_event(CallEvent("status", payload))

    def _enqueue_flush(self, audio_queue: queue.Queue[object]) -> None:
        audio_cfg = self._config["audio"]
        frames = int(audio_cfg["sample_rate"] * audio_cfg["segment_silence_ms"] / 1000)
        if frames > 0:
            audio_queue.put(np.zeros(frames, dtype=np.float32))

    def _warmup_asr(self) -> None:
        warmup = getattr(self._transcription, "warmup", None)
        try:
            if callable(warmup):
                warmup()
        except Exception:
            logger.exception("ASR warmup failed")
        finally:
            self._asr_ready.set()

    def _shutdown_workers(
        self,
        pipeline: threading.Thread | None,
        llm: threading.Thread | None,
    ) -> None:
        if pipeline is not None:
            pipeline.join(timeout=_PIPELINE_JOIN_S)
        if llm is not None:
            llm.join(timeout=_LLM_JOIN_S)
        self._stop_transcription()

    def _join_shutdown(self, timeout: float) -> None:
        thread = self._shutdown_thread
        if thread is not None:
            thread.join(timeout=timeout)

    def _stop_transcription(self) -> None:
        stop_transcription = getattr(self._transcription, "stop", None)
        if callable(stop_transcription):
            stop_transcription()
