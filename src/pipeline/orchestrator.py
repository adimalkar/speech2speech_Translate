# Save this file as: src/pipeline/orchestrator.py

from __future__ import annotations

import contextlib
import math
import queue
import threading
import time
from collections.abc import Callable
from typing import Any

import numpy as np
import sounddevice as sd

from config.config import audio_config
from src.audio.capture import StreamingAudioCapture
from src.mt.helsinki_mt import HelsinkiMT, normalize_mt_language
from src.pipeline.message import PipelineMessage
from src.stt.whisper_stt import WhisperSTT
from src.tts.mms_tts import MMSTTS, resolve_mms_language
from src.utils.logger import logger


def _drain_queue(target_queue: Any) -> None:
    """Discard any queued items without blocking."""
    if not isinstance(target_queue, queue.Queue):
        return
    while True:
        try:
            target_queue.get_nowait()
        except queue.Empty:
            break


class LiveTranslator:
    def __init__(
        self,
        source_lang: str = "en",
        target_lang: str = "es",
        event_sink: Callable[[dict[str, Any]], None] | None = None,
        device_index: int | None = None,
        mic_sample_rate: int | None = None,
    ):
        source_lang = normalize_mt_language(source_lang, "source_lang")
        target_lang = normalize_mt_language(target_lang, "target_lang")
        logger.info(f"Initializing Pipeline ({source_lang} -> {target_lang})...")
        self.event_sink = event_sink
        
        # 1. Audio Capture
        self.capture = StreamingAudioCapture(
            enable_vad=True,
            device_index=device_index,
            mic_sample_rate=mic_sample_rate,
            chunk_duration_ms=audio_config.chunk_duration_ms 
        )
        
        # 2. Speech-to-Text (Brain)
        if source_lang == "en":
            # CHANGE 'small.en' TO 'medium.en'
            stt_model = "medium.en" 
        else:
            # CHANGE 'small' TO 'medium'
            stt_model = "medium"
            
        self.stt = WhisperSTT(model_size=stt_model, language=source_lang)
        
        # 3. Translator
        self.mt = HelsinkiMT(source_lang=source_lang, target_lang=target_lang)
        
        # 4. Text-to-Speech
        tts_lang = resolve_mms_language(target_lang)
        self.tts = MMSTTS(lang=tts_lang)
        
        self.text_queue: queue.Queue[PipelineMessage] = queue.Queue()
        self.translation_queue: queue.Queue[PipelineMessage] = queue.Queue()
        self.audio_output_queue: queue.Queue[PipelineMessage] = queue.Queue()
        
        self.stop_event = threading.Event()
        self.threads: list[threading.Thread] = []
        self._lifecycle_lock = threading.Lock()
        
        self._warmup_models()
        self._emit(
            "status",
            msg="warmup_complete",
            source_lang=source_lang,
            target_lang=target_lang,
        )

    def _get_sample_rate(self) -> int:
        get_sr = getattr(self.tts, "get_sample_rate", None)
        if not callable(get_sr):
            return 16000
        sample_rate = get_sr()
        if (
            isinstance(sample_rate, (int, float))
            and not isinstance(sample_rate, bool)
            and math.isfinite(sample_rate)
            and sample_rate > 0
        ):
            return int(sample_rate)
        return 16000

    def _safe_stop_playback(self) -> None:
        try:
            sd.stop()
        except Exception as e:  # noqa: BLE001
            logger.debug(f"Playback stop error: {e}")

    def _emit(self, event_type: str, **payload):
        if self.event_sink:
            try:
                self.event_sink({"type": event_type, **payload})
            except Exception as e:  # noqa: BLE001
                logger.debug(f"Event sink error: {e}")

    def _warmup_models(self):
        logger.info("Warming up AI models...")
        try:
            dummy_audio = np.zeros(16000, dtype=np.float32)
            self.stt.model.transcribe(dummy_audio, beam_size=1)
            self.mt.translate_text("warmup")
            self.tts.synthesize("warmup")
            logger.info("Warmup complete.")
        except Exception as e:  # noqa: BLE001
            logger.warning(f"Warmup warning: {e}")

    def start(self):
        lock = getattr(self, "_lifecycle_lock", None) or contextlib.nullcontext()
        with lock:
            if any(t.is_alive() for t in self.threads):
                return
            self.stop_event.clear()
            self.capture.start()

            self.threads = [
                threading.Thread(target=self.process_stt, name="STT_Worker"),
                threading.Thread(target=self.process_mt, name="MT_Worker"),
                threading.Thread(target=self.process_tts, name="TTS_Worker"),
                threading.Thread(target=self.process_output, name="Output_Worker"),
            ]

            for t in self.threads:
                t.start()

        logger.info("System is LIVE! Speak into your microphone.")
        self._emit("status", msg="started")

    def stop(self):
        lock = getattr(self, "_lifecycle_lock", None) or contextlib.nullcontext()
        with lock:
            self.stop_event.set()
            threads = list(self.threads)
            self.threads = []

        try:
            self.capture.stop()
        except Exception as e:  # noqa: BLE001
            logger.debug(f"Capture stop error: {e}")

        current = threading.current_thread()
        for t in threads:
            if t is not current:
                t.join()

        _drain_queue(getattr(self.capture, "audio_queue", None))
        _drain_queue(self.text_queue)
        _drain_queue(self.translation_queue)
        _drain_queue(self.audio_output_queue)

        reset_stt = getattr(self.stt, "reset", None)
        if callable(reset_stt):
            reset_stt()

        logger.info("Pipeline Stopped.")
        self._emit("status", msg="stopped")

    def process_stt(self):
        while not self.stop_event.is_set():
            try:
                chunk = self.capture.audio_queue.get(timeout=0.5)
                if chunk is None:
                    continue
                if chunk.is_speech:
                    self.stt.process_chunk(chunk)
                    print(".", end="", flush=True)
                if chunk.is_final:
                    result = self.stt.finalize()
                    if result and isinstance(result.text, str) and result.text.strip():
                        self.text_queue.put(PipelineMessage(result.text, is_final=True))
                        print(f"\n[You]: {result.text}")
                        self._emit("stt_final", text=result.text)
            except queue.Empty:
                continue
            except Exception as e:  # noqa: BLE001
                logger.error(f"STT Error: {e}")
                self._emit("error", stage="stt", detail=str(e))

    def process_mt(self):
        while not self.stop_event.is_set():
            try:
                msg = self.text_queue.get(timeout=0.5)
                if msg.is_final and isinstance(msg.data, str) and msg.data.strip():
                    result = self.mt.translate_text(msg.data, is_final=True)
                    if result and isinstance(result.text, str) and result.text.strip():
                        self.translation_queue.put(
                            PipelineMessage(result.text, is_final=True)
                        )
                        print(f"[Trans]: {result.text}")
                        self._emit("mt_final", text=result.text)
            except queue.Empty:
                continue
            except Exception as e:  # noqa: BLE001
                logger.error(f"MT Error: {e}")
                self._emit("error", stage="mt", detail=str(e))

    def process_tts(self):
        while not self.stop_event.is_set():
            try:
                msg = self.translation_queue.get(timeout=0.5)
                if isinstance(msg.data, str) and msg.data.strip():
                    audio_data = self.tts.synthesize(msg.data)
                    if audio_data is not None and len(audio_data) > 0:
                        sample_rate = self._get_sample_rate()
                        self.audio_output_queue.put(
                            PipelineMessage(audio_data, is_final=True)
                        )
                        self._emit(
                            "tts_ready",
                            text=msg.data,
                            duration=len(audio_data) / sample_rate,
                        )
            except queue.Empty:
                continue
            except Exception as e:  # noqa: BLE001
                logger.error(f"TTS Error: {e}")
                self._emit("error", stage="tts", detail=str(e))

    def process_output(self):
        while not self.stop_event.is_set():
            try:
                msg = self.audio_output_queue.get(timeout=0.5)
                if msg.data is not None:
                    try:
                        audio = np.asarray(msg.data, dtype=np.float32).reshape(-1)
                        if audio.size == 0:
                            continue
                        if not np.all(np.isfinite(audio)):
                            audio = np.nan_to_num(
                                audio, nan=0.0, posinf=0.0, neginf=0.0
                            ).astype(np.float32, copy=False)
                        sample_rate = self._get_sample_rate()

                        # Pad tiny clips up to 0.25s to avoid driver hiccups
                        min_samples = int(sample_rate * 0.25)
                        if len(audio) < min_samples:
                            padding = np.zeros(
                                min_samples - len(audio), dtype=np.float32
                            )
                            audio = np.concatenate((audio, padding))
                        duration = len(audio) / sample_rate

                        # Non-blocking playback with a capped wait to avoid hangs
                        sd.play(audio, samplerate=sample_rate, blocking=False)
                        self._emit("playback_start", duration=duration)

                        # Wait briefly so stop_event can interrupt playback promptly
                        max_wait = min(duration + 0.5, 6.0)  # never wait more than 6s
                        waited = 0.0
                        step = 0.05
                        while waited < max_wait and not self.stop_event.is_set():
                            time.sleep(step)
                            waited += step

                        self._safe_stop_playback()
                        self._emit("playback_end")

                    except Exception as e:  # noqa: BLE001
                        logger.error(f"Playback Error: {e}")
                        self._safe_stop_playback()
                        time.sleep(0.1)
                        self._emit("error", stage="playback", detail=str(e))
            except queue.Empty:
                continue
            except Exception as e:  # noqa: BLE001
                logger.error(f"Output Error: {e}")
                self._emit("error", stage="output", detail=str(e))