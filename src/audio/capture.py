# Save this file as: src/audio/capture.py

import queue
import time
from threading import Event, Thread, current_thread
from typing import Optional

import librosa
import numpy as np
import pyaudio

from src.audio.chunk import AudioBuffer, AudioChunk
from src.audio.vad import StreamingVAD
from src.utils.logger import logger


class StreamingAudioCapture:
    def __init__(
        self,
        sample_rate: int = 16000,
        chunk_duration_ms: int = 500,
        audio_queue: Optional[queue.Queue] = None,
        enable_vad: bool = True,
        device_index: Optional[int] = None,
        mic_sample_rate: Optional[int] = None,
    ):
        if sample_rate <= 0:
            raise ValueError(f"sample_rate must be positive, got {sample_rate}")
        if chunk_duration_ms <= 0:
            raise ValueError(
                f"chunk_duration_ms must be positive, got {chunk_duration_ms}"
            )
        if mic_sample_rate is not None and int(mic_sample_rate) <= 0:
            raise ValueError(
                f"mic_sample_rate must be positive, got {mic_sample_rate}"
            )

        self.target_rate = sample_rate
        self.mic_rate = int(mic_sample_rate) if mic_sample_rate is not None else None
        self.device_index = device_index
        self.chunk_size = int(self.target_rate * chunk_duration_ms / 1000)
        if self.chunk_size <= 0:
            raise ValueError(
                f"Computed chunk_size must be positive, got {self.chunk_size}"
            )

        self.audio_queue = (
            audio_queue if audio_queue is not None else queue.Queue(maxsize=10)
        )
        self.enable_vad = enable_vad

        self.stop_event = Event()
        self.audio_buffer = AudioBuffer(self.chunk_size)
        self.chunk_counter = 0
        self._thread: Optional[Thread] = None
        self._vad_remainder = np.array([], dtype=np.float32)

        # VAD Settings tuned for lower latency while keeping stability:
        # - speech_threshold=0.2 : sensitive to short/quiet speech
        # - silence_duration_ms=900 : ~0.9s pause before finalize (faster commit)
        self.vad = (
            StreamingVAD(
                sample_rate=self.target_rate,
                frame_duration_ms=32,
                silence_duration_ms=900,
                speech_threshold=0.2,
            )
            if enable_vad
            else None
        )

        self.p: Optional[pyaudio.PyAudio] = None
        self.stream = None

    def start(self) -> Thread:
        if self._thread is not None and self._thread.is_alive():
            return self._thread
        self.stop_event.clear()
        self._thread = Thread(
            target=self._capture_loop, daemon=True, name="AudioCapture"
        )
        self._thread.start()
        logger.info(
            f"Capture started. Mic: {self.mic_rate}Hz -> AI: {self.target_rate}Hz"
        )
        return self._thread

    def _preprocess_raw_audio(self, raw_audio: np.ndarray) -> np.ndarray:
        samples = np.asarray(raw_audio, dtype=np.float32).reshape(-1)
        if samples.size == 0:
            return samples
        if not np.all(np.isfinite(samples)):
            samples = np.nan_to_num(samples, nan=0.0, posinf=0.0, neginf=0.0).astype(
                np.float32, copy=False
            )

        # Manual Volume Boost (Software Gain) with clipping protection
        boosted = np.clip(samples * 2.0, -1.0, 1.0).astype(np.float32, copy=False)

        if self.mic_rate and self.mic_rate != self.target_rate:
            resampled = librosa.resample(
                boosted, orig_sr=self.mic_rate, target_sr=self.target_rate
            )
            return np.asarray(resampled, dtype=np.float32).reshape(-1)
        return boosted

    def _feed_audio(self, samples: np.ndarray) -> None:
        arr = np.asarray(samples, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return
        if not np.all(np.isfinite(arr)):
            arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).astype(
                np.float32, copy=False
            )

        offset = 0
        total = len(arr)
        while offset < total:
            space_remaining = self.chunk_size - len(self.audio_buffer)
            take = min(space_remaining, total - offset)
            self.audio_buffer.add(arr[offset : offset + take])
            offset += take

            if self.audio_buffer.full:
                self._process_and_emit_chunk()
                self.audio_buffer.reset()

    def _capture_loop(self):
        self.p = pyaudio.PyAudio()
        try:
            # Auto-select default input device if not provided
            if self.device_index is None:
                try:
                    default_info = self.p.get_default_input_device_info()
                    self.device_index = default_info.get("index", None)
                    if self.mic_rate is None:
                        default_sr = default_info.get("defaultSampleRate", 48000)
                        self.mic_rate = int(default_sr)
                    logger.info(
                        f"Auto-selected input device {self.device_index} "
                        f"@ {self.mic_rate}Hz"
                    )
                except Exception as e:
                    logger.warning(
                        f"Could not get default input device, falling back. {e}"
                    )
                    self.device_index = None
                    if self.mic_rate is None:
                        self.mic_rate = 48000

            # If mic_rate still None, set a safe default
            if self.mic_rate is None:
                self.mic_rate = 48000

            self.stream = self.p.open(
                format=pyaudio.paFloat32,
                channels=1,
                rate=self.mic_rate,
                input=True,
                input_device_index=self.device_index,
                frames_per_buffer=1024,
            )

            logger.info(f"PyAudio stream opened on device {self.device_index}")

            while not self.stop_event.is_set():
                try:
                    data = self.stream.read(1024, exception_on_overflow=False)
                    raw_audio = np.frombuffer(data, dtype=np.float32)
                    processed_audio = self._preprocess_raw_audio(raw_audio)
                    self._feed_audio(processed_audio)
                except Exception as e:
                    logger.error(f"Error reading/resampling: {e}")
                    time.sleep(0.1)
        except Exception as e:
            logger.error(f"Critical capture error: {e}")
        finally:
            self._cleanup()

    def _process_and_emit_chunk(self):
        chunk_audio = self.audio_buffer.get_chunk()

        is_speech = False
        confidence = 0.0
        is_final = False

        if self.vad:
            step_size = self.vad.frame_size
            vad_input = (
                np.concatenate((self._vad_remainder, chunk_audio))
                if self._vad_remainder.size > 0
                else chunk_audio
            )
            full_len = (len(vad_input) // step_size) * step_size
            for i in range(0, full_len, step_size):
                frame = vad_input[i : i + step_size]
                is_speech_frame, conf = self.vad.process_frame(frame)
                if is_speech_frame:
                    is_speech = True
                    confidence = max(confidence, conf)

            self._vad_remainder = vad_input[full_len:].copy()
            is_final = self.vad.should_end_utterance()
        else:
            is_speech = True
            confidence = 1.0

        # Don't queue silence unless it's an "End of Sentence" marker
        if not is_speech and not is_final:
            return

        self.chunk_counter += 1
        chunk = AudioChunk(
            chunk_id=self.chunk_counter,
            audio_data=chunk_audio,
            timestamp=time.time(),
            duration_ms=self.chunk_size / self.target_rate * 1000,
            sample_rate=self.target_rate,
            vad_confidence=confidence,
            is_speech=is_speech,
            is_final=is_final,
        )

        if is_final and self.vad:
            self.vad.reset()
            self._vad_remainder = np.array([], dtype=np.float32)

        if self.audio_queue.full():
            try:
                self.audio_queue.get_nowait()  # Discard oldest
            except queue.Empty:
                pass

        try:
            self.audio_queue.put_nowait(chunk)
        except queue.Full:
            pass

    def stop(self, timeout: float = 2.0):
        self.stop_event.set()
        if (
            self._thread is not None
            and self._thread.is_alive()
            and current_thread() is not self._thread
        ):
            self._thread.join(timeout=timeout)
        self._thread = None

    def _cleanup(self):
        try:
            if self.stream is not None:
                try:
                    self.stream.stop_stream()
                finally:
                    self.stream.close()
        except Exception as e:
            logger.debug(f"Error closing audio stream: {e}")
        finally:
            self.stream = None

        try:
            if self.p is not None:
                self.p.terminate()
        except Exception as e:
            logger.debug(f"Error terminating PyAudio: {e}")
        finally:
            self.p = None

        logger.info("Microphone capture stopped")