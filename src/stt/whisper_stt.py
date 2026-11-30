from __future__ import annotations

import numpy as np
import torch
from faster_whisper import WhisperModel

from src.stt.base import StreamingSTTInterface, STTResult
from src.utils.logger import logger


class WhisperSTT(StreamingSTTInterface):
    """Streaming speech-to-text backend powered by faster-whisper."""

    def __init__(
        self,
        model_size: str = "small.en",
        device: str | None = None,
        compute_type: str | None = None,
        language: str | None = "en",
        sample_rate: int = 16000,
        min_audio_duration: float = 0.4,
    ):
        if sample_rate <= 0:
            raise ValueError(f"sample_rate must be positive, got {sample_rate}")
        if min_audio_duration < 0:
            raise ValueError(f"min_audio_duration must be non-negative, got {min_audio_duration}")

        if device is None or device == "auto":
            resolved_device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            resolved_device = device

        if compute_type is None:
            resolved_compute_type = "float16" if resolved_device == "cuda" else "int8"
        else:
            resolved_compute_type = compute_type

        if isinstance(language, str):
            cleaned_lang = language.strip().lower()
            self.language: str | None = cleaned_lang or None
        else:
            self.language = None

        self.model_size = model_size
        self.device = resolved_device
        self.compute_type = resolved_compute_type
        self.sample_rate = sample_rate
        # Minimum audio duration to avoid hallucinations but allow short words
        # (single-word utterances like "hello" are ~0.4-0.8s)
        self.min_audio_duration = min_audio_duration

        logger.info(
            f"Loading Whisper Model: {model_size} "
            f"(device={resolved_device}, compute_type={resolved_compute_type}, language={self.language})..."
        )
        try:
            self.model = WhisperModel(
                model_size,
                device=resolved_device,
                compute_type=resolved_compute_type,
            )
            logger.info("Whisper Model loaded successfully.")
        except Exception as e:
            logger.error(f"Critical error loading Whisper: {e}")
            raise

        self._chunks: list[np.ndarray] = []

        # Whisper hallucinations - ONLY things that indicate no real speech
        # Don't include real words like "hello", "yes", "no" - those could be intentional!
        self.hallucinations = {
            "you", "the", "a", "i", "it", "is", "to", "in", "and",
            "um", "uh", "hmm", "ah",
            "thanks for watching", "thank you for watching",
            "subtitles by", "subtitle by", "copyright",
            "please subscribe", "like and subscribe",
        }

    @property
    def buffer(self) -> np.ndarray:
        """Return currently buffered audio as a contiguous 1D float32 array."""
        if not self._chunks:
            return np.array([], dtype=np.float32)
        return np.concatenate(self._chunks)

    @buffer.setter
    def buffer(self, value: np.ndarray | None) -> None:
        if value is None:
            self._chunks = []
            return
        arr = np.asarray(value, dtype=np.float32).reshape(-1)
        self._chunks = [arr] if arr.size > 0 else []

    def reset(self) -> None:
        """Clear any buffered audio chunks."""
        self._chunks.clear()

    def process_chunk(self, audio_chunk) -> STTResult | None:
        if audio_chunk is None:
            return None
        audio_data = getattr(audio_chunk, "audio_data", None)
        if audio_data is None:
            return None
        samples = np.asarray(audio_data, dtype=np.float32).reshape(-1)
        if samples.size == 0:
            return None
        self._chunks.append(samples)
        return None

    def finalize(self) -> STTResult | None:
        if not self._chunks:
            return None

        audio_data = np.concatenate(self._chunks)
        self.reset()

        # Calculate audio duration
        duration = len(audio_data) / self.sample_rate
        if duration > 5.0:
            logger.debug(f"Auto-finalizing long buffer ({duration:.2f}s)")

        # Reject audio that's too short - these cause hallucinations
        if duration < self.min_audio_duration:
            logger.debug(f"Audio too short ({duration:.2f}s < {self.min_audio_duration}s), skipping")
            return None

        if not np.all(np.isfinite(audio_data)):
            audio_data = np.nan_to_num(audio_data, nan=0.0, posinf=0.0, neginf=0.0)

        max_val = float(np.max(np.abs(audio_data)))
        if max_val > 0.0:
            audio_data = audio_data / max_val

        # Reject segments that are essentially silence (very low energy)
        rms = float(np.sqrt(np.mean(np.square(audio_data))))
        if rms < 1e-4:
            logger.debug(f"Audio RMS too low ({rms:.2e}), skipping as silence")
            return None

        try:
            segments, info = self.model.transcribe(
                audio_data,
                beam_size=5,
                language=self.language,
                condition_on_previous_text=False,
                vad_filter=True,  # Use Whisper's built-in VAD to filter silence
                vad_parameters={"min_silence_duration_ms": 500},
            )

            text = " ".join(
                segment.text.strip()
                for segment in segments
                if getattr(segment, "text", None) and segment.text.strip()
            ).strip()

            if not text:
                return None

            clean_text = text.lower().strip(" .!?-,")

            # Filter out known hallucinations (single words or short phrases)
            if not clean_text or clean_text in self.hallucinations:
                logger.debug(f"Filtered hallucination: '{text}'")
                return None

            result_language = self.language or getattr(info, "language", None) or "en"
            return STTResult(
                text=text,
                confidence=1.0,
                is_partial=False,
                is_final=True,
                language=result_language,
            )

        except Exception as e:  # noqa: BLE001
            logger.error(f"Whisper Error: {e}")
            return None