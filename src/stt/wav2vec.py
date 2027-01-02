# Save this file as: src/stt/wav2vec.py

from __future__ import annotations

import math

import numpy as np
import torch
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

from src.stt.base import StreamingSTTInterface, STTResult
from src.utils.logger import logger


def _resolve_device(device: str | None) -> str:
    """Resolve explicit or automatic inference device."""
    if device is None or (
        isinstance(device, str) and device.strip().lower() == "auto"
    ):
        return "cuda" if torch.cuda.is_available() else "cpu"
    if not isinstance(device, str) or not device.strip():
        raise ValueError(f"device must be a non-empty string or None, got {device!r}")
    return device.strip()


class Wav2VecSTT(StreamingSTTInterface):
    """
    Real-time Speech-to-Text using Wav2Vec2 (Large).
    """

    def __init__(
        self,
        model_name: str = "facebook/wav2vec2-large-960h",
        device: str | None = None,
        sample_rate: int = 16000,
        min_partial_duration: float = 0.5,
        language: str = "en",
    ):
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError(
                f"model_name must be a non-empty string, got {model_name!r}"
            )
        if (
            isinstance(sample_rate, bool)
            or not isinstance(sample_rate, int)
            or sample_rate <= 0
        ):
            raise ValueError(
                f"sample_rate must be a positive integer, got {sample_rate!r}"
            )
        if (
            isinstance(min_partial_duration, bool)
            or not isinstance(min_partial_duration, (int, float))
            or not math.isfinite(min_partial_duration)
            or min_partial_duration < 0
        ):
            raise ValueError(
                "min_partial_duration must be a finite non-negative number, "
                f"got {min_partial_duration!r}"
            )
        if not isinstance(language, str) or not language.strip():
            raise ValueError(f"language must be a non-empty string, got {language!r}")

        self.model_name = model_name.strip()
        self.device = _resolve_device(device)
        self.sample_rate = sample_rate
        self.min_partial_duration = float(min_partial_duration)
        self.language = language.strip().lower()

        logger.info(
            f"Loading STT Model: {self.model_name} (device={self.device}, "
            f"language={self.language})..."
        )

        try:
            processor = Wav2Vec2Processor.from_pretrained(self.model_name)
            model = Wav2Vec2ForCTC.from_pretrained(self.model_name)
            model.eval()
            moved_model = model.to(self.device)

            self.processor = processor
            self.model = moved_model if moved_model is not None else model
            logger.info(f"STT Model loaded successfully on {self.device}.")

        except Exception as e:
            logger.error(f"Critical error loading STT model: {e}")
            raise

        self._chunks: list[np.ndarray] = []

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

        min_samples = int(self.sample_rate * self.min_partial_duration)
        buffered_samples = sum(chunk.size for chunk in self._chunks)
        if buffered_samples < min_samples:
            return None

        return self._transcribe(is_final=False)

    def finalize(self) -> STTResult | None:
        if not self._chunks:
            return None

        audio_data = np.concatenate(self._chunks)
        self.reset()
        return self._transcribe(is_final=True, audio_data=audio_data)

    def _transcribe(
        self,
        is_final: bool,
        audio_data: np.ndarray | None = None,
    ) -> STTResult | None:
        try:
            raw_audio = self.buffer if audio_data is None else audio_data
            audio = np.asarray(raw_audio, dtype=np.float32).reshape(-1)
            if audio.size == 0:
                return None

            if not np.all(np.isfinite(audio)):
                audio = np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0)

            # --- FIX: Normalize Volume (Boost Audio) ---
            # If audio is too quiet, the AI fails. We boost it here.
            max_val = float(np.max(np.abs(audio)))
            if max_val == 0.0:
                return None
            # Normalize to -1.0 to 1.0 range (Standard volume)
            audio = audio / max_val
            # -------------------------------------------

            input_values = self.processor(
                audio,
                sampling_rate=self.sample_rate,
                return_tensors="pt",
            ).input_values

            # Move input to the same device as the model
            if hasattr(input_values, "to"):
                moved = input_values.to(self.device)
                if moved is not None:
                    input_values = moved

            with torch.no_grad():
                logits = self.model(input_values).logits

            predicted_ids = torch.argmax(logits, dim=-1)
            decoded = self.processor.batch_decode(predicted_ids)
            if not decoded or not isinstance(decoded[0], str):
                return None

            transcription = decoded[0].strip().lower()
            if not transcription:
                return None

            return STTResult(
                text=transcription,
                confidence=1.0,
                is_partial=not is_final,
                is_final=is_final,
                language=self.language,
            )

        except Exception as e:  # noqa: BLE001
            logger.error(f"STT Error: {e}")
            return None