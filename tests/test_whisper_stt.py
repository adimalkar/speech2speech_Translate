from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from src.audio.chunk import AudioChunk
from src.stt.whisper_stt import WhisperSTT


def _make_chunk(samples: np.ndarray, chunk_id: int = 1) -> AudioChunk:
    return AudioChunk(
        chunk_id=chunk_id,
        audio_data=samples,
        timestamp=0.0,
        duration_ms=len(samples) / 16.0,
        sample_rate=16000,
    )


def _sine_wave(duration_s: float = 0.6, sample_rate: int = 16000, amp: float = 0.2) -> np.ndarray:
    t = np.linspace(0.0, duration_s, int(duration_s * sample_rate), endpoint=False, dtype=np.float32)
    return (amp * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)


class TestWhisperSTTInit:
    def test_invalid_audio_params_raise(self):
        with pytest.raises(ValueError, match="sample_rate"):
            WhisperSTT(sample_rate=0)
        with pytest.raises(ValueError, match="min_audio_duration"):
            WhisperSTT(min_audio_duration=-0.1)

    @patch("src.stt.whisper_stt.WhisperModel")
    @patch("src.stt.whisper_stt.torch.cuda.is_available", return_value=False)
    def test_auto_resolves_cpu_and_int8_when_cuda_unavailable(self, _mock_cuda, mock_model_cls):
        stt = WhisperSTT(model_size="medium", language="ES ")

        mock_model_cls.assert_called_once_with("medium", device="cpu", compute_type="int8")
        assert stt.device == "cpu"
        assert stt.compute_type == "int8"
        assert stt.language == "es"

    @patch("src.stt.whisper_stt.WhisperModel")
    @patch("src.stt.whisper_stt.torch.cuda.is_available", return_value=True)
    def test_auto_resolves_cuda_and_float16_when_cuda_available(self, _mock_cuda, mock_model_cls):
        stt = WhisperSTT(model_size="medium.en", device="auto", language="")

        mock_model_cls.assert_called_once_with("medium.en", device="cuda", compute_type="float16")
        assert stt.device == "cuda"
        assert stt.compute_type == "float16"
        assert stt.language is None

    @patch("src.stt.whisper_stt.WhisperModel")
    def test_explicit_device_and_compute_type_preserved(self, mock_model_cls):
        stt = WhisperSTT(model_size="small.en", device="cpu", compute_type="float32")

        mock_model_cls.assert_called_once_with("small.en", device="cpu", compute_type="float32")
        assert stt.device == "cpu"
        assert stt.compute_type == "float32"


class TestWhisperSTTBufferingAndFinalize:
    @patch("src.stt.whisper_stt.WhisperModel")
    def test_chunk_buffering_and_reset(self, mock_model_cls):
        mock_model_cls.return_value = MagicMock()
        stt = WhisperSTT(device="cpu")

        assert stt.buffer.tolist() == []
        assert stt.process_chunk(None) is None
        assert stt.process_chunk(_make_chunk(np.array([], dtype=np.float32))) is None
        assert stt.buffer.tolist() == []

        stt.process_chunk(_make_chunk(np.array([0.1, 0.2], dtype=np.float64)))
        stt.process_chunk(_make_chunk(np.array([[0.3], [0.4]], dtype=np.float32)))

        assert stt.buffer.dtype == np.float32
        np.testing.assert_allclose(stt.buffer, [0.1, 0.2, 0.3, 0.4], atol=1e-6)

        stt.reset()
        assert stt.buffer.tolist() == []

        stt.buffer = np.array([0.5, 0.6], dtype=np.float64)
        np.testing.assert_allclose(stt.buffer, [0.5, 0.6], atol=1e-6)

    @patch("src.stt.whisper_stt.WhisperModel")
    def test_finalize_empty_short_and_silent_buffers(self, mock_model_cls):
        model = MagicMock()
        mock_model_cls.return_value = model
        stt = WhisperSTT(device="cpu", min_audio_duration=0.4)

        assert stt.finalize() is None

        # Too short (0.1s < 0.4s)
        stt.process_chunk(_make_chunk(_sine_wave(duration_s=0.1)))
        assert stt.finalize() is None
        assert stt.buffer.tolist() == []

        # Silence (all zeros, 0.6s)
        stt.process_chunk(_make_chunk(np.zeros(9600, dtype=np.float32)))
        assert stt.finalize() is None
        assert stt.buffer.tolist() == []

        # Non-finite only samples sanitize to zero and skip transcription
        stt.process_chunk(_make_chunk(np.full(9600, np.nan, dtype=np.float32)))
        assert stt.finalize() is None
        assert stt.buffer.tolist() == []

        model.transcribe.assert_not_called()

    @patch("src.stt.whisper_stt.WhisperModel")
    def test_finalize_passes_language_normalizes_audio_and_joins_segments(self, mock_model_cls):
        model = MagicMock()
        model.transcribe.return_value = (
            [SimpleNamespace(text="  Hola "), SimpleNamespace(text=" mundo ")],
            SimpleNamespace(language="es"),
        )
        mock_model_cls.return_value = model
        stt = WhisperSTT(model_size="medium", device="cpu", language="es")

        raw = _sine_wave(duration_s=0.6, amp=0.25)
        raw[10] = np.nan  # mixed non-finite sample should be sanitized
        stt.process_chunk(_make_chunk(raw[:4800]))
        stt.process_chunk(_make_chunk(raw[4800:]))

        result = stt.finalize()

        assert result is not None
        assert result.text == "Hola mundo"
        assert result.language == "es"
        assert result.is_final is True
        assert result.is_partial is False
        assert stt.buffer.tolist() == []

        call_args, call_kwargs = model.transcribe.call_args
        passed_audio = call_args[0]
        assert np.all(np.isfinite(passed_audio))
        assert np.isclose(np.max(np.abs(passed_audio)), 1.0, atol=1e-5)
        assert call_kwargs["language"] == "es"

    @patch("src.stt.whisper_stt.WhisperModel")
    def test_finalize_uses_detected_language_when_language_is_none(self, mock_model_cls):
        model = MagicMock()
        model.transcribe.return_value = (
            [SimpleNamespace(text="Bonjour")],
            SimpleNamespace(language="fr"),
        )
        mock_model_cls.return_value = model
        stt = WhisperSTT(model_size="medium", device="cpu", language=None)

        stt.process_chunk(_make_chunk(_sine_wave(duration_s=0.6)))
        result = stt.finalize()

        assert result is not None
        assert result.text == "Bonjour"
        assert result.language == "fr"
        assert model.transcribe.call_args.kwargs["language"] is None

    @patch("src.stt.whisper_stt.WhisperModel")
    @pytest.mark.parametrize("hallucination", ["Thank you for watching.", "you", "...", "  "])
    def test_finalize_filters_hallucinations_and_empty_text(self, mock_model_cls, hallucination):
        model = MagicMock()
        model.transcribe.return_value = (
            [SimpleNamespace(text=hallucination)],
            SimpleNamespace(language="en"),
        )
        mock_model_cls.return_value = model
        stt = WhisperSTT(device="cpu", language="en")

        stt.process_chunk(_make_chunk(_sine_wave(duration_s=0.6)))
        assert stt.finalize() is None
        assert stt.buffer.tolist() == []

    @patch("src.stt.whisper_stt.WhisperModel")
    def test_finalize_clears_buffer_on_transcribe_error(self, mock_model_cls):
        model = MagicMock()
        model.transcribe.side_effect = RuntimeError("decode failure")
        mock_model_cls.return_value = model
        stt = WhisperSTT(device="cpu")

        stt.process_chunk(_make_chunk(_sine_wave(duration_s=0.6)))
        assert stt.finalize() is None
        assert stt.buffer.tolist() == []
