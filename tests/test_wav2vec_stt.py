import contextlib
import importlib
import sys
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from src.audio.chunk import AudioChunk


class _FakeTensor:
    """Minimal tensor stub tracking `.to(device)` calls."""

    def __init__(self, values: Any = None):
        self.values = values
        self.moved_to: list[str] = []

    def to(self, device: str):
        self.moved_to.append(device)
        return self


def _make_loguru_stub() -> ModuleType:
    stub: Any = ModuleType("loguru")
    stub.logger = MagicMock()
    return stub


def _make_torch_stub() -> ModuleType:
    stub: Any = ModuleType("torch")
    cuda: Any = ModuleType("torch.cuda")
    cuda.is_available = MagicMock(return_value=False)
    stub.cuda = cuda
    stub.no_grad = lambda: contextlib.nullcontext()
    stub.argmax = MagicMock(return_value=_FakeTensor())
    return stub


def _make_transformers_stub() -> ModuleType:
    stub: Any = ModuleType("transformers")
    stub.Wav2Vec2Processor = MagicMock()
    stub.Wav2Vec2ForCTC = MagicMock()
    return stub


def _import_wav2vec_stt():
    """Import src.stt.wav2vec, stubbing optional ML deps if absent."""
    stubs: dict[str, ModuleType] = {}
    for mod_name, factory in (
        ("loguru", _make_loguru_stub),
        ("torch", _make_torch_stub),
        ("transformers", _make_transformers_stub),
    ):
        if mod_name not in sys.modules:
            try:
                importlib.import_module(mod_name)
            except ImportError:
                stubs[mod_name] = factory()

    for mod_name, stub in stubs.items():
        sys.modules[mod_name] = stub

    try:
        return importlib.import_module("src.stt.wav2vec")
    finally:
        for mod_name in stubs:
            sys.modules.pop(mod_name, None)


wav2vec_mod = _import_wav2vec_stt()
Wav2VecSTT = wav2vec_mod.Wav2VecSTT


def _make_chunk(samples: np.ndarray, sample_rate: int = 16000) -> AudioChunk:
    return AudioChunk(
        chunk_id=1,
        audio_data=samples,
        timestamp=0.0,
        duration_ms=(len(samples) / sample_rate) * 1000.0,
        sample_rate=sample_rate,
    )


def _sine(
    duration_s: float = 0.6, sample_rate: int = 16000, amp: float = 0.25
) -> np.ndarray:
    n_samples = int(duration_s * sample_rate)
    t = np.linspace(0.0, duration_s, n_samples, endpoint=False, dtype=np.float32)
    return (amp * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)


def _build_mocks(decoded: list[str] | None = None):
    input_tensor = _FakeTensor()
    processor = MagicMock()
    processor.return_value = SimpleNamespace(input_values=input_tensor)
    processor.batch_decode.return_value = (
        ["  HELLO WORLD  "] if decoded is None else decoded
    )

    model = MagicMock()
    model.to.return_value = model
    model.return_value = SimpleNamespace(logits="logits")
    return processor, model, input_tensor


@contextlib.contextmanager
def _patched_pretrained(processor: Any, model: Any, cuda_available: bool | None = None):
    with contextlib.ExitStack() as stack:
        if cuda_available is not None:
            stack.enter_context(
                patch.object(
                    wav2vec_mod.torch.cuda,
                    "is_available",
                    return_value=cuda_available,
                )
            )
        stack.enter_context(
            patch.object(
                wav2vec_mod.Wav2Vec2Processor,
                "from_pretrained",
                return_value=processor,
            )
        )
        stack.enter_context(
            patch.object(
                wav2vec_mod.Wav2Vec2ForCTC,
                "from_pretrained",
                return_value=model,
            )
        )
        yield


class TestWav2VecSTTInit:
    @pytest.mark.parametrize("bad_name", ["", "   ", None, 123])
    def test_invalid_model_name_raises(self, bad_name):
        with pytest.raises(ValueError, match="model_name"):
            Wav2VecSTT(model_name=bad_name)

    @pytest.mark.parametrize("bad_device", ["", "   ", 123, True])
    def test_invalid_device_raises(self, bad_device):
        with pytest.raises(ValueError, match="device"):
            Wav2VecSTT(device=bad_device)

    @pytest.mark.parametrize("bad_sr", [0, -16000, 16000.0, True])
    def test_invalid_sample_rate_raises(self, bad_sr):
        with pytest.raises(ValueError, match="sample_rate"):
            Wav2VecSTT(sample_rate=bad_sr)

    @pytest.mark.parametrize("bad_dur", [-0.1, float("nan"), float("inf"), True, "0.5"])
    def test_invalid_min_partial_duration_raises(self, bad_dur):
        with pytest.raises(ValueError, match="min_partial_duration"):
            Wav2VecSTT(min_partial_duration=bad_dur)

    @pytest.mark.parametrize("bad_lang", ["", "   ", None, 42])
    def test_invalid_language_raises(self, bad_lang):
        with pytest.raises(ValueError, match="language"):
            Wav2VecSTT(language=bad_lang)

    def test_auto_resolves_cpu_when_cuda_unavailable(self):
        processor, model, _ = _build_mocks()
        with _patched_pretrained(processor, model, cuda_available=False):
            stt = Wav2VecSTT(
                model_name=" facebook/wav2vec2-base-960h ", language=" EN "
            )

        assert stt.model_name == "facebook/wav2vec2-base-960h"
        assert stt.device == "cpu"
        assert stt.language == "en"
        model.eval.assert_called_once()
        model.to.assert_called_once_with("cpu")

    def test_auto_resolves_cuda_and_explicit_device_preserved(self):
        processor, model, _ = _build_mocks()
        with _patched_pretrained(processor, model, cuda_available=True):
            cuda_stt = Wav2VecSTT(device="auto")
            cpu_stt = Wav2VecSTT(device=" cpu ")

        assert cuda_stt.device == "cuda"
        assert cpu_stt.device == "cpu"
        assert model.to.call_args_list[0].args == ("cuda",)
        assert model.to.call_args_list[1].args == ("cpu",)


class TestWav2VecSTTBufferingAndTranscribe:
    def test_uses_model_device_even_if_cuda_availability_changes(self):
        processor, model, input_tensor = _build_mocks(["hello"])
        with _patched_pretrained(processor, model, cuda_available=False):
            stt = Wav2VecSTT(device="cpu")

        # CUDA becomes True at inference time; inputs must stay on self.device ("cpu")
        with patch.object(wav2vec_mod.torch.cuda, "is_available", return_value=True):
            stt.process_chunk(_make_chunk(_sine(duration_s=0.6)))
            result = stt.finalize()

        assert result is not None
        assert input_tensor.moved_to == ["cpu", "cpu"]

    def test_buffer_handles_none_empty_float64_2d_and_reset(self):
        processor, model, _ = _build_mocks(["ok"])
        with _patched_pretrained(processor, model):
            stt = Wav2VecSTT(device="cpu", sample_rate=16000, min_partial_duration=0.5)

        assert stt.buffer.tolist() == []
        assert stt.process_chunk(None) is None
        assert stt.process_chunk(SimpleNamespace(audio_data=None)) is None
        assert stt.process_chunk(_make_chunk(np.array([], dtype=np.float32))) is None
        assert stt.buffer.tolist() == []

        stt.process_chunk(_make_chunk(np.array([0.1, 0.2], dtype=np.float64)))
        stt.process_chunk(_make_chunk(np.array([[0.3], [0.4]], dtype=np.float32)))

        assert stt.buffer.dtype == np.float32
        assert stt.buffer.ndim == 1
        np.testing.assert_allclose(stt.buffer, [0.1, 0.2, 0.3, 0.4], atol=1e-6)

        stt.reset()
        assert stt.buffer.tolist() == []

        stt.buffer = np.array([[0.5], [0.6]], dtype=np.float64)
        assert stt.buffer.dtype == np.float32
        np.testing.assert_allclose(stt.buffer, [0.5, 0.6], atol=1e-6)

        stt.buffer = None
        assert stt.buffer.tolist() == []

    def test_respects_custom_sample_rate_and_min_partial_duration(self):
        processor, model, _ = _build_mocks(["partial"])
        with _patched_pretrained(processor, model):
            stt = Wav2VecSTT(device="cpu", sample_rate=8000, min_partial_duration=0.5)

        # 3999 samples < 4000 (0.5s at 8kHz) -> waits for more audio
        short_chunk = _make_chunk(
            np.full(3999, 0.2, dtype=np.float32), sample_rate=8000
        )
        assert stt.process_chunk(short_chunk) is None
        model.assert_not_called()

        # 1 more sample hits 4000 -> triggers partial transcription
        final_chunk = _make_chunk(np.full(1, 0.2, dtype=np.float32), sample_rate=8000)
        result = stt.process_chunk(final_chunk)
        assert result is not None
        assert result.is_partial is True
        assert result.is_final is False
        assert processor.call_args.kwargs["sampling_rate"] == 8000

    def test_sanitizes_nan_inf_and_skips_silence(self):
        processor, model, _ = _build_mocks(["  HELLO WORLD  "])
        with _patched_pretrained(processor, model):
            stt = Wav2VecSTT(device="cpu", language="fr")

        # Pure silence skips model inference
        stt.process_chunk(_make_chunk(np.zeros(8000, dtype=np.float32)))
        assert stt.finalize() is None
        model.assert_not_called()

        # All non-finite samples sanitize to zeros and skip inference
        bad_samples = np.array([np.nan, np.inf, -np.inf] * 100, dtype=np.float32)
        stt.process_chunk(_make_chunk(bad_samples))
        assert stt.finalize() is None
        model.assert_not_called()

        # Mixed finite + non-finite sanitizes and normalizes safely
        raw = _sine(duration_s=0.5, amp=0.25)
        raw[0] = np.nan
        raw[1] = np.inf
        raw[2] = -np.inf
        stt.process_chunk(_make_chunk(raw))
        result = stt.finalize()

        assert result is not None
        assert result.text == "hello world"
        assert result.is_final is True
        assert result.is_partial is False
        assert result.language == "fr"
        assert stt.buffer.tolist() == []

        passed_audio = processor.call_args.args[0]
        assert np.all(np.isfinite(passed_audio))
        assert np.isclose(np.max(np.abs(passed_audio)), 1.0, atol=1e-5)

    @pytest.mark.parametrize("decoded", [[], [""], ["   "], [None]])
    def test_empty_or_invalid_batch_decode_returns_none(self, decoded):
        processor, model, _ = _build_mocks(decoded)
        with _patched_pretrained(processor, model):
            stt = Wav2VecSTT(device="cpu")

        stt.process_chunk(_make_chunk(_sine(duration_s=0.5)))
        assert stt.finalize() is None
        assert stt.buffer.tolist() == []

    def test_finalize_clears_buffer_before_transcription_error(self):
        processor, model, _ = _build_mocks()
        model.side_effect = RuntimeError("oom")
        with _patched_pretrained(processor, model):
            stt = Wav2VecSTT(device="cpu")

        stt.process_chunk(_make_chunk(_sine(duration_s=0.5)))
        assert stt.finalize() is None
        assert stt.buffer.tolist() == []
        assert stt.finalize() is None

    def test_direct_transcribe_uses_buffer_for_backwards_compatibility(self):
        processor, model, _ = _build_mocks(["TEST"])
        with _patched_pretrained(processor, model):
            stt = Wav2VecSTT(device="cpu")

        stt.buffer = _sine(duration_s=0.2)
        result = stt._transcribe(is_final=False)
        assert result is not None
        assert result.text == "test"
        assert result.is_partial is True
        assert result.is_final is False
