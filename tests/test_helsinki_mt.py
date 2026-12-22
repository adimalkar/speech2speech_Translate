import contextlib
import importlib
import sys
from types import ModuleType
from typing import Any
from unittest.mock import MagicMock, patch

import pytest


class _FakeTensor:
    """Minimal tensor stub tracking `.to(device)` calls."""

    def __init__(self, shape: tuple[int, ...] = (1, 4)):
        self.shape = shape
        self.moved_to: list[str] = []

    def numel(self) -> int:
        total = 1
        for dim in self.shape:
            total *= dim
        return total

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
    return stub


def _make_transformers_stub() -> ModuleType:
    stub: Any = ModuleType("transformers")
    stub.MarianMTModel = MagicMock()
    stub.MarianTokenizer = MagicMock()
    stub.AutoTokenizer = MagicMock()
    stub.VitsModel = MagicMock()
    return stub


def _import_helsinki_mt():
    """Import src.mt.helsinki_mt, stubbing optional ML deps if absent."""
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
        return importlib.import_module("src.mt.helsinki_mt")
    finally:
        for mod_name in stubs:
            sys.modules.pop(mod_name, None)


def _import_orchestrator():
    """Import src.pipeline.orchestrator, stubbing optional deps if absent."""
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

    for mod_name in ("pyaudio", "librosa", "sounddevice", "faster_whisper"):
        if mod_name not in sys.modules:
            try:
                importlib.import_module(mod_name)
            except ImportError:
                stub: Any = ModuleType(mod_name)
                if mod_name == "pyaudio":
                    stub.paFloat32 = 1
                    stub.PyAudio = MagicMock
                elif mod_name == "librosa":
                    stub.resample = MagicMock(side_effect=lambda x, **_kwargs: x)
                elif mod_name == "sounddevice":
                    stub.play = MagicMock()
                    stub.stop = MagicMock()
                elif mod_name == "faster_whisper":
                    stub.WhisperModel = MagicMock
                stubs[mod_name] = stub

    for mod_name, stub in stubs.items():
        sys.modules[mod_name] = stub

    try:
        return importlib.import_module("src.pipeline.orchestrator")
    finally:
        for mod_name in stubs:
            sys.modules.pop(mod_name, None)


helsinki_mt = _import_helsinki_mt()
HelsinkiMT = helsinki_mt.HelsinkiMT
normalize_mt_language = helsinki_mt.normalize_mt_language


def _make_mock_model():
    model = MagicMock()
    model.to.return_value = model
    model.generate.return_value = [[1, 2, 3]]
    return model


class TestNormalizeMTLanguage:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("en", "en"),
            ("es", "es"),
            ("fr", "fr"),
            ("de", "de"),
            ("roa", "roa"),
            (" ES ", "es"),
            ("en-US", "en"),
            ("pt_BR", "pt"),
            ("ZH-Hans", "zh"),
        ],
    )
    def test_normalizes_valid_language_codes(self, raw, expected):
        assert normalize_mt_language(raw) == expected

    @pytest.mark.parametrize(
        "bad_lang",
        ["", "   ", "-", "_", "en/es", "en es", "../en", "123", "es1", None, 42],
    )
    def test_rejects_invalid_language_codes(self, bad_lang):
        with pytest.raises(ValueError, match="source_lang"):
            normalize_mt_language(bad_lang, "source_lang")


class TestHelsinkiMTInit:
    def test_auto_device_resolves_cpu_and_normalizes_model_name(self):
        mock_tok = MagicMock()
        mock_model = _make_mock_model()
        with (
            patch.object(helsinki_mt.torch.cuda, "is_available", return_value=False),
            patch.object(
                helsinki_mt.MarianTokenizer,
                "from_pretrained",
                return_value=mock_tok,
            ) as tok_cls,
            patch.object(
                helsinki_mt.MarianMTModel,
                "from_pretrained",
                return_value=mock_model,
            ) as model_cls,
        ):
            mt = HelsinkiMT(source_lang=" EN-US ", target_lang="es_MX")

        tok_cls.assert_called_once_with("Helsinki-NLP/opus-mt-en-es")
        model_cls.assert_called_once_with("Helsinki-NLP/opus-mt-en-es")
        mock_model.eval.assert_called_once()
        mock_model.to.assert_called_once_with("cpu")
        assert mt.source_lang == "en"
        assert mt.target_lang == "es"
        assert mt.device == "cpu"
        assert mt.model_name == "Helsinki-NLP/opus-mt-en-es"

    def test_auto_device_resolves_cuda_when_available(self):
        mock_model = _make_mock_model()
        with (
            patch.object(helsinki_mt.torch.cuda, "is_available", return_value=True),
            patch.object(
                helsinki_mt.MarianTokenizer,
                "from_pretrained",
                return_value=MagicMock(),
            ),
            patch.object(
                helsinki_mt.MarianMTModel,
                "from_pretrained",
                return_value=mock_model,
            ),
        ):
            mt = HelsinkiMT(source_lang="en", target_lang="fr")

        mock_model.to.assert_called_once_with("cuda")
        assert mt.device == "cuda"

    def test_explicit_cpu_device_overrides_cuda(self):
        mock_model = _make_mock_model()
        with (
            patch.object(helsinki_mt.torch.cuda, "is_available", return_value=True),
            patch.object(
                helsinki_mt.MarianTokenizer,
                "from_pretrained",
                return_value=MagicMock(),
            ),
            patch.object(
                helsinki_mt.MarianMTModel,
                "from_pretrained",
                return_value=mock_model,
            ),
        ):
            mt = HelsinkiMT(source_lang="en", target_lang="de", device=" cpu ")

        mock_model.to.assert_called_once_with("cpu")
        assert mt.device == "cpu"

    def test_model_to_returning_none_keeps_original_model(self):
        mock_model = MagicMock()
        mock_model.to.return_value = None
        with (
            patch.object(helsinki_mt.torch.cuda, "is_available", return_value=False),
            patch.object(
                helsinki_mt.MarianTokenizer,
                "from_pretrained",
                return_value=MagicMock(),
            ),
            patch.object(
                helsinki_mt.MarianMTModel,
                "from_pretrained",
                return_value=mock_model,
            ),
        ):
            mt = HelsinkiMT(source_lang="en", target_lang="es")

        assert mt.model is mock_model

    @pytest.mark.parametrize("bad_device", ["", "   ", 123])
    def test_invalid_device_raises(self, bad_device):
        with pytest.raises(ValueError, match="device"):
            HelsinkiMT(source_lang="en", target_lang="es", device=bad_device)

    @pytest.mark.parametrize(
        ("src", "tgt"),
        [("en", "en"), (" EN ", "en-US"), ("fr", "fr_FR")],
    )
    def test_identical_source_and_target_raises_before_loading(self, src, tgt):
        with (
            patch.object(helsinki_mt.MarianTokenizer, "from_pretrained") as tok_cls,
            patch.object(helsinki_mt.MarianMTModel, "from_pretrained") as model_cls,
        ):
            with pytest.raises(ValueError, match="must differ"):
                HelsinkiMT(source_lang=src, target_lang=tgt)

        tok_cls.assert_not_called()
        model_cls.assert_not_called()

    def test_load_error_propagates(self):
        with (
            patch.object(helsinki_mt.torch.cuda, "is_available", return_value=False),
            patch.object(
                helsinki_mt.MarianTokenizer,
                "from_pretrained",
                side_effect=OSError("missing repo"),
            ),
        ):
            with pytest.raises(OSError, match="missing repo"):
                HelsinkiMT(source_lang="en", target_lang="es")


class TestHelsinkiMTTranslateText:
    def _build_mt(self, device: str = "cpu", tokenizer=None, model=None):
        mt = HelsinkiMT.__new__(HelsinkiMT)
        mt.source_lang = "en"
        mt.target_lang = "es"
        mt.device = device
        mt.tokenizer = tokenizer if tokenizer is not None else MagicMock()
        mt.model = model if model is not None else _make_mock_model()
        return mt

    @pytest.mark.parametrize("bad_text", [None, 123, b"hello", "", "   \t\n  "])
    def test_non_string_or_blank_returns_none(self, bad_text):
        mt = self._build_mt()
        assert mt.translate_text(bad_text) is None
        mt.tokenizer.assert_not_called()
        mt.model.generate.assert_not_called()

    def test_strips_input_moves_tensors_to_device_and_strips_output(self):
        input_ids = _FakeTensor(shape=(1, 3))
        attention_mask = _FakeTensor(shape=(1, 3))
        tokenizer = MagicMock(
            return_value={
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "meta": "keep-as-is",
            }
        )
        tokenizer.batch_decode.return_value = ["  Hola mundo  "]
        model = _make_mock_model()

        mt = self._build_mt(device="cpu", tokenizer=tokenizer, model=model)
        result = mt.translate_text("  Hello world  ", is_final=True)

        tokenizer.assert_called_once_with(
            "Hello world",
            return_tensors="pt",
            padding=True,
            truncation=True,
        )
        assert input_ids.moved_to == ["cpu"]
        assert attention_mask.moved_to == ["cpu"]
        assert model.generate.call_args.kwargs["meta"] == "keep-as-is"
        assert result is not None
        assert result.text == "Hola mundo"
        assert result.source_lang == "en"
        assert result.target_lang == "es"
        assert result.is_final is True

    def test_defaults_device_to_cpu_when_attribute_missing(self):
        input_ids = _FakeTensor(shape=(1, 2))
        tokenizer = MagicMock(return_value={"input_ids": input_ids})
        tokenizer.batch_decode.return_value = ["Hola"]
        model = _make_mock_model()

        mt = HelsinkiMT.__new__(HelsinkiMT)
        mt.source_lang = "en"
        mt.target_lang = "es"
        mt.tokenizer = tokenizer
        mt.model = model

        result = mt.translate_text("Hi")

        assert input_ids.moved_to == ["cpu"]
        assert result is not None and result.text == "Hola"

    def test_empty_input_ids_returns_none_without_generate(self):
        tokenizer = MagicMock(return_value={"input_ids": _FakeTensor(shape=(1, 0))})
        model = _make_mock_model()

        mt = self._build_mt(tokenizer=tokenizer, model=model)
        assert mt.translate_text("...") is None
        model.generate.assert_not_called()

    def test_none_generated_tokens_returns_none(self):
        tokenizer = MagicMock(return_value={"input_ids": _FakeTensor(shape=(1, 2))})
        model = _make_mock_model()
        model.generate.return_value = None

        mt = self._build_mt(tokenizer=tokenizer, model=model)
        assert mt.translate_text("Hello") is None
        tokenizer.batch_decode.assert_not_called()

    @pytest.mark.parametrize("decoded", [[], [""], ["   "]])
    def test_empty_or_blank_decoded_output_returns_none(self, decoded):
        tokenizer = MagicMock(return_value={"input_ids": _FakeTensor(shape=(1, 2))})
        tokenizer.batch_decode.return_value = decoded

        mt = self._build_mt(tokenizer=tokenizer)
        assert mt.translate_text("Hello") is None

    def test_inference_error_returns_none(self):
        tokenizer = MagicMock(return_value={"input_ids": _FakeTensor(shape=(1, 2))})
        model = _make_mock_model()
        model.generate.side_effect = RuntimeError("OOM")

        mt = self._build_mt(tokenizer=tokenizer, model=model)
        assert mt.translate_text("Hello") is None


class TestOrchestratorLanguageNormalization:
    @pytest.mark.parametrize(
        (
            "source",
            "target",
            "expected_stt_model",
            "expected_src",
            "expected_tgt",
            "expected_tts",
        ),
        [
            (" EN ", " ES ", "medium.en", "en", "es", "spa"),
            ("en-US", "pt_BR", "medium.en", "en", "pt", "por"),
            ("fr_FR", "en", "medium", "fr", "en", "eng"),
        ],
    )
    def test_live_translator_normalizes_source_and_target_languages(
        self,
        source,
        target,
        expected_stt_model,
        expected_src,
        expected_tgt,
        expected_tts,
    ):
        orchestrator = _import_orchestrator()
        events = []
        with (
            patch.object(orchestrator, "StreamingAudioCapture"),
            patch.object(orchestrator, "WhisperSTT") as mock_stt,
            patch.object(orchestrator, "HelsinkiMT") as mock_mt,
            patch.object(orchestrator, "MMSTTS") as mock_tts,
        ):
            mock_stt.return_value.model.transcribe.return_value = ([], None)
            orchestrator.LiveTranslator(
                source_lang=source,
                target_lang=target,
                event_sink=events.append,
            )

        mock_stt.assert_called_once_with(
            model_size=expected_stt_model,
            language=expected_src,
        )
        mock_mt.assert_called_once_with(
            source_lang=expected_src,
            target_lang=expected_tgt,
        )
        mock_tts.assert_called_once_with(lang=expected_tts)
        assert {
            "type": "status",
            "msg": "warmup_complete",
            "source_lang": expected_src,
            "target_lang": expected_tgt,
        } in events
