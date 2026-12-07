from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch

from src.tts.mms_tts import MMSTTS, resolve_mms_language


class _FakeTensor:
    """Minimal tensor stub tracking `.to(device)` calls."""

    def __init__(self, shape=(1, 4)):
        self.shape = shape
        self.moved_to = []

    def numel(self) -> int:
        total = 1
        for dim in self.shape:
            total *= dim
        return total

    def to(self, device: str):
        self.moved_to.append(device)
        return self


def _make_mock_model(sampling_rate=16000, waveform=None):
    model = MagicMock()
    model.config = SimpleNamespace(sampling_rate=sampling_rate)
    model.to.return_value = model
    if waveform is None:
        waveform = torch.tensor([[0.1, -0.2, 0.3]], dtype=torch.float32)
    model.return_value = SimpleNamespace(waveform=waveform)
    return model


class TestResolveMMSLanguage:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("en", "eng"),
            ("es", "spa"),
            ("fr", "fra"),
            ("de", "deu"),
            ("it", "ita"),
            ("pt", "por"),
            ("ru", "rus"),
            ("hi", "hin"),
            ("ar", "ara"),
            (" ES ", "spa"),
            ("en-US", "eng"),
            ("pt_BR", "por"),
            ("FRA", "fra"),
            ("spa", "spa"),
        ],
    )
    def test_normalizes_and_maps_languages(self, raw, expected):
        assert resolve_mms_language(raw) == expected

    @pytest.mark.parametrize("bad_lang", ["", "   ", "-", None, 123])
    def test_invalid_language_raises(self, bad_lang):
        with pytest.raises(ValueError, match="lang"):
            resolve_mms_language(bad_lang)


class TestMMSTTSInit:
    @patch("src.tts.mms_tts.VitsModel.from_pretrained")
    @patch("src.tts.mms_tts.AutoTokenizer.from_pretrained")
    @patch("src.tts.mms_tts.torch.cuda.is_available", return_value=False)
    def test_auto_device_resolves_cpu_and_maps_iso_code(
        self, _mock_cuda, mock_tok_cls, mock_model_cls
    ):
        mock_tok_cls.return_value = MagicMock()
        mock_model = _make_mock_model()
        mock_model_cls.return_value = mock_model

        tts = MMSTTS(lang="es")

        mock_tok_cls.assert_called_once_with("facebook/mms-tts-spa")
        mock_model_cls.assert_called_once_with("facebook/mms-tts-spa")
        mock_model.eval.assert_called_once()
        mock_model.to.assert_called_once_with("cpu")
        assert tts.device == "cpu"
        assert tts.lang == "spa"
        assert tts.model_id == "facebook/mms-tts-spa"

    @patch("src.tts.mms_tts.VitsModel.from_pretrained")
    @patch("src.tts.mms_tts.AutoTokenizer.from_pretrained")
    @patch("src.tts.mms_tts.torch.cuda.is_available", return_value=True)
    def test_explicit_cpu_device_overrides_cuda_availability(
        self, _mock_cuda, mock_tok_cls, mock_model_cls
    ):
        mock_tok_cls.return_value = MagicMock()
        mock_model = _make_mock_model()
        mock_model_cls.return_value = mock_model

        tts = MMSTTS(lang="it", device="cpu")

        mock_model_cls.assert_called_once_with("facebook/mms-tts-ita")
        mock_model.to.assert_called_once_with("cpu")
        assert tts.device == "cpu"
        assert tts.lang == "ita"

    def test_invalid_device_raises(self):
        with pytest.raises(ValueError, match="device"):
            MMSTTS(lang="en", device="   ")

    @patch("src.tts.mms_tts.VitsModel.from_pretrained")
    @patch("src.tts.mms_tts.AutoTokenizer.from_pretrained")
    @patch("src.tts.mms_tts.torch.cuda.is_available", return_value=False)
    def test_falls_back_to_english_when_requested_model_fails(
        self, _mock_cuda, mock_tok_cls, mock_model_cls
    ):
        fallback_model = _make_mock_model(sampling_rate=22050)
        mock_tok_cls.side_effect = [OSError("missing repo"), MagicMock()]
        mock_model_cls.return_value = fallback_model

        tts = MMSTTS(lang="xyz")

        assert tts.lang == "eng"
        assert tts.model_id == "facebook/mms-tts-eng"
        assert mock_tok_cls.call_args_list[0].args == ("facebook/mms-tts-xyz",)
        assert mock_tok_cls.call_args_list[1].args == ("facebook/mms-tts-eng",)

    @patch("src.tts.mms_tts.AutoTokenizer.from_pretrained")
    @patch("src.tts.mms_tts.torch.cuda.is_available", return_value=False)
    def test_raises_primary_error_when_fallback_also_fails(self, _mock_cuda, mock_tok_cls):
        mock_tok_cls.side_effect = [RuntimeError("primary fail"), OSError("fallback fail")]

        with pytest.raises(RuntimeError, match="primary fail") as exc_info:
            MMSTTS(lang="xyz")

        assert isinstance(exc_info.value.__cause__, OSError)

    @patch("src.tts.mms_tts.AutoTokenizer.from_pretrained", side_effect=RuntimeError("eng fail"))
    @patch("src.tts.mms_tts.torch.cuda.is_available", return_value=False)
    def test_english_failure_raises_without_fallback(self, _mock_cuda, mock_tok_cls):
        with pytest.raises(RuntimeError, match="eng fail"):
            MMSTTS(lang="en")

        mock_tok_cls.assert_called_once_with("facebook/mms-tts-eng")


class TestMMSTTSSynthesize:
    @patch("src.tts.mms_tts.VitsModel.from_pretrained")
    @patch("src.tts.mms_tts.AutoTokenizer.from_pretrained")
    @patch("src.tts.mms_tts.torch.cuda.is_available", return_value=False)
    @pytest.mark.parametrize(
        "skipped_text",
        [None, "", "   ", "50.", " 50 ", "-1,234.50", "...", "?!", "$42.00"],
    )
    def test_skips_non_speakable_inputs_with_empty_float32(
        self, _mock_cuda, mock_tok_cls, mock_model_cls, skipped_text
    ):
        tokenizer = MagicMock()
        mock_tok_cls.return_value = tokenizer
        model = _make_mock_model()
        mock_model_cls.return_value = model

        tts = MMSTTS(lang="spa", device="cpu")
        audio = tts.synthesize(skipped_text)

        assert isinstance(audio, np.ndarray)
        assert audio.dtype == np.float32
        assert audio.size == 0
        tokenizer.assert_not_called()
        model.assert_not_called()

    @patch("src.tts.mms_tts.VitsModel.from_pretrained")
    @patch("src.tts.mms_tts.AutoTokenizer.from_pretrained")
    @patch("src.tts.mms_tts.torch.cuda.is_available", return_value=True)
    def test_allows_single_letter_word_and_moves_inputs_to_explicit_device(
        self, _mock_cuda, mock_tok_cls, mock_model_cls
    ):
        input_ids = _FakeTensor(shape=(1, 1))
        attention_mask = _FakeTensor(shape=(1, 1))
        tokenizer = MagicMock(return_value={"input_ids": input_ids, "attention_mask": attention_mask})
        mock_tok_cls.return_value = tokenizer
        model = _make_mock_model(waveform=torch.tensor([[0.25, -0.5]], dtype=torch.float64))
        mock_model_cls.return_value = model

        tts = MMSTTS(lang="es", device="cpu")
        audio = tts.synthesize("  y  ")

        tokenizer.assert_called_once_with("y", return_tensors="pt")
        assert input_ids.moved_to == ["cpu"]
        assert attention_mask.moved_to == ["cpu"]
        assert audio.dtype == np.float32
        assert audio.ndim == 1
        np.testing.assert_allclose(audio, [0.25, -0.5], atol=1e-6)

    @patch("src.tts.mms_tts.VitsModel.from_pretrained")
    @patch("src.tts.mms_tts.AutoTokenizer.from_pretrained")
    @patch("src.tts.mms_tts.torch.cuda.is_available", return_value=False)
    def test_returns_empty_when_tokenizer_produces_empty_input_ids(
        self, _mock_cuda, mock_tok_cls, mock_model_cls
    ):
        tokenizer = MagicMock(return_value={"input_ids": torch.empty((1, 0), dtype=torch.long)})
        mock_tok_cls.return_value = tokenizer
        model = _make_mock_model()
        mock_model_cls.return_value = model

        tts = MMSTTS(lang="eng", device="cpu")
        audio = tts.synthesize("αβγ")

        assert audio.dtype == np.float32
        assert audio.size == 0
        model.assert_not_called()

    @patch("src.tts.mms_tts.VitsModel.from_pretrained")
    @patch("src.tts.mms_tts.AutoTokenizer.from_pretrained")
    @patch("src.tts.mms_tts.torch.cuda.is_available", return_value=False)
    def test_sanitizes_non_finite_and_clips_waveform(
        self, _mock_cuda, mock_tok_cls, mock_model_cls
    ):
        mock_tok_cls.return_value = MagicMock(
            return_value={"input_ids": torch.tensor([[1, 2]], dtype=torch.long)}
        )
        raw_waveform = torch.tensor([[np.nan, 1.5, -2.0, np.inf, 0.4]], dtype=torch.float32)
        mock_model_cls.return_value = _make_mock_model(waveform=raw_waveform)

        tts = MMSTTS(lang="en", device="cpu")
        audio = tts.synthesize("Hello")

        assert audio.dtype == np.float32
        assert np.all(np.isfinite(audio))
        np.testing.assert_allclose(audio, [0.0, 1.0, -1.0, 0.0, 0.4], atol=1e-6)

    @patch("src.tts.mms_tts.VitsModel.from_pretrained")
    @patch("src.tts.mms_tts.AutoTokenizer.from_pretrained")
    @patch("src.tts.mms_tts.torch.cuda.is_available", return_value=False)
    def test_returns_empty_float32_on_inference_error(
        self, _mock_cuda, mock_tok_cls, mock_model_cls
    ):
        mock_tok_cls.return_value = MagicMock(
            return_value={"input_ids": torch.tensor([[1, 2]], dtype=torch.long)}
        )
        model = _make_mock_model()
        model.side_effect = RuntimeError("CUDA OOM")
        mock_model_cls.return_value = model

        tts = MMSTTS(lang="en", device="cpu")
        audio = tts.synthesize("Hello world")

        assert audio.dtype == np.float32
        assert audio.size == 0


class TestMMSTTSGetSampleRate:
    @patch("src.tts.mms_tts.VitsModel.from_pretrained")
    @patch("src.tts.mms_tts.AutoTokenizer.from_pretrained")
    @patch("src.tts.mms_tts.torch.cuda.is_available", return_value=False)
    @pytest.mark.parametrize(
        ("configured_sr", "expected_sr"),
        [(24000, 24000), (16000.0, 16000), (None, 16000), (0, 16000), (-1, 16000), (True, 16000)],
    )
    def test_get_sample_rate_validates_config_value(
        self, _mock_cuda, mock_tok_cls, mock_model_cls, configured_sr, expected_sr
    ):
        mock_tok_cls.return_value = MagicMock()
        mock_model_cls.return_value = _make_mock_model(sampling_rate=configured_sr)

        tts = MMSTTS(lang="en", device="cpu")
        assert tts.get_sample_rate() == expected_sr
