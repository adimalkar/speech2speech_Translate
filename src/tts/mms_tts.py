from __future__ import annotations

import numpy as np
import torch
from transformers import AutoTokenizer, VitsModel

from src.tts.base import StreamingTTSInterface
from src.utils.logger import logger

ISO_639_1_TO_3: dict[str, str] = {
    "ar": "ara",
    "bg": "bul",
    "cs": "ces",
    "da": "dan",
    "de": "deu",
    "el": "ell",
    "en": "eng",
    "es": "spa",
    "fa": "fas",
    "fi": "fin",
    "fr": "fra",
    "he": "heb",
    "hi": "hin",
    "hu": "hun",
    "id": "ind",
    "it": "ita",
    "ko": "kor",
    "nl": "nld",
    "pl": "pol",
    "pt": "por",
    "ro": "ron",
    "ru": "rus",
    "sv": "swe",
    "ta": "tam",
    "te": "tel",
    "th": "tha",
    "tr": "tur",
    "uk": "ukr",
    "ur": "urd",
    "vi": "vie",
}


def resolve_mms_language(lang: str) -> str:
    """Normalize a language tag and map ISO 639-1 codes to MMS ISO 639-3 codes."""
    if not isinstance(lang, str) or not lang.strip():
        raise ValueError(f"lang must be a non-empty string, got {lang!r}")

    normalized = lang.strip().lower().replace("_", "-")
    base = normalized.split("-", 1)[0]
    if not base:
        raise ValueError(f"lang must be a non-empty string, got {lang!r}")
    return ISO_639_1_TO_3.get(base, base)


def _resolve_device(device: str | None) -> str:
    """Resolve explicit or automatic inference device."""
    if device is None or (isinstance(device, str) and device.strip().lower() == "auto"):
        return "cuda" if torch.cuda.is_available() else "cpu"
    if not isinstance(device, str) or not device.strip():
        raise ValueError(f"device must be a non-empty string or None, got {device!r}")
    return device.strip()


def _empty_audio() -> np.ndarray:
    """Return an empty 1D float32 waveform array."""
    return np.array([], dtype=np.float32)


class MMSTTS(StreamingTTSInterface):
    """
    Local, GPU-accelerated Text-to-Speech using Meta's MMS.
    Supports dynamic language loading (spa, eng, fra, deu, etc.)
    """

    def __init__(self, lang: str = "spa", device: str | None = None):
        self.device = _resolve_device(device)
        requested_lang = resolve_mms_language(lang)

        try:
            self._load_model(requested_lang)
        except Exception as primary_err:
            logger.error(f"Critical error loading TTS model (facebook/mms-tts-{requested_lang}): {primary_err}")
            if requested_lang == "eng":
                raise

            logger.warning("Attempting fallback to English TTS...")
            try:
                self._load_model("eng")
            except Exception as fallback_err:
                raise primary_err from fallback_err

    def _load_model(self, lang_code: str) -> None:
        model_id = f"facebook/mms-tts-{lang_code}"
        logger.info(f"Loading TTS Model: {model_id} (device={self.device})...")

        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = VitsModel.from_pretrained(model_id)
        model.eval()
        moved_model = model.to(self.device)

        self.tokenizer = tokenizer
        self.model = moved_model if moved_model is not None else model
        self.lang = lang_code
        self.model_id = model_id
        logger.info(f"TTS Model loaded on {self.device}.")

    def synthesize(self, text: str) -> np.ndarray:
        if not isinstance(text, str):
            return _empty_audio()

        cleaned = text.strip()
        # MMS character tokenizers have no phonemes for punctuation-only or numeric-only strings.
        if not cleaned or not any(ch.isalpha() for ch in cleaned):
            return _empty_audio()

        try:
            inputs = self.tokenizer(cleaned, return_tensors="pt")
            input_ids = inputs.get("input_ids") if hasattr(inputs, "get") else getattr(inputs, "input_ids", None)
            if input_ids is not None and (input_ids.numel() == 0 or input_ids.shape[-1] == 0):
                logger.debug(f"TTS tokenizer produced empty input_ids for text: {cleaned!r}")
                return _empty_audio()

            target_device = getattr(self, "device", "cpu")
            model_inputs = {
                k: v.to(target_device) if hasattr(v, "to") else v
                for k, v in inputs.items()
            }

            with torch.no_grad():
                output = self.model(**model_inputs).waveform

            if output is None:
                return _empty_audio()

            waveform = output.detach().cpu().float().numpy().reshape(-1).astype(np.float32, copy=False)
            if waveform.size == 0:
                return _empty_audio()

            if not np.all(np.isfinite(waveform)):
                waveform = np.nan_to_num(waveform, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)

            max_abs = float(np.max(np.abs(waveform)))
            if max_abs > 1.0:
                waveform = np.clip(waveform, -1.0, 1.0).astype(np.float32, copy=False)

            return waveform

        except Exception as e:  # noqa: BLE001
            logger.error(f"TTS Error: {e}")
            return _empty_audio()

    def get_sample_rate(self) -> int:
        config = getattr(self.model, "config", None)
        sample_rate = getattr(config, "sampling_rate", None)
        if isinstance(sample_rate, (int, float)) and not isinstance(sample_rate, bool) and sample_rate > 0:
            return int(sample_rate)
        return 16000
