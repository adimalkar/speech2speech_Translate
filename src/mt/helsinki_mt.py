from __future__ import annotations

import torch
from transformers import MarianMTModel, MarianTokenizer

from src.mt.base import MTResult, StreamingMTInterface
from src.utils.logger import logger


def normalize_mt_language(lang: str, field_name: str = "lang") -> str:
    """Normalize a language tag to a lowercase ASCII base code for OPUS-MT model IDs."""
    if not isinstance(lang, str) or not lang.strip():
        raise ValueError(f"{field_name} must be a non-empty string, got {lang!r}")

    normalized = lang.strip().lower().replace("_", "-")
    base = normalized.split("-", 1)[0]
    if not base or not base.isascii() or not base.isalpha():
        raise ValueError(
            f"{field_name} must be a valid alphabetic language code, got {lang!r}"
        )
    return base


def _resolve_device(device: str | None) -> str:
    """Resolve explicit or automatic inference device."""
    if device is None or (isinstance(device, str) and device.strip().lower() == "auto"):
        return "cuda" if torch.cuda.is_available() else "cpu"
    if not isinstance(device, str) or not device.strip():
        raise ValueError(f"device must be a non-empty string or None, got {device!r}")
    return device.strip()


class HelsinkiMT(StreamingMTInterface):
    """
    Machine Translation using Helsinki-NLP/MarianMT models.
    """

    def __init__(
        self,
        source_lang: str = "en",
        target_lang: str = "es",
        device: str | None = None,
    ):
        self.source_lang = normalize_mt_language(source_lang, "source_lang")
        self.target_lang = normalize_mt_language(target_lang, "target_lang")
        if self.source_lang == self.target_lang:
            raise ValueError(
                f"source_lang and target_lang must differ, got {self.source_lang!r}"
            )
        self.device = _resolve_device(device)

        # Construct model name dynamically (e.g., Helsinki-NLP/opus-mt-en-es)
        model_name = f"Helsinki-NLP/opus-mt-{self.source_lang}-{self.target_lang}"
        self.model_name = model_name
        logger.info(f"Loading MT Model: {model_name} (device={self.device})...")

        try:
            tokenizer = MarianTokenizer.from_pretrained(model_name)
            model = MarianMTModel.from_pretrained(model_name)
            model.eval()
            moved_model = model.to(self.device)

            self.tokenizer = tokenizer
            self.model = moved_model if moved_model is not None else model
            logger.info(f"MT Model loaded successfully on {self.device}.")

        except Exception as e:
            logger.error(f"Critical error loading MT model {model_name}: {e}")
            raise

    def translate_text(self, text: str, is_final: bool = False) -> MTResult | None:
        """
        Translates text from source_lang to target_lang.
        """
        if not isinstance(text, str):
            return None

        cleaned = text.strip()
        if not cleaned:
            return None

        try:
            # Tokenize
            inputs = self.tokenizer(
                cleaned,
                return_tensors="pt",
                padding=True,
                truncation=True,
            )
            input_ids = (
                inputs.get("input_ids")
                if hasattr(inputs, "get")
                else getattr(inputs, "input_ids", None)
            )
            if input_ids is not None and (
                input_ids.numel() == 0 or input_ids.shape[-1] == 0
            ):
                logger.debug(
                    f"MT tokenizer produced empty input_ids for text: {cleaned!r}"
                )
                return None

            target_device = getattr(self, "device", "cpu")
            model_inputs = {
                k: v.to(target_device) if hasattr(v, "to") else v
                for k, v in inputs.items()
            }

            # Generate translation
            with torch.no_grad():
                translated_tokens = self.model.generate(**model_inputs)

            if translated_tokens is None:
                return None

            # Decode
            decoded = self.tokenizer.batch_decode(
                translated_tokens,
                skip_special_tokens=True,
            )
            if not decoded:
                return None

            translated_text = decoded[0].strip()
            if not translated_text:
                return None

            return MTResult(
                text=translated_text,
                source_lang=self.source_lang,
                target_lang=self.target_lang,
                is_final=is_final,
            )

        except Exception as e:  # noqa: BLE001
            logger.error(f"MT Error during translation: {e}")
            return None

