import importlib
import queue
import sys
import threading
from types import ModuleType
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from src.audio.chunk import AudioChunk
from src.pipeline.message import PipelineMessage
from src.stt.base import STTResult


def _import_orchestrator():
    """Import src.pipeline.orchestrator, stubbing optional audio-driver deps if absent."""
    importlib.import_module("src.mt.helsinki_mt")
    importlib.import_module("src.tts.mms_tts")

    stubs = {}
    for mod_name in ("pyaudio", "librosa"):
        if mod_name not in sys.modules:
            stub = ModuleType(mod_name)
            if mod_name == "pyaudio":
                stub.paFloat32 = 1
                stub.PyAudio = MagicMock
            else:
                stub.resample = MagicMock(side_effect=lambda x, **_kwargs: x)
            stubs[mod_name] = stub
            sys.modules[mod_name] = stub
    try:
        return importlib.import_module("src.pipeline.orchestrator")
    finally:
        for mod_name in stubs:
            sys.modules.pop(mod_name, None)


orchestrator = _import_orchestrator()


def _build_translator_stub(orch_mod):
    translator = orch_mod.LiveTranslator.__new__(orch_mod.LiveTranslator)
    translator.event_sink = MagicMock()
    translator.capture = MagicMock()
    translator.capture.audio_queue = queue.Queue()
    translator.stt = MagicMock()
    translator.mt = MagicMock()
    translator.tts = MagicMock()
    translator.text_queue = queue.Queue()
    translator.translation_queue = queue.Queue()
    translator.audio_output_queue = queue.Queue()
    translator.stop_event = threading.Event()
    translator.threads = []
    return translator


class TestLiveTranslator:
    @pytest.mark.parametrize(
        ("source_lang", "expected_model"),
        [
            ("en", "medium.en"),
            ("es", "medium"),
            ("fr", "medium"),
        ],
    )
    def test_init_passes_source_language_to_whisper_stt(self, source_lang, expected_model):
        events = []
        with (
            patch.object(orchestrator, "StreamingAudioCapture"),
            patch.object(orchestrator, "WhisperSTT") as mock_stt,
            patch.object(orchestrator, "HelsinkiMT"),
            patch.object(orchestrator, "MMSTTS"),
        ):
            mock_stt.return_value.model.transcribe.return_value = ([], None)
            orchestrator.LiveTranslator(
                source_lang=source_lang,
                target_lang="en",
                event_sink=events.append,
            )

        mock_stt.assert_called_once_with(model_size=expected_model, language=source_lang)
        assert any(e["type"] == "status" and e["msg"] == "warmup_complete" for e in events)

    @pytest.mark.parametrize(
        ("target_lang", "expected_tts_lang"),
        [
            ("en", "eng"),
            ("es", "spa"),
            ("it", "ita"),
            ("pt", "por"),
            (" ES ", "spa"),
            ("spa", "spa"),
        ],
    )
    def test_init_resolves_target_language_for_mms_tts(self, target_lang, expected_tts_lang):
        with (
            patch.object(orchestrator, "StreamingAudioCapture"),
            patch.object(orchestrator, "WhisperSTT") as mock_stt,
            patch.object(orchestrator, "HelsinkiMT"),
            patch.object(orchestrator, "MMSTTS") as mock_tts,
        ):
            mock_stt.return_value.model.transcribe.return_value = ([], None)
            orchestrator.LiveTranslator(
                source_lang="en",
                target_lang=target_lang,
            )

        mock_tts.assert_called_once_with(lang=expected_tts_lang)

    def test_process_stt_processes_final_speech_chunk_before_finalize(self):
        translator = _build_translator_stub(orchestrator)
        call_order = []

        def record_process(chunk):
            call_order.append(("process", chunk.chunk_id))

        def record_finalize():
            call_order.append(("finalize", None))
            translator.stop_event.set()
            return STTResult(text="Hola mundo", confidence=1.0, is_partial=False, is_final=True, language="es")

        translator.stt.process_chunk.side_effect = record_process
        translator.stt.finalize.side_effect = record_finalize

        chunk = AudioChunk(
            chunk_id=7,
            audio_data=np.ones(1600, dtype=np.float32),
            timestamp=0.0,
            duration_ms=100.0,
            sample_rate=16000,
            is_speech=True,
            is_final=True,
        )
        translator.capture.audio_queue.put(chunk)

        translator.process_stt()

        assert call_order == [("process", 7), ("finalize", None)]
        msg = translator.text_queue.get_nowait()
        assert msg.data == "Hola mundo"
        assert msg.is_final is True
        translator.event_sink.assert_called_once_with({"type": "stt_final", "text": "Hola mundo"})

    def test_process_stt_skips_process_chunk_when_not_speech(self):
        translator = _build_translator_stub(orchestrator)
        translator.stt.finalize.side_effect = lambda: (translator.stop_event.set(), None)[1]

        chunk = AudioChunk(
            chunk_id=8,
            audio_data=np.zeros(1600, dtype=np.float32),
            timestamp=0.0,
            duration_ms=100.0,
            sample_rate=16000,
            is_speech=False,
            is_final=True,
        )
        translator.capture.audio_queue.put(chunk)

        translator.process_stt()

        translator.stt.process_chunk.assert_not_called()
        translator.stt.finalize.assert_called_once()
        assert translator.text_queue.empty()

    def test_process_tts_and_output_use_tts_sample_rate(self):
        translator = _build_translator_stub(orchestrator)
        translator.tts.get_sample_rate.return_value = 24000
        # 0.5s at 24000 Hz = 12000 samples (no padding needed)
        synth_audio = np.ones(12000, dtype=np.float32)

        def fake_synthesize(_text):
            translator.stop_event.set()
            return synth_audio

        translator.tts.synthesize.side_effect = fake_synthesize
        translator.translation_queue.put(PipelineMessage("Hola", is_final=True))

        translator.process_tts()

        translator.event_sink.assert_called_with(
            {"type": "tts_ready", "text": "Hola", "duration": 0.5}
        )
        out_msg = translator.audio_output_queue.get_nowait()
        assert len(out_msg.data) == 12000

        # Now test process_output uses 24000 Hz for sd.play
        translator.stop_event.clear()
        with patch.object(orchestrator, "sd") as mock_sd:
            def stop_on_play(*_args, **_kwargs):
                translator.stop_event.set()

            mock_sd.play.side_effect = stop_on_play
            translator.audio_output_queue.put(out_msg)
            translator.process_output()

        mock_sd.play.assert_called_once()
        assert mock_sd.play.call_args.kwargs["samplerate"] == 24000
        mock_sd.stop.assert_called()
