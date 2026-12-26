import contextlib
import importlib
import queue
import sys
import threading
import time
from types import ModuleType
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from src.audio.chunk import AudioChunk
from src.mt.base import MTResult
from src.pipeline.message import PipelineMessage
from src.stt.base import STTResult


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
    hub: Any = ModuleType("torch.hub")
    hub.load = MagicMock()
    stub.hub = hub
    return stub


def _make_transformers_stub() -> ModuleType:
    stub: Any = ModuleType("transformers")
    stub.MarianMTModel = MagicMock()
    stub.MarianTokenizer = MagicMock()
    stub.AutoTokenizer = MagicMock()
    stub.VitsModel = MagicMock()
    return stub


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


orchestrator = _import_orchestrator()


def _build_translator_stub() -> Any:
    translator = orchestrator.LiveTranslator.__new__(orchestrator.LiveTranslator)
    translator.event_sink = MagicMock()
    translator.capture = MagicMock()
    translator.capture.audio_queue = queue.Queue()
    translator.stt = MagicMock()
    translator.mt = MagicMock()
    translator.tts = MagicMock()
    translator.tts.get_sample_rate.return_value = 16000
    translator.text_queue = queue.Queue()
    translator.translation_queue = queue.Queue()
    translator.audio_output_queue = queue.Queue()
    translator.stop_event = threading.Event()
    translator.threads = []
    translator._lifecycle_lock = threading.Lock()
    return translator


def _make_chunk(
    chunk_id: int = 1, is_speech: bool = True, is_final: bool = True
) -> AudioChunk:
    return AudioChunk(
        chunk_id=chunk_id,
        audio_data=np.ones(1600, dtype=np.float32),
        timestamp=0.0,
        duration_ms=100.0,
        sample_rate=16000,
        is_speech=is_speech,
        is_final=is_final,
    )


class TestDrainQueue:
    def test_drains_all_items_and_handles_empty(self):
        q: queue.Queue[str] = queue.Queue()
        orchestrator._drain_queue(q)
        assert q.empty()

        q.put("a")
        q.put("b")
        orchestrator._drain_queue(q)
        assert q.empty()

    def test_ignores_non_queue_objects(self):
        mock_q = MagicMock()
        orchestrator._drain_queue(mock_q)
        mock_q.get_nowait.assert_not_called()
        orchestrator._drain_queue(None)


class TestLifecycle:
    def test_start_is_idempotent_while_workers_alive(self):
        translator = _build_translator_stub()
        started_event = threading.Event()

        def idle_worker():
            started_event.set()
            while not translator.stop_event.is_set():
                time.sleep(0.01)

        with (
            patch.object(translator, "process_stt", side_effect=idle_worker),
            patch.object(translator, "process_mt", side_effect=idle_worker),
            patch.object(translator, "process_tts", side_effect=idle_worker),
            patch.object(translator, "process_output", side_effect=idle_worker),
        ):
            translator.start()
            assert started_event.wait(timeout=1.0)
            first_threads = list(translator.threads)
            assert len(first_threads) == 4
            assert all(t.is_alive() for t in first_threads)

            # Second start must be a no-op
            translator.start()
            assert translator.threads == first_threads
            assert translator.capture.start.call_count == 1

            translator.stop()
            assert translator.threads == []
            assert all(not t.is_alive() for t in first_threads)

    def test_stop_drains_stale_queues_resets_stt_and_allows_restart(self):
        translator = _build_translator_stub()
        translator.capture.audio_queue.put(_make_chunk())
        translator.text_queue.put(PipelineMessage("stale text", is_final=True))
        translator.translation_queue.put(PipelineMessage("stale trans", is_final=True))
        translator.audio_output_queue.put(
            PipelineMessage(np.ones(100, dtype=np.float32), is_final=True)
        )

        translator.stop()

        assert translator.stop_event.is_set()
        assert translator.capture.audio_queue.empty()
        assert translator.text_queue.empty()
        assert translator.translation_queue.empty()
        assert translator.audio_output_queue.empty()
        translator.stt.reset.assert_called_once()
        translator.event_sink.assert_called_with({"type": "status", "msg": "stopped"})

        # Restart works cleanly
        with (
            patch.object(translator, "process_stt", side_effect=lambda: None),
            patch.object(translator, "process_mt", side_effect=lambda: None),
            patch.object(translator, "process_tts", side_effect=lambda: None),
            patch.object(translator, "process_output", side_effect=lambda: None),
        ):
            translator.start()
            assert not translator.stop_event.is_set()
            assert len(translator.threads) == 4
            translator.stop()

    def test_stop_tolerates_capture_stop_error_and_joins_threads(self):
        translator = _build_translator_stub()
        translator.capture.stop.side_effect = RuntimeError("device gone")
        worker_exited = threading.Event()

        def worker():
            while not translator.stop_event.is_set():
                time.sleep(0.01)
            worker_exited.set()

        t = threading.Thread(target=worker)
        t.start()
        translator.threads = [t]

        translator.stop()

        assert worker_exited.is_set()
        assert not t.is_alive()
        assert translator.threads == []
        translator.event_sink.assert_called_with({"type": "status", "msg": "stopped"})

    def test_stop_skips_self_join_when_called_from_worker(self):
        translator = _build_translator_stub()
        errors: list[Exception] = []

        def self_stopping_worker():
            try:
                translator.stop()
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

        t = threading.Thread(target=self_stopping_worker)
        translator.threads = [t]
        t.start()
        t.join(timeout=2.0)

        assert not t.is_alive()
        assert errors == []
        assert translator.threads == []


class TestSampleRateValidation:
    @pytest.mark.parametrize(
        ("raw_rate", "expected"),
        [
            (24000, 24000),
            (22050.9, 22050),
            (0, 16000),
            (-16000, 16000),
            (True, 16000),
            (False, 16000),
            (float("nan"), 16000),
            (float("inf"), 16000),
            ("24000", 16000),
            (None, 16000),
        ],
    )
    def test_get_sample_rate_validates_and_falls_back(self, raw_rate, expected):
        translator = _build_translator_stub()
        translator.tts.get_sample_rate.return_value = raw_rate
        assert translator._get_sample_rate() == expected

    def test_get_sample_rate_missing_method_falls_back(self):
        translator = _build_translator_stub()
        translator.tts = object()
        assert translator._get_sample_rate() == 16000


class TestWorkerGuards:
    def test_process_stt_skips_none_and_whitespace_result(self):
        translator = _build_translator_stub()
        translator.capture.audio_queue.put(None)
        translator.capture.audio_queue.put(_make_chunk(is_speech=True, is_final=True))

        def fake_finalize():
            translator.stop_event.set()
            return STTResult(
                text="   \t  ", confidence=1.0, is_partial=False, is_final=True
            )

        translator.stt.finalize.side_effect = fake_finalize
        translator.process_stt()

        translator.stt.process_chunk.assert_called_once()
        assert translator.text_queue.empty()
        translator.event_sink.assert_not_called()

    def test_process_mt_skips_blank_input_and_blank_output(self):
        translator = _build_translator_stub()
        translator.text_queue.put(PipelineMessage("   ", is_final=True))
        translator.text_queue.put(PipelineMessage(123, is_final=True))
        translator.text_queue.put(PipelineMessage("hello", is_final=False))
        translator.text_queue.put(PipelineMessage("hello", is_final=True))

        def fake_translate(_text, is_final=False):
            translator.stop_event.set()
            return MTResult(
                text="   ", source_lang="en", target_lang="es", is_final=is_final
            )

        translator.mt.translate_text.side_effect = fake_translate
        translator.process_mt()

        translator.mt.translate_text.assert_called_once_with("hello", is_final=True)
        assert translator.translation_queue.empty()
        translator.event_sink.assert_not_called()

    def test_process_tts_handles_none_and_blank_and_invalid_sample_rate(self):
        translator = _build_translator_stub()
        translator.tts.get_sample_rate.return_value = 0
        translator.translation_queue.put(PipelineMessage("   ", is_final=True))
        translator.translation_queue.put(PipelineMessage(None, is_final=True))
        translator.translation_queue.put(PipelineMessage("hola", is_final=True))
        translator.translation_queue.put(PipelineMessage("mundo", is_final=True))

        synth_results = [None, np.ones(8000, dtype=np.float32)]

        def fake_synth(_text):
            out = synth_results.pop(0)
            if not synth_results:
                translator.stop_event.set()
            return out

        translator.tts.synthesize.side_effect = fake_synth
        translator.process_tts()

        assert translator.tts.synthesize.call_count == 2
        out_msg = translator.audio_output_queue.get_nowait()
        assert len(out_msg.data) == 8000
        # 8000 / fallback 16000 = 0.5s
        translator.event_sink.assert_called_once_with(
            {"type": "tts_ready", "text": "mundo", "duration": 0.5}
        )


class TestProcessOutput:
    def test_short_clip_padded_up_to_quarter_second_not_appended(self):
        translator = _build_translator_stub()
        translator.tts.get_sample_rate.return_value = 16000
        # 0.125s (2000 samples) should be padded TO 0.25s (4000 samples), not 6000
        short_clip = np.ones(2000, dtype=np.float32) * 0.5
        translator.audio_output_queue.put(PipelineMessage(short_clip, is_final=True))

        with patch.object(orchestrator, "sd") as mock_sd:
            def stop_after_play(*_args, **_kwargs):
                translator.stop_event.set()

            mock_sd.play.side_effect = stop_after_play
            translator.process_output()

        played_audio = mock_sd.play.call_args.args[0]
        assert len(played_audio) == 4000
        assert np.allclose(played_audio[:2000], 0.5)
        assert np.allclose(played_audio[2000:], 0.0)
        assert mock_sd.play.call_args.kwargs["samplerate"] == 16000

    def test_sanitizes_2d_list_and_non_finite_samples(self):
        translator = _build_translator_stub()
        translator.tts.get_sample_rate.return_value = 16000
        raw_audio = [[0.25, float("nan")], [float("inf"), float("-inf")]]
        translator.audio_output_queue.put(PipelineMessage(raw_audio, is_final=True))

        with patch.object(orchestrator, "sd") as mock_sd:
            mock_sd.play.side_effect = lambda *_a, **_kw: translator.stop_event.set()
            translator.process_output()

        played_audio = mock_sd.play.call_args.args[0]
        assert played_audio.dtype == np.float32
        assert played_audio.ndim == 1
        assert np.all(np.isfinite(played_audio))
        assert np.allclose(played_audio[:4], [0.25, 0.0, 0.0, 0.0])

    def test_skips_none_and_empty_audio(self):
        translator = _build_translator_stub()
        translator.audio_output_queue.put(PipelineMessage(None, is_final=True))
        translator.audio_output_queue.put(
            PipelineMessage(np.array([], dtype=np.float32), is_final=True)
        )
        translator.audio_output_queue.put(
            PipelineMessage(np.ones(4000, dtype=np.float32), is_final=True)
        )

        with patch.object(orchestrator, "sd") as mock_sd:
            mock_sd.play.side_effect = lambda *_a, **_kw: translator.stop_event.set()
            translator.process_output()

        mock_sd.play.assert_called_once()

    def test_playback_error_not_masked_when_sd_stop_raises(self):
        translator = _build_translator_stub()
        translator.audio_output_queue.put(
            PipelineMessage(np.ones(4000, dtype=np.float32), is_final=True)
        )

        with (
            patch.object(orchestrator, "sd") as mock_sd,
            patch.object(orchestrator.time, "sleep") as mock_sleep,
        ):
            def fail_play(*_args, **_kwargs):
                translator.stop_event.set()
                raise RuntimeError("audio device busy")

            mock_sd.play.side_effect = fail_play
            mock_sd.stop.side_effect = RuntimeError("portaudio stop failed")
            translator.process_output()

        mock_sleep.assert_called_once_with(0.1)
        translator.event_sink.assert_called_once_with(
            {"type": "error", "stage": "playback", "detail": "audio device busy"}
        )

    def test_playback_end_emitted_even_if_sd_stop_raises(self):
        translator = _build_translator_stub()
        translator.audio_output_queue.put(
            PipelineMessage(np.ones(4000, dtype=np.float32), is_final=True)
        )

        with patch.object(orchestrator, "sd") as mock_sd:
            mock_sd.play.side_effect = lambda *_a, **_kw: translator.stop_event.set()
            mock_sd.stop.side_effect = RuntimeError("stop failed")
            translator.process_output()

        events = [call.args[0] for call in translator.event_sink.call_args_list]
        assert events[0]["type"] == "playback_start"
        assert events[1] == {"type": "playback_end"}
