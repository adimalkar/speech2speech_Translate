import contextlib
import importlib
import sys
import threading
import time
from types import ModuleType
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pytest


def _make_torch_stub() -> ModuleType:
    stub: Any = ModuleType("torch")

    class _TensorProxy:
        def __init__(self, array: np.ndarray):
            self.array = array

        def float(self):
            return self

        def __len__(self) -> int:
            return len(self.array)

    stub.from_numpy = lambda arr: _TensorProxy(arr)
    stub.no_grad = lambda: contextlib.nullcontext()
    hub: Any = ModuleType("torch.hub")
    hub.load = MagicMock()
    stub.hub = hub
    return stub


def _make_loguru_stub() -> ModuleType:
    stub: Any = ModuleType("loguru")
    stub.logger = MagicMock()
    return stub


def _import_audio_modules():
    """Import src.audio.vad and src.audio.capture, stubbing optional deps if absent."""
    stubs: dict[str, ModuleType] = {}

    if "loguru" not in sys.modules:
        try:
            importlib.import_module("loguru")
        except ImportError:
            stubs["loguru"] = _make_loguru_stub()

    if "torch" not in sys.modules:
        try:
            importlib.import_module("torch")
        except ImportError:
            stubs["torch"] = _make_torch_stub()

    for mod_name in ("pyaudio", "librosa"):
        if mod_name not in sys.modules:
            try:
                importlib.import_module(mod_name)
            except ImportError:
                stub = ModuleType(mod_name)
                if mod_name == "pyaudio":
                    stub.paFloat32 = 1
                    stub.PyAudio = MagicMock
                else:
                    stub.resample = MagicMock(side_effect=lambda x, **_kwargs: x)
                stubs[mod_name] = stub

    for mod_name, stub in stubs.items():
        sys.modules[mod_name] = stub

    try:
        vad_mod = importlib.import_module("src.audio.vad")
        capture_mod = importlib.import_module("src.audio.capture")
        return vad_mod, capture_mod
    finally:
        for mod_name in stubs:
            sys.modules.pop(mod_name, None)


vad_mod, capture_mod = _import_audio_modules()
StreamingVAD = vad_mod.StreamingVAD
StreamingAudioCapture = capture_mod.StreamingAudioCapture


def _make_vad_model(prob: float | list[float] = 0.0):
    model = MagicMock()
    if isinstance(prob, list):
        probs = iter(prob)

        def _call(tensor, sr):
            out = MagicMock()
            out.item.return_value = next(probs)
            return out

        model.side_effect = _call
    else:
        out = MagicMock()
        out.item.return_value = prob
        model.return_value = out
    return model


def _hub_return(model):
    return (model, (None, None, None, None, None))


class TestStreamingVAD:
    def test_invalid_init_params_raise(self):
        with pytest.raises(ValueError, match="sample_rate"):
            StreamingVAD(sample_rate=0)
        with pytest.raises(ValueError, match="frame_duration_ms"):
            StreamingVAD(frame_duration_ms=0)
        with pytest.raises(ValueError, match="silence_duration_ms"):
            StreamingVAD(silence_duration_ms=-1)
        with pytest.raises(ValueError, match="speech_threshold"):
            StreamingVAD(speech_threshold=1.5)
        with pytest.raises(ValueError, match="speech_threshold"):
            StreamingVAD(speech_threshold=float("nan"))
        with pytest.raises(ValueError, match="frame_size"):
            StreamingVAD(sample_rate=100, frame_duration_ms=1)

    def test_silence_threshold_at_least_one_even_when_short_duration(self):
        model = _make_vad_model(prob=0.9)
        with patch.object(vad_mod.torch.hub, "load", return_value=_hub_return(model)):
            vad = StreamingVAD(
                sample_rate=16000,
                frame_duration_ms=32,
                silence_duration_ms=10,
                speech_threshold=0.5,
            )

        assert vad.silence_frames_threshold == 1
        is_speech, _ = vad.process_frame(np.ones(512, dtype=np.float32))
        assert is_speech is True
        # Active speech frame must NOT immediately end the utterance
        assert vad.should_end_utterance() is False

    def test_process_frame_normalizes_shape_length_and_non_finite_values(self):
        seen_arrays: list[np.ndarray] = []
        model = MagicMock()

        def _capture_call(tensor, sr):
            arr = tensor.numpy() if hasattr(tensor, "numpy") else tensor.array
            seen_arrays.append(np.asarray(arr, dtype=np.float32).copy())
            out = MagicMock()
            out.item.return_value = 0.8
            return out

        model.side_effect = _capture_call

        with patch.object(vad_mod.torch.hub, "load", return_value=_hub_return(model)):
            vad = StreamingVAD(sample_rate=16000, frame_duration_ms=32)

        # Short 2D frame with non-finite values -> flattened, sanitized, padded to 512
        short_2d = np.array([[np.nan, np.inf, -np.inf, 0.25]], dtype=np.float64)
        is_speech, prob = vad.process_frame(short_2d)
        assert is_speech is True
        assert prob == pytest.approx(0.8)
        assert seen_arrays[0].shape == (512,)
        assert np.all(np.isfinite(seen_arrays[0]))
        assert seen_arrays[0][:4].tolist() == pytest.approx([0.0, 0.0, 0.0, 0.25])
        assert np.all(seen_arrays[0][4:] == 0.0)

        # Oversized frame -> truncated to 512
        oversized = np.arange(700, dtype=np.float32)
        vad.process_frame(oversized)
        assert seen_arrays[1].shape == (512,)
        np.testing.assert_allclose(seen_arrays[1], np.arange(512, dtype=np.float32))

    def test_utterance_lifecycle_and_reset_clears_model_states(self):
        model = _make_vad_model(prob=[0.1, 0.9, 0.1, 0.1])
        with patch.object(vad_mod.torch.hub, "load", return_value=_hub_return(model)):
            vad = StreamingVAD(
                sample_rate=16000,
                frame_duration_ms=32,
                silence_duration_ms=64,
                speech_threshold=0.5,
            )

        frame = np.zeros(512, dtype=np.float32)

        # Initial silence without prior speech must not end utterance
        assert vad.process_frame(frame)[0] is False
        assert vad.should_end_utterance() is False

        # Speech activates utterance
        assert vad.process_frame(frame)[0] is True
        assert vad.should_end_utterance() is False

        # Need 2 silence frames (64ms / 32ms)
        assert vad.process_frame(frame)[0] is False
        assert vad.should_end_utterance() is False
        assert vad.process_frame(frame)[0] is False
        assert vad.should_end_utterance() is True

        state = vad.get_state_dict()
        assert state == {
            "silence_frames": 2,
            "silence_frames_threshold": 2,
            "is_speech_active": True,
            "frame_count": 4,
        }

        vad.reset()
        model.reset_states.assert_called_once()
        assert vad.silence_frames == 0
        assert vad.is_speech_active is False
        assert vad.frame_count == 0
        assert vad.should_end_utterance() is False


class TestStreamingAudioCapture:
    def test_invalid_init_params_raise(self):
        with pytest.raises(ValueError, match="sample_rate"):
            StreamingAudioCapture(sample_rate=0, enable_vad=False)
        with pytest.raises(ValueError, match="chunk_duration_ms"):
            StreamingAudioCapture(chunk_duration_ms=-10, enable_vad=False)
        with pytest.raises(ValueError, match="mic_sample_rate"):
            StreamingAudioCapture(mic_sample_rate=0, enable_vad=False)
        with pytest.raises(ValueError, match="chunk_size"):
            StreamingAudioCapture(
                sample_rate=100, chunk_duration_ms=1, enable_vad=False
            )

    def test_preprocess_raw_audio_sanitizes_clips_and_resamples(self):
        with patch.object(capture_mod, "librosa") as mock_librosa:
            mock_librosa.resample.side_effect = lambda arr, **_kw: arr[::3]
            cap = StreamingAudioCapture(
                sample_rate=16000,
                chunk_duration_ms=200,
                enable_vad=False,
                mic_sample_rate=48000,
            )

            raw = np.array(
                [0.2, 0.8, -0.9, np.nan, np.inf, -0.1], dtype=np.float32
            )
            processed = cap._preprocess_raw_audio(raw)

            mock_librosa.resample.assert_called_once()
            passed = mock_librosa.resample.call_args.args[0]
            # *2.0 gain clipped to [-1.0, 1.0], non-finite replaced with 0.0
            np.testing.assert_allclose(
                passed, [0.4, 1.0, -1.0, 0.0, 0.0, -0.2], atol=1e-6
            )
            assert processed.dtype == np.float32

    def test_feed_audio_preserves_all_samples_across_unaligned_reads(self):
        # chunk_size = 3200 (200ms @ 16kHz), read blocks of 341 samples
        cap = StreamingAudioCapture(
            sample_rate=16000,
            chunk_duration_ms=200,
            enable_vad=False,
        )

        # 21 * 341 = 7161 samples -> should emit 2 full chunks (6400) + leave 761
        total_samples = np.arange(7161, dtype=np.float32)
        for i in range(0, len(total_samples), 341):
            cap._feed_audio(total_samples[i : i + 341])

        emitted = []
        while not cap.audio_queue.empty():
            emitted.append(cap.audio_queue.get_nowait())

        assert len(emitted) == 2
        assert emitted[0].chunk_id == 1
        assert emitted[1].chunk_id == 2
        np.testing.assert_allclose(emitted[0].audio_data, total_samples[:3200])
        np.testing.assert_allclose(emitted[1].audio_data, total_samples[3200:6400])
        assert len(cap.audio_buffer) == 761
        np.testing.assert_allclose(cap.audio_buffer.get_chunk(), total_samples[6400:])

    def test_feed_audio_handles_oversized_block(self):
        cap = StreamingAudioCapture(
            sample_rate=16000,
            chunk_duration_ms=100,  # 1600 samples
            enable_vad=False,
        )
        samples = np.arange(3500, dtype=np.float32)
        cap._feed_audio(samples)

        c1 = cap.audio_queue.get_nowait()
        c2 = cap.audio_queue.get_nowait()
        assert cap.audio_queue.empty()
        np.testing.assert_allclose(c1.audio_data, samples[:1600])
        np.testing.assert_allclose(c2.audio_data, samples[1600:3200])
        np.testing.assert_allclose(cap.audio_buffer.get_chunk(), samples[3200:])

    def test_vad_frames_stay_contiguous_across_chunk_boundaries(self):
        seen_frames: list[np.ndarray] = []
        model = MagicMock()

        def _record_frame(tensor, sr):
            arr = tensor.numpy() if hasattr(tensor, "numpy") else tensor.array
            seen_frames.append(np.asarray(arr, dtype=np.float32).copy())
            out = MagicMock()
            out.item.return_value = 0.9
            return out

        model.side_effect = _record_frame

        with patch.object(vad_mod.torch.hub, "load", return_value=_hub_return(model)):
            cap = StreamingAudioCapture(
                sample_rate=16000,
                chunk_duration_ms=200,  # 3200 samples (not divisible by 512)
                enable_vad=True,
            )

        # 4 chunks = 12800 samples = exactly 25 contiguous 512-sample frames
        samples = np.arange(12800, dtype=np.float32)
        cap._feed_audio(samples)

        assert len(seen_frames) == 25
        for idx, frame in enumerate(seen_frames):
            assert frame.shape == (512,)
            expected = samples[idx * 512 : (idx + 1) * 512]
            np.testing.assert_allclose(frame, expected)
        assert cap._vad_remainder.size == 0

    def test_vad_silence_suppressed_until_final_and_resets_state(self):
        # 200ms chunks = 3200 samples; first chunk -> 6 frames, second chunk -> 6 frames
        # silence_duration_ms=900 -> 28 frames; use custom lower threshold via vad attr
        model = _make_vad_model(prob=0.0)
        with patch.object(vad_mod.torch.hub, "load", return_value=_hub_return(model)):
            cap = StreamingAudioCapture(
                sample_rate=16000,
                chunk_duration_ms=200,
                enable_vad=True,
            )
        cap.vad.silence_frames_threshold = 3

        # 1) Pure silence before any speech: should NOT enqueue
        cap._feed_audio(np.zeros(3200, dtype=np.float32))
        assert cap.audio_queue.empty()

        # 2) Speech chunk: should enqueue with is_speech=True, is_final=False
        model.side_effect = None
        model.return_value.item.return_value = 0.9
        cap._feed_audio(np.ones(3200, dtype=np.float32))
        chunk1 = cap.audio_queue.get_nowait()
        assert chunk1.is_speech is True
        assert chunk1.is_final is False

        # 3) Silence chunk reaching threshold: should enqueue final marker & reset VAD
        model.return_value.item.return_value = 0.0
        cap._feed_audio(np.zeros(3200, dtype=np.float32))
        chunk2 = cap.audio_queue.get_nowait()
        assert chunk2.is_speech is False
        assert chunk2.is_final is True
        model.reset_states.assert_called_once()
        assert cap._vad_remainder.size == 0

    def test_start_idempotent_stop_joins_and_cleanup_resilient(self):
        cap = StreamingAudioCapture(
            sample_rate=16000,
            chunk_duration_ms=200,
            enable_vad=False,
        )
        started = threading.Event()

        def _fake_loop():
            started.set()
            while not cap.stop_event.is_set():
                time.sleep(0.01)

        with patch.object(cap, "_capture_loop", side_effect=_fake_loop):
            t1 = cap.start()
            assert started.wait(timeout=1.0)
            t2 = cap.start()
            assert t2 is t1
            cap.stop(timeout=1.0)
            assert not t1.is_alive()
            assert cap._thread is None

        # Cleanup must close stream and terminate PyAudio even if stop_stream fails
        mock_stream = MagicMock()
        mock_stream.stop_stream.side_effect = RuntimeError("alsa error")
        mock_p = MagicMock()
        cap.stream = mock_stream
        cap.p = mock_p

        cap._cleanup()

        mock_stream.stop_stream.assert_called_once()
        mock_stream.close.assert_called_once()
        mock_p.terminate.assert_called_once()
        assert cap.stream is None
        assert cap.p is None

    def test_capture_loop_auto_selects_device_emits_chunk_and_cleans_up(self):
        cap = StreamingAudioCapture(
            sample_rate=16000,
            chunk_duration_ms=64,  # 1024 samples -> 1 read @ 16kHz
            enable_vad=False,
        )

        read_payload = np.full(1024, 0.25, dtype=np.float32).tobytes()
        mock_stream = MagicMock()

        def _read_once(_frames, exception_on_overflow=False):
            cap.stop_event.set()
            return read_payload

        mock_stream.read.side_effect = _read_once

        mock_pa_instance = MagicMock()
        mock_pa_instance.get_default_input_device_info.return_value = {
            "index": 3,
            "defaultSampleRate": 16000,
        }
        mock_pa_instance.open.return_value = mock_stream

        with patch.object(
            capture_mod.pyaudio, "PyAudio", return_value=mock_pa_instance
        ):
            cap._capture_loop()

        assert cap.device_index == 3
        assert cap.mic_rate == 16000
        emitted = cap.audio_queue.get_nowait()
        assert emitted.chunk_id == 1
        # 0.25 * 2.0 gain = 0.5
        np.testing.assert_allclose(emitted.audio_data, 0.5)
        mock_stream.stop_stream.assert_called_once()
        mock_stream.close.assert_called_once()
        mock_pa_instance.terminate.assert_called_once()

    def test_audio_queue_drops_oldest_when_full(self):
        q = capture_mod.queue.Queue(maxsize=2)
        cap = StreamingAudioCapture(
            sample_rate=16000,
            chunk_duration_ms=100,  # 1600 samples
            audio_queue=q,
            enable_vad=False,
        )

        cap._feed_audio(np.full(1600, 1.0, dtype=np.float32))
        cap._feed_audio(np.full(1600, 2.0, dtype=np.float32))
        cap._feed_audio(np.full(1600, 3.0, dtype=np.float32))

        c_a = q.get_nowait()
        c_b = q.get_nowait()
        assert q.empty()
        assert c_a.chunk_id == 2
        assert c_b.chunk_id == 3
