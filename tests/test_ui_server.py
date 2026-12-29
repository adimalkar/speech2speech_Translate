import asyncio
import contextlib
import importlib
import json
import sys
import threading
from types import ModuleType
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest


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


def _make_fastapi_stubs() -> dict[str, ModuleType]:
    fastapi_mod: Any = ModuleType("fastapi")

    class _FakeWebSocketDisconnect(Exception):
        pass

    class _FakeFastAPI:
        def __init__(self, *args, **kwargs):
            self.args = args
            self.kwargs = kwargs
            self.lifespan = kwargs.get("lifespan")
            self.middlewares: list[tuple[Any, dict[str, Any]]] = []
            self.routes: dict[tuple[str, str], Any] = {}

        def add_middleware(self, middleware_cls, **options):
            self.middlewares.append((middleware_cls, options))

        def post(self, path: str):
            def decorator(fn):
                self.routes[("POST", path)] = fn
                return fn

            return decorator

        def get(self, path: str):
            def decorator(fn):
                self.routes[("GET", path)] = fn
                return fn

            return decorator

        def websocket(self, path: str):
            def decorator(fn):
                self.routes[("WS", path)] = fn
                return fn

            return decorator

        def mount(self, path: str, app: Any, name: str | None = None):
            self.routes[("MOUNT", path)] = (app, name)

    fastapi_mod.FastAPI = _FakeFastAPI
    fastapi_mod.WebSocket = object
    fastapi_mod.WebSocketDisconnect = _FakeWebSocketDisconnect

    cors_mod: Any = ModuleType("fastapi.middleware.cors")
    cors_mod.CORSMiddleware = type("CORSMiddleware", (), {})

    middleware_mod: Any = ModuleType("fastapi.middleware")
    middleware_mod.cors = cors_mod

    static_mod: Any = ModuleType("fastapi.staticfiles")

    class _FakeStaticFiles:
        def __init__(self, directory: str, html: bool = False):
            self.directory = directory
            self.html = html

    static_mod.StaticFiles = _FakeStaticFiles

    responses_mod: Any = ModuleType("fastapi.responses")

    class _FakeJSONResponse:
        def __init__(self, content: Any, status_code: int = 200):
            self.content = content
            self.status_code = status_code

    class _FakeFileResponse:
        def __init__(self, path: Any):
            self.path = path

    responses_mod.JSONResponse = _FakeJSONResponse
    responses_mod.FileResponse = _FakeFileResponse

    uvicorn_mod: Any = ModuleType("uvicorn")
    uvicorn_mod.run = MagicMock()

    return {
        "fastapi": fastapi_mod,
        "fastapi.middleware": middleware_mod,
        "fastapi.middleware.cors": cors_mod,
        "fastapi.staticfiles": static_mod,
        "fastapi.responses": responses_mod,
        "uvicorn": uvicorn_mod,
    }


def _import_server():
    """Import ui.server, stubbing optional deps if absent."""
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

    try:
        importlib.import_module("fastapi")
        importlib.import_module("uvicorn")
    except ImportError:
        for mod_name, stub in _make_fastapi_stubs().items():
            if mod_name not in sys.modules:
                stubs[mod_name] = stub

    for mod_name, stub in stubs.items():
        sys.modules[mod_name] = stub

    try:
        return importlib.import_module("ui.server")
    finally:
        for mod_name in stubs:
            sys.modules.pop(mod_name, None)


server = _import_server()


@pytest.fixture(autouse=True)
def reset_server_state():
    server.pipeline = None
    server.clients.clear()
    server.event_loop = None
    server._dispatch_task = None
    server.event_queue = asyncio.Queue(maxsize=server.MAX_EVENT_QUEUE_SIZE)
    server.pipeline_lock = asyncio.Lock()
    yield
    server.pipeline = None
    server.clients.clear()
    server.event_loop = None
    server._dispatch_task = None


def _response_payload(resp: Any) -> tuple[int, Any]:
    if isinstance(resp, dict):
        return 200, resp
    if hasattr(resp, "body"):
        return resp.status_code, json.loads(resp.body.decode("utf-8"))
    return resp.status_code, resp.content


class TestSecurityConfig:
    def test_cors_does_not_combine_wildcard_origin_with_credentials(self):
        assert server.ALLOWED_ORIGINS
        assert "*" not in server.ALLOWED_ORIGINS
        assert all(
            origin.startswith(("http://localhost", "http://127.0.0.1"))
            for origin in server.ALLOWED_ORIGINS
        )
        if hasattr(server.app, "middlewares"):
            _, opts = server.app.middlewares[0]
            assert opts["allow_credentials"] is False
            assert opts["allow_origins"] == server.ALLOWED_ORIGINS
        else:
            cors = next(
                m
                for m in server.app.user_middleware
                if m.cls.__name__ == "CORSMiddleware"
            )
            assert cors.kwargs["allow_credentials"] is False
            assert cors.kwargs["allow_origins"] == server.ALLOWED_ORIGINS


class TestConfigValidation:
    @pytest.mark.parametrize(
        "bad_cfg",
        [
            "not-a-dict",
            {"source": "", "target": "fr"},
            {"source": "en", "target": "123"},
            {"source": "en", "target": "en"},
            {"source": "EN_US", "target": "en-gb"},
            {"source": "en", "target": "fr", "device_index": -1},
            {"source": "en", "target": "fr", "device_index": True},
            {"source": "en", "target": "fr", "device_index": "0"},
            {"source": "en", "target": "fr", "mic_sample_rate": 0},
            {"source": "en", "target": "fr", "mic_sample_rate": -16000},
            {"source": "en", "target": "fr", "mic_sample_rate": False},
            {"source": "en", "target": "fr", "mic_sample_rate": 48000.0},
        ],
    )
    def test_start_rejects_invalid_payloads_with_400(self, bad_cfg):
        with patch.object(server, "LiveTranslator") as mock_cls:
            resp = asyncio.run(server.start_pipeline(bad_cfg))

        status_code, body = _response_payload(resp)
        assert status_code == 400
        assert body["status"] == "error"
        mock_cls.assert_not_called()
        assert server.pipeline is None

    def test_start_normalizes_language_codes_and_accepts_optional_ints(self):
        instance = MagicMock()
        with patch.object(server, "LiveTranslator", return_value=instance) as mock_cls:
            resp = asyncio.run(
                server.start_pipeline(
                    {
                        "source": " EN_US ",
                        "target": "fr-FR",
                        "device_index": 0,
                        "mic_sample_rate": 48000,
                    }
                )
            )

        status_code, body = _response_payload(resp)
        assert status_code == 200
        assert body == {
            "status": "started",
            "source": "en",
            "target": "fr",
            "device_index": 0,
            "mic_sample_rate": 48000,
        }
        mock_cls.assert_called_once_with(
            source_lang="en",
            target_lang="fr",
            event_sink=server._event_sink,
            device_index=0,
            mic_sample_rate=48000,
        )
        instance.start.assert_called_once()
        assert server.pipeline is instance


class TestStartStopLifecycle:
    def test_start_failure_does_not_leak_pipeline_state(self):
        instance = MagicMock()
        instance.start.side_effect = RuntimeError("mic unavailable")

        with patch.object(server, "LiveTranslator", return_value=instance):
            resp = asyncio.run(
                server.start_pipeline({"source": "en", "target": "fr"})
            )

        status_code, body = _response_payload(resp)
        assert status_code == 500
        assert body == {"status": "error", "detail": "mic unavailable"}
        instance.stop.assert_called_once()
        assert server.pipeline is None
        assert asyncio.run(server.status()) == {"running": False}

    def test_start_failure_cleanup_error_does_not_mask_original_error(self):
        instance = MagicMock()
        instance.start.side_effect = RuntimeError("start boom")
        instance.stop.side_effect = RuntimeError("stop boom")

        with patch.object(server, "LiveTranslator", return_value=instance):
            resp = asyncio.run(
                server.start_pipeline({"source": "en", "target": "fr"})
            )

        status_code, body = _response_payload(resp)
        assert status_code == 500
        assert body == {"status": "error", "detail": "start boom"}
        assert server.pipeline is None

    def test_start_returns_already_running_when_active(self):
        server.pipeline = MagicMock()

        with patch.object(server, "LiveTranslator") as mock_cls:
            resp = asyncio.run(
                server.start_pipeline({"source": "en", "target": "fr"})
            )

        status_code, body = _response_payload(resp)
        assert status_code == 200
        assert body == {"status": "already_running"}
        mock_cls.assert_not_called()

    def test_start_and_stop_run_off_event_loop_thread(self):
        loop_thread_id: int | None = None
        init_thread_id: int | None = None
        stop_thread_id: int | None = None

        instance = MagicMock()

        def fake_ctor(**_kwargs):
            nonlocal init_thread_id
            init_thread_id = threading.get_ident()
            return instance

        def fake_stop():
            nonlocal stop_thread_id
            stop_thread_id = threading.get_ident()

        instance.stop.side_effect = fake_stop

        async def scenario():
            nonlocal loop_thread_id
            loop_thread_id = threading.get_ident()
            start_resp = await server.start_pipeline({"source": "en", "target": "es"})
            assert start_resp["status"] == "started"
            assert await server.status() == {"running": True}
            stop_resp = await server.stop_pipeline()
            assert stop_resp == {"status": "stopped"}
            assert await server.status() == {"running": False}

        with patch.object(server, "LiveTranslator", side_effect=fake_ctor):
            asyncio.run(scenario())

        assert init_thread_id is not None and init_thread_id != loop_thread_id
        assert stop_thread_id is not None and stop_thread_id != loop_thread_id

    def test_stop_clears_pipeline_even_if_stop_raises(self):
        instance = MagicMock()
        instance.stop.side_effect = RuntimeError("portaudio error")
        server.pipeline = instance

        resp = asyncio.run(server.stop_pipeline())
        status_code, body = _response_payload(resp)

        assert status_code == 500
        assert body == {"status": "error", "detail": "portaudio error"}
        assert server.pipeline is None

    def test_lifespan_cancels_dispatch_task_and_stops_active_pipeline(self):
        active_pipeline = MagicMock()

        async def scenario():
            async with server._lifespan(server.app):
                assert server.event_loop is asyncio.get_running_loop()
                assert server._dispatch_task is not None
                assert not server._dispatch_task.done()
                task = server._dispatch_task
                server.pipeline = active_pipeline
                server.clients.add(MagicMock())

            assert task.cancelled() or task.done()
            assert server._dispatch_task is None
            assert server.event_loop is None
            assert server.pipeline is None
            assert server.clients == set()

        asyncio.run(scenario())
        active_pipeline.stop.assert_called_once()


class TestEventDispatchAndSink:
    def test_event_sink_ignores_none_or_closed_loop(self):
        server.event_loop = None
        server._event_sink({"type": "status", "msg": "ignored"})

        closed_loop = asyncio.new_event_loop()
        closed_loop.close()
        server.event_loop = closed_loop
        server._event_sink({"type": "status", "msg": "closed"})

    def test_event_sink_forwards_from_worker_thread(self):
        async def scenario():
            server.event_loop = asyncio.get_running_loop()
            server.event_queue = asyncio.Queue(maxsize=10)

            worker = threading.Thread(
                target=server._event_sink,
                args=({"type": "stt_final", "text": "hello"},),
            )
            worker.start()
            worker.join(timeout=1.0)
            return await asyncio.wait_for(server.event_queue.get(), timeout=1.0)

        received = asyncio.run(scenario())
        assert received == {"type": "stt_final", "text": "hello"}

    def test_enqueue_event_drops_when_queue_full(self):
        async def scenario():
            server.event_queue = asyncio.Queue(maxsize=1)
            server._enqueue_event({"type": "first"})
            server._enqueue_event({"type": "second"})
            return server.event_queue.get_nowait()

        assert asyncio.run(scenario()) == {"type": "first"}

    def test_non_serializable_event_does_not_disconnect_clients(self):
        healthy_ws = MagicMock()
        healthy_ws.send_text = AsyncMock()
        broken_ws = MagicMock()
        broken_ws.send_text = AsyncMock(side_effect=RuntimeError("socket closed"))

        async def scenario():
            server.event_queue = asyncio.Queue(maxsize=10)
            server.clients.update({healthy_ws, broken_ws})
            dispatch_task = asyncio.create_task(server._dispatch_events())
            try:
                await server.event_queue.put({"type": "bad", "obj": object()})
                await server.event_queue.put({"type": "good", "text": "ok"})
                for _ in range(50):
                    if healthy_ws.send_text.await_count >= 1:
                        break
                    await asyncio.sleep(0.01)
            finally:
                dispatch_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await dispatch_task

        asyncio.run(scenario())
        healthy_ws.send_text.assert_awaited_once_with(
            json.dumps({"type": "good", "text": "ok"})
        )
        assert healthy_ws in server.clients
        assert broken_ws not in server.clients

    def test_websocket_cleanup_runs_on_cancellation(self):
        ws = MagicMock()
        ws.accept = AsyncMock()
        ws.receive_text = AsyncMock(side_effect=asyncio.CancelledError())

        async def scenario():
            with pytest.raises(asyncio.CancelledError):
                await server.websocket_endpoint(ws)

        asyncio.run(scenario())
        assert ws not in server.clients
