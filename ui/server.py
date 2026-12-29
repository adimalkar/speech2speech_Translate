from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from src.mt.helsinki_mt import normalize_mt_language
from src.pipeline.orchestrator import LiveTranslator
from src.utils.logger import logger

MAX_EVENT_QUEUE_SIZE = 1000
ALLOWED_ORIGINS = [
    "http://localhost:8000",
    "http://127.0.0.1:8000",
]

# Globals for pipeline control and event fan-out
pipeline: LiveTranslator | None = None
clients: set[WebSocket] = set()
event_queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(
    maxsize=MAX_EVENT_QUEUE_SIZE
)
pipeline_lock = asyncio.Lock()
event_loop: asyncio.AbstractEventLoop | None = None
_dispatch_task: asyncio.Task[None] | None = None


def _enqueue_event(event: dict[str, Any]) -> None:
    """Enqueue an event on the event loop thread without blocking."""
    try:
        event_queue.put_nowait(event)
    except asyncio.QueueFull:
        logger.debug("Event queue full; dropping event.")


def _event_sink(event: dict[str, Any]) -> None:
    """Called from pipeline threads; forwards to asyncio queue."""
    loop = event_loop
    if loop is None or loop.is_closed():
        return
    try:
        loop.call_soon_threadsafe(_enqueue_event, event)
    except RuntimeError as e:
        logger.debug(f"Event sink enqueue error: {e}")


async def _dispatch_events() -> None:
    """Broadcast events to all connected websockets."""
    while True:
        event = await event_queue.get()
        try:
            payload = json.dumps(event)
        except (TypeError, ValueError) as e:
            logger.error(f"Failed to serialize event: {e}")
            continue

        dead: list[WebSocket] = []
        for ws in list(clients):
            try:
                await ws.send_text(payload)
            except Exception:  # noqa: BLE001
                dead.append(ws)
        for ws in dead:
            clients.discard(ws)


def _parse_optional_int(value: Any, field_name: str, minimum: int) -> int | None:
    """Validate an optional integer configuration value."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field_name} must be an integer, got {value!r}")
    if value < minimum:
        raise ValueError(f"{field_name} must be >= {minimum}, got {value}")
    return value


def _parse_start_config(
    cfg: dict[str, Any],
) -> tuple[str, str, int | None, int | None]:
    """Validate and normalize /start request parameters."""
    if not isinstance(cfg, dict):
        raise ValueError("Configuration payload must be a JSON object")

    source = normalize_mt_language(cfg.get("source", "en"), "source")
    target = normalize_mt_language(cfg.get("target", "fr"), "target")
    if source == target:
        raise ValueError(f"source and target must differ, got {source!r}")

    device_index = _parse_optional_int(
        cfg.get("device_index"), "device_index", minimum=0
    )
    mic_rate = _parse_optional_int(
        cfg.get("mic_sample_rate"), "mic_sample_rate", minimum=1
    )
    return source, target, device_index, mic_rate


def _create_and_start_pipeline(
    source: str,
    target: str,
    device_index: int | None,
    mic_rate: int | None,
) -> LiveTranslator:
    """Construct and start a LiveTranslator, cleaning up if start fails."""
    instance = LiveTranslator(
        source_lang=source,
        target_lang=target,
        event_sink=_event_sink,
        device_index=device_index,
        mic_sample_rate=mic_rate,
    )
    try:
        instance.start()
    except Exception:
        try:
            instance.stop()
        except Exception as stop_err:  # noqa: BLE001
            logger.debug(f"Cleanup stop error after failed start: {stop_err}")
        raise
    return instance


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    global event_loop, event_queue, pipeline_lock, _dispatch_task, pipeline
    event_loop = asyncio.get_running_loop()
    event_queue = asyncio.Queue(maxsize=MAX_EVENT_QUEUE_SIZE)
    pipeline_lock = asyncio.Lock()
    _dispatch_task = asyncio.create_task(_dispatch_events())
    logger.info("Control server started.")
    try:
        yield
    finally:
        task = _dispatch_task
        _dispatch_task = None
        if task is not None:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

        active = pipeline
        pipeline = None
        if active is not None:
            try:
                await asyncio.to_thread(active.stop)
            except Exception as e:  # noqa: BLE001
                logger.error(f"Error stopping pipeline during shutdown: {e}")

        clients.clear()
        event_loop = None
        logger.info("Control server stopped.")


app = FastAPI(title="S2ST Control Panel", version="1.0.0", lifespan=_lifespan)

# Allow local browser access
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.post("/start")
async def start_pipeline(cfg: dict[str, Any]):
    """Start the pipeline with given source/target languages."""
    global pipeline
    try:
        source, target, device_index, mic_rate = _parse_start_config(cfg)
    except ValueError as e:
        return JSONResponse({"status": "error", "detail": str(e)}, status_code=400)

    async with pipeline_lock:
        if pipeline is not None:
            return JSONResponse({"status": "already_running"}, status_code=200)

        try:
            new_pipeline = await asyncio.to_thread(
                _create_and_start_pipeline,
                source,
                target,
                device_index,
                mic_rate,
            )
        except ValueError as e:
            return JSONResponse({"status": "error", "detail": str(e)}, status_code=400)
        except Exception as e:  # noqa: BLE001
            logger.error(f"Failed to start pipeline: {e}")
            return JSONResponse({"status": "error", "detail": str(e)}, status_code=500)

        pipeline = new_pipeline
        return {
            "status": "started",
            "source": source,
            "target": target,
            "device_index": device_index,
            "mic_sample_rate": mic_rate,
        }


@app.post("/stop")
async def stop_pipeline():
    """Stop the pipeline if running."""
    global pipeline
    async with pipeline_lock:
        active = pipeline
        pipeline = None
        if active is not None:
            try:
                await asyncio.to_thread(active.stop)
            except Exception as e:  # noqa: BLE001
                logger.error(f"Failed to stop pipeline: {e}")
                return JSONResponse(
                    {"status": "error", "detail": str(e)}, status_code=500
                )
        return {"status": "stopped"}


@app.get("/status")
async def status():
    """Return pipeline status."""
    return {"running": pipeline is not None}


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    clients.add(websocket)
    try:
        while True:
            # We don't expect incoming messages; keep connection alive
            await websocket.receive_text()
    except WebSocketDisconnect:
        pass
    except Exception:  # noqa: BLE001
        pass
    finally:
        clients.discard(websocket)


# Serve static UI under /static and root /
static_dir = Path(__file__).parent / "static"
static_dir.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(static_dir), html=True), name="static")


@app.get("/")
async def root_page():
    index_path = static_dir / "index.html"
    return FileResponse(index_path)


def run():
    uvicorn.run("ui.server:app", host="0.0.0.0", port=8000, reload=False)


if __name__ == "__main__":
    run()

