import asyncio
import logging
import socket
from typing import cast

import pytest
import uvicorn
from fastapi import FastAPI
from fastapi.responses import StreamingResponse

from reactor_runtime.event_stream import EventStream
from reactor_runtime.http.routes import _stream_events
from reactor_runtime.http.server import _ServerWithoutSignals
from reactor_runtime.runner import Runner


class _Runner:
    def __init__(self) -> None:
        self.events = EventStream()


async def test_cancelling_an_events_stream_at_shutdown_does_not_log_an_asgi_error(
    caplog: pytest.LogCaptureFixture,
) -> None:
    app = FastAPI()
    runner = _Runner()

    @app.get("/events")
    async def events() -> StreamingResponse:
        return StreamingResponse(
            _stream_events(cast(Runner, runner), None), media_type="text/event-stream"
        )

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    config = uvicorn.Config(
        app,
        host="127.0.0.1",
        port=port,
        log_level="warning",
        timeout_graceful_shutdown=1,
    )
    server = _ServerWithoutSignals(config)
    serve_task = asyncio.create_task(server.serve())
    async with asyncio.timeout(2):
        while not server.started:  # noqa: ASYNC110 — wait for Uvicorn's readiness signal
            await asyncio.sleep(0.01)
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    writer.write(b"GET /events HTTP/1.1\r\nHost: localhost\r\n\r\n")
    await writer.drain()
    headers = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=2)
    assert headers.startswith(b"HTTP/1.1 200")

    with caplog.at_level(logging.ERROR, logger="uvicorn.error"):
        server.should_exit = True
        await asyncio.wait_for(serve_task, timeout=2)

    assert not caplog.records
    writer.close()
    await writer.wait_closed()
