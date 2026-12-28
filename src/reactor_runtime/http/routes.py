"""The fixed HTTP route groups over the runner.

Thin endpoint groups that translate HTTP requests into calls on the runner and
read its egress journal. They hold the runner only as a caller of its session-
control surface and a reader of its read-only properties; the model, signalling,
and connections never surface here.
"""

from __future__ import annotations

import asyncio
import os
from collections.abc import AsyncGenerator, Callable, Iterator
from typing import Annotated, Any, BinaryIO

from fastapi import Body, FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse, Response, StreamingResponse
from pydantic import BaseModel, Field
from starlette.types import Receive, Scope, Send

from reactor_runtime.artifacts import HeldFile
from reactor_runtime.core import Health, HealthStatus, RuntimeState, SessionState
from reactor_runtime.http.events import format_sse
from reactor_runtime.http.step_usage import StepUsage
from reactor_runtime.metrics import CONTENT_TYPE as METRICS_CONTENT_TYPE
from reactor_runtime.metrics import RuntimeMetrics
from reactor_runtime.recording import ClipManifest, ClipSessionGoneError, Pending
from reactor_runtime.runner import Runner
from reactor_runtime.runner.session_start import InvalidSessionStartError
from reactor_runtime.transport.router import (
    ErrorDetail,
    SessionNotRunningError,
    SessionTransitionError,
    UnknownSessionError,
)
from reactor_runtime.upload_store import (
    UnknownUploadError,
    UploadAlreadyCompleteError,
    UploadIdTakenError,
    UploadSizeMismatchError,
)


class StopSessionRequest(BaseModel):
    """Optional qualifiers on a session stop.

    ``moderate`` marks the stop as a content-moderation verdict: the session
    ends as moderated and clients are notified before their connections close.
    ``reason`` is the platform's human-readable description of why the session
    is ending: when set, clients receive a session-ended notice carrying it
    verbatim before their connections close. A moderated stop outranks it —
    clients see only the moderation notice. The body itself is optional — a
    bare ``POST /stop_session`` is a plain stop.
    """

    moderate: bool = False
    reason: str = Field(default="", max_length=64)


# The non-2xx statuses a route can answer, declared so the published contract
# carries every code a client branches on (FastAPI cannot infer a runtime
# raise). Bare statuses + the error shape only; the motives live in the code.
_TRANSITION_RESPONSES: dict[int | str, dict[str, Any]] = {
    409: {"model": ErrorDetail},
    503: {"model": ErrorDetail},
}
_START_RESPONSES: dict[int | str, dict[str, Any]] = {
    400: {"model": ErrorDetail},
    **_TRANSITION_RESPONSES,
}
_GUARD_RESPONSES: dict[int | str, dict[str, Any]] = {
    400: {"model": ErrorDetail},
    404: {"model": ErrorDetail},
}


def _transition_rejection(error: SessionTransitionError) -> HTTPException:
    """Map a rejected session start/stop to its HTTP response.

    The session's current state is the motive. A model still loading
    (``CREATED``) is a transient unavailability, so it answers ``503`` with a
    ``Retry-After``; a terminated process is a permanent ``503``. Every other
    wrong-state — a session already running, one still closing, or nothing to
    stop — is a ``409`` conflict. The detail names the action and the state, so
    the caller sees exactly why the transition was refused.
    """
    state = error.state
    detail = f"cannot {error.action} session while {state.name.lower()}"
    if state is SessionState.CREATED:
        return HTTPException(
            status_code=503,
            detail=f"{detail}: the model is still loading",
            headers={"Retry-After": "1"},
        )
    if state is SessionState.TERMINATED:
        return HTTPException(status_code=503, detail=f"{detail}: the model is terminated")
    return HTTPException(status_code=409, detail=detail)


def _require_session(runner: Runner, sid: str) -> None:
    """Admit a request against *sid*, or answer 400 (no session) / 404 (wrong id)."""
    try:
        runner.require_session_running(sid)
    except SessionNotRunningError:
        raise HTTPException(status_code=400, detail="No session running") from None
    except UnknownSessionError:
        raise HTTPException(status_code=404, detail="Unknown session") from None


class SessionRoutes:
    """Session lifecycle control, driving the runner's session-control face."""

    def __init__(self, runner: Runner) -> None:
        """Bind the route group to the runner it drives."""
        self._runner = runner

    def mount(self, app: FastAPI) -> None:
        """Register the session-control routes against *app*."""
        runner = self._runner

        @app.post("/start_session", responses=_START_RESPONSES)
        async def start_session(
            params: Annotated[dict[str, Any] | None, Body()] = None,
        ) -> dict[str, Any]:
            try:
                runner.start_session(params or {})
            except InvalidSessionStartError as invalid:
                raise HTTPException(status_code=400, detail=str(invalid)) from None
            except SessionTransitionError as rejected:
                raise _transition_rejection(rejected) from None
            return runner.descriptor()

        @app.get("/session")
        async def get_session() -> dict[str, Any]:
            return runner.descriptor()

        @app.get("/schema")
        async def get_schema() -> dict[str, Any]:
            return runner.schema()

        @app.post("/stop_session", responses=_TRANSITION_RESPONSES)
        async def stop_session(
            req: Annotated[StopSessionRequest | None, Body()] = None,
        ) -> Response:
            try:
                runner.stop_session(
                    moderated=req.moderate if req else False,
                    reason=req.reason if req else "",
                )
            except SessionTransitionError as rejected:
                raise _transition_rejection(rejected) from None
            return Response(status_code=200)


class CreateUploadRequest(BaseModel):
    """Metadata a client announces to reserve an upload slot.

    ``upload_id`` is optional: when omitted the store mints one, and when present
    the slot is reserved under that exact id so a caller can seed bytes a later
    reference already names.
    """

    name: str
    size: int
    mime_type: str
    upload_id: str | None = None


class CreateUploadResponse(BaseModel):
    """The reserved slot: its id, the URL to PUT the bytes to, and its path."""

    presigned_id: str
    presigned_url: str
    path: str


class UploadRoutes:
    """File-upload ingress: slot allocation and the byte write.

    Two endpoints reproduce the client's two-step upload against the local store:
    a ``POST`` reserves a slot and hands back the URL to write to, and a ``PUT``
    delivers the bytes. The model reads the result later, when a command or a
    file-uploaded notification references the slot.
    """

    def __init__(self, runner: Runner) -> None:
        """Bind the route group to the runner whose upload store it drives."""
        self._runner = runner

    def mount(self, app: FastAPI) -> None:
        """Register the upload routes against *app*."""
        runner = self._runner

        @app.post(
            "/sessions/{sid}/uploads",
            status_code=201,
            responses={**_GUARD_RESPONSES, 409: {"model": ErrorDetail}},
        )
        async def create_upload(
            sid: str, req: CreateUploadRequest, request: Request
        ) -> CreateUploadResponse:
            _require_session(runner, sid)
            if not req.name:
                raise HTTPException(status_code=400, detail="name is required")
            if not req.mime_type:
                raise HTTPException(status_code=400, detail="mime_type is required")
            if req.size <= 0:
                raise HTTPException(status_code=400, detail="size must be > 0")
            try:
                upload_id = runner.uploads.create_slot(
                    req.name, req.mime_type, req.size, req.upload_id
                )
            except UploadIdTakenError:
                raise HTTPException(status_code=409, detail="Upload id already reserved") from None
            base = str(request.base_url).rstrip("/")
            return CreateUploadResponse(
                presigned_id=upload_id,
                presigned_url=f"{base}/uploads/{upload_id}",
                path=f"sessions/{sid}/uploads/{upload_id}/{req.name}",
            )

        @app.put(
            "/uploads/{upload_id}",
            openapi_extra={
                "requestBody": {
                    "required": True,
                    "content": {
                        "application/octet-stream": {
                            "schema": {"type": "string", "format": "binary"}
                        }
                    },
                }
            },
            responses={**_GUARD_RESPONSES, 409: {"model": ErrorDetail}},
        )
        async def put_upload(upload_id: str, request: Request) -> Response:
            # The slot knows the exact byte count it expects, so a write whose
            # declared length is wrong is rejected before the body is read —
            # otherwise an oversized payload is buffered whole only to fail.
            try:
                expected = runner.uploads.expected_size(upload_id)
            except UnknownUploadError:
                raise HTTPException(status_code=404, detail="Upload not found") from None
            except UploadAlreadyCompleteError:
                raise HTTPException(status_code=409, detail="Upload already completed") from None
            declared = request.headers.get("content-length")
            if declared is not None and declared.isdigit() and int(declared) != expected:
                raise HTTPException(
                    status_code=400, detail=f"expected {expected} bytes, got {declared}"
                )
            body = await _read_capped(
                request, expected, lambda: runner.uploads.note_progress(upload_id)
            )
            try:
                runner.uploads.put(upload_id, body)
            except UnknownUploadError:
                raise HTTPException(status_code=404, detail="Upload not found") from None
            except UploadAlreadyCompleteError:
                raise HTTPException(status_code=409, detail="Upload already completed") from None
            except UploadSizeMismatchError as error:
                raise HTTPException(status_code=400, detail=str(error)) from None
            return Response(status_code=200)


async def _read_capped(
    request: Request, limit: int, on_part: Callable[[], None] | None = None
) -> bytes:
    """Read the request body, aborting once it runs past *limit* bytes.

    Streaming the body and stopping at the slot's expected size bounds the memory
    a single upload can take: a chunked ``PUT`` that declares no length (or lies
    about it) cannot buffer an unbounded payload before the store rejects it. The
    store stays the authoritative validator of the exact byte count; this only
    caps what is read off the wire. *on_part*, when given, is called after each
    part of the body is read, so a reader waiting for the bytes can tell a slow
    transfer from a stopped one.

    Raises:
        HTTPException: 400 if the body exceeds *limit* bytes.
    """
    body = bytearray()
    async for chunk in request.stream():
        body.extend(chunk)
        if len(body) > limit:
            raise HTTPException(status_code=400, detail=f"expected {limit} bytes, got more")
        if on_part is not None and chunk:
            on_part()
    return bytes(body)


class RecordingRoutes:
    """Clip manifest and segment serving over HTTP.

    Two endpoints reproduce the clip contract the shipped client speaks: a
    ``GET /clips`` resolves a marker range to an HLS manifest (200), a
    not-ready hint (202), or gone (410), and a ``GET /clips/chunks/...`` serves
    the fMP4 segments the manifest points at, straight from local disk.
    """

    def __init__(self, runner: Runner) -> None:
        """Bind the route group to the runner whose recorder it reads."""
        self._runner = runner

    def mount(self, app: FastAPI) -> None:
        """Register the clip routes against *app*."""
        runner = self._runner

        # response_class=Response keeps FastAPI from advertising a default
        # application/json body these responses never carry.
        @app.get(
            "/clips",
            response_class=Response,
            responses={
                200: {
                    "description": "The clip's HLS manifest.",
                    "content": {"application/vnd.apple.mpegurl": {"schema": {"type": "string"}}},
                },
                202: {"description": "Still being prepared; retry later."},
                400: {"model": ErrorDetail},
                410: {"model": ErrorDetail},
            },
        )
        async def get_clip_manifest(session_id: str, start: float, end: float) -> Response:
            try:
                result = runner.recorder.manifest(session_id, start, end)
            except ValueError as error:
                raise HTTPException(status_code=400, detail=str(error)) from None
            if isinstance(result, ClipManifest):
                return Response(content=result.body, media_type=result.media_type)
            if isinstance(result, Pending):
                return Response(status_code=202, headers={"Retry-After": str(result.retry_after)})
            raise HTTPException(status_code=410, detail="Recording unknown or aged out")

        @app.get(
            "/clips/chunks/{session_id}/{filename}",
            response_class=Response,
            responses={
                200: {
                    "description": "The fMP4 segment bytes.",
                    "content": {
                        "video/mp4": {"schema": {"type": "string", "format": "binary"}},
                        "video/iso.segment": {"schema": {"type": "string", "format": "binary"}},
                    },
                },
                404: {"model": ErrorDetail},
                410: {"model": ErrorDetail},
            },
        )
        async def get_clip_chunk(session_id: str, filename: str) -> FileResponse:
            try:
                path = runner.recorder.chunk_path(session_id, filename)
            except ClipSessionGoneError:
                detail = "Recording unknown or aged out"
                raise HTTPException(status_code=410, detail=detail) from None
            if path is None:
                raise HTTPException(status_code=404, detail="Segment not found")
            media_type = "video/mp4" if filename == "init.mp4" else "video/iso.segment"
            return FileResponse(path, media_type=media_type)


class StepList(BaseModel):
    """The steps of a session whose folders are complete."""

    steps: list[int] = Field(description="Step numbers, in order.")


class StepFile(BaseModel):
    """One file kept in a step's folder."""

    name: str
    content_type: str
    size: int = Field(description="Size in bytes.")


class StepMessage(BaseModel):
    """A message the model broadcast during the step, in its wire form."""

    type: str
    data: dict[str, Any]


class StepTimings(BaseModel):
    """How long the step took, in seconds."""

    generate_s: float | None = Field(description="Time to generate, when measured.")
    encode_s: float = Field(description="Time to save the step's files.")


class StepResult(BaseModel):
    """A step's ``result.json``: what the folder holds and how the step went."""

    step: int
    session_id: str
    files: list[StepFile] = Field(description="The files beside result.json.")
    usage: list[StepUsage] = Field(
        description="One entry per video track the step wrote; empty when it wrote none."
    )
    messages: list[StepMessage] = Field(
        description="The messages the model broadcast since the step before."
    )
    error: str | None = Field(description="Why the step failed, or null when it worked.")
    save_error: str | None = Field(
        description="Why the step's files could not be saved, or null when they were."
    )
    timings: StepTimings


class StepRoutes:
    """Saved step folders over HTTP.

    A session is addressed by its own id, the one ``/clips/chunks`` uses, and
    its folders stay readable after it ends, until they age out. A step is
    served only once its ``result.json`` is written, so a reader never sees a
    step that is half saved.
    """

    def __init__(self, runner: Runner) -> None:
        """Bind the route group to the runner whose step store it reads."""
        self._runner = runner

    def mount(self, app: FastAPI) -> None:
        """Register the step routes against *app*."""
        runner = self._runner

        @app.get(
            "/sessions/{session_id}/steps",
            response_model=StepList,
            responses={404: {"model": ErrorDetail}},
        )
        async def list_steps(session_id: str) -> StepList:
            store = runner.step_store
            steps = store.ready_steps(session_id) if store is not None else None
            if steps is None:
                raise HTTPException(status_code=404, detail="No step results for this session")
            return StepList(steps=steps)

        @app.get(
            "/sessions/{session_id}/steps/{step}",
            response_class=Response,
            responses={
                200: {"model": StepResult, "description": "The step's result.json."},
                404: {"model": ErrorDetail},
            },
        )
        async def get_step(session_id: str, step: int) -> Response:
            store = runner.step_store
            path = store.result_path(session_id, step) if store is not None else None
            # The folder can age out between the lookup and the read.
            try:
                body = path.read_bytes() if path is not None else None
            except FileNotFoundError:
                body = None
            if body is None:
                raise HTTPException(status_code=404, detail="Step result not found")
            return Response(content=body, media_type="application/json")

        @app.get(
            "/sessions/{session_id}/steps/{step}/{name}",
            response_class=Response,
            responses={
                200: {
                    "description": "A file the step's result.json lists.",
                    "content": {
                        "application/octet-stream": {
                            "schema": {"type": "string", "format": "binary"}
                        }
                    },
                },
                404: {"model": ErrorDetail},
            },
        )
        async def get_step_file(session_id: str, step: int, name: str) -> StreamingResponse:
            store = runner.step_store
            found = store.file_path(session_id, step, name) if store is not None else None
            # Opening the file here, rather than when the response is sent, means
            # a folder that ages out after the lookup is a 404, and one that ages
            # out mid-response is still read whole from the open handle.
            try:
                handle = found[0].open("rb") if found is not None else None
            except FileNotFoundError:
                handle = None
            if found is None or handle is None:
                raise HTTPException(status_code=404, detail="Step file not found")
            size = os.fstat(handle.fileno()).st_size
            return StreamingResponse(
                _read_chunks(handle),
                media_type=found[1],
                headers={"Content-Length": str(size)},
            )


class ArtifactSummary(BaseModel):
    """What a list says of one artifact, enough to choose what to fetch."""

    path: str = Field(description="The path the model saved it at.")
    submitted_at: str = Field(description="When it was submitted, in RFC 3339 and UTC.")
    size: int = Field(description="The size of its files together, in bytes.")
    metadata: dict[str, Any] = Field(description="What the model said about it.")


class ArtifactList(BaseModel):
    """The artifacts of a session that are submitted, in the order the model created them."""

    artifacts: list[ArtifactSummary]


class ArtifactFile(BaseModel):
    """One file of an artifact."""

    name: str = Field(description="Its name, which can hold folders, as in meta/info.json.")
    content_type: str
    size: int = Field(description="Size in bytes.")


class ArtifactRecord(ArtifactSummary):
    """An artifact's ``artifact.json``: what it holds and what the model said about it."""

    session_id: str
    files: list[ArtifactFile] = Field(description="Its files, sorted by name.")


class ArtifactRoutes:
    """The artifacts a model submitted, over HTTP. Experimental.

    A session is addressed by its own id, as for the step routes, and its
    artifacts stay readable after it ends, for 30 minutes from their submit. An
    artifact is served only once it is submitted, so a reader never sees one that
    is incomplete, and what it read never changes.
    """

    def __init__(self, runner: Runner) -> None:
        """Bind the route group to the runner whose artifact store it reads."""
        self._runner = runner

    def mount(self, app: FastAPI) -> None:
        """Register the artifact routes against *app*."""
        store = self._runner.artifact_store

        @app.get(
            "/sessions/{session_id}/artifacts",
            response_model=ArtifactList,
            responses={404: {"model": ErrorDetail}},
        )
        async def list_artifacts(session_id: str) -> dict[str, Any]:
            """List a session's artifacts. Each file is fetched from the artifact's own address.

            Experimental: this route and its response may change in a minor release.
            """
            records = store.submitted(session_id)
            if records is None:
                raise HTTPException(status_code=404, detail="Session unknown or aged out")
            return {"artifacts": records}

        @app.get(
            "/sessions/{session_id}/artifacts/{path:path}",
            response_class=Response,
            responses={
                200: {
                    "description": (
                        "The artifact.json of the artifact at the path, or, when the path goes "
                        "on with a file's name, that file."
                    ),
                    "model": ArtifactRecord,
                    "content": {
                        "application/octet-stream": {
                            "schema": {"type": "string", "format": "binary"}
                        }
                    },
                },
                206: {"description": "The part of the file a Range header asked for."},
                404: {"model": ErrorDetail},
                416: {"description": "The Range header asks for a part the file does not have."},
            },
        )
        async def get_artifact(session_id: str, path: str) -> FileResponse:
            """Fetch an artifact's record, or one of its files, whole or in part.

            Experimental: this route and its response may change in a minor release.
            """
            held = store.hold(session_id, path)
            if held is None:
                raise HTTPException(status_code=404, detail="Artifact or file not found")
            return _HeldFileResponse(held)


class _HeldFileResponse(FileResponse):
    """Serve a file of an artifact, and let go of it once it is sent or its client is gone.

    The response opens the file only after the route has returned, and a client can
    take longer to read it than the artifact has left to live.
    """

    def __init__(self, held: HeldFile) -> None:
        super().__init__(held.path, media_type=held.content_type)
        self._held = held

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            # On a worker thread: the last reader of an aged-out artifact deletes it.
            await asyncio.to_thread(self._held.release)


def _read_chunks(handle: BinaryIO, size: int = 1 << 16) -> Iterator[bytes]:
    """Yield an open file's bytes in chunks, closing it once read."""
    try:
        while chunk := handle.read(size):
            yield chunk
    finally:
        handle.close()


class HealthResponse(BaseModel):
    """The process verdict, the lifecycle word behind it, and why.

    ``status`` is the machine-checkable verdict a probe branches on; ``state``
    says what the process is doing, which a probe reads to tell a runtime that
    cannot serve yet from one that is finished; ``detail`` explains an unhealthy
    verdict.
    """

    status: HealthStatus
    state: RuntimeState
    detail: str | None


class EgressRoutes:
    """The egress journal, liveness, and the metrics scrape over HTTP."""

    def __init__(
        self,
        runner: Runner,
        process_health: Callable[[], Health],
        metrics: RuntimeMetrics,
    ) -> None:
        """Bind the route group to the runner it reads, the health source, and the metrics.

        Args:
            runner: The runner whose journal and lifecycle state the routes read.
            process_health: The health report ``/health`` answers with —
                injected so the endpoint speaks for the whole process, not for
                any one component.
            metrics: The registry ``/metrics`` renders, injected for the same
                reason: the assembly owns it, and every component that observes
                on it holds the one instance.
        """
        self._runner = runner
        self._process_health = process_health
        self._metrics = metrics

    def mount(self, app: FastAPI) -> None:
        """Register the egress, health, and metrics routes against *app*."""
        runner = self._runner
        process_health = self._process_health
        metrics = self._metrics

        @app.get(
            "/events",
            response_class=Response,
            responses={
                200: {
                    "description": "The egress journal as a server-sent event stream.",
                    "content": {"text/event-stream": {"schema": {"type": "string"}}},
                }
            },
        )
        async def events(
            since: int | None = None,
            last_event_id: Annotated[str | None, Header()] = None,
        ) -> StreamingResponse:
            resume = since if since is not None else _resume_from(last_event_id)
            return StreamingResponse(_stream_events(runner, resume), media_type="text/event-stream")

        @app.get(
            "/health",
            responses={
                503: {
                    "description": (
                        "The process is unhealthy: a component reports it, such as the model, "
                        "the HTTP server, or a transport that keeps failing to release what its "
                        "connections held (LiveKit: a room connection stuck leaving its room while "
                        "the server answers others). `detail` says which."
                    )
                }
            },
        )
        async def health(response: Response) -> HealthResponse:
            report = process_health()
            response.status_code = 503 if report.status is HealthStatus.UNHEALTHY else 200
            return HealthResponse(status=report.status, state=runner.state(), detail=report.detail)

        # A scraper reads this endpoint on its own schedule, and it answers from
        # the moment the socket binds — before the model loads — so a slow load
        # is itself observable rather than a gap in the series.
        @app.get(
            "/metrics",
            response_class=Response,
            responses={
                200: {
                    "description": "The process's instruments in the Prometheus text format.",
                    "content": {"text/plain": {"schema": {"type": "string"}}},
                }
            },
        )
        async def scrape_metrics() -> Response:
            return Response(content=metrics.render(), media_type=METRICS_CONTENT_TYPE)


def _resume_from(last_event_id: str | None) -> int | None:
    """Read a ``Last-Event-ID`` header as a resumption point, when it is one.

    A standard ``EventSource`` replays the last ``id:`` it received on
    auto-reconnect, so an integer value resumes the stream after that sequence;
    a missing or non-numeric header resumes from live. An explicit ``?since=``
    always takes precedence over the header.

    Args:
        last_event_id: The ``Last-Event-ID`` request header, if the client sent
            one.

    Returns:
        The sequence number to resume after, or ``None`` to resume from live.
    """
    if last_event_id is None or not last_event_id.isdigit():
        return None
    return int(last_event_id)


async def _stream_events(runner: Runner, since: int | None) -> AsyncGenerator[str, None]:
    """Yield the runner's events as SSE messages, resuming after *since*.

    Each event carries its own sequence number, emitted as the SSE ``id``. The
    journal bounds its memory and may drop events for a consumer that falls
    behind, so the numbers are not necessarily contiguous: a jump is how a
    consumer learns it missed events and should reconcile from ``GET /session``.
    """
    async for seq, event in runner.events.subscribe(since):
        yield format_sse(seq, event)
