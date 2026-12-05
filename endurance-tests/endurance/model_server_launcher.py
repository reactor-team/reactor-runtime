"""Run the model server with a probe for the requests it still holds."""

from __future__ import annotations

import gc
from typing import Any

from reactor_runtime.http import HealthServer
from reactor_runtime.model_server import ModelServerCore, ShmLink
from reactor_runtime.model_server import __main__ as entrypoint


def pending_requests() -> int:
    """Count the requests the model server holds without an answer from the model."""
    gc.collect()
    count = 0
    for obj in gc.get_objects():
        if isinstance(obj, ModelServerCore):
            with obj._cond:
                count += len(getattr(obj, "_pending", ()))
    return count


def held_spans() -> int:
    """Count the output-block spans the model server keeps for results a session still holds.

    Only a link in ``typed-lease`` mode holds spans; every other link counts 0.
    """
    count = 0
    for obj in gc.get_objects():
        if isinstance(obj, ShmLink):
            spans = getattr(obj, "_spans", None)
            count += spans.held if spans is not None else 0
    return count


class ProbedHealthServer(HealthServer):
    """Expose the model server's held request and span counts beside its health route."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)

        @self._app.get("/_endurance/model_server")
        async def probe() -> dict[str, int]:
            return {"pending_requests": pending_requests(), "held_spans": held_spans()}


def main() -> int:
    """Install the model-server probe and run its public entrypoint."""
    vars(entrypoint)["HealthServer"] = ProbedHealthServer
    return entrypoint.main()


if __name__ == "__main__":
    raise SystemExit(main())
