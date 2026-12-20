"""Package-level smoke tests."""

from importlib.metadata import requires

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

import reactor_runtime


def test_fastapi_floor_admits_model_serving_stacks() -> None:
    assert _admits("fastapi", "0.136.0")
    assert not _admits("fastapi", "0.135.2")


def test_version_is_exposed() -> None:
    assert reactor_runtime.__version__


def _admits(package: str, version: str) -> bool:
    """Return whether the runtime's own requirements admit ``package==version``."""
    for line in requires("reactor-runtime") or []:
        requirement = Requirement(line)
        if requirement.marker is not None or canonicalize_name(requirement.name) != package:
            continue
        if not requirement.specifier.contains(version, prereleases=True):
            return False
    return True


def test_requirements_refuse_the_fastapi_and_opentelemetry_pair_that_fails_every_request() -> None:
    # FastAPI 0.165.1 calls opentelemetry._logs.get_logger() with positional
    # arguments, and opentelemetry-api 1.46.0 refuses them. One environment with
    # both raises a TypeError on each HTTP request, health checks included.
    assert not (_admits("fastapi", "0.165.1") and _admits("opentelemetry-api", "1.46.0"))
