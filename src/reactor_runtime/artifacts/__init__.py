"""Artifacts: sets of files a model saves at a path it chooses, for a client to fetch.

A model fills an artifact over any part of its session and submits it once. From
then on the files are complete and never change, which is what sets an artifact
apart from a recording, that a client reads while it grows, and from a step
result, that the runtime builds for each step.
"""

from reactor_runtime.artifacts.names import RECORD_FILE, check_file_name, check_path
from reactor_runtime.artifacts.store import ArtifactStore, HeldFile, SubmittedArtifact

__all__ = [
    "RECORD_FILE",
    "ArtifactStore",
    "HeldFile",
    "SubmittedArtifact",
    "check_file_name",
    "check_path",
]
