"""Model-boundary vocabulary.

The types the model bridge keys off, split by authority. ``Command`` is the open
set a client authors and the contract validates before it reaches a handler. The
``ReactorEvent`` set is the closed, reactor-authoritative facts the runtime hands
the model directly — never from the wire, never validated. ``TransitionEvent``
is the single fact the runtime journals outward for an external consumer to
mirror: every egress signal is a session-state move whose payload rides the
transition's ``detail``.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Any, ClassVar, dataclass_transform, get_origin, get_type_hints

from reactor_runtime.core.fields import (
    NO_DEFAULT,
    FieldInfo,
    InputField,
    apply_dataclass,
    inherited_record,
    own_annotations,
    raise_if_default_invalid,
    raise_if_default_not_static,
)
from reactor_runtime.core.naming import pascal_to_snake
from reactor_runtime.core.session import Transition
from reactor_runtime.core.values import ConnId

if TYPE_CHECKING:
    from reactor_runtime.core.typespec import TypeSpec


@dataclass(frozen=True)
class CommandField:
    """The resolved type and constraints of one command field.

    Built once when the command class is created and cached on it, so the
    contract validates a payload and renders the schema from the same resolved
    form rather than re-walking annotations.

    Attributes:
        spec: The field's resolved type, driving both validation and schema.
        info: The field's default and constraint metadata.
    """

    spec: TypeSpec
    info: FieldInfo


@dataclass_transform(field_specifiers=(InputField, FieldInfo))
class Command:
    """Marker base for a user-authored command — the open set.

    A model declares its commands by subclassing with typed fields; the contract
    validates raw client arguments into one of these before dispatch. Untrusted
    by definition: a command originates on the wire, so it is proven valid before
    any handler sees it.

    Subclassing is the definition-time gate. Creating a subclass resolves every
    annotated field into a :class:`CommandField` (rejecting unsupported types and
    invalid defaults at import), turns the class into a dataclass, and caches the
    resolved fields on the class. There is no global registry — each command
    carries its own contract.

    A subclass of a command inherits every field of its parents, and a field it
    declares again replaces the parent's. The fields a subclass adds are
    keyword-only in its constructor.
    """

    name: ClassVar[str]
    __command_fields__: ClassVar[dict[str, CommandField]]
    __upload_fields__: ClassVar[frozenset[str]]

    def __init_subclass__(cls, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)
        _build_command(cls)
        if "name" not in cls.__dict__:
            cls.name = pascal_to_snake(cls.__name__)


def _is_classvar(annotation: Any) -> bool:
    """Return whether *annotation* is ``ClassVar`` or ``ClassVar[...]``."""
    return annotation is ClassVar or get_origin(annotation) is ClassVar


def _build_command(cls: type[Command]) -> None:
    """Resolve a command class's fields, cache them on it, and make it a dataclass.

    Runs once per subclass. Starts from the fields the parents declared, unwraps
    ``InputField`` defaults so the dataclass sees plain values, resolves each
    field's :class:`TypeSpec` (the support check), records which fields are
    uploads, and reorders so fields without a default come first — the order a
    dataclass requires.

    Args:
        cls: The freshly created command subclass.

    Raises:
        TypeError: If a field uses an unsupported type, a raw ``dataclasses.field``,
            or a default that is mutable or out of its own constraints.
    """
    # Imported here, not at module level, so this vocabulary stays the leaf the
    # type system reads back from for upload detection — the cycle is broken by
    # deferring the import until a command is actually declared.
    from reactor_runtime.core.typespec import ConstrainedSpec, OptionalSpec, TypeSpec, UploadSpec

    def is_upload(spec: TypeSpec) -> bool:
        while isinstance(spec, (OptionalSpec, ConstrainedSpec)):
            spec = spec.inner
        return isinstance(spec, UploadSpec)

    fields = inherited_record(cls, "__command_fields__")
    inherits = bool(fields)

    annotations = own_annotations(cls)
    if not annotations:
        cls.__command_fields__ = fields
        cls.__upload_fields__ = frozenset(n for n, f in fields.items() if is_upload(f.spec))
        apply_dataclass(cls, required=[], inherits=inherits)
        return

    try:
        hints = get_type_hints(cls, include_extras=True)
    except Exception:
        hints = {}

    owner = cls.__qualname__
    no_default: list[str] = []
    has_default: list[str] = []
    class_vars: list[str] = []

    for name in list(annotations):
        annotation = hints.get(name, annotations[name])
        if _is_classvar(annotation):
            # A ClassVar is not a field. Redeclaring an inherited field as one
            # takes it out of the dataclass, so it leaves the record too.
            fields.pop(name, None)
            class_vars.append(name)
            continue

        raw = cls.__dict__.get(name, NO_DEFAULT)
        if isinstance(raw, dataclasses.Field):
            raise TypeError(
                f"{owner}.{name}: a raw `dataclasses.field(...)` is not supported on "
                "a command — use `InputField(default=..., ...)`."
            )

        spec = TypeSpec.of(annotation)

        if isinstance(raw, FieldInfo):
            info = raw
            raise_if_default_invalid(owner, name, info.default, info)
            if info.default is NO_DEFAULT:
                no_default.append(name)
            else:
                setattr(cls, name, info.default)
                has_default.append(name)
        elif raw is NO_DEFAULT:
            info = FieldInfo()
            no_default.append(name)
        else:
            raise_if_default_not_static(owner, name, raw)
            info = FieldInfo(default=raw)
            has_default.append(name)

        if info.default is not NO_DEFAULT and info.default is not None:
            default_reason = spec.check(info.default)
            if default_reason is not None:
                raise TypeError(
                    f"{owner}: default for '{name}' does not match its type ({default_reason})."
                )

        fields[name] = CommandField(spec=spec, info=info)

    if no_default and has_default:
        cls.__annotations__ = {
            key: annotations[key] for key in no_default + has_default + class_vars
        }

    cls.__command_fields__ = fields
    # Read off the winning definition of every field, so a name one base
    # declares as an upload and a nearer base as something else follows the
    # nearer base.
    cls.__upload_fields__ = frozenset(n for n, f in fields.items() if is_upload(f.spec))
    apply_dataclass(cls, required=no_default, inherits=inherits)


class EndReason(StrEnum):
    """Why a session ended.

    ``START_REFUSED`` ends a session with a step count whose starting input
    cannot be applied: a starting command names an upload whose bytes never
    arrive, or the contract refuses its arguments.
    """

    STOPPED = "stopped"
    TIMED_OUT = "timed_out"
    EVICTED = "evicted"
    MODERATED = "moderated"
    ERROR = "error"
    START_REFUSED = "start_refused"


class EvictionCause(StrEnum):
    """What made a crash's ``eviction`` happen, journalled in its ``detail.cause``.

    A crash carries a cause only when the runtime can name one; any other
    crash's ``detail`` has no ``cause`` key.
    :class:`~reactor_runtime.core.SessionEvent` says when each cause is set.
    """

    MODEL_SERVER_LOST = "model_server_lost"
    """The session lost its model server; the model did not fail on its own."""


@dataclass(frozen=True)
class UploadedFile:
    """A file the runtime has fetched and vouched for, ready for the model.

    The model-facing view of an upload — only what a handler needs to act on the
    file. The reference the client used to address it (its upload id) and any
    other runtime-only metadata stay inside the upload store and never cross the
    model boundary.

    Attributes:
        name: Original file name.
        mime_type: Declared content type.
        data: The fetched bytes.
    """

    name: str
    mime_type: str
    data: bytes

    @property
    def size(self) -> int:
        """Return the file's size in bytes, measured from the bytes themselves.

        An upload reaches a handler only once its bytes match the length the
        client announced, so this is both the length that arrived and the length
        that was promised.
        """
        return len(self.data)


@dataclass(frozen=True)
class ReactorEvent:
    """Base for the closed set of reactor-authoritative facts.

    Authored by the runtime, never by a client and never carried on the wire, so
    the model trusts these without validation.
    """


@dataclass(frozen=True)
class SessionStarted(ReactorEvent):
    """The session has begun.

    Attributes:
        session_id: Identifier for the session that started.
        starting_input: Whether a starting input follows. When one does, the
            step loop takes no step until :class:`StartingInputApplied`
            arrives, so its first step sees the state the starting input set.
        stepped: Whether the session is stepped: the step loop runs one step
            per client request instead of streaming, and emits no media.
        steps: The most steps the session takes, or ``None`` when it has no
            bound. A stepped session refuses a request once it took them all.
    """

    session_id: str
    starting_input: bool = False
    stepped: bool = False
    steps: int | None = None


@dataclass(frozen=True)
class StartingInputApplied(ReactorEvent):
    """Every command of the session's starting input has been handed to the model.

    It follows the last starting command on the same ordered queue, so every
    starting handler has returned by the time the model handles it.
    """


@dataclass(frozen=True)
class SessionEnded(ReactorEvent):
    """The session has ended.

    Attributes:
        session_id: Identifier for the session that ended.
        reason: Why the session ended.
        _log_binding: The log session binding to retire once the
            ``@session_ended`` hook has run. Internal plumbing between the
            runner and the reactor loop, never surfaced to a hook: dispatch is
            what proves the hook's records were written while the binding was
            live, so dispatch is where it is released.
    """

    session_id: str
    reason: EndReason
    _log_binding: int = 0


@dataclass(frozen=True)
class ClientConnected(ReactorEvent):
    """A client connection opened.

    Attributes:
        conn_id: The connection that opened.
        total: Live connection count after the open.
        system: Whether the connection is the runtime's own system client.
    """

    conn_id: ConnId
    total: int
    system: bool = False


@dataclass(frozen=True)
class ClientDisconnected(ReactorEvent):
    """A client connection closed.

    Attributes:
        conn_id: The connection that closed.
        total: Live connection count after the close.
    """

    conn_id: ConnId
    total: int


@dataclass(frozen=True)
class FileUploaded(ReactorEvent):
    """A client-uploaded file is available to the model.

    Attributes:
        file: The fetched, vouched-for file.
        conn_id: The connection that uploaded it.
    """

    file: UploadedFile
    conn_id: ConnId


@dataclass(frozen=True)
class TransitionEvent:
    """A session-state move, journalled for an external consumer.

    The one fact type the egress journal carries. Lifecycle moves and the
    journal-only self-loops (``chunk_ready``, ``clip_ready``, ``command``,
    ``error``, ``metric``) all ride it, each with its payload in the
    transition's ``detail``.

    Attributes:
        transition: The move that was applied.
    """

    transition: Transition
