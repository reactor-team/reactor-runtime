"""The per-model contract — :class:`ModelContract`.

The messages a model sends back and its media tracks are read from the
process-global registries every declaration populates, so a message or track
reaches the schema by being declared, never by being wired onto the model class.
Commands are the exception: they are handler-bound, and a command can be
*synthesised* (a pipeline's ``set_<field>`` setters stamp their handlers directly
rather than through the ``@event`` decorator that fills the registry), so the
registry is not a complete command set. The complete set is the one a single
class-level traversal resolves — binding each command to its handler method and
its response type, and collecting the lifecycle hooks — cached on the class. That
resolved set is what validation, dispatch, and the rendered schema all read, so
they can never disagree.

A class may add a ``robot`` section to the schema's ``x-reactor`` extension by
defining the classmethod named :data:`ROBOT_SCHEMA_HOOK`; the contract calls it
each time the schema renders.

The handler-bound parts are built once, when the model class is created;
:meth:`ModelContract.of` is the accessor for the cached result. The message and
track registries are read lazily, so a message class declared after the model
class still reaches the schema.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from reactor_runtime.core.fields import NO_DEFAULT, validate_field
from reactor_runtime.core.model import Command
from reactor_runtime.core.naming import pascal_to_snake
from reactor_runtime.core.values import TrackInfo
from reactor_runtime.interface.events.decorators import (
    CONNECTED_ATTR,
    DISCONNECTED_ATTR,
    EVENT_ATTR,
    FILE_UPLOADED_ATTR,
    GENERATED_SETTER_ATTR,
    SESSION_ENDED_ATTR,
    SESSION_STARTED_ATTR,
    EventHandler,
    check_file_uploaded_signature,
)
from reactor_runtime.interface.events.messages import MESSAGE_REGISTRY, ModelMessage
from reactor_runtime.interface.model.schema import (
    CommandSchema,
    MessageSchema,
    ModelSchema,
    command_field_schema,
    message_field_schema,
    track_schema,
)
from reactor_runtime.interface.tracks.input import all_input_tracks
from reactor_runtime.interface.tracks.output import all_output_tracks


class ContractError(Exception):
    """A client payload that fails the contract at request time.

    Attributes:
        field: The offending field, command, or argument name.
        reason: Why it was rejected.
    """

    def __init__(self, field: str, reason: str) -> None:
        self.field = field
        self.reason = reason
        super().__init__(f"{field}: {reason}")


@dataclass(frozen=True)
class CommandSpec:
    """A resolved command and everything needed to dispatch and document it.

    Attributes:
        name: The command's wire name.
        command: The :class:`Command` subclass a payload validates into.
        handler: The unbound handler method the command dispatches to.
        description: Human-readable description, surfaced in the schema.
        response: The message type the handler returns, or ``None``.
        is_async: Whether the handler is a coroutine function.
        reserved: Reserved parameters the runtime injects, in injection order.
    """

    name: str
    command: type[Command]
    handler: Callable[..., Any]
    description: str
    response: type[ModelMessage] | None
    is_async: bool
    reserved: tuple[str, ...]


@dataclass(frozen=True)
class LifecycleHooks:
    """The lifecycle handler methods a model declares, by scope.

    Attributes:
        session_started: Runs once when the session begins.
        session_ended: Runs once when the session ends.
        connected: Runs each time a client connects.
        disconnected: Runs each time a client disconnects.
        file_uploaded: Runs when a client uploads a file.
    """

    session_started: Callable[..., Any] | None = None
    session_ended: Callable[..., Any] | None = None
    connected: Callable[..., Any] | None = None
    disconnected: Callable[..., Any] | None = None
    file_uploaded: Callable[..., Any] | None = None


ROBOT_SCHEMA_HOOK = "__reactor_robot_schema__"
"""The classmethod a model class defines to publish a ``robot`` section in its schema.

It takes no argument and returns the section as a JSON object, or ``None`` for
no section. The contract reads it from the class when the class is created and
calls it each time the schema renders.
"""


@dataclass(frozen=True)
class ModelContract:
    """The assembled, cached, client-facing contract of one model.

    The handler-bound parts (:attr:`commands`, :attr:`lifecycle`) are resolved
    once from the class. The media :attr:`tracks` and outbound :attr:`messages`
    are read lazily from the process-global registries every declaration
    populates.

    Attributes:
        model: The model identifier, lowercase.
        description: Human-readable model description.
        commands: Command name to its resolved spec.
        lifecycle: The model's lifecycle hook methods.
        robot_schema: The class's :data:`ROBOT_SCHEMA_HOOK`, bound to it, or
            ``None`` when the class defines none.
    """

    model: str
    description: str
    commands: dict[str, CommandSpec]
    lifecycle: LifecycleHooks
    robot_schema: Callable[[], dict[str, Any] | None] | None = None

    @property
    def tracks(self) -> dict[str, TrackInfo]:
        """The model's media tracks, inbound first, from the track registries.

        Reads the union of every declared :class:`Output` and :class:`MediaInput`.
        Inbound tracks come first so their m-line indices precede the outbound
        ones during transport negotiation.

        Raises:
            ValueError: If a track name is declared in both directions.
        """
        merged: dict[str, TrackInfo] = dict(all_input_tracks())
        for name, info in all_output_tracks().items():
            if name in merged:
                raise ValueError(f"track name '{name}' is declared as both input and output")
            merged[name] = info
        return merged

    @property
    def messages(self) -> dict[str, type[ModelMessage]]:
        """The outbound messages the model can send, from the message registry.

        Every declared :class:`ModelMessage` — whether a command's reply or one
        the model only broadcasts — rather than only those a handler returns.
        """
        return dict(MESSAGE_REGISTRY)

    @classmethod
    def of(cls, model_cls: type) -> ModelContract:
        """Return the contract cached on *model_cls*.

        Args:
            model_cls: A model class whose contract was built at creation.

        Returns:
            The cached contract.

        Raises:
            TypeError: If *model_cls* carries no contract.
        """
        contract = getattr(model_cls, "__reactor_contract__", None)
        if not isinstance(contract, ModelContract):
            raise TypeError(f"{model_cls.__qualname__} has no model contract")
        return contract

    @classmethod
    def build(cls, model_cls: type) -> ModelContract:
        """Assemble the contract from a single traversal of *model_cls*.

        Walks the MRO binding each command and lifecycle hook to its handler
        method, resolving a command's response type from its handler's return
        annotation. Inheritance is ordinary: a subclass inherits every command
        its bases declare, and overrides one by re-applying ``@event`` (the
        most-derived ``@event`` definition wins, binding that class's method as
        the handler). A plain, undecorated method of the same name is not an
        override — it neither un-declares the inherited command nor rebinds it, so
        the command keeps the base's ``@event`` definition and runs the base
        method. The model's tracks and outbound messages are not snapshotted
        here — they are read from the registries through :attr:`tracks` /
        :attr:`messages` when the schema renders.

        A lifecycle hook kind binds to one method name across the hierarchy.
        The method that runs is the most-derived definition of that name,
        decorated again or not, so a subclass extends a base's hook by
        overriding the method and calling ``super()``. A second method marked
        with the same kind, in the same class or in a subclass, is rejected:
        the alternative is a hook that is silently never run.

        Args:
            model_cls: The model class to assemble the contract for.

        Returns:
            The assembled contract.

        Raises:
            ValueError: If two distinct handlers claim the same command name.
            TypeError: If a handler's return annotation is neither a
                :class:`ModelMessage` subclass nor ``None``, or if two methods
                are marked with the same lifecycle hook. Declaring the model
                calls this, so a mismatch between the schema and the wire is a
                failure to import the model rather than a run-time surprise.
        """
        commands: dict[str, CommandSpec] = {}
        claimed_by: dict[str, str] = {}
        hooks: dict[str, Callable[..., Any]] = {}
        hook_owner: dict[str, tuple[type, str]] = {}
        state_fields = _state_field_names(model_cls)

        for klass in model_cls.__mro__:
            marked_here: dict[str, str] = {}
            for attr_name, attr in vars(klass).items():
                handler = getattr(attr, EVENT_ATTR, None)
                if isinstance(handler, EventHandler):
                    generated_for = getattr(attr, GENERATED_SETTER_ATTR, None)
                    if generated_for is not None and generated_for not in state_fields:
                        # A base app generated this setter for its own state
                        # class. The state class this app names does not
                        # declare the field, so the command is not this app's.
                        continue
                    if handler.name in commands:
                        # A less-derived copy of the same method is the inherited
                        # original; a different method is a genuine name clash.
                        if claimed_by[handler.name] != attr_name:
                            raise ValueError(f"duplicate command name '{handler.name}'")
                        continue
                    commands[handler.name] = _command_spec(handler, attr)
                    claimed_by[handler.name] = attr_name
                    continue
                for lifecycle_attr, key in _LIFECYCLE_ATTRS.items():
                    if not getattr(attr, lifecycle_attr, False):
                        continue
                    if key in marked_here:
                        raise TypeError(
                            f"{klass.__qualname__} marks both {marked_here[key]} and "
                            f"{attr_name} with @{key}. A class has one method per "
                            f"lifecycle hook."
                        )
                    marked_here[key] = attr_name
                    owner = hook_owner.get(key)
                    if owner is None:
                        hook_owner[key] = (klass, attr_name)
                        hook = inspect.getattr_static(model_cls, attr_name)
                        if not callable(hook):
                            raise TypeError(
                                f"{model_cls.__qualname__}.{attr_name} is "
                                f"{type(hook).__name__}, not a method, but "
                                f"{klass.__qualname__}.{attr_name} is marked @{key}. "
                                f"A subclass may override a lifecycle hook only with "
                                f"a method."
                            )
                        if hook is not attr and isinstance(
                            getattr(hook, EVENT_ATTR, None), EventHandler
                        ):
                            raise TypeError(
                                f"{model_cls.__qualname__}.{attr_name} is an @event "
                                f"handler, but {klass.__qualname__}.{attr_name} is "
                                f"marked @{key}. A method is a command or a lifecycle "
                                f"hook, not both."
                            )
                        if key == "file_uploaded" and hook is not attr:
                            check_file_uploaded_signature(hook)
                        hooks[key] = hook
                    elif owner[1] != attr_name:
                        owner_cls, owner_name = owner
                        raise TypeError(
                            f"{owner_cls.__qualname__}.{owner_name} and "
                            f"{klass.__qualname__}.{attr_name} are both marked @{key}. "
                            f"A model has one method per lifecycle hook: override "
                            f"{attr_name} in {owner_cls.__qualname__} and call "
                            f"super().{attr_name}() to extend it."
                        )

        return cls(
            model=pascal_to_snake(model_cls.__name__),
            description=_normalize(model_cls.__doc__),
            commands=commands,
            lifecycle=LifecycleHooks(**hooks),
            robot_schema=getattr(model_cls, ROBOT_SCHEMA_HOOK, None),
        )

    def validate(self, name: str, raw_args: dict[str, Any]) -> Command:
        """Validate a client payload into a typed command.

        Each accepted value is coerced into its Python form, so an enum field
        holds a member rather than its wire value. An upload field keeps its
        reference: the bytes are fetched by the runtime, not here.

        Args:
            name: The command name the client sent.
            raw_args: The raw argument mapping from the wire.

        Returns:
            The constructed, validated command.

        Raises:
            ContractError: If the command is unknown, an argument is unexpected
                or missing, or a value fails its field's type or constraints.
        """
        spec = self.commands.get(name)
        if spec is None:
            raise ContractError(name, "unknown command")

        fields = spec.command.__command_fields__
        for arg in raw_args:
            if arg not in fields:
                raise ContractError(arg, "unexpected argument")

        kwargs: dict[str, Any] = {}
        for field_name, command_field in fields.items():
            if field_name in raw_args:
                value = raw_args[field_name]
                type_reason = command_field.spec.check(value)
                if type_reason is not None:
                    raise ContractError(field_name, type_reason)
                ok, constraint_reason = validate_field(field_name, value, command_field.info)
                if not ok:
                    raise ContractError(field_name, constraint_reason)
                kwargs[field_name] = command_field.spec.coerce(value)
            elif command_field.info.default is NO_DEFAULT:
                raise ContractError(field_name, "missing required argument")

        return spec.command(**kwargs)

    def render_schema(self, version: str = "v0.0.0", name: str | None = None) -> ModelSchema:
        """Render the contract as a versioned :class:`ModelSchema`.

        Args:
            version: The release tag to stamp, carrying a leading ``v``.
            name: The name the model is published under, which titles the
                schema. Defaults to the name derived from the class, which is
                all a model declared outside a manifest has.

        Returns:
            The schema, ready to emit as an OpenAPI document.
        """
        commands = {
            name: CommandSchema(
                description=spec.description,
                schema={
                    field_name: command_field_schema(command_field)
                    for field_name, command_field in spec.command.__command_fields__.items()
                },
                response=_response_name(spec),
            )
            for name, spec in self.commands.items()
        }
        messages = {
            name: MessageSchema(
                description=_normalize(message.user_doc),
                schema={
                    field_name: message_field_schema(message_field)
                    for field_name, message_field in message.__message_fields__.items()
                },
                type_name=message.__name__,
            )
            for name, message in self.messages.items()
        }
        tracks = {name: track_schema(track) for name, track in self.tracks.items()}
        robot = self.robot_schema() if self.robot_schema is not None else None
        return ModelSchema(
            version=version,
            name=name or self.model,
            description=self.description,
            tracks=tracks,
            commands=commands,
            messages=messages,
            robot=robot,
        )


_LIFECYCLE_ATTRS = {
    SESSION_STARTED_ATTR: "session_started",
    SESSION_ENDED_ATTR: "session_ended",
    CONNECTED_ATTR: "connected",
    DISCONNECTED_ATTR: "disconnected",
    FILE_UPLOADED_ATTR: "file_uploaded",
}


def _state_field_names(model_cls: type) -> frozenset[str]:
    """Return the public field names of the state class *model_cls* declares.

    An app records its state class as ``__app_state__``. A class with none
    has no fields, so a generated setter inherited from a base app is dropped.
    """
    state_cls = getattr(model_cls, "__app_state__", None)
    if state_cls is None:
        return frozenset()
    return frozenset(getattr(state_cls, "_public_fields", {}))


def _command_spec(handler: EventHandler, method: Callable[..., Any]) -> CommandSpec:
    """Build a :class:`CommandSpec`, resolving the handler's response type."""
    return CommandSpec(
        name=handler.name,
        command=handler.command,
        handler=method,
        description=handler.description,
        response=_response_type(method),
        is_async=handler.is_async,
        reserved=handler.reserved,
    )


def _response_type(handler: Callable[..., Any]) -> type[ModelMessage] | None:
    """Resolve a handler's return annotation to a message type, or ``None``.

    A handler that returns a :class:`ModelMessage` subclass registers it as the
    command's response. A handler that annotates ``None``, or annotates nothing,
    has no response and is answered with a bodyless acknowledgement.

    Any other return annotation is rejected, and that includes a union such as
    ``Reply | None``. The schema publishes the type this function resolves, but
    the dispatcher sends whatever the handler returns, so an annotation the
    contract cannot read produces a schema that disagrees with the wire. A client
    generated from that schema expects no body and receives one.

    Args:
        handler: The handler method to read the return annotation from.

    Returns:
        The command's response message type, or ``None`` when it has no response.

    Raises:
        TypeError: If the return annotation does not resolve, or is neither a
            :class:`ModelMessage` subclass nor ``None``.
    """
    annotations = getattr(handler, "__annotations__", {})
    if "return" not in annotations:
        return None
    name = getattr(handler, "__qualname__", repr(handler))
    try:
        returned = _resolve(annotations["return"], handler)
    except Exception as exc:
        raise TypeError(
            f"Cannot resolve the return annotation of command handler {name!r}: {exc}. "
            f"An @event handler must return a type that exists at import time, so a "
            f"type imported only under TYPE_CHECKING does not work here."
        ) from exc
    if returned is None or returned is type(None):
        return None
    if isinstance(returned, type) and issubclass(returned, ModelMessage):
        return returned
    raise TypeError(
        f"Command handler {name!r} returns {_annotation_name(returned)}, which a client "
        f"cannot receive. Annotate one ModelMessage subclass for a typed reply, or None "
        f"for a bodyless acknowledgement. A union has no single response shape to publish, "
        f"and that includes 'Message | None'. To report a failure, raise CommandError."
    )


def _resolve(annotation: Any, handler: Callable[..., Any]) -> Any:
    """Resolve one annotation against the module the handler was defined in.

    Scoped to a single annotation on purpose. ``get_type_hints`` resolves the whole
    dict, which would let a parameter the module cannot resolve decide the command's
    response — and only for a handler that happens to carry a return annotation.
    Parameter annotations are read where the command is built, which falls back to
    ``Any`` rather than failing the model.

    ``from __future__ import annotations`` leaves every annotation a string, so a
    string is evaluated the way ``get_type_hints`` evaluates one.
    """
    if not isinstance(annotation, str):
        return annotation
    return eval(annotation, getattr(handler, "__globals__", {}))


def _annotation_name(annotation: Any) -> str:
    """Return a readable name for an annotation, for use in an error message."""
    if isinstance(annotation, type):
        return annotation.__name__
    return str(annotation)


def _response_name(spec: CommandSpec | None) -> str | None:
    """Return the PascalCase type name of a command's reply message, if any."""
    if spec is None or spec.response is None:
        return None
    return spec.response.__name__


def _normalize(doc: str | None) -> str:
    """Dedent and trim a docstring for use as a schema description."""
    if not doc:
        return ""
    return inspect.cleandoc(doc)
