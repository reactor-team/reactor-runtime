"""The class-definition check that keeps a model's names apart from the runtime's.

The runtime keeps its own state and hooks in private names on the classes a
model subclasses. A model that defines one of those names would replace it
without notice, so :func:`refuse_replaced_private_names` refuses the class when
it is defined.
"""

from __future__ import annotations

from types import FunctionType

from reactor_runtime.core.fields import own_annotations


def refuse_replaced_private_names(cls: type) -> None:
    """Raise when a class outside the runtime takes the place of a runtime private name.

    For each private name a runtime class in the bases of *cls* defines or
    annotates, the class that supplies it to *cls* (the first in its MRO to
    define it) must be a runtime class. Classes inside the runtime package are
    not checked. A function defined in a ``reactor_runtime`` module and set on
    a model's class, such as a handler the runtime generates for that class,
    is the runtime's: it may take a runtime private name. A function a model
    defines may not.

    Raises:
        TypeError: If a class outside the runtime defines or annotates a
            private name a runtime class in the bases of *cls* uses.
    """
    if is_runtime_class(cls):
        return
    mro = cls.__mro__
    defined = {
        klass: private_names(klass) if is_runtime_class(klass) else _model_names(klass)
        for klass in mro
    }
    checked: set[str] = set()
    for base in mro:
        if not is_runtime_class(base):
            continue
        for name in sorted(defined[base] - checked):
            checked.add(name)
            owner = next(klass for klass in mro if name in defined[klass])
            if not is_runtime_class(owner):
                raise TypeError(
                    f"{owner.__name__}.{name} replaces {base.__name__}.{name}, which "
                    "the runtime uses internally; give it another name"
                )


def is_runtime_class(cls: type) -> bool:
    """Return whether *cls* is defined inside the ``reactor_runtime`` package."""
    module = cls.__module__
    return module == "reactor_runtime" or module.startswith("reactor_runtime.")


def _is_runtime_function(value: object) -> bool:
    """Return whether *value* is a function defined in a ``reactor_runtime`` module."""
    if not isinstance(value, FunctionType):
        return False
    module = value.__module__ or ""
    return module == "reactor_runtime" or module.startswith("reactor_runtime.")


def _model_names(cls: type) -> set[str]:
    """Return the private names of a model's class, less the runtime functions set on it."""
    own = vars(cls)
    return {name for name in private_names(cls) if not _is_runtime_function(own.get(name))}


def private_names(cls: type) -> set[str]:
    """Return the private names *cls* defines or annotates in its own body, dunders excluded."""
    names = set(vars(cls)) | set(own_annotations(cls, evaluated=False))
    return {
        name
        for name in names
        if name.startswith("_") and not (name.startswith("__") and name.endswith("__"))
    }
