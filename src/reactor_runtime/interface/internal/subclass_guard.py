"""The class-definition check that keeps a model's names apart from the runtime's.

The runtime keeps its own state and hooks in private names on the classes a
model subclasses. A model that defines one of those names would replace it
without notice, so :func:`refuse_replaced_private_names` refuses the class when
it is defined.
"""

from __future__ import annotations

from reactor_runtime.core.fields import own_annotations


def refuse_replaced_private_names(cls: type) -> None:
    """Raise when a class outside the runtime takes the place of a runtime private name.

    For each private name a runtime class in the bases of *cls* defines or
    annotates, the class that supplies it to *cls* (the first in its MRO to
    define it) must be a runtime class. Classes inside the runtime package are
    not checked.

    Raises:
        TypeError: If a class outside the runtime defines or annotates a
            private name a runtime class in the bases of *cls* uses.
    """
    if is_runtime_class(cls):
        return
    mro = cls.__mro__
    defined = {klass: private_names(klass) for klass in mro}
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


RUNTIME_GENERATED_ATTR = "__reactor_runtime_generated__"
"""Marks a value the runtime itself sets on a model's class, such as a generated handler.

A private name that holds a value with this attribute set to ``True`` is the
runtime's, not the model's, so :func:`refuse_replaced_private_names` lets it
take the place of the runtime's own.
"""


def private_names(cls: type) -> set[str]:
    """Return the private names *cls* defines or annotates in its own body, dunders excluded.

    A name whose value the runtime generated (see :data:`RUNTIME_GENERATED_ATTR`)
    is left out.
    """
    own = vars(cls)
    names = {name for name in own if not getattr(own[name], RUNTIME_GENERATED_ATTR, False)} | set(
        own_annotations(cls, evaluated=False)
    )
    return {
        name
        for name in names
        if name.startswith("_") and not (name.startswith("__") and name.endswith("__"))
    }
