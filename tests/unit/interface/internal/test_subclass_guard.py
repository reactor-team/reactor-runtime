import sys
from typing import Any

import pytest

from reactor_runtime import ReactorApp
from reactor_runtime.interface.internal.subclass_guard import (
    is_runtime_class,
    private_names,
    refuse_replaced_private_names,
)


def test_a_subclass_cannot_define_a_private_method_of_the_runtime() -> None:
    with pytest.raises(TypeError, match=r"Helper\._fail replaces ReactorApp\._fail"):

        class Helper(ReactorApp):
            def _fail(self, envelope: Any, failure: Any) -> None:
                pass


def test_a_subclass_cannot_define_a_private_attribute_of_the_runtime() -> None:
    with pytest.raises(TypeError, match=r"Looped\._loop replaces ReactorCore\._loop"):

        class Looped(ReactorApp):
            _loop = None


def test_a_subclass_cannot_annotate_a_private_attribute_of_the_runtime() -> None:
    with pytest.raises(TypeError, match=r"Threaded\._thread replaces ReactorCore\._thread"):

        class Threaded(ReactorApp):
            _thread: int


def test_a_subclass_cannot_take_a_private_name_from_a_mixin() -> None:
    class Mixin:
        def _reply(self) -> None:
            pass

    with pytest.raises(TypeError, match=r"Mixin\._reply replaces ReactorApp\._reply"):

        class Mixed(Mixin, ReactorApp):
            pass


def test_a_subclass_may_define_private_names_the_runtime_does_not_use() -> None:
    class Own(ReactorApp):
        _render_count = 0

        def _render(self) -> None:
            pass

        def __scratch(self) -> None:
            pass

    assert Own._render_count == 0


def test_a_class_inside_the_runtime_may_override_its_hooks() -> None:
    class RuntimeApp(ReactorApp):
        __module__ = "reactor_runtime.apps.example"

        _queue_depth = 4

        async def _run_streamed(self) -> None:
            pass

    assert RuntimeApp._queue_depth == 4

    with pytest.raises(TypeError, match=r"Author\._queue_depth replaces RuntimeApp\._queue_depth"):

        class Author(RuntimeApp):
            _queue_depth = 8


def test_the_check_applies_to_any_class_with_a_runtime_base() -> None:
    class Base:
        __module__ = "reactor_runtime.example"

        _state: int

    class Author(Base):
        _state = 1

    with pytest.raises(TypeError, match=r"Author\._state replaces Base\._state"):
        refuse_replaced_private_names(Author)


@pytest.mark.skipif(
    sys.version_info < (3, 14), reason="before 3.14 a class evaluates its annotations when defined"
)
def test_the_check_reads_annotation_names_without_resolving_them() -> None:
    # Defers its annotations, as every class does from 3.14 without a
    # `from __future__ import annotations`: the name is never resolved.
    class Forward(ReactorApp):
        helper: NotDefinedAnywhere  # noqa: F821  # ty: ignore[unresolved-reference]

    assert Forward.__name__ == "Forward"


def test_every_private_attribute_the_runtime_sets_is_declared_on_its_class() -> None:
    class App(ReactorApp):
        pass

    app = App()
    app._on_loop_ready()

    actual = {name for name in vars(app) if name.startswith("_")}
    declared = set().union(
        *(private_names(base) for base in type(app).__mro__ if is_runtime_class(base))
    )
    assert actual - declared == set()


def test_a_function_the_runtime_defined_may_take_a_private_name() -> None:
    class Generated(ReactorApp):
        pass

    # A function from a reactor_runtime module, as a handler the runtime generates is.
    Generated._generate = ReactorApp.__dict__["_generate"]

    refuse_replaced_private_names(Generated)


def test_a_function_a_model_defines_is_refused_even_when_marked() -> None:
    def _generate(self: Any, input: Any) -> Any:
        pass

    _generate.__reactor_runtime_generated__ = True  # ty: ignore[unresolved-attribute]  # a marker grants nothing

    class Model(ReactorApp):
        pass

    Model._generate = _generate

    with pytest.raises(TypeError, match=r"Model\._generate replaces"):
        refuse_replaced_private_names(Model)
