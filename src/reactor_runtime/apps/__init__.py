"""Base classes for families of models, each built on :class:`~reactor_runtime.ReactorApp`.

A family is a kind of model whose models share one loop and one wire contract,
such as talking avatars. Each family has a package here with one base class: a
model subclasses it, writes the family's few methods, and the class runs the
rest, in streamed and stepped sessions alike. Nothing here is re-exported from
:mod:`reactor_runtime`, so a model imports its family's package by name.
"""
