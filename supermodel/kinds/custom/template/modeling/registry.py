"""Registry of methods. Experiments refer to them by name.

    @register_method("proportional_split")
    class ProportionalSplit(Method): ...
"""
from __future__ import annotations

import importlib
import inspect
import pkgutil

from modeling.base import Method

METHODS: dict[str, type] = {}
_LOADED = False


def register_method(name: str):
    def deco(cls):
        if not (inspect.isclass(cls) and issubclass(cls, Method)):
            raise TypeError("methods must subclass Method")
        if name in METHODS and METHODS[name] is not cls:
            raise ValueError(f"method '{name}' is already registered")
        cls.name = name
        METHODS[name] = cls
        return cls
    return deco


def load_all() -> None:
    """Import every module under modeling.methods so their decorators run."""
    global _LOADED
    if _LOADED:
        return
    pkg = importlib.import_module("modeling.methods")
    for info in pkgutil.iter_modules(pkg.__path__):
        importlib.import_module(f"modeling.methods.{info.name}")
    _LOADED = True


def get_method(name: str) -> Method:
    load_all()
    if name not in METHODS:
        raise KeyError(f"method '{name}' is not registered")
    return METHODS[name]()
