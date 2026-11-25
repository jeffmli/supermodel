"""Registry of project kinds. Kinds are constructed lazily so `supermodel.config`
can import this package inside functions without an import cycle."""
from __future__ import annotations

from supermodel.kinds.base import Kind

NAMES: tuple[str, ...] = ("supervised", "custom")
_cache: dict[str, Kind] = {}


class KindNotSet(Exception):
    """The project's kind is still 'unset' (blank project, /setup not yet run)."""


def get(name: str) -> Kind:
    if name not in NAMES:
        raise ValueError(f"unknown kind {name!r}; must be one of {NAMES}")
    if name not in _cache:
        if name == "supervised":
            from supermodel.kinds.supervised import SupervisedKind as cls
        else:
            from supermodel.kinds.custom import CustomKind as cls
        _cache[name] = cls()
    return _cache[name]


def for_config(cfg: dict) -> Kind:
    name = cfg.get("kind", "supervised")
    if name == "unset":
        raise KindNotSet("kind: not set; describe what you want to build and Claude will run /setup")
    return get(name)
