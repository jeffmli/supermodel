"""Project dependencies declared in supermodel.yaml.

    dependencies:
      - torch>=2.3
      - statsmodels

The runner, backtests, crown and promote run model code with the Python that runs
supermodel itself (for a uv tool install, the tool's own environment). Declaring what the
project's model code needs records it with the project, and every command that runs that
code checks it first, naming the exact command that installs whatever is missing.
"""
from __future__ import annotations

import shlex
import sys
from importlib import metadata

from packaging.requirements import InvalidRequirement, Requirement


def parse(spec: str) -> Requirement:
    return Requirement(spec)


def problems_in(value) -> str | None:
    """Why a `dependencies` value is invalid, or None."""
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        return "must be a list of requirement strings, like ['torch>=2.3']"
    for v in value:
        try:
            parse(v)
        except InvalidRequirement as exc:
            return f"'{v}' is not a valid requirement ({exc})"
    return None


def missing(cfg: dict) -> list[str]:
    """Declared requirements the running interpreter does not satisfy."""
    out = []
    for spec in cfg.get("dependencies") or []:
        req = parse(spec)
        if req.marker is not None and not req.marker.evaluate():
            continue
        try:
            version = metadata.version(req.name)
        except metadata.PackageNotFoundError:
            out.append(spec)
            continue
        if req.specifier and not req.specifier.contains(version, prereleases=True):
            out.append(f"{spec} (installed {version})")
    return out


def install_command(specs: list[str]) -> str:
    reqs = [s.split(" (installed", 1)[0] for s in specs]
    return f"uv pip install --python {shlex.quote(sys.executable)} " + " ".join(shlex.quote(r) for r in reqs)


def refusal(cfg: dict) -> str | None:
    """A message naming the missing dependencies and how to install them, or None."""
    gone = missing(cfg)
    if not gone:
        return None
    return ("project dependencies from supermodel.yaml are not installed in the Python that runs supermodel "
            f"({sys.executable}): {', '.join(gone)}\nInstall them with `supermodel env` (installs every declared "
            f"dependency into the project's .venv), or:\n  {install_command(gone)}")
