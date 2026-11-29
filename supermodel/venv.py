"""The project's own Python environment (.venv), created when the workspace is scaffolded.

Everything that runs project code (runs, backtests, notebooks, `supermodel deps`) uses one
interpreter: `supermodel` started anywhere inside a project re-executes itself with the project's
.venv when it has supermodel installed. Nobody has to activate anything. Root-run steps (pin,
install) never use the project venv: it is writable by the agent.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from supermodel import paths

VENV = ".venv"
EXTRAS = ["marimo", "ipykernel"]
# Root steps must not run an interpreter the agent can write to.
NO_REEXEC = {"pin", "install", "unfreeze", "selftest"}


def python(root: Path) -> Path:
    return Path(root) / VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def has_supermodel(root: Path) -> bool:
    py = python(root)
    return py.exists() and subprocess.run([str(py), "-c", "import supermodel"], capture_output=True).returncode == 0


def _source_spec() -> list[str]:
    """How to install this same supermodel into the venv: editable from its source tree when there is one."""
    src = paths.PACKAGE_DIR.parent
    if (src / "pyproject.toml").exists():
        return ["-e", str(src)]
    from importlib import metadata
    dist = _distribution(metadata)
    name, version = dist.metadata["Name"], dist.version
    # Installed from a git URL or a local file: install from the same place (PEP 610 direct_url.json).
    try:
        direct = json.loads(dist.read_text("direct_url.json") or "null")
    except (OSError, ValueError):
        direct = None
    if direct and direct.get("url"):
        url, vcs = direct["url"], direct.get("vcs_info")
        if vcs:
            commit = vcs.get("commit_id") or vcs.get("requested_revision")
            return [f"{name} @ {vcs['vcs']}+{url}" + (f"@{commit}" if commit else "")]
        if not (direct.get("dir_info") or {}).get("editable"):
            return [f"{name} @ {url}"]
    return [f"{name}=={version}"]


def _distribution(metadata):
    """The installed distribution that provides the `supermodel` package (published as supermodel-ml)."""
    for name in metadata.packages_distributions().get("supermodel", []) + ["supermodel-ml", "supermodel"]:
        try:
            return metadata.distribution(name)
        except metadata.PackageNotFoundError:
            continue
    raise RuntimeError("cannot find the installed supermodel distribution")


def _declared(root: Path) -> list[str]:
    try:
        from supermodel import config as C
        return list(C.parse(C.read_text(root)).get("dependencies") or [])
    except Exception:
        return []


def _vscode(root: Path) -> None:
    """Point VS Code / Jupyter at the project venv, without overwriting the modeler's settings."""
    p = Path(root) / ".vscode" / "settings.json"
    try:
        settings = json.loads(p.read_text()) if p.exists() else {}
    except json.JSONDecodeError:
        return
    if "python.defaultInterpreterPath" in settings:
        return
    settings["python.defaultInterpreterPath"] = "${workspaceFolder}/" + (
        f"{VENV}/Scripts/python.exe" if os.name == "nt" else f"{VENV}/bin/python")
    p.parent.mkdir(exist_ok=True)
    p.write_text(json.dumps(settings, indent=2) + "\n")


def ensure(root: Path, *, recreate: bool = False, quiet: bool = False) -> int:
    """Create (or repair) the project venv and install supermodel, marimo, ipykernel and the declared
    dependencies into it. Safe to re-run: it only installs what is missing or changed."""
    root = Path(root).resolve()
    venv = root / VENV
    say = (lambda *a: None) if quiet else print
    uv = shutil.which("uv")
    if recreate and venv.exists():
        shutil.rmtree(venv)
    if not python(root).exists():
        say(f"Creating {VENV} for this project ...")
        ver = f"{sys.version_info.major}.{sys.version_info.minor}"
        cmd = [uv, "venv", "-q", "--python", ver, str(venv)] if uv else [sys.executable, "-m", "venv", str(venv)]
        if subprocess.run(cmd, cwd=root).returncode != 0:
            print(f"Could not create {VENV}; `supermodel env` retries.", file=sys.stderr)
            return 1
    pkgs = _source_spec() + EXTRAS + _declared(root)
    py = str(python(root))
    cmd = ([uv, "pip", "install", "-q", "--python", py, *pkgs] if uv
           else [py, "-m", "pip", "install", "-q", *pkgs])
    say(f"Installing supermodel, {', '.join(EXTRAS)}" + (" and the declared dependencies" if _declared(root) else "")
        + f" into {VENV} ...")
    if subprocess.run(cmd, cwd=root).returncode != 0:
        print(f"Installing into {VENV} failed; fix the error above and run `supermodel env`.", file=sys.stderr)
        return 1
    _vscode(root)
    say(f"Ready: {VENV} ({py}). `supermodel` uses it automatically inside this project; "
        "open a notebook with `supermodel notebook eda/<file>.py`.")
    return 0


def maybe_reexec(argv: list[str]) -> None:
    """Inside a project with a ready .venv, re-run this command with the venv's interpreter."""
    if os.environ.get("SUPERMODEL_IN_VENV") or paths.is_root() or any(a in NO_REEXEC for a in argv[:3]):
        return
    try:
        root = paths.find_project_root(argv[argv.index("--root") + 1] if "--root" in argv else None)
    except IndexError:
        return
    if root is None:
        return
    py = python(root)
    if not py.exists() or Path(sys.prefix).resolve() == (root / VENV).resolve():
        return
    if subprocess.run([str(py), "-c", "import supermodel.cli"], capture_output=True).returncode != 0:
        return
    env = dict(os.environ, SUPERMODEL_IN_VENV="1", SUPERMODEL_TOOL_PYTHON=sys.executable)
    os.execve(str(py), [str(py), "-m", "supermodel.cli", *argv], env)


def trusted_python(root: Path) -> str:
    """The interpreter for root-run steps: the supermodel install itself, never one inside the project
    (its .venv is writable by the agent)."""
    root = Path(root).resolve()
    for cand in (os.environ.get("SUPERMODEL_TOOL_PYTHON"), sys.executable):
        if cand and Path(cand).exists() and not Path(cand).resolve().is_relative_to(root) \
                and not Path(cand).absolute().is_relative_to(root):
            return cand
    raise SystemExit("This step runs as root and must not use the project's .venv. Run it with the supermodel "
                     "install instead, e.g. `sudo $(command -v supermodel) ...` from outside the venv.")
