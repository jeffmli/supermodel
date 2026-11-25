import subprocess
import sys

import pytest

from supermodel import scaffold


def test_project_imports_exclude_unrelated_bytecode(tmp_path):
    # Query discovery only. The unrelated file must never be selected as a module.
    (tmp_path / "unused_project_dependency.pyc").touch()
    for name in ("eval", "modeling", "runner"):
        package = tmp_path / name
        package.mkdir()
        (package / "__init__.py").touch()
    subprocess.run([sys.executable, "-c", """
from pathlib import Path
from importlib.util import find_spec
from supermodel.project_imports import project_on_path
root = Path.cwd()
project_on_path(root)
assert find_spec("unused_project_dependency") is None
for name in ("eval", "modeling", "runner"):
    assert Path(find_spec(name).origin) == root / name / "__init__.py"
"""], cwd=tmp_path, check=True)


@pytest.mark.parametrize("kind", ["supervised", "custom"])
def test_trusted_entry_points_limit_project_discovery(tmp_path, kind):
    scaffold.copy_template(tmp_path, kind)
    (tmp_path / "unused_project_dependency.pyc").touch()
    subprocess.run([sys.executable, "-c", """
import runpy
from pathlib import Path
from importlib.util import find_spec
root = Path.cwd()
run = runpy.run_path(str(root / "runner" / "run.py"))
from runner import kind
kind.preload()
assert find_spec("unused_project_dependency") is None
from unittest.mock import patch
import signal
with patch("subprocess.Popen") as spawn, patch("os.killpg") as kill:
    worker = spawn.return_value
    worker.communicate.return_value = ("ok", None)
    worker.returncode = 0
    assert run["run_worker"]("E001", root, 1, None) == (0, "ok")
    assert spawn.call_args.kwargs["start_new_session"]
    kill.assert_called_once_with(worker.pid, signal.SIGKILL)
"""], cwd=tmp_path, check=True)
    subprocess.run([sys.executable, "-c", """
from pathlib import Path
from importlib.util import find_spec
from supermodel import modeler
def check_imports(_):
    assert find_spec("unused_project_dependency") is None
modeler.require_terminal = check_imports
assert modeler.promote(Path.cwd(), []) == 2  # blank project has no champion
"""], cwd=tmp_path, check=True)
