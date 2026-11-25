"""Create a starter folder to drive Supermodel yourself in Claude Code, sandboxed (no sudo).

    python examples/setup_project.py churn ~/sm-churn      # or: diabetes, sales

It writes the data, a sandbox trust anchor (hooks, pin, managed-style settings) inside the
folder, wires the guard hooks and deny rules into .claude/settings.local.json, and adds the
/init-project command. Then:

    cd ~/sm-churn && source sandbox.env && claude

Note: in this sandbox the guards live inside the folder, so they demonstrate behavior but
don't have the root-owned protection of `sudo supermodel install`.
"""
from __future__ import annotations

import argparse
import json
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from catalog import EXAMPLES  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("example", choices=list(EXAMPLES))
    ap.add_argument("folder")
    a = ap.parse_args(argv)
    ex = EXAMPLES[a.example]
    root = Path(a.folder).expanduser().resolve()
    if root.exists() and any(root.iterdir()):
        raise SystemExit(f"{root} is not empty")
    (root / "data").mkdir(parents=True, exist_ok=True)
    ex["data"]().to_parquet(root / "data" / ex["file"], index=False)

    anchor = root / ".sandbox-anchor"
    env = {
        "SUPERMODEL_TEST_MODE": "1",
        "SUPERMODEL_PIN_ROOT": str(anchor / "pins"),
        "SUPERMODEL_HOOKS_DIR": str(anchor / "hooks"),
        "SUPERMODEL_MANAGED_SETTINGS": str(anchor / "managed-settings.json"),
    }
    bin_dir = Path(sys.executable).parent
    lines = [f"export {k}={shlex.quote(v)}" for k, v in env.items()]
    lines.append(f"export PATH={shlex.quote(str(bin_dir))}:$PATH  # the venv with supermodel installed")
    (root / "sandbox.env").write_text("# Sandbox mode: trust anchor inside this folder, no sudo.\n" + "\n".join(lines) + "\n")

    import os
    subprocess.run([sys.executable, "-m", "supermodel.cli", "install", "--project", str(root)],
                   env={**os.environ, **env}, check=True, capture_output=True)
    managed = json.loads((anchor / "managed-settings.json").read_text())
    prefix = " ".join(f"{k}={shlex.quote(v)}" for k, v in env.items())
    for groups in managed["hooks"].values():
        for g in groups:
            for h in g["hooks"]:
                h["command"] = f"{prefix} {shlex.quote(h['command'])}"
    claude = root / ".claude"
    (claude / "commands").mkdir(parents=True, exist_ok=True)
    (claude / "settings.local.json").write_text(json.dumps(
        {"permissions": {"deny": managed["permissions"]["deny"]}, "hooks": managed["hooks"]}, indent=2))
    shutil.copy(HERE.parent / "commands" / "init-project.md", claude / "commands" / "init-project.md")

    print(f"""Ready: {root}

  cd {root}
  source sandbox.env
  claude

Then say:  {ex['prompt']}

Claude runs /init-project (intake interview, one question at a time). When it hands
you the modeler steps, run these yourself in a terminal where sandbox.env is sourced:

  supermodel freeze                       # type 'freeze', then a passphrase you'll remember
  supermodel pin --reason "initial freeze"  # no sudo needed in the sandbox

Later: `supermodel crown E### --reason "..."` and `supermodel promote`. Skip the
`sudo supermodel install` step it suggests; the sandbox guards are already wired in.""")
    return 0


if __name__ == "__main__":
    sys.exit(main())
