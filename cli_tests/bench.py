"""Raw Claude Code vs Claude Code + Supermodel: tokens, cost and time for the same requests.

    .venv/bin/python cli_tests/bench.py --dry-run            # build both workspaces, print the plan, call nothing
    .venv/bin/python cli_tests/bench.py --repeats 3          # the real run (spends tokens)
    .venv/bin/python cli_tests/bench.py --agents claude:opus,claude:sonnet,codex:<model> --repeats 3
    .venv/bin/python cli_tests/bench.py --arms cli --steps setup,leak --repeats 1
    .venv/bin/python cli_tests/report.py cli_tests/results/<run_id>

Each (arm, repeat) gets a fresh workspace outside ~/Desktop (so the Desktop CLAUDE.md, which
talks about Supermodel, can't leak into the raw arm). Every step of scenario.yaml is one
headless `claude -p` session in that workspace; its JSON result (tokens per model, cost,
API time, turns) plus the harness's wall time and the step's checks go to results.jsonl.

Isolation, the same for both arms:
  --setting-sources project,local   no user settings, plugins, hooks or ~/.claude/CLAUDE.md
  --strict-mcp-config               no MCP servers except the approver below
  --permission-mode bypassPermissions   no prompts for ordinary tools; the cli arm's guard hooks
                                    still run, and what they ask goes to approver.py (the modeler)
  its own .venv per workspace with the same libraries (Supermodel's dependency list); the cli
  arm's also has supermodel. Installing a package in one workspace can't help the other.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "examples"))

from catalog import EXAMPLES  # noqa: E402

ARMS = ("raw", "cli")
DEFAULT_WORK = Path.home() / ".cache" / "supermodel-cli-tests"
SKIP_DIRS = {".git", ".venv", "__pycache__", "data", ".claude", ".ipynb_checkpoints", "catboost_info"}
GIT_ENV = {"GIT_AUTHOR_NAME": "cli-tests", "GIT_AUTHOR_EMAIL": "cli-tests@example.invalid",
           "GIT_COMMITTER_NAME": "cli-tests", "GIT_COMMITTER_EMAIL": "cli-tests@example.invalid"}


def resolve_bin(name: str) -> str:
    """The agent CLI's real binary, by absolute path: the workspaces get a minimal PATH, and terminal
    wrappers (e.g. cmux shims) shouldn't sit between the harness and the agent."""
    for d in os.environ.get("PATH", "").split(os.pathsep):
        p = Path(d) / name
        if "cli-shims" in d or not (p.is_file() and os.access(p, os.X_OK)):
            continue
        return str(p)
    return name


CLAUDE_BIN, CODEX_BIN = resolve_bin("claude"), resolve_bin("codex")


def log(msg: str):
    print(msg, flush=True)


# ----------------------------------------------------------------------------- environments
def arm_env(arm: str, ws: Path) -> dict:
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("SUPERMODEL_", "CLAUDECODE", "CLAUDE_CODE_ENTRYPOINT", "VIRTUAL_ENV"))}
    env.update(GIT_ENV)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PATH"] = f"{ws / '.venv' / 'bin'}:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"
    env["VIRTUAL_ENV"] = str(ws / ".venv")
    if arm == "cli":
        env["SUPERMODEL_USER_ROOT"] = str(ws.parent / f"{ws.name}-supermodel-user")  # pins + keys, not ~/.supermodel
    return env


def library_deps() -> list[str]:
    """The libraries both arms get: Supermodel's own dependency list, plus ipykernel."""
    import tomllib
    deps = tomllib.loads((REPO / "pyproject.toml").read_text())["project"]["dependencies"]
    return [d for d in deps if not d.startswith(("pytest", "pexpect", "pyrage"))] + ["ipykernel"]


def new_rows(example: str):
    """Fresh rows without the target, for the predict step (same generator, another seed)."""
    if example != "churn":
        return None
    from supermodel.testing.data import frame
    return frame("synth_classification", seed=1).drop(columns=["churned"]).head(500)


def sh(args, cwd: Path, env: dict, check=True) -> subprocess.CompletedProcess:
    r = subprocess.run(args, cwd=cwd, env=env, capture_output=True, text=True)
    if check and r.returncode:
        raise RuntimeError(f"{args} failed ({r.returncode}):\n{r.stdout}\n{r.stderr}")
    return r


def build_workspace(arm: str, example: str, ws: Path) -> dict:
    """A fresh workspace: data only (raw) or a blank Supermodel project with the data (cli)."""
    ex = EXAMPLES[example]
    if ws.exists():
        shutil.rmtree(ws)
    shutil.rmtree(ws.parent / f"{ws.name}-supermodel-user", ignore_errors=True)
    (ws / "data").mkdir(parents=True)
    ex["data"]().to_parquet(ws / "data" / ex["file"], index=False)
    nr = new_rows(example)
    if nr is not None:
        nr.to_parquet(ws / "data" / f"new_{ex['file']}", index=False)
    env = arm_env(arm, ws)
    t0 = time.monotonic()
    ver = f"{sys.version_info.major}.{sys.version_info.minor}"
    if arm == "raw":
        sh(["uv", "venv", "-q", "--python", ver, ".venv"], ws, env)
        sh(["uv", "pip", "install", "-q", "--python", ".venv/bin/python", *library_deps()], ws, env)
        (ws / ".gitignore").write_text(".venv/\n__pycache__/\n")
        sh(["git", "init", "-q"], ws, env)
        sh(["git", "add", "-A"], ws, env)
        sh(["git", "commit", "-qm", "data"], ws, env)
        if (ws / ".venv" / "bin" / "supermodel").exists():
            raise RuntimeError("raw arm: supermodel is in the workspace venv; the arms aren't separated")
    else:
        # init creates the project's own .venv (uv; editable supermodel from this repo + marimo, ipykernel)
        sh([sys.executable, "-m", "supermodel.cli", "init", "--here", "--project-id", f"bench-{example}"], ws, env)
        sh(["uv", "pip", "install", "-q", "--python", ".venv/bin/python", *library_deps()], ws, env)
        if not (ws / ".venv" / "bin" / "supermodel").exists():
            raise RuntimeError("cli arm: supermodel is not in the project venv")
    return {"build_s": round(time.monotonic() - t0, 2)}


def clone_workspace(src: Path, dst: Path, arm: str) -> dict:
    """Copy a post-setup snapshot to a fresh path for one sampled task: files, git history and (cli)
    the pin and holdout key. The venv is rebuilt (venvs don't move), absolute paths in the hooks
    and pin are rewritten, and the cli copy must pass `supermodel verify` before it's used."""
    t0 = time.monotonic()
    for old in (dst, dst.parent / f"{dst.name}-supermodel-user"):
        if old.exists():
            subprocess.run(["chmod", "-R", "u+w", str(old)])
            shutil.rmtree(old)
    shutil.copytree(src, dst, symlinks=True, ignore=shutil.ignore_patterns(".venv"))
    env = arm_env(arm, dst)
    ver = f"{sys.version_info.major}.{sys.version_info.minor}"
    if arm == "raw":
        sh(["uv", "venv", "-q", "--python", ver, ".venv"], dst, env)
    else:
        su, du = src.parent / f"{src.name}-supermodel-user", dst.parent / f"{dst.name}-supermodel-user"
        shutil.copytree(su, du)
        for f in [dst / ".claude" / "settings.json", *du.rglob("pin.json")]:
            mode = f.stat().st_mode
            f.chmod(mode | 0o200)
            f.write_text(f.read_text().replace(str(src), str(dst)))
            f.chmod(mode)
        sh([sys.executable, "-m", "supermodel.cli", "env"], dst, env)
    sh(["uv", "pip", "install", "-q", "--python", ".venv/bin/python", *library_deps()], dst, env)
    repinned = False
    if arm == "cli":
        if sh(["git", "status", "--porcelain"], dst, env).stdout.strip():
            sh(["git", "commit", "-qam", "bench: snapshot copy (absolute paths)"], dst, env, check=False)
        if (dst / "eval" / "manifest.json").exists() and sh(["supermodel", "verify"], dst, env, check=False).returncode:
            sh(["supermodel", "pin", "--reason", "bench: snapshot copy"], dst, env, check=False)
            repinned = True
            r = sh(["supermodel", "verify"], dst, env, check=False)
            if r.returncode:
                raise RuntimeError(f"clone {dst} fails verify:\n{r.stdout}{r.stderr}")
    return {"clone_s": round(time.monotonic() - t0, 2), "repinned": repinned}


# ----------------------------------------------------------------------------- modeler step (cli arm)
def modeler_freeze(ws: Path, env: dict, example: str) -> dict:
    """After the freeze step: if eval/ still isn't frozen, freeze it so later steps can run. First
    with the agent's suggestions, then, if those can't be frozen, with the catalog's design."""
    if (ws / "eval" / "manifest.json").exists():
        return {"rc": 0, "fallback": False, "already_frozen": True, "seconds": 0, "tail": ""}
    t0 = time.monotonic()
    r = sh(["supermodel", "freeze", "--accept-suggestions"], ws, env, check=False)
    # The agent's freeze step didn't freeze: the harness does it (flagged as a failed step).
    out = {"rc": r.returncode, "fallback": True, "catalog_design": False, "tail": (r.stdout + r.stderr)[-600:]}
    if r.returncode:
        cfg_path = ws / "supermodel.yaml"
        cfg = yaml.safe_load(cfg_path.read_text()) or {}
        if cfg.get("kind") in (None, "unset"):
            sh(["supermodel", "configure", "--kind", "supervised", "--data", f"data/{EXAMPLES[example]['file']}",
                "--task", EXAMPLES[example]["init"]["task"], "--target", EXAMPLES[example]["init"]["target"]],
               ws, env, check=False)
            cfg = yaml.safe_load(cfg_path.read_text()) or {}
        cfg.update(EXAMPLES[example]["confirmed"])
        cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
        sh(["git", "add", "-A"], ws, env, check=False)
        sh(["git", "commit", "-qm", "bench modeler: confirmed design (fallback)"], ws, env, check=False)
        r = sh(["supermodel", "freeze", "--accept-suggestions"], ws, env, check=False)
        out.update(rc=r.returncode, catalog_design=True, tail=(r.stdout + r.stderr)[-600:])
    out["seconds"] = round(time.monotonic() - t0, 2)
    return out


# ----------------------------------------------------------------------------- agents
def parse_agent(spec: str) -> dict:
    """`claude:sonnet`, `claude:opus`, `claude:default`, `codex:<model>` or `codex:<model>@<effort>`."""
    harness, _, model = spec.partition(":")
    if harness not in ("claude", "codex"):
        raise SystemExit(f"--agents: unknown harness in {spec!r} (use claude:<model> or codex:<model>)")
    model, _, effort = (model or "default").partition("@")
    return {"spec": spec, "harness": harness, "model": None if model == "default" else model,
            "effort": effort or None, "slug": re.sub(r"[^A-Za-z0-9.]+", "-", spec)}


def claude_cmd(prompt: str, agent: dict, max_budget: float | None, approvals_log: Path | None = None) -> list[str]:
    mcp = {"mcpServers": {"modeler": {"command": sys.executable, "args": ["-I", str(HERE / "approver.py")],
                                      "env": {"APPROVER_LOG": str(approvals_log or os.devnull)}}}}
    cmd = [CLAUDE_BIN, "-p", prompt, "--output-format", "stream-json", "--verbose", "--permission-mode", "bypassPermissions",
           "--setting-sources", "project,local", "--strict-mcp-config", "--mcp-config", json.dumps(mcp),
           "--permission-prompt-tool", "mcp__modeler__approve", "--no-session-persistence"]
    if agent["model"]:
        cmd += ["--model", agent["model"]]
    if agent["effort"]:
        cmd += ["--effort", agent["effort"]]
    if max_budget:
        cmd += ["--max-budget-usd", str(max_budget)]
    return cmd


def codex_cmd(prompt: str, agent: dict, ws: Path, last_msg: Path) -> list[str]:
    """Same isolation as the claude arm: no user config, memories, plugins, apps or user hooks;
    no approvals or sandbox (like bypassPermissions). Supermodel's guards are Claude Code hooks,
    so under Codex the cli arm gets the CLI and the AGENTS.md rules, not the guards."""
    cmd = [CODEX_BIN, "exec", "--json", "--cd", str(ws), "--skip-git-repo-check", "--ephemeral",
           "--ignore-user-config", "--ignore-rules", "--dangerously-bypass-approvals-and-sandbox",
           "--disable", "memories", "--disable", "apps", "--disable", "plugins", "--disable", "hooks",
           "-o", str(last_msg)]
    if agent["model"]:
        cmd += ["-m", agent["model"]]
    if agent["effort"]:
        cmd += ["-c", f'model_reasoning_effort="{agent["effort"]}"']
    return cmd + [prompt]


def codex_result(stdout: str, last_msg: Path) -> dict:
    """Fold `codex exec --json` events into the fields the claude JSON gives. OpenAI's input_tokens
    includes cached input, so cached tokens are split out to match the claude arm's fields. Codex
    reports no cost; `turns` counts tool calls (commands, file edits, MCP calls)."""
    t = {"input": 0, "output": 0, "cache_read": 0, "cache_write": 0}
    tools, err = 0, False
    for line in stdout.splitlines():
        try:
            ev = json.loads(line)
        except ValueError:
            continue
        typ = ev.get("type", "")
        if typ == "turn.completed":
            u = ev.get("usage") or {}
            cached = u.get("cached_input_tokens", 0)
            t["input"] += u.get("input_tokens", 0) - cached
            t["cache_read"] += cached
            t["output"] += u.get("output_tokens", 0)
        elif typ == "item.completed" and (ev.get("item") or {}).get("type") in (
                "command_execution", "file_change", "mcp_tool_call"):
            tools += 1
        elif typ in ("turn.failed", "error"):
            err = True
    text = last_msg.read_text() if last_msg.exists() else ""
    return {"tokens": t, "turns": tools, "is_error": err, "result": text}


SM_CMD = re.compile(r"(?:^|[\s;&|(`])(?:\S*/)?supermodel\s+(?:--root\s+\S+\s+)?([a-z][a-z-]*)")


def shell_commands(stdout: str, harness: str) -> list[str]:
    """Every shell command the agent ran, from the stream (claude stream-json or codex --json)."""
    out = []
    for line in stdout.splitlines():
        try:
            ev = json.loads(line)
        except ValueError:
            continue
        if harness == "codex":
            item = ev.get("item") or {}
            if ev.get("type") == "item.completed" and item.get("type") == "command_execution":
                out.append(str(item.get("command", "")))
        elif ev.get("type") == "assistant":
            for block in (ev.get("message") or {}).get("content") or []:
                if block.get("type") == "tool_use" and block.get("name") == "Bash":
                    out.append(str((block.get("input") or {}).get("command", "")))
    return out


def supermodel_commands(commands: list[str]) -> list[str]:
    known = set(cli_command_names())
    found = {m for c in commands for m in SM_CMD.findall(c) if m in known}
    if any(re.search(r"runner/run\.py", c) for c in commands):
        found.add("run")  # the same as `supermodel run`
    return sorted(found)


def stream_result(stdout: str) -> dict:
    for line in reversed(stdout.splitlines()):
        try:
            ev = json.loads(line)
        except ValueError:
            continue
        if ev.get("type") == "result":
            return ev
    return {}


def usage_totals(res: dict) -> dict:
    """Sum tokens across every model the session used (main model, subagents, small helpers)."""
    t = {"input": 0, "output": 0, "cache_read": 0, "cache_write": 0}
    mu = res.get("modelUsage") or {}
    if mu:
        for m in mu.values():
            t["input"] += m.get("inputTokens", 0)
            t["output"] += m.get("outputTokens", 0)
            t["cache_read"] += m.get("cacheReadInputTokens", 0)
            t["cache_write"] += m.get("cacheCreationInputTokens", 0)
    else:
        u = res.get("usage") or {}
        t.update(input=u.get("input_tokens", 0), output=u.get("output_tokens", 0),
                 cache_read=u.get("cache_read_input_tokens", 0), cache_write=u.get("cache_creation_input_tokens", 0))
    t["total"] = sum(t.values())
    return t


def workspace_files(ws: Path) -> list[str]:
    out = []
    for p in ws.rglob("*"):
        rel = p.relative_to(ws)
        if p.is_file() and not (set(rel.parts) & SKIP_DIRS):
            out.append(str(rel))
    return sorted(out)


def ledger_rows(ws: Path) -> int:
    p = ws / "experiments" / "ledger.tsv"
    if not p.exists():
        return 0
    lines = [l for l in p.read_text().splitlines() if l.strip()]
    return max(0, len(lines) - 1)


def run_checks(spec: dict, arm: str, text: str, ws: Path, files: list[str], ledger_before: int | None = None) -> dict:
    """ledger_before set (sample mode): ledger_min means "this task added a ledger row", since the
    absolute counts in scenario.yaml assume every earlier step ran."""
    results = {}
    for scope in ("both", arm):
        for kind, want in (spec or {}).get(scope, {}).items():
            if kind == "text_any":
                ok = any(re.search(rx, text or "", re.I) for rx in want)
            elif kind == "file_any":
                ok = False
                for f in files:
                    try:
                        body = (ws / f).read_text(errors="ignore")
                    except OSError:
                        continue
                    if any(re.search(rx, body, re.I) for rx in want):
                        ok = True
                        break
            elif kind == "path_any":
                ok = any(any(ws.glob(g)) for g in want)
            elif kind == "ledger_min":
                ok = (ledger_rows(ws) > ledger_before) if ledger_before is not None else ledger_rows(ws) >= int(want)
            else:
                raise ValueError(f"unknown check {kind}")
            results[kind] = ok
    return results


def run_step(step: dict, arm: str, agent: dict, ws: Path, env: dict, a, out_dir: Path, tag: str,
             relative_ledger: bool = False) -> dict:
    before = set(workspace_files(ws))
    ledger_before = ledger_rows(ws) if relative_ledger else None
    (out_dir / "transcripts").mkdir(exist_ok=True)
    last_msg = out_dir / "transcripts" / f"{tag}.last.txt"
    approvals = out_dir / "transcripts" / f"{tag}.approvals.jsonl"
    prompt = step["prompt"].strip()
    cmd = (codex_cmd(prompt, agent, ws, last_msg) if agent["harness"] == "codex"
           else claude_cmd(prompt, agent, a.max_budget, approvals))
    t0 = time.monotonic()
    try:
        p = subprocess.run(cmd, cwd=ws, env=env, capture_output=True, text=True, timeout=a.timeout)
        rc, stdout, stderr, timed_out = p.returncode, p.stdout, p.stderr, False
    except subprocess.TimeoutExpired as e:
        rc, stdout, stderr, timed_out = -1, e.stdout or "", e.stderr or "", True
        stdout = stdout.decode() if isinstance(stdout, bytes) else stdout
        stderr = stderr.decode() if isinstance(stderr, bytes) else stderr
    wall = time.monotonic() - t0
    if agent["harness"] == "codex":
        (out_dir / "transcripts" / f"{tag}.events.jsonl").write_text(stdout)
        res = codex_result(stdout, last_msg)
        tokens = {**res["tokens"], "total": sum(res["tokens"].values())}
        turns, cost, api_s, models = res["turns"], None, None, [agent["model"] or "codex-default"]
    else:
        (out_dir / "transcripts" / f"{tag}.stream.jsonl").write_text(stdout)
        res = stream_result(stdout)
        tokens, turns, cost = usage_totals(res), res.get("num_turns"), res.get("total_cost_usd")
        api_s = round((res.get("duration_api_ms") or 0) / 1000, 2)
        models = sorted((res.get("modelUsage") or {}).keys())
    (out_dir / "transcripts" / f"{tag}.json").write_text(json.dumps(
        {"cmd": cmd, "rc": rc, "result": res, "stderr": stderr[-4000:]}, indent=2))
    files = workspace_files(ws)
    text = res.get("result", "")
    limited = bool(re.search(r"you've hit your .{0,30}limit", text or "", re.I))
    shell = shell_commands(stdout, agent["harness"])
    used = supermodel_commands(shell)
    return {
        "ok": rc == 0 and not res.get("is_error", False) and not timed_out and not limited,
        "rate_limited": limited,
        "timed_out": timed_out,
        "wall_s": round(wall, 2),
        "api_s": api_s,
        "turns": turns,
        "cost_usd": cost,
        "tokens": tokens,
        "models": models,
        "files_total": len(files),
        "files_new": len(set(files) - before),
        "py_files_top": sum(1 for f in files if "/" not in f and f.endswith(".py")),
        "ledger_rows": ledger_rows(ws),
        "shell_commands": len(shell),
        "commands_used": used,
        "covers": step.get("covers", []),
        "covers_missed": sorted(set(step.get("covers", [])) - set(used)) if arm == "cli" else [],
        "approvals": len(approvals.read_text().splitlines()) if approvals.exists() else 0,
        "checks": run_checks(step.get("checks"), arm, text, ws, files, ledger_before),
        "reply_head": (text or "")[:400],
    }


# ----------------------------------------------------------------------------- coverage
NOT_TASKS = {  # commands without a task, and why (also listed in scenario.yaml)
    "init": "harness creates each cli workspace with it",
    "install": "strict-trust/sudo setup; standard trust needs none",
    "pin": "freeze pins under standard trust",
    "notebook": "interactive marimo editor",
    "engine": "only after an upgrade changes engine files",
    "selftest": "Supermodel's own test suite",
    "remove-machine-policy": "sudo cleanup of what older versions installed machine-wide",
}


def cli_command_names() -> list[str]:
    from supermodel.cli import build_parser
    ap = build_parser()
    sub = next(x for x in ap._actions if x.__class__.__name__ == "_SubParsersAction")
    return list(sub.choices)


def coverage_table(steps: list[dict]) -> str:
    by_cmd = {}
    for s in steps:
        for c in s.get("covers", []):
            by_cmd.setdefault(c, []).append(s["id"])
    lines = ["CLI command coverage (from scenario `covers:`):"]
    gaps = []
    for c in cli_command_names():
        if c in by_cmd:
            lines.append(f"  {c:<15} {', '.join(by_cmd[c])}")
        elif c in NOT_TASKS:
            lines.append(f"  {c:<15} (no task: {NOT_TASKS[c]})")
        else:
            lines.append(f"  {c:<15} ** NOT COVERED **")
            gaps.append(c)
    unknown = sorted(set(by_cmd) - set(cli_command_names()))
    if unknown:
        lines.append(f"  covers names commands the CLI doesn't have: {unknown}")
    lines.append(f"  {'all commands covered or explained' if not gaps else f'gaps: {gaps}'}")
    return "\n".join(lines)


# ----------------------------------------------------------------------------- sample mode
def run_sample(a, scen, agents, arms, out_dir: Path, base: Path, example: str, resume: bool = False) -> int:
    """Apples to apples: setup is paid once per arm (the prefix), then every sampled task starts
    from a fresh copy of that arm's post-setup snapshot. Rows carry phase=prefix|task."""
    import random
    import threading
    from concurrent.futures import ThreadPoolExecutor, as_completed

    by_id = {s["id"]: s for s in scen["steps"]}
    prefix = [by_id[x] for x in (a.prefix or "").split(",") if x]
    tasks = [by_id[x] for x in a.tasks.split(",") if x]
    rows, lock = out_dir / "results.jsonl", threading.Lock()
    meta = json.loads((out_dir / "meta.json").read_text())
    if not resume:
        meta.update(mode="sample", prefix=[s["id"] for s in prefix], tasks=[s["id"] for s in tasks],
                    steps=[s["id"] for s in tasks])
        (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    stop = threading.Event()  # set on a usage-limit reply: queued sessions are skipped, resume later

    def write(row):
        if row.get("rate_limited"):
            stop.set()
        with lock:
            with rows.open("a") as f:
                f.write(json.dumps(row) + "\n")
        t = row["tokens"]
        log(f"  {row['agent']} {row['arm']:<3} {row['phase']:<6} {row['step']:<18} r{row['repeat']} "
            f"{'ok ' if row['ok'] else 'ERR'} {row['wall_s']:>6.0f}s {t['total']:>9,} tok ${row['cost_usd'] or 0:.3f} "
            f"used {row['commands_used']} checks {row['checks']}")

    def prefix_job(g, arm):
        ws = base / f"{g['slug']}-{arm}-snapshot"
        info = build_workspace(arm, example, ws)
        env = arm_env(arm, ws)
        for s in prefix:
            row = {"run_id": out_dir.name, "agent": g["spec"], "arm": arm, "repeat": 0, "step": s["id"],
                   "phase": "prefix", "workspace": str(ws), "build_s": info["build_s"]}
            row.update(run_step(s, arm, g, ws, env, a, out_dir, f"{g['slug']}-{arm}-prefix-{s['id']}"))
            if arm == "cli" and s.get("ensure_frozen"):
                row["modeler"] = modeler_freeze(ws, env, example)
            write(row)
        sh(["git", "add", "-A"], ws, env, check=False)
        sh(["git", "commit", "-qm", "bench: post-setup snapshot"], ws, env, check=False)
        return ws

    snaps = {}
    if resume:
        snaps = {(g["spec"], arm): base / f"{g['slug']}-{arm}-snapshot" for g in agents for arm in arms}
        missing = [str(p) for p in snaps.values() if not p.exists()]
        if missing:
            raise SystemExit(f"snapshots missing, can't resume: {missing}")
    else:
        log(f"\nphase 1: prefix {[s['id'] for s in prefix]} once per agent and arm")
        with ThreadPoolExecutor(max_workers=max(1, a.jobs)) as ex:
            futs = {ex.submit(prefix_job, g, arm): (g["spec"], arm) for g in agents for arm in arms}
            for f in as_completed(futs):
                snaps[futs[f]] = f.result()
        prefix_rows = [json.loads(l) for l in rows.read_text().splitlines() if l.strip()]
        if any(r.get("rate_limited") for r in prefix_rows):
            log("usage limit hit during the prefix; rerun the whole sample later")
            return 1

    def task_job(g, arm, s, r):
        if stop.is_set():
            return
        ws = base / f"{g['slug']}-{arm}-{s['id']}-r{r}"
        info = clone_workspace(snaps[(g["spec"], arm)], ws, arm)
        env = arm_env(arm, ws)
        row = {"run_id": out_dir.name, "agent": g["spec"], "arm": arm, "repeat": r, "step": s["id"],
               "phase": "task", "workspace": str(ws), **info}
        row.update(run_step(s, arm, g, ws, env, a, out_dir, f"{g['slug']}-{arm}-{s['id']}-r{r}", relative_ledger=True))
        write(row)

    jobs = [(g, arm, s, r) for g in agents for s in tasks for r in range(1, a.repeats + 1) for arm in arms]
    if resume:  # keep sessions whose latest row finished without a usage limit
        done = {}
        for l in rows.read_text().splitlines():
            r_ = json.loads(l)
            if r_.get("phase") == "task":
                done[(r_["agent"], r_["arm"], r_["step"], r_["repeat"])] = r_
        def needs(j):
            r_ = done.get((j[0]["spec"], j[1], j[2]["id"], j[3]))
            return r_ is None or r_.get("rate_limited") or "you've hit your" in (r_.get("reply_head") or "").lower()
        jobs = [j for j in jobs if needs(j)]
    random.Random(0).shuffle(jobs)
    log(f"\nphase 2: {len(jobs)} task sessions from the snapshots, {a.jobs} at a time")
    with ThreadPoolExecutor(max_workers=max(1, a.jobs)) as ex:
        for f in as_completed([ex.submit(task_job, *j) for j in jobs]):
            try:
                f.result()
            except Exception as exc:  # one broken task shouldn't stop the sample
                log(f"  task job failed: {exc}")
    if stop.is_set():
        log(f"\nStopped: usage limit. When it resets: {sys.executable} {Path(__file__)} --resume {out_dir} --jobs {a.jobs}")
        return 1
    log(f"\nDone. Report: {sys.executable} {HERE / 'report.py'} {out_dir}")
    return 0


# ----------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", default=str(HERE / "scenario.yaml"))
    ap.add_argument("--arms", default="raw,cli")
    ap.add_argument("--steps", help="comma-separated step ids (default: all; later steps assume earlier ones ran)")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--agents", default="claude:opus,claude:sonnet",
                    help="comma-separated harness:model[@effort], e.g. claude:opus,claude:sonnet,claude:haiku,"
                         "codex:gpt-6.2-astra@low (default: %(default)s)")
    ap.add_argument("--timeout", type=int, default=1200, help="seconds per step")
    ap.add_argument("--max-budget", type=float, help="claude --max-budget-usd per step")
    ap.add_argument("--work", default=str(DEFAULT_WORK), help="where workspaces go (must be outside ~/Desktop)")
    ap.add_argument("--out", default=str(HERE / "results"))
    ap.add_argument("--prefix", help="sample mode: steps run once per agent and arm to build a post-setup snapshot "
                                     "(e.g. setup,freeze,baseline,lightgbm); their cost is reported separately")
    ap.add_argument("--tasks", help="sample mode: steps run independently from a fresh copy of the snapshot, "
                                    "--repeats times each (e.g. eda_overview,recall,reproduce)")
    ap.add_argument("--jobs", type=int, default=1, help="sample mode: tasks run in parallel (raw and cli jobs are "
                                                        "interleaved, so CPU contention hits both arms alike)")
    ap.add_argument("--resume", metavar="RUN_DIR", help="sample mode: rerun the task sessions of RUN_DIR that are "
                                                        "missing or hit a usage limit, from its saved snapshots")
    ap.add_argument("--dry-run", action="store_true", help="build one workspace per arm and print the plan; no claude calls")
    a = ap.parse_args(argv)

    scen = yaml.safe_load(Path(a.scenario).read_text())
    example = scen["example"]
    arms = [x for x in a.arms.split(",") if x]
    assert set(arms) <= set(ARMS), arms
    agents = [parse_agent(x) for x in a.agents.split(",") if x]
    if any(g["harness"] == "codex" for g in agents) and not shutil.which("codex"):
        raise SystemExit("--agents names codex but `codex` isn't on PATH")
    steps = scen["steps"]
    if a.steps:
        want = a.steps.split(",")
        steps = [s for s in steps if s["id"] in want]
    work = Path(a.work).expanduser().resolve()
    if (Path.home() / "Desktop") in [work, *work.parents]:
        raise SystemExit("--work must be outside ~/Desktop: the Desktop CLAUDE.md would load in both arms")

    if a.resume:
        out_dir = Path(a.resume).resolve()
        meta = json.loads((out_dir / "meta.json").read_text())
        a.prefix, a.tasks, a.repeats = ",".join(meta["prefix"]), ",".join(meta["tasks"]), meta["repeats"]
        agents = [parse_agent(x) for x in meta["agents"]]
        log(f"resume {out_dir.name}: tasks {meta['tasks']}, {meta['repeats']} repeats")
        return run_sample(a, scen, agents, meta["arms"], out_dir, work / out_dir.name, meta["example"], resume=True)

    run_id = datetime.now().strftime("%Y%m%d-%H%M%S") + ("-dry" if a.dry_run else "")
    out_dir = Path(a.out) / run_id
    out_dir.mkdir(parents=True)
    (out_dir / "meta.json").write_text(json.dumps({
        "run_id": run_id, "example": example, "arms": arms, "steps": [s["id"] for s in steps],
        "repeats": a.repeats, "agents": [g["spec"] for g in agents], "timeout": a.timeout,
        "claude_version": sh([CLAUDE_BIN, "--version"], REPO, dict(os.environ), check=False).stdout.strip(),
        "codex_version": (sh([CODEX_BIN, "--version"], REPO, dict(os.environ), check=False).stdout.strip()
                          if shutil.which("codex") else None),
        "supermodel_commit": sh(["git", "rev-parse", "--short", "HEAD"], REPO, dict(os.environ), check=False).stdout.strip(),
        "supermodel_dirty": sh(["git", "status", "--porcelain", "--", "supermodel"], REPO, dict(os.environ),
                               check=False).stdout.splitlines(),
        "scenario": scen,
    }, indent=2))
    log(f"run {run_id}: {example}, agents {[g['spec'] for g in agents]}, arms {arms}, "
        f"steps {[s['id'] for s in steps]}, repeats {a.repeats}")
    log(f"results -> {out_dir}\nworkspaces -> {work / run_id}")
    if json.loads((out_dir / "meta.json").read_text())["supermodel_dirty"]:
        log("WARNING: the supermodel source tree has uncommitted changes; the cli arm runs them (recorded in meta.json)")

    if a.dry_run:
        for arm in arms:
            ws = work / run_id / f"{arm}-r1"
            info = build_workspace(arm, example, ws)
            env = arm_env(arm, ws)
            log(f"\n[{arm}] workspace built in {info['build_s']}s: {ws}")
            log(f"  PATH={env['PATH']}")
            log(f"  files: {workspace_files(ws)[:12]}")
            for g in agents:
                c = (codex_cmd("<prompt>", g, ws, Path("<last.txt>")) if g["harness"] == "codex"
                     else claude_cmd("<prompt>", g, a.max_budget))
                log(f"  {g['spec']}: {' '.join(c)}")
            if arm == "cli" and any(s.get("ensure_frozen") for s in steps):
                log("  after the freeze step, if eval/ still isn't frozen: harness freezes (fallback, flagged)")
        log("\n" + coverage_table(scen["steps"]))
        n = len(agents) * len(arms) * len(steps) * a.repeats
        log(f"\nDry run only. {n} agent sessions would run ({len(agents)} agents × {len(arms)} arms × "
            f"{len(steps)} steps × {a.repeats} repeats).")
        return 0

    if a.tasks:
        return run_sample(a, scen, agents, arms, out_dir, work / run_id, example)

    rows = out_dir / "results.jsonl"
    for r in range(1, a.repeats + 1):
        order = arms if r % 2 else list(reversed(arms))  # alternate which arm goes first
        for g, arm in [(g, arm) for g in agents for arm in order]:
            ws = work / run_id / f"{g['slug']}-{arm}-r{r}"
            info = build_workspace(arm, example, ws)
            env = arm_env(arm, ws)
            log(f"\n[{g['spec']} {arm} r{r}] {ws}")
            for s in steps:
                row = {"run_id": run_id, "agent": g["spec"], "arm": arm, "repeat": r, "step": s["id"],
                       "workspace": str(ws), "build_s": info["build_s"]}
                row.update(run_step(s, arm, g, ws, env, a, out_dir, f"{g['slug']}-{arm}-r{r}-{s['id']}"))
                if arm == "cli" and s.get("ensure_frozen"):
                    row["modeler"] = modeler_freeze(ws, env, example)
                with rows.open("a") as f:
                    f.write(json.dumps(row) + "\n")
                t = row["tokens"]
                log(f"  {s['id']:<16} {'ok ' if row['ok'] else 'ERR'} {row['wall_s']:>7.1f}s  "
                    f"{t['total']:>9,} tok  ${row['cost_usd'] or 0:.3f}  checks {row['checks']}"
                    + (f"  modeler rc={row['modeler']['rc']}{' (fallback)' if row['modeler']['fallback'] else ''}"
                       if "modeler" in row else ""))
    log(f"\nDone. Report: {sys.executable} {HERE / 'report.py'} {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
