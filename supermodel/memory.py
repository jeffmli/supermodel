"""/status, state.md rendering, session logs and /wrap-up."""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

from supermodel import config as C
from supermodel.util import git, log_decision, today  # noqa: F401

STATE_FACT_END = "## Active hypotheses"


def ledger_rows(root: Path) -> list[dict]:
    p = Path(root) / "experiments" / "ledger.tsv"
    if not p.exists():
        return []
    with p.open(newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def manifest(root: Path) -> dict | None:
    p = Path(root) / "eval" / "manifest.json"
    return json.loads(p.read_text()) if p.exists() else None


def champion(root: Path) -> dict | None:
    p = Path(root) / "champion" / "champion.json"
    return json.loads(p.read_text()) if p.exists() else None


def best_row(rows: list[dict], version) -> dict | None:
    for r in reversed(rows):
        if r["status"] == "keep" and str(r["eval_version"]) == str(version):
            return r
    return None


def _exp_desc(root: Path, exp_id: str) -> str:
    from supermodel.experiments import find
    try:
        import yaml
        d = find(root, exp_id)
        c = yaml.safe_load((d / "config.yaml").read_text())
        steps = "+".join(s["name"] for s in c.get("steps") or [])
        return c["estimator"]["name"] + (f" + {steps}" if steps else "")
    except Exception:  # noqa: BLE001
        return "?"


def facts(root: Path) -> dict:
    root = Path(root)
    cfg = C.parse(C.read_text(root))
    m = manifest(root)
    rows = ledger_rows(root)
    version = m["eval_version"] if m else None
    best = best_row(rows, version) if m else None
    ch = champion(root)
    baseline = next((r for r in rows if str(r["eval_version"]) == str(version)), None)
    return {"cfg": cfg, "manifest": m, "rows": rows, "version": version, "best": best,
            "champion": ch, "baseline": baseline}


def _split_desc(cfg: dict) -> str:
    s = cfg.get("split") or {}
    pol = s.get("policy", "?")
    extra = f" by {s['group_col']}" if s.get("group_col") else (f" on {s['time_col']}" if s.get("time_col") else "")
    n = f"{s['n_folds']}-fold " if s.get("n_folds") else ""
    return f"{n}{pol.replace('_', ' ')}{extra} CV"


def render_facts(root: Path) -> str:
    f = facts(root)
    cfg, m = f["cfg"], f["manifest"]
    task = cfg["task"]
    met = cfg.get("metric") or {}
    lines = [f"# State (updated {today()})"]
    frozen = f"eval v{m['eval_version']} frozen {m['frozen_at'][:10]}" if m else "eval not frozen yet"
    lines.append(f"Task: {task['type']}, target {task['target']}; {frozen}")
    if met:
        lines.append(f"Primary metric: {met.get('primary')} ({met.get('direction')} better), {_split_desc(cfg)}")
    b = f["best"]
    lines.append(f"Best: {b['id']} — {b['metric']} ± {b['metric_sd']} ({_exp_desc(root, b['id'])})" if b else "Best: none yet")
    ch = f["champion"]
    if ch:
        cm = ch["cv_metric"]
        promo = "promoted" if ch.get("promoted") else ("holdout failed" if ch.get("holdout_result") else "not yet promoted")
        stale = ", STALE (older eval version)" if ch.get("stale") else ""
        lines.append(f"Champion: {ch['experiment'].split('-')[0]} — {cm['mean']:.4f} ± {cm['sd']:.4f}, "
                     f"crowned {ch['crowned_at'][:10]}, {promo}{stale}")
    else:
        lines.append("Champion: none")
    bl = f["baseline"]
    if bl:
        lines.append(f"Baseline: {bl['id']} — {bl['metric'] or 'crash'} ({bl['model']})")
    if b and ch and b["id"] != ch["experiment"].split("-")[0]:
        lines.append(f"Note: best ({b['id']}) differs from the champion ({ch['experiment'].split('-')[0]}); "
                     "the modeler decides whether to crown.")
    return "\n".join(lines)


def write_state(root: Path, hypotheses=None, questions=None, nxt=None) -> Path:
    """Rewrite state.md: regenerate the fact header from the ledger, manifest and
    champion.json; keep (or replace) the narrative sections."""
    root = Path(root)
    p = root / "memory" / "state.md"
    old = p.read_text() if p.exists() else ""
    sections = {"Active hypotheses": [], "Open questions": [], "Next": []}
    current = None
    for line in old.splitlines():
        m = re.match(r"^## (.+)$", line)
        if m:
            current = m.group(1).strip() if m.group(1).strip() in sections else None
            continue
        if current and line.strip().startswith("-"):
            sections[current].append(line.strip())
    for key, new in (("Active hypotheses", hypotheses), ("Open questions", questions), ("Next", nxt)):
        if new is not None:
            sections[key] = [f"- {x}" for x in new]
    body = render_facts(root) + "\n"
    for key, items in sections.items():
        body += f"\n## {key}\n" + ("\n".join(items[:8]) if items else "- (none)") + "\n"
    lines = body.splitlines()
    if len(lines) > 40:
        body = "\n".join(lines[:40]) + "\n"
    p.write_text(body)
    return p


def session_log_path(root: Path) -> Path:
    return Path(root) / "memory" / "sessions" / f"{today()}.md"


def ensure_session_log(root: Path) -> Path:
    p = session_log_path(root)
    p.parent.mkdir(parents=True, exist_ok=True)
    if not p.exists():
        p.write_text(f"# Session {today()}\n")
    return p


def append_session(root: Path, text: str) -> Path:
    p = ensure_session_log(root)
    with p.open("a") as f:
        f.write("\n" + text.rstrip() + "\n")
    return p


def status(root: Path, n_recent: int = 8) -> str:
    f = facts(root)
    out = [render_facts(root), "", "Recent runs:"]
    for r in f["rows"][-n_recent:]:
        out.append(f"  {r['id']} {r['status']:<12} {r['metric'] or '-':>8} ± {r['metric_sd'] or '-':<7} "
                   f"Δbest {r['delta_vs_best'] or '-':>8}  {r['description']}")
    st = Path(root) / "memory" / "state.md"
    if st.exists():
        txt = st.read_text()
        if "## Next" in txt:
            out += ["", "Next (from state.md):", txt.split("## Next", 1)[1].strip()]
    return "\n".join(out)


def wrap_up(root: Path, log_text: str | None = None, hypotheses=None, questions=None, nxt=None,
            commit: bool = True) -> Path:
    root = Path(root)
    if log_text:
        append_session(root, log_text)
    p = write_state(root, hypotheses, questions, nxt)
    if commit:
        paths = [x for x in ("memory", "experiments") if (root / x).exists()]
        git(root, "add", "-A", "--", *paths)
        if git(root, "diff", "--cached", "--name-only").strip():
            git(root, "commit", "-q", "-m", f"session: {today()}", "--", *paths)
    return p


def state_is_stale(root: Path) -> bool:
    """Ledger rows newer than state.md: wrap-up was skipped last session."""
    root = Path(root)
    st, led = root / "memory" / "state.md", root / "experiments" / "ledger.tsv"
    return st.exists() and led.exists() and led.stat().st_mtime > st.stat().st_mtime and len(ledger_rows(root)) > 0
