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


def _score(r: dict) -> float | None:
    try:
        v = float(r.get("metric"))
    except (TypeError, ValueError):
        return None
    return None if v != v else v


def best_row(rows: list[dict], version, direction: str = "higher") -> dict | None:
    """The best-scoring scored run on this eval version (earliest on a tie), whatever its status
    label, so ledgers from older runners (keep / discard / inconclusive) read the same way."""
    best = None
    for r in rows:
        v = _score(r)
        if r.get("status") == "crash" or v is None or str(r.get("eval_version")) != str(version):
            continue
        if best is None or ((v > _score(best)) if direction == "higher" else (v < _score(best))):
            best = r
    return best


def backtests(root: Path) -> list[dict]:
    """Development backtest runs, oldest first: methodology plus scores when completed."""
    out = []
    for m in sorted((Path(root) / "experiments" / "backtests").glob("*/methodology.json")):
        try:
            rec = json.loads(m.read_text())
            res = m.with_name("results.json")
            rec["scores"] = json.loads(res.read_text()).get("scores") if res.exists() else None
        except (OSError, ValueError):
            continue
        out.append(rec)
    return out


def _bt_direction(rec: dict, cfg: dict) -> str | None:
    method = rec.get("method") or {}
    for sec in ("metric", "evaluation"):
        d = (method.get(sec) or {}).get("direction") if isinstance(method.get(sec), dict) else None
        if d in ("higher", "lower"):
            return d
    try:
        return C.direction(cfg)
    except Exception:  # noqa: BLE001
        return None


def _bt_primary(rec: dict) -> dict | None:
    prim = (rec.get("scores") or {}).get("primary")
    return prim if isinstance(prim, dict) and isinstance(prim.get("value"), (int, float)) else None


def _bt_score(rec: dict) -> str:
    prim = _bt_primary(rec)
    sd = prim.get("std")
    return f"{prim['name']} {prim['value']:.4f} ± " + ("n/a" if sd is None else f"{sd:.4f}")


def backtest_summary(root: Path, cfg: dict) -> str | None:
    """One line on development backtests: unofficial (not on the ledger), compared only within
    the latest strategy, since different strategies score different splits."""
    runs = backtests(root)
    if not runs:
        return None
    done = [r for r in runs if r.get("status", "completed") == "completed" and _bt_primary(r)]
    failed = len(runs) - len(done)
    head = f"Backtests (development, unofficial): {len(runs)} run{'s' if len(runs) != 1 else ''}" + \
        (f", {failed} failed" if failed else "")
    if not done:
        return head
    latest = done[-1]
    same = [r for r in done if r["strategy"] == latest["strategy"]]
    direction = _bt_direction(latest, cfg)
    if direction:
        pick = (max if direction == "higher" else min)(same, key=lambda r: _bt_primary(r)["value"])
        best = f"best {pick.get('experiment') or '?'} {_bt_score(pick)} (run {pick['run']})"
    else:
        best = f"latest {latest.get('experiment') or '?'} {_bt_score(latest)}"
    return f"{head}. Strategy {latest['strategy']} ({len(same)} run{'s' if len(same) != 1 else ''}): {best}"


def _exp_desc(root: Path, exp_id: str, cfg: dict) -> str:
    from supermodel import kinds
    from supermodel.experiments import find
    try:
        import yaml
        d = find(root, exp_id)
        return kinds.for_config(cfg).experiment_desc(yaml.safe_load((d / "config.yaml").read_text()))
    except Exception:  # noqa: BLE001
        return "?"


def facts(root: Path) -> dict:
    root = Path(root)
    cfg = C.parse(C.read_text(root))
    m = manifest(root)
    rows = ledger_rows(root)
    version = m["eval_version"] if m else None
    try:
        direction = C.direction(cfg)
    except Exception:  # noqa: BLE001 - an incomplete config still renders
        direction = "higher"
    best = best_row(rows, version, direction) if m else None
    ch = champion(root)
    baseline = next((r for r in rows if str(r["eval_version"]) == str(version)), None)
    return {"cfg": cfg, "manifest": m, "rows": rows, "version": version, "best": best,
            "champion": ch, "baseline": baseline}


def render_facts(root: Path) -> str:
    from supermodel import kinds
    f = facts(root)
    cfg, m = f["cfg"], f["manifest"]
    lines = [f"# State (updated {today()})"]
    if C.kind_name(cfg) == "unset":
        lines.append("Kind: not set — describe what you want to build and Claude will run /setup")
    else:
        frozen = f"eval v{m['eval_version']} frozen {m['frozen_at'][:10]}" if m else "eval not frozen yet"
        lines += kinds.for_config(cfg).describe(cfg, frozen)
    b = f["best"]
    lines.append(f"Best: {b['id']} — {b['metric']} ± {b['metric_sd'] or 'n/a'} ({_exp_desc(root, b['id'], cfg)})"
                 if b else "Best: none yet")
    ch = f["champion"]
    if ch:
        cm = ch["cv_metric"]
        sd = "n/a" if cm.get("sd") is None else f"{cm['sd']:.4f}"
        promo = "promoted" if ch.get("promoted") else ("holdout failed" if ch.get("holdout_result") else "not yet promoted")
        stale = ", STALE (older eval version)" if ch.get("stale") else ""
        lines.append(f"Champion: {ch['experiment'].split('-')[0]} — {cm['mean']:.4f} ± {sd}, "
                     f"crowned {ch['crowned_at'][:10]}, {promo}{stale}")
    else:
        lines.append("Champion: none")
    bt = backtest_summary(root, cfg) if C.kind_name(cfg) != "unset" else None
    if bt:
        lines.append(bt)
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


def training_sizes(root: Path, rows: list[dict]) -> list[str]:
    """Per-fold training rows of the latest scored run, flagged when expanding folds don't grow."""
    import json
    for r in reversed(rows):
        if r.get("status") == "crash":
            continue
        hits = sorted((Path(root) / "experiments").glob(f"{r['id']}-*/results.json"))
        if not hits:
            return []
        res = json.loads(hits[0].read_text())
        folds = res.get("folds") or []
        sizes = [f.get("n_train") for f in folds if f.get("n_train") is not None]
        out = []
        metric = res.get("metric") or {}
        name = (metric.get("primary") or {}).get("name")
        tv = ((metric.get("train") or {}).get(name) or {}).get("value") if name else None
        if tv is not None:
            gap = metric.get("overfit_gap")
            out += ["", f"Train vs validation ({r['id']}): train {name} {tv:.4f}, validation "
                        f"{metric['primary']['value']:.4f}" + ("" if gap is None else f", gap {gap:+.4f}")]
        if not sizes:
            return out
        out += ["", f"Training rows per fold ({r['id']}): " + " -> ".join(map(str, sizes))]
        spans = [f["train_range"] for f in folds if f.get("train_range")]
        if spans:
            out.append("  training ranges: " + "; ".join(f"{a}..{b}" for a, b in spans))
            expanding = len({a for a, _ in spans}) == 1  # every fold trains from the same start
            if expanding and any(b <= a for a, b in zip(sizes, sizes[1:])):
                out.append("  WARNING: training rows do not grow across ordered folds; expanding folds should. "
                           "Check that the runner reads the frozen folds (`supermodel engine`).")
        return out
    return []


def status(root: Path, n_recent: int = 8) -> str:
    f = facts(root)
    out = [render_facts(root), "", "Recent runs:"]
    for r in f["rows"][-n_recent:]:
        out.append(f"  {r['id']} {r['status']:<12} {r['metric'] or '-':>8} ± {r['metric_sd'] or '-':<7} "
                   f"Δbest {r['delta_vs_best'] or '-':>8}  {r['description']}")
    out += training_sizes(root, f["rows"])
    recent_bt = backtests(root)[-n_recent:]
    if recent_bt:
        out += ["", "Recent backtests (development, unofficial; compare within a strategy):"]
        for r in recent_bt:
            score = _bt_score(r) if _bt_primary(r) else r.get("status", "failed")
            out.append(f"  {r['run']}  {r.get('experiment') or '-':<5} strategy {r['strategy']}  {score}  {r.get('reason', '')}")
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
        paths = [x for x in ("memory", "experiments", "docs") if (root / x).exists()]
        git(root, "add", "-A", "--", *paths)
        if git(root, "diff", "--cached", "--name-only").strip():
            git(root, "commit", "-q", "-m", f"session: {today()}", "--", *paths)
    return p


def state_is_stale(root: Path) -> bool:
    """Ledger rows newer than state.md: wrap-up was skipped last session."""
    root = Path(root)
    st, led = root / "memory" / "state.md", root / "experiments" / "ledger.tsv"
    return st.exists() and led.exists() and led.stat().st_mtime > st.stat().st_mtime and len(ledger_rows(root)) > 0
