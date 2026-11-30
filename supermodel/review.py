"""Where the code lives: a Markdown file tree with clickable links, printed after a run,
a backtest or an EDA render so the modeler can open the exact files behind a result.

Paths are absolute so the links work from the terminal, the IDE and Claude's replies.
Nothing here imports project code; registered components are found by reading source."""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

import yaml

_DECORATOR = re.compile(r"^\s*@register_(\w+)\s*(?:\(\s*(?:name\s*=\s*)?([\"'])([^\"']+)\2)?")
_DEF = re.compile(r"^\s*(?:async\s+)?(?:def|class)\s+(\w+)")
_UTILS_IMPORT = re.compile(r"^\s*(?:from\s+utils(?:\.([\w.]+))?\s+import\s+([\w, ]+)|import\s+utils\.([\w.]+))", re.M)

EXPERIMENT_FILES = (("hypothesis.md", "hypothesis and expected effect"),
                    ("config.yaml", "model configuration: which components and parameters"),
                    ("protocol.yaml", "dataset and evaluation design at creation"),
                    ("notes.md", "what happened and why"),
                    ("results.json", "runner scores"),
                    ("run.log", "runner and training output"))


def _link(root: Path, rel: str, line: int | None = None) -> str:
    path = (root / rel).resolve()
    label = Path(rel).name + (f":{line}" if line else "")
    return f"[{label}]({path}{f'#L{line}' if line else ''})"


def _git(root: Path, *args: str) -> str:
    r = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True)
    return r.stdout if r.returncode == 0 else ""


def registered_components(root: Path) -> dict[tuple[str, str], tuple[str, int]]:
    """(kind, name) -> (path relative to root, line of the decorator) for modeling/."""
    out: dict = {}
    for path in sorted((Path(root) / "modeling").rglob("*.py")):
        rel = path.relative_to(root).as_posix()
        if "/tests/" in f"/{rel}" or path.name == "registry.py":
            continue
        try:
            lines = path.read_text().splitlines()
        except (OSError, UnicodeDecodeError):
            continue
        for i, text in enumerate(lines):
            m = _DECORATOR.match(text)
            if not m:
                continue
            name = m.group(3)
            if name is None:  # bare @register_step: the function or class name is the name
                name = next((d.group(1) for d in map(_DEF.match, lines[i + 1:i + 6]) if d), None)
            if name:
                out.setdefault((m.group(1), name), (rel, i + 1))
    return out


def _named(value, kind: str) -> list[tuple[str, str]]:
    if isinstance(value, str):
        return [(kind, value)]
    if isinstance(value, dict) and isinstance(value.get("name"), str):
        return [(kind, value["name"])]
    return []


def components_used(exp_cfg: dict) -> list[tuple[str, str]]:
    """(kind, name) pairs an experiment config selects, in pipeline order."""
    used: list = []
    for step in exp_cfg.get("steps") or []:
        used += _named(step, "step")
    used += _named(exp_cfg.get("estimator"), "estimator")
    if "estimator" in exp_cfg:
        used += _named(exp_cfg.get("model_class") or "tabular", "model_class")
    used += _named(exp_cfg.get("method"), "method")
    return list(dict.fromkeys(used))


def _changed(root: Path, commit: str | None, exp_name: str) -> tuple[set[str], set[str]]:
    """Code files changed in this run's commit, and code files with uncommitted edits."""
    committed: set[str] = set()
    if commit and _git(root, "log", "-1", "--format=%s", commit).startswith(exp_name):
        committed = set(_git(root, "show", "--name-only", "--format=", commit).split())
    dirty = {line[3:].strip('"') for line in _git(root, "status", "--porcelain", "-uall", "--", "modeling", "utils")
             .splitlines()}
    return committed, dirty


def _tree(root: Path, entries: list[tuple[str, int | None, str]]) -> list[str]:
    """Markdown nested list grouped by folder; each file is a link."""
    folders: dict[str, list] = {}
    for rel, line, note in entries:
        folders.setdefault(str(Path(rel).parent.as_posix()) + "/", []).append((rel, line, note))
    out = []
    for folder, files in folders.items():
        out.append(f"- `{folder}`")
        for rel, line, note in files:
            out.append(f"  - {_link(root, rel, line)}" + (f" — {note}" if note else ""))
    return out


def code_entries(root: Path, exp_cfg: dict, committed: set[str] = frozenset(),
                 dirty: set[str] = frozenset()) -> list[tuple[str, int | None, str]]:
    registry = registered_components(root)
    entries, seen = [], set()
    for kind, name in components_used(exp_cfg):
        hit = registry.get((kind, name))
        if not hit:
            continue
        rel, line = hit
        tags = [f"{kind.replace('_', ' ')} `{name}`"]
        tags += ["changed in this run"] if rel in committed else []
        tags += ["uncommitted edits"] if rel in dirty else []
        entries.append((rel, line, ", ".join(tags)))
        seen.add(rel)
    for rel in sorted((committed | dirty) - seen):
        if rel.startswith(("modeling/", "utils/")) and rel.endswith(".py") and (root / rel).exists():
            entries.append((rel, None, "changed in this run" if rel in committed else "uncommitted edits"))
    return entries


def for_experiment(root: Path, exp_dir: Path, *, commit: str | None = None,
                   extra: list[tuple[str, int | None, str]] = (), heading: str | None = None) -> str:
    root = Path(root).resolve()
    exp_dir = Path(exp_dir).resolve()
    exp_cfg = yaml.safe_load((exp_dir / "config.yaml").read_text()) or {}
    rel_dir = exp_dir.relative_to(root).as_posix()
    entries = [(f"{rel_dir}/{f}", None, note) for f, note in EXPERIMENT_FILES if (exp_dir / f).exists()]
    entries += list(extra)
    committed, dirty = _changed(root, commit, exp_dir.name)
    code = code_entries(root, exp_cfg, committed, dirty)
    head = [heading, ""] if heading else [f"## Review {exp_dir.name.split('-')[0]}: where the code lives", "",
                                          f"Project: `{root}`", ""]
    lines = [*head, "Record and results:", *_tree(root, entries)]
    lines += ["", "Code the run executed (line numbers point at each component):", *_tree(root, code)] if code else \
        ["", "No registered component in modeling/ matched this config; check config.yaml."]
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------ run card
def _num(x) -> float | None:
    try:
        return None if x in (None, "") else float(x)
    except (TypeError, ValueError):
        return None


def _short(v) -> str:
    """A fold-range end as the runner recorded it, without a midnight time."""
    s = str(v)
    for tail in (" 00:00:00", "T00:00:00"):
        if s.endswith(tail):
            s = s[: -len(tail)]
    return s


def _rows(n) -> str:
    return f"{int(n):,}" if isinstance(n, (int, float)) else "?"


def _verdict(res: dict, best: dict | None, band: float | None, k: float) -> str:
    """One plain sentence: how the run compares with the best run, and whether the gap is beyond noise.
    Reads the old labels (keep / discard / inconclusive) too, for runs from older runners."""
    status, d = res.get("status"), _num(res.get("delta_vs_best"))
    status = {"keep": "better", "discard": "worse", "inconclusive": "within_noise"}.get(status, status)
    if status == "crash":
        return f"**Crashed:** {res.get('error') or 'see run.log'}. No score was recorded."
    if d is None or best is None:
        return (f"First scored run on eval v{res.get('eval_version')}: it is the reference "
                "later runs are compared with.")
    ref = f"the best run {best['id']} ({_num(best.get('metric')):.4f})" if _num(best.get("metric")) is not None \
        else f"the best run {best['id']}"
    noise = res.get("noise") or {}
    how = {"paired": f", from the fold-by-fold differences over {noise.get('n_units')} folds or cases",
           "spread": f", {k:g} × this run's sd", "none": ", min_sd only: no noise estimate"}.get(noise.get("method"),
                                                                                              f", {k:g} × sd")
    band_txt = "" if band is None else f" the noise band of ±{band:.4f}{how}"
    word = "better" if d > 0 else "worse"
    if status == "better" and band is not None and abs(d) <= band:  # an old simplification keep
        return f"Within{band_txt} of {ref}; recorded as kept because it is a simplification."
    if status == "better":
        return f"{d:.4f} better than {ref}, beyond{band_txt}. {res['id']} is the new best."
    if status == "worse":
        return f"{abs(d):.4f} worse than {ref}, beyond{band_txt}."
    simpler = " It is a simplification, so prefer it if the extra complexity isn't worth the difference." \
        if res.get("simplification") else ""
    return f"{abs(d):.4f} {word} than {ref}, inside{band_txt}. Within noise: not an improvement.{simpler}"


def _next_step(res: dict, best: dict | None, champ_id: str) -> str:
    """One line on what to do now, so the run card is enough without rereading the ledger or decisions."""
    eid = res.get("id") or "?"
    status = {"keep": "better", "discard": "worse", "inconclusive": "within_noise"}.get(res.get("status"),
                                                                                       res.get("status"))
    ref = (best or {}).get("id")
    note = f" Then write 2-5 lines in {res.get('experiment') or eid}/notes.md: what happened and why you think so."
    if status == "crash":
        return (f"**Next:** fix the cause shown above (details in run.log) and run the fix as a new experiment; "
                f"{eid}'s row stays as the record of the crash.")
    if status == "first" or (status == "better" and ref is None):
        return f"**Next:** {eid} is the reference; change one thing against it (parent {eid})." + note
    if status == "better":
        crown = "" if champ_id else " There is no champion yet; crowning is the modeler's call."
        return f"**Next:** build on {eid} (use it as the parent).{crown}" + note
    if status == "worse":
        return f"**Next:** drop this change; keep {ref} as the parent of the next experiment." + note
    if status == "within_noise":
        simpler = " Prefer it only if it's simpler." if res.get("simplification") else ""
        return (f"**Next:** treat it as no change: report it as within noise, not as an improvement, and keep "
                f"{ref} as the parent.{simpler}" + note)
    return "**Next:** see `supermodel status`." + note


def _fold_table(folds: list[dict]) -> list[str]:
    if not folds or not all(isinstance(f, dict) and "n_train" in f for f in folds):
        return []
    ranges = any("train_range" in f for f in folds)
    head = "| fold | train rows | validation rows |" + (" train range | validation range |" if ranges else "") \
        + " fit time |"
    out = [head, "|" + "---|" * (head.count("|") - 1)]
    for f in folds:
        cells = [str(f.get("fold", "")), _rows(f.get("n_train")), _rows(f.get("n_val"))]
        if ranges:
            cells += [" → ".join(_short(v) for v in f.get(key) or ["", ""]) for key in ("train_range", "val_range")]
        fit = _num(f.get("fit_s"))
        cells.append("" if fit is None else f"{fit:.1f} s")
        out.append("| " + " | ".join(cells) + " |")
    return out


def run_card(root: Path, exp_dir: Path) -> str:
    """What `supermodel run` prints: the result in plain words, the folds it trained on, and links
    to everything about the experiment. Built from results.json, the ledger and the config, so it
    reads the same for every project whatever version of runner/run.py produced the run."""
    import csv
    import json

    from supermodel import config as C

    root, exp_dir = Path(root).resolve(), Path(exp_dir).resolve()
    res = json.loads((exp_dir / "results.json").read_text())
    eid = res.get("id") or exp_dir.name.split("-")[0]
    ledger = root / "experiments" / "ledger.tsv"
    rows = list(csv.DictReader(ledger.open(newline=""), delimiter="\t")) if ledger.exists() else []
    try:
        cfg = C.load(root, complete=False)
    except Exception:  # noqa: BLE001 - the card never fails over a config problem
        try:
            cfg = C.parse(C.read_text(root))
        except Exception:  # noqa: BLE001
            cfg = {}
    keep = cfg.get("keep_rule") or {}
    k = _num(keep.get("k")) or 1.0
    prim = (res.get("metric") or {}).get("primary") or {}
    sd = _num(prim.get("std"))
    band = _num((res.get("noise") or {}).get("band"))
    if band is None and prim:  # runs from older runners: their band was k x the run's own sd
        band = k * max(sd or 0.0, _num(keep.get("min_sd")) or 0.0)
    try:
        direction = C.direction(cfg)
    except Exception:  # noqa: BLE001
        direction = None
    best = next((r for r in rows if r["id"] == res.get("best_at_run")), None)
    folds = res.get("folds") or []

    status = res.get("status") or "?"
    lines = [f"## {eid} · {status}", ""]
    if prim:
        better = {"lower": " (lower is better)", "higher": " (higher is better)"}.get(direction, "")
        spread = f" ± {sd:.4f}" if sd is not None else ""
        lines += [f"**{prim.get('name')} {prim['value']:.4f}{spread}**{better}", ""]
    lines += [_verdict(res, best, band, k)]

    paired = res.get("paired_vs_best") or {}
    per = paired.get("per_fold_delta") or []
    if per:
        worse = sum(per) < 0
        n = sum((d < 0) if worse else (d > 0) for d in per)
        lines += [f"Fold by fold against {paired.get('against')}: {'worse' if worse else 'better'} on {n} of "
                  f"{len(per)} folds."]
    champ_path = root / "champion" / "champion.json"
    champ = json.loads(champ_path.read_text()) if champ_path.exists() else None
    dc = _num(res.get("delta_vs_champion"))
    champ_id = (champ or {}).get("experiment", "").split("-")[0]
    if dc is not None and champ_id and champ_id != (best or {}).get("id"):
        lines += [f"Against the champion {champ_id}: {abs(dc):.4f} {'better' if dc > 0 else 'worse'}."]
    train = (((res.get("metric") or {}).get("train") or {}).get(prim.get("name")) or {}).get("value") if prim else None
    if train is not None:
        gap = _num((res.get("metric") or {}).get("overfit_gap"))
        lines += [f"Train {train:.4f} against validation {prim['value']:.4f}"
                  + ("" if gap is None else f": gap {gap:+.4f} (larger means more overfitting)") + "."]
    if status in ("better", "keep") and champ_id and champ_id != eid:
        lines += [f"{eid} is the new best but not the champion ({champ_id}); crowning is the modeler's call: "
                  f"`supermodel crown {eid} --reason \"...\"`."]
    lines += [_next_step(res, best, champ_id)]

    facts = [f"eval v{res.get('eval_version')}"]
    facts += [f"{len(folds)} fold{'s' * (len(folds) != 1)}"] if folds else []
    facts += [f"model `{res['model']}`"] if res.get("model") else []
    facts += [f"commit `{res['commit']}`"] if res.get("commit") else []
    facts += [f"{res['runtime_s']:g} s"] if isinstance(res.get("runtime_s"), (int, float)) else []
    lines += ["", " · ".join(facts)]
    table = _fold_table(folds)
    if table:
        lines += ["", *table]

    rel_dir = exp_dir.relative_to(root).as_posix()
    extra = []
    if (exp_dir / "artifacts").is_dir():
        extra.append((f"{rel_dir}/artifacts", None, "fitted fold models and out-of-fold predictions"))
    if (exp_dir / "backtests").is_dir():
        extra.append((f"{rel_dir}/backtests", None, "links to this experiment's backtests"))
    line = next((i + 2 for i, r in enumerate(rows) if r["id"] == eid), None)
    if line:
        extra.append(("experiments/ledger.tsv", line, f"{eid}'s ledger row"))
    if (root / "champion" / "model_card.md").exists():
        extra.append(("champion/model_card.md", None, f"current champion {champ_id}".rstrip()))
    lines += ["", for_experiment(root, exp_dir, commit=res.get("commit"), extra=extra,
                                 heading="### Where everything lives").rstrip("\n")]
    return "\n".join(lines) + "\n"


def for_notebook(root: Path, notebook: Path, html: Path | None = None) -> str:
    root = Path(root).resolve()
    nb = Path(notebook).resolve()
    entries = [(nb.relative_to(root).as_posix(), None, "notebook source: every cell's code")]
    if html and Path(html).exists():
        entries.append((Path(html).resolve().relative_to(root).as_posix(), None, "rendered output (open in a browser)"))
    helpers = []
    for m in _UTILS_IMPORT.finditer(nb.read_text()):
        mod = m.group(1) or m.group(3)
        names = [mod] if mod else [n.strip() for n in (m.group(2) or "").split(",")]
        for name in names:
            for cand in (f"utils/{name.replace('.', '/')}.py", f"utils/{name.replace('.', '/')}/__init__.py"):
                if (root / cand).exists() and cand not in helpers:
                    helpers.append(cand)
    lines = [f"## Review {nb.stem}: where the code lives", "", f"Project: `{root}`", "", *_tree(root, entries)]
    if helpers:
        lines += ["", "Helpers the notebook imports:", *_tree(root, [(h, None, "") for h in helpers])]
    return "\n".join(lines) + "\n"
