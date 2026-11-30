"""Helpers behind the EDA notebooks (marimo .py files in eda/).

Before freeze: schema and structure only, on the full source.
After freeze: dev rows only (never the holdout), including target relationships
and leakage flags.
"""
from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from supermodel import config as C
from supermodel.profile import read_source, render_profile, schema_profile

LEAK_AUC = 0.97
LEAK_CORR = 0.9


@dataclass
class Context:
    root: Path
    cfg: dict
    frozen: bool
    df: pd.DataFrame | None  # dev rows after freeze, None before


def load(root=None) -> Context:
    root = Path(root or Path.cwd())
    if not (root / "supermodel.yaml").exists() and (root.parent / "supermodel.yaml").exists():
        root = root.parent
    cfg = C.parse(C.read_text(root))
    frozen = (root / "eval" / "manifest.json").exists()
    df = pd.read_parquet(root / "eval" / "splits" / "dev.parquet") if frozen else None
    return Context(root, cfg, frozen, df)


def schema(ctx: Context) -> str:
    src = C.parse(C.read_text(ctx.root))["data"]["source"]
    p = Path(src) if Path(src).is_absolute() else ctx.root / src
    return render_profile(schema_profile(p, ctx.cfg["task"]["target"])) if not ctx.frozen else \
        render_profile({"source": "eval/splits/dev.parquet (dev rows only)", "n_rows": len(ctx.df),
                        "n_columns": ctx.df.shape[1], "repeated_entities": [],
                        "columns": [{"name": c, "dtype": str(ctx.df[c].dtype), "n_unique": int(ctx.df[c].nunique()),
                                     "missing_frac": round(float(ctx.df[c].isna().mean()), 4)} for c in ctx.df.columns]})


def _features(ctx: Context) -> list[str]:
    return C.feature_columns([c for c in ctx.df.columns if c != "fold"], ctx.cfg)


def missingness(ctx: Context) -> pd.DataFrame:
    t = ctx.cfg["task"]["target"]
    rows = []
    for c in _features(ctx):
        m = ctx.df[c].isna()
        if m.any():
            y = pd.to_numeric(ctx.df[t], errors="coerce") if ctx.cfg["task"]["type"] != "classification" \
                else pd.Series(pd.factorize(ctx.df[t], sort=True)[0], index=ctx.df.index)
            rows.append({"column": c, "missing_frac": float(m.mean()),
                         "target_mean_missing": float(y[m].mean()), "target_mean_present": float(y[~m].mean())})
    return pd.DataFrame(rows)


def target_distribution(ctx: Context) -> pd.Series | pd.DataFrame:
    y = ctx.df[ctx.cfg["task"]["target"]]
    if ctx.cfg["task"]["type"] == "classification":
        return y.value_counts(normalize=True).sort_index()
    return y.describe(percentiles=[0.01, 0.25, 0.5, 0.75, 0.99])


def univariate(ctx: Context) -> pd.DataFrame:
    rows = []
    for c in _features(ctx):
        s = ctx.df[c]
        r = {"column": c, "dtype": str(s.dtype), "n_unique": int(s.nunique())}
        if pd.api.types.is_numeric_dtype(s):
            r.update({"mean": float(s.mean()), "std": float(s.std()), "min": float(s.min()), "max": float(s.max())})
        rows.append(r)
    return pd.DataFrame(rows)


def _auc(y01: np.ndarray, x: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score
    m = ~np.isnan(x)
    if m.sum() < 10 or len(np.unique(y01[m])) < 2:
        return 0.5
    a = roc_auc_score(y01[m], x[m])
    return max(a, 1 - a)


def feature_target(ctx: Context, top: int = 15) -> pd.DataFrame:
    t = ctx.cfg["task"]["target"]
    task = ctx.cfg["task"]["type"]
    y = ctx.df[t]
    rows = []
    for c in _features(ctx):
        s = ctx.df[c]
        if not pd.api.types.is_numeric_dtype(s):
            s = pd.Series(pd.factorize(s.astype(str))[0], index=s.index).astype(float)
        x = s.to_numpy(dtype=float)
        if task == "classification" and y.nunique() == 2:
            score = _auc(pd.factorize(y, sort=True)[0], x)
            rows.append({"column": c, "single_feature_auc": score})
        else:
            corr = pd.Series(x).corr(pd.Series(pd.to_numeric(y, errors="coerce").to_numpy()), method="spearman")
            rows.append({"column": c, "abs_spearman": abs(float(corr)) if pd.notna(corr) else 0.0})
    df = pd.DataFrame(rows)
    key = "single_feature_auc" if "single_feature_auc" in df.columns else "abs_spearman"
    return df.sort_values(key, ascending=False).head(top).reset_index(drop=True)


def leak_flags(ctx: Context) -> list[dict]:
    """Columns near-perfectly predictive of the target on their own, plus IDs or
    timestamps that encode the label."""
    flags = []
    ft = feature_target(ctx, top=10_000)
    for _, r in ft.iterrows():
        if "single_feature_auc" in r and r.get("single_feature_auc", 0) >= LEAK_AUC:
            flags.append({"column": r["column"], "why": f"single-feature AUC {r['single_feature_auc']:.3f}"})
        elif "abs_spearman" in r and r.get("abs_spearman", 0) >= LEAK_CORR:
            flags.append({"column": r["column"], "why": f"|spearman| {r['abs_spearman']:.3f} with the target"})
    t = ctx.cfg["task"]["target"]
    if ctx.cfg["task"]["type"] == "classification":
        y01 = pd.factorize(ctx.df[t], sort=True)[0]
        for c in [m for m in C.meta_columns(ctx.cfg) if m in ctx.df.columns and m != "row_id"]:
            s = ctx.df[c]
            x = (s.astype("int64") if pd.api.types.is_datetime64_any_dtype(s) else
                 pd.Series(pd.factorize(s.astype(str), sort=True)[0])).to_numpy(dtype=float)
            if _auc(y01, x) >= LEAK_AUC:
                flags.append({"column": c, "why": "ID/timestamp ordering encodes the label"})
    return flags


def fold_drift(ctx: Context) -> pd.DataFrame | None:
    s = ctx.cfg.get("split") or {}
    if s.get("policy") != "time":
        return None
    t = ctx.cfg["task"]["target"]
    d = ctx.df[ctx.df["fold"] >= 0]
    return d.groupby("fold")[t].agg(["count", "mean", "std"])


# ---------------------------------------------------------------- notebooks (marimo)
# Notebooks are marimo .py files: plain Python that diffs cleanly, runs as a script
# (`python eda/x.py`), and renders to a static eda/x.html you can open with a click
# (`supermodel eda --render eda/x.py`). `marimo edit eda/x.py` opens one interactively.
# A code cell's last expression is its displayed output.
GENERIC_MARKER = "# supermodel-notebook: generic"
TRIPLE = '"' * 3

CELLS = [
    ("markdown", "# {title}\n\nQuestion: {question}\n\nBefore freeze this notebook shows schema and structure only. "
                 "After freeze it uses dev rows only. Never load the holdout."),
    ("code", "from supermodel import eda\nimport json\nctx = eda.load(mo.notebook_dir().parent)\n"
             "print('frozen:', ctx.frozen)"),
    ("code", "print(eda.schema(ctx))"),
    ("code", "eda.missingness(ctx) if ctx.frozen else None"),
    ("code", "eda.target_distribution(ctx) if ctx.frozen else None"),
    ("code", "eda.univariate(ctx) if ctx.frozen else None"),
    ("code", "eda.feature_target(ctx) if ctx.frozen else None"),
    ("code", "flags = eda.leak_flags(ctx) if ctx.frozen else []\nprint('LEAK_FLAGS: ' + json.dumps(flags))\nflags"),
    ("code", "eda.fold_drift(ctx) if ctx.frozen else None"),
]

# Kind-neutral notebook (custom kind): no target, no folds, no leakage helpers.
GENERIC_CELLS = [
    ("markdown", "# {title}\n\nQuestion: {question}\n\nMethods see only the dev cases' inputs "
                 "(eval/cases/dev/inputs) or data.source; the evaluator also reads eval/cases/dev/answers. "
                 "Never look for the holdout cases."),
    ("code", "from pathlib import Path\nimport yaml\n"
             "root = mo.notebook_dir().parent\n"
             "cfg = yaml.safe_load((root / 'supermodel.yaml').read_text())\n"
             "dev = root / 'eval' / 'cases' / 'dev' / 'inputs'\n"
             "cases = sorted(p.name for p in dev.iterdir() if not p.name.startswith('.')) if dev.is_dir() else []\n"
             "print(f'{{len(cases)}} dev cases in eval/cases/dev/inputs:', cases[:20])"),
    ("code", "src = (cfg.get('data') or {{}}).get('source')\n"
             "data = None\n"
             "if src:\n"
             "    _p = Path(src) if Path(src).is_absolute() else root / src\n"
             "    if _p.is_file():\n"
             "        from supermodel.profile import read_source\n"
             "        data = read_source(_p)\n"
             "    elif _p.is_dir():\n"
             "        print('data.source files:', sorted(x.name for x in _p.iterdir())[:20])\n"
             "    else:\n"
             "        print(f'data.source {{src}} not found')\n"
             "data.head(20) if data is not None else None"),
]


def _indent(src: str) -> str:
    return "\n".join(("    " + line) if line.strip() else "" for line in src.splitlines())


def notebook_source(cells: list[tuple[str, str]], title: str, question: str, generic: bool = False) -> str:
    """Render cells as a marimo notebook file."""
    import marimo
    parts = [GENERIC_MARKER + "\n" if generic else "", "import marimo\n\n",
             f'__generated_with = "{marimo.__version__}"\napp = marimo.App(width="medium")\n\n\n',
             "@app.cell\ndef _():\n    import marimo as mo\n    return\n\n\n"]
    for kind, src in cells:
        src = src.format(title=title, question=question)
        if kind == "markdown":
            body = "mo.md(r" + TRIPLE + "\n" + src.replace(TRIPLE, "'''") + "\n" + TRIPLE + ")"
        else:
            body = src
        parts.append(f"@app.cell\ndef _():\n{_indent(body)}\n    return\n\n\n")
    parts.append('if __name__ == "__main__":\n    app.run()\n')
    return "".join(parts)


def write_notebook(path: Path, question: str, title: str = "EDA") -> Path:
    """The supervised EDA notebook: schema before freeze; dev-row analysis and leak flags after."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(notebook_source(CELLS, title, question))
    return path


def write_generic_notebook(path: Path, question: str, title: str = "EDA") -> Path:
    """A kind-neutral EDA notebook: the question, the dev cases, and data.source when the config sets one."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(notebook_source(GENERIC_CELLS, title, question, generic=True))
    return path


def new_eda(root: Path, question: str) -> Path:
    """/eda: write eda/YYYY-MM-DD-<slug>.py in the project's notebook style, titled with the question."""
    from supermodel.experiments import slugify
    from supermodel.util import today
    root = Path(root)
    template = root / "eda" / "_template.py"
    generic = template.exists() and template.read_text().startswith(GENERIC_MARKER)
    source = notebook_source(GENERIC_CELLS if generic else CELLS, question, question, generic=generic)
    template.parent.mkdir(parents=True, exist_ok=True)
    stem = f"{today()}-{slugify(question)}"
    from itertools import count
    for number in count(1):
        suffix = "" if number == 1 else f"-{number}"
        out = template.parent / f"{stem}{suffix}.py"
        if out.with_suffix(".html").exists():
            continue
        try:
            stream = out.open("x")
        except FileExistsError:
            continue
        with stream:
            stream.write(source)
        return out


def render(path: Path, timeout: int = 300) -> Path:
    """Run the notebook and write a static <name>.html next to it with every output included.
    Open it in a browser; no server needed."""
    path = Path(path).resolve()
    html = path.with_suffix(".html")
    r = subprocess.run([sys.executable, "-m", "marimo", "export", "html", str(path), "-o", str(html)],
                       capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0 or not html.exists():
        raise RuntimeError(f"rendering {path.name} failed:\n{r.stdout}\n{r.stderr}")
    return html


def _html_text(fragment: str) -> str:
    import html as H
    import re
    t = re.sub(r"<(script|style)\b.*?</\1>", " ", fragment, flags=re.S | re.I)
    t = re.sub(r"<br\s*/?>|</(p|div|li|h\d|tr|span class=\"paragraph\")>", "\n", t, flags=re.I)
    t = H.unescape(re.sub(r"<[^>]+>", " ", t))
    return "\n".join(" ".join(line.split()) for line in t.splitlines() if line.strip())


def _table_text(fragment: str, n_rows: int = 5) -> str | None:
    """A marimo table's rows (its data-data attribute holds them as JSON)."""
    import html as H
    import re
    m = re.search(r"data-data='([^']*)'", fragment)
    if not m:
        return None
    try:
        raw = json.loads(H.unescape(m.group(1)))
        rows = json.loads(raw) if isinstance(raw, str) else raw
    except ValueError:
        return None
    if not isinstance(rows, list) or not rows:
        return "table: 0 rows"
    try:
        frame = pd.DataFrame(rows)
    except ValueError:
        return f"table: {len(rows)} rows"
    shown = frame.head(n_rows).to_string(index=False, max_colwidth=24)
    return f"table: {len(frame)} rows x {frame.shape[1]} columns" + (", first rows:" if len(frame) else "") + "\n" + shown


def _output_text(mime: str, value) -> str:
    import re
    v = value if isinstance(value, str) else json.dumps(value)
    if mime.startswith("image/"):
        return "[image]"
    if mime in ("text/html", "text/markdown"):
        charts = re.findall(r"<svg\b", v, flags=re.I) + re.findall(r"<img\b", v, flags=re.I)
        table = _table_text(v) if "marimo-table" in v or "marimo-dataframe" in v else None
        text = _html_text(re.sub(r"<svg\b.*?</svg>", " [chart] ", v, flags=re.S | re.I))
        if table:
            return table
        if charts and not text.replace("[chart]", "").strip():
            return f"[{len(charts)} chart(s)]"
        return text
    if mime == "application/json":
        return "" if v in ("[]", "{}", "null") else v
    return v


def summarize_html(html_path: Path, per_cell: int = 600, limit: int = 6000) -> str:
    """What each cell printed and displayed, as text, read from the static export (no re-run): its stdout
    and stderr, markdown and HTML as plain text, tables as a row count plus the first rows, charts as
    [chart] with their titles. Lets the agent check a render without opening the page or its images."""
    import re
    try:
        h = Path(html_path).read_text()
        m = re.search(r'"session"\s*:\s*', h)
        session, _ = json.JSONDecoder().raw_decode(h[m.end():]) if m else ({}, 0)
    except (OSError, ValueError):
        return ""
    out, n = [], 0
    for cell in session.get("cells") or []:
        n += 1
        bits = []
        for c in cell.get("console") or []:
            t = str(c.get("text") or "").strip()
            if t:
                bits.append(("stderr: " if c.get("name") == "stderr" else "") + t)
        for o in cell.get("outputs") or []:
            if o.get("type") == "error":
                bits.append(f"ERROR: {o.get('ename') or ''} {o.get('evalue') or ''}".strip())
            for mime, value in (o.get("data") or {}).items():
                t = _output_text(mime, value).strip()
                if t:
                    bits.append(t)
        if bits:
            text = "\n".join(bits)
            if len(text) > per_cell:
                text = text[:per_cell].rstrip() + " ..."
            out.append(f"[cell {n}]\n" + text)
    body = "\n".join(out)
    if len(body) > limit:
        body = body[:limit].rstrip() + f"\n... (cut; open {Path(html_path).name} for the rest)"
    return body


def run_notebook(path: Path, timeout: int = 300) -> str:
    """Run the notebook as a script and return what it printed. A failing cell raises."""
    r = subprocess.run([sys.executable, str(Path(path).resolve())], capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError(f"notebook {Path(path).name} failed:\n{r.stdout}\n{r.stderr}")
    return r.stdout


def notebook_leak_flags(output: str) -> list[dict]:
    for line in output.splitlines():
        if line.startswith("LEAK_FLAGS: "):
            return json.loads(line[len("LEAK_FLAGS: "):])
    raise ValueError("notebook produced no LEAK_FLAGS line")
