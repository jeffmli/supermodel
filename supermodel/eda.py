"""Helpers behind eda/_template.ipynb.

Before freeze: schema and structure only, on the full source.
After freeze: dev rows only (never the holdout), including target relationships
and leakage flags.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import nbformat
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


# ---------------------------------------------------------------- notebook template
CELLS = [
    ("markdown", "# {title}\n\nQuestion: {question}\n\nBefore freeze this notebook shows schema and structure only. "
                 "After freeze it uses dev rows only. Never load the holdout."),
    ("code", "from supermodel import eda\nimport json\nctx = eda.load('..')\nprint('frozen:', ctx.frozen)"),
    ("code", "print(eda.schema(ctx))"),
    ("code", "if ctx.frozen:\n    display(eda.missingness(ctx))"),
    ("code", "if ctx.frozen:\n    display(eda.target_distribution(ctx))"),
    ("code", "if ctx.frozen:\n    display(eda.univariate(ctx))"),
    ("code", "if ctx.frozen:\n    display(eda.feature_target(ctx))"),
    ("code", "flags = eda.leak_flags(ctx) if ctx.frozen else []\nprint('LEAK_FLAGS: ' + json.dumps(flags))"),
    ("code", "if ctx.frozen:\n    drift = eda.fold_drift(ctx)\n    if drift is not None:\n        display(drift)"),
]


def make_notebook(question: str, title: str = "EDA") -> nbformat.NotebookNode:
    nb = nbformat.v4.new_notebook()
    for kind, src in CELLS:
        src = src.format(title=title, question=question)
        nb.cells.append(nbformat.v4.new_markdown_cell(src) if kind == "markdown" else nbformat.v4.new_code_cell(src))
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    return nb


def write_notebook(path: Path, question: str, title: str = "EDA") -> Path:
    path = Path(path)
    nbformat.write(make_notebook(question, title), str(path))
    return path


# Kind-neutral notebook (custom kind): no target, no folds, no leakage helpers.
GENERIC_CELLS = [
    ("markdown", "# {title}\n\nQuestion: {question}\n\nMethods see only the dev cases' inputs "
                 "(eval/cases/dev/inputs) or data.source; the evaluator also reads eval/cases/dev/answers. "
                 "Never look for the holdout cases."),
    ("code", "from pathlib import Path\nimport yaml\n"
             "root = Path('..').resolve()\n"
             "cfg = yaml.safe_load((root / 'supermodel.yaml').read_text())\n"
             "dev = root / 'eval' / 'cases' / 'dev' / 'inputs'\n"
             "cases = sorted(p.name for p in dev.iterdir() if not p.name.startswith('.')) if dev.is_dir() else []\n"
             "print(f'{{len(cases)}} dev cases in eval/cases/dev/inputs:', cases[:20])\n"
             "src = (cfg.get('data') or {{}}).get('source')\n"
             "data = None\n"
             "if src:\n"
             "    p = Path(src) if Path(src).is_absolute() else root / src\n"
             "    if p.is_file():\n"
             "        from supermodel.profile import read_source\n"
             "        data = read_source(p)\n"
             "        print(data.head())\n"
             "    elif p.is_dir():\n"
             "        print('data.source files:', sorted(x.name for x in p.iterdir())[:20])\n"
             "    else:\n"
             "        print(f'data.source {{src}} not found')"),
]


def write_generic_notebook(path: Path, question: str, title: str = "EDA") -> Path:
    """A kind-neutral EDA notebook: the question, then a cell listing the dev cases and
    loading data.source when the config sets one."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    nb = nbformat.v4.new_notebook()
    for kind, src in GENERIC_CELLS:
        src = src.format(title=title, question=question)
        nb.cells.append(nbformat.v4.new_markdown_cell(src) if kind == "markdown" else nbformat.v4.new_code_cell(src))
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nb.metadata["supermodel"] = {"generic": True}
    nbformat.write(nb, str(path))
    return path


def new_eda(root: Path, question: str) -> Path:
    """/eda: copy the template to eda/YYYY-MM-DD-<slug>.ipynb with the question in the first cell."""
    from supermodel.experiments import slugify
    from supermodel.util import today
    root = Path(root)
    nb = nbformat.read(str(root / "eda" / "_template.ipynb"), as_version=4)
    first = GENERIC_CELLS[0][1] if (nb.metadata.get("supermodel") or {}).get("generic") else CELLS[0][1]
    nb.cells[0].source = first.format(title=question, question=question)
    out = root / "eda" / f"{today()}-{slugify(question)}.ipynb"
    nbformat.write(nb, str(out))
    return out


def run_notebook(path: Path, timeout: int = 300) -> nbformat.NotebookNode:
    from nbclient import NotebookClient
    nb = nbformat.read(str(path), as_version=4)
    NotebookClient(nb, timeout=timeout, kernel_name="python3",
                   resources={"metadata": {"path": str(Path(path).parent)}}).execute()
    return nb


def notebook_leak_flags(nb) -> list[dict]:
    for cell in nb.cells:
        for out in cell.get("outputs", []):
            text = out.get("text", "")
            for line in text.splitlines():
                if line.startswith("LEAK_FLAGS: "):
                    return json.loads(line[len("LEAK_FLAGS: "):])
    raise ValueError("notebook produced no LEAK_FLAGS line")
