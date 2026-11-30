"""`supermodel look "<question>" --code '<python>'`: a quick answer from dev data, without a notebook.

For a count, a rate or a value range, a notebook is overhead. `look` runs a snippet with the allowed data
already loaded and prints the result (the value of the last line, like a notebook cell), capped so it
can't flood the agent's context. It loads only what the data-access rules allow:

  supervised, after freeze: `df` = eval/splits/dev.parquet (dev rows with their fold; the holdout is not
    in it and is never loaded). Before freeze it refuses: use `supermodel profile` for schema.
  custom: `cases` = eval/cases/dev (inputs/ and answers/), `inputs` = its inputs/, and `df` when
    data.source is a CSV or Parquet file.

Anything with a plot, or worth rereading, belongs in a notebook: `supermodel eda "<question>"`.
"""
from __future__ import annotations

import ast
import contextlib
import io
from pathlib import Path

MAX_CHARS = 4000


class LookRefused(RuntimeError):
    pass


def namespace(root: Path) -> dict:
    import numpy as np
    import pandas as pd

    from supermodel import config as C
    root = Path(root)
    cfg = C.parse(C.read_text(root))
    kind = C.kind_name(cfg)
    ns = {"pd": pd, "np": np, "root": root}
    if kind == "supervised":
        dev = root / "eval" / "splits" / "dev.parquet"
        if not (root / "eval" / "manifest.json").exists() or not dev.exists():
            raise LookRefused("before freeze, look only at schema and structure: `supermodel profile <data file>`. "
                              "After freeze, `look` runs on the dev rows.")
        ns["df"] = pd.read_parquet(dev)
        ns["target"] = (cfg.get("task") or {}).get("target")
    elif kind == "custom":
        cases = root / "eval" / "cases" / "dev"
        ns["cases"], ns["inputs"] = cases, cases / "inputs"
        src = (cfg.get("data") or {}).get("source")
        p = (root / src) if src and not Path(src).is_absolute() else Path(src) if src else None
        if p is not None and p.is_file() and p.suffix in (".csv", ".parquet"):
            ns["df"] = pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)
    else:
        raise LookRefused("the project isn't configured yet (kind: unset): describe it and run /setup first.")
    return ns


def run(code: str, ns: dict) -> str:
    """Execute code in ns; return its printed output plus the repr of a final expression."""
    import pandas as pd
    tree = ast.parse(code, mode="exec")
    last = tree.body.pop() if tree.body and isinstance(tree.body[-1], ast.Expr) else None
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), pd.option_context("display.max_rows", 40, "display.max_columns", 30,
                                                            "display.width", 160):
        exec(compile(tree, "<look>", "exec"), ns)  # noqa: S102 - the agent's own snippet, as in a notebook cell
        if last is not None:
            value = eval(compile(ast.Expression(last.value), "<look>", "eval"), ns)  # noqa: S307
            if value is not None:
                if isinstance(value, str):
                    print(value)
                elif isinstance(value, pd.DataFrame):
                    print(value.to_string(max_rows=40, max_cols=30))
                elif isinstance(value, pd.Series):
                    print(value.to_string(max_rows=40))
                else:
                    print(repr(value))
    return buf.getvalue()


def cap(text: str, limit: int = MAX_CHARS) -> str:
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + f"\n... [{len(text) - limit} more characters cut; aggregate or use .head()]\n"


def look(root: Path, question: str, code: str, limit: int = MAX_CHARS) -> str:
    out = run(code, namespace(root))
    head = f"look: {question}\n" if question else ""
    return head + cap(out or "(no output: end the snippet with an expression, or print)\n", limit)
