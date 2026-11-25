"""The custom kind's runner seam. Pinned.

runner/run.py calls the same three names in every kind:

    produce(exp_id, out_dir, config_file=None, inputs=None) -> info   # writes out_dir/info.json
    score(out_dir, split="dev", cases=None) -> normalized result
    model_name(exp_cfg) -> str

    python -m runner.kind produce --config E014 --out DIR [--config-file PATH] [--inputs PATH]

Custom: produce runs the registered Method and writes out_dir/outputs; score runs
eval/evaluate.py on those outputs and validates the result.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class ResultError(ValueError):
    """The evaluator returned a malformed result."""


def _find_experiment(exp_id: str, root: Path) -> Path:
    exp_root = root / "experiments"
    hits = sorted(p for p in exp_root.iterdir() if p.is_dir() and (p.name == exp_id or p.name.startswith(exp_id + "-")))
    if not hits:
        raise FileNotFoundError(f"experiment {exp_id} not found under experiments/")
    return hits[0]


def _default_inputs(root: Path) -> Path | None:
    dev = root / "eval" / "cases" / "dev"
    if dev.exists():
        return dev
    try:
        from supermodel import config as C
        src = (C.load(root, complete=False).get("data") or {}).get("source")
    except Exception:  # noqa: BLE001
        return None
    if not src:
        return None
    p = Path(src)
    return p if p.is_absolute() else root / p


def produce(exp_id: str, out_dir: Path, config_file: Path | None = None, inputs: Path | None = None) -> dict:
    """Run the experiment's method, write out_dir/outputs and info.json."""
    import yaml
    from modeling.registry import get_method
    out_dir = Path(out_dir)
    cf = Path(config_file) if config_file else _find_experiment(exp_id, ROOT) / "config.yaml"
    exp_cfg = yaml.safe_load(cf.read_text())
    name = exp_cfg["method"]["name"]
    params = exp_cfg["method"].get("params") or {}
    seed = exp_cfg.get("seed", 0)
    if inputs is None:
        inputs = _default_inputs(ROOT)
    outputs = out_dir / "outputs"
    outputs.mkdir(parents=True, exist_ok=True)
    get_method(name).run(inputs, outputs, params, seed)
    if not any(outputs.iterdir()):
        raise RuntimeError("method wrote no outputs")
    info = {"method": name, "inputs": str(inputs)}
    (out_dir / "info.json").write_text(json.dumps(info, indent=2, default=str))
    return info


def _finite(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def normalize(raw: dict, cfg: dict, manifest: dict) -> dict:
    """Validate the evaluator's raw result and add eval_version, split and direction."""
    if not isinstance(raw, dict):
        raise ResultError("evaluate() must return a dict")
    prim = raw.get("primary")
    if not isinstance(prim, dict):
        raise ResultError("result needs a 'primary' mapping")
    want = cfg["evaluation"]["primary"]
    if prim.get("name") != want:
        raise ResultError(f"primary name {prim.get('name')!r} does not match evaluation.primary {want!r}")
    if not _finite(prim.get("value")):
        raise ResultError("primary value must be a finite number")
    std = prim.get("std")
    if std is not None and not (_finite(std) and std >= 0):
        raise ResultError("primary std must be None or a finite number >= 0")
    pu = prim.get("per_unit")
    if pu is not None and not (isinstance(pu, list) and all(_finite(x) for x in pu)):
        raise ResultError("primary per_unit must be None or a list of finite numbers")
    secondary = {}
    sec = raw.get("secondary") or {}
    if not isinstance(sec, dict):
        raise ResultError("secondary must be a mapping")
    for k, v in sec.items():
        if not isinstance(v, dict):
            v = {"value": v, "std": None}
        if not _finite(v.get("value")):
            raise ResultError(f"secondary '{k}' value must be a finite number")
        s = v.get("std")
        if s is not None and not (_finite(s) and s >= 0):
            raise ResultError(f"secondary '{k}' std must be None or a finite number >= 0")
        secondary[k] = {"value": v["value"], "std": s}
    checks = raw.get("checks") or []
    if not isinstance(checks, list):
        raise ResultError("checks must be a list")
    norm_checks = []
    for c in checks:
        if not (isinstance(c, dict) and isinstance(c.get("name"), str) and isinstance(c.get("passed"), bool)):
            raise ResultError(f"checks entries need a string 'name' and a boolean 'passed', got {c!r}")
        norm_checks.append({"name": c["name"], "passed": c["passed"], "detail": str(c.get("detail", ""))})
    return {
        "eval_version": manifest["eval_version"],
        "split": raw.get("split", "dev"),
        "primary": {"name": want, "value": prim["value"], "std": std, "per_unit": pu},
        "direction": cfg["evaluation"]["direction"],
        "secondary": secondary,
        "checks": norm_checks,
    }


def score(out_dir: Path, split: str = "dev", cases: Path | None = None) -> dict:
    """Score out_dir/outputs with eval/evaluate.py and return the normalized result."""
    from eval.evaluate import evaluate
    from supermodel import config as C
    cfg = C.load(ROOT, complete=True)
    manifest = json.loads((ROOT / "eval" / "manifest.json").read_text())
    if cases is None:
        cases = _default_inputs(ROOT) if split == "dev" else ROOT / "eval" / "cases" / split
    raw = evaluate(Path(out_dir) / "outputs", split, cases)
    res = normalize(raw, cfg, manifest)
    res["split"] = split
    return res


def model_name(exp_cfg: dict) -> str:
    return exp_cfg["method"]["name"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m runner.kind")
    sub = ap.add_subparsers(dest="cmd", required=True)
    pr = sub.add_parser("produce")
    pr.add_argument("--config", required=True, help="experiment id, e.g. E014")
    pr.add_argument("--out", required=True)
    pr.add_argument("--config-file", default=None)
    pr.add_argument("--inputs", default=None)
    a = ap.parse_args(argv)
    out = Path(a.out)
    try:
        info = produce(a.config, out,
                       Path(a.config_file) if a.config_file else None,
                       Path(a.inputs) if a.inputs else None)
    except Exception as exc:  # noqa: BLE001
        out.mkdir(parents=True, exist_ok=True)
        (out / "error.json").write_text(json.dumps({"error": f"{type(exc).__name__}: {exc}",
                                                    "traceback": traceback.format_exc()}))
        traceback.print_exc()
        return 1
    print(json.dumps(info, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
