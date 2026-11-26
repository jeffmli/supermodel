"""Evaluate a named subset of a custom project's dev cases."""
import fnmatch
import shutil

import yaml

from supermodel.integrity import sha256_file


def defaults(cfg):
    return {"case_pattern": "*", "evaluation": cfg["evaluation"]}


def prepare(method, cfg):
    if not isinstance(method["case_pattern"], str):
        raise ValueError("case_pattern must be a dev filename pattern.")
    if method["evaluation"].get("direction") not in {"higher", "lower"}:
        raise ValueError("A custom evaluation needs a higher or lower score direction.")


def evaluate(root, scratch, cfg, method, model):
    from eval.evaluate import evaluate as score
    from runner.kind import normalize, produce

    source = root / "eval/cases/dev"
    cases = scratch / "cases"
    inputs = cases / "inputs"
    inputs.mkdir(parents=True)
    (cases / "answers").mkdir()
    hashes = {}
    for case in sorted((source / "inputs").iterdir()):
        if case.is_file() and fnmatch.fnmatchcase(case.name, method["case_pattern"]):
            for part in ("inputs", "answers"):
                src = source / part / case.name
                shutil.copyfile(src, cases / part / case.name)
                hashes[f"{part}/{case.name}"] = sha256_file(src)
    if not hashes:
        raise ValueError("No matching dev cases.")
    if model["method"]["name"] == "TODO":
        raise ValueError("Create an experiment with a registered method before running a custom backtest.")
    cf = scratch / "model.yaml"
    cf.write_text(yaml.safe_dump(model))
    out = scratch / "out"
    produce("backtest", out, config_file=cf, inputs=inputs)
    raw = score(out / "outputs", "dev", cases)
    primary = method["evaluation"]["primary"]
    if raw["primary"]["name"] != primary and primary in raw.get("secondary", {}):
        raw["primary"] = {"name": primary, **raw["secondary"][primary]}
    result = normalize(raw, {**cfg, "evaluation": method["evaluation"]}, {"eval_version": "development"})
    if any(not c["passed"] for c in result["checks"]):
        raise ValueError("Development evaluator checks failed.")
    return result, dict(dev_case_hashes=hashes)
