"""Registries for steps, estimators and model classes. Experiments refer to them by name.

    @register_step("impute_median")           # a class with fit/transform, or a function df -> df
    @register_estimator("lightgbm", task_types=("classification", "regression"))
    @register_model_class("tabular")
"""
from __future__ import annotations

import importlib
import inspect
import pkgutil

from modeling.base import EarlyStoppingConfig, FunctionStep, InnerSplitSpec, ModelClass

STEPS: dict = {}
ESTIMATORS: dict = {}
MODEL_CLASSES: dict = {}
_LOADED = False


def _register(table: dict, kind: str, name: str, obj, **attrs):
    if name in table and table[name]["obj"] is not obj:
        raise ValueError(f"{kind} '{name}' is already registered")
    table[name] = {"obj": obj, **attrs}
    return obj


def register_step(name=None, *, fake: bool = False, contract_params: dict | None = None):
    """Register a step. Classes must implement fit/transform (they learn state);
    plain functions df -> df are stateless and receive X only."""
    def deco(obj, _name=name):
        n = _name if isinstance(_name, str) else obj.__name__
        _register(STEPS, "step", n, obj, fake=fake, contract_params=contract_params or {},
                  is_function=not inspect.isclass(obj))
        return obj
    if callable(name) and not isinstance(name, str):
        return deco(name, None)
    return deco


def register_estimator(name: str, *, task_types=None, fake: bool = False, contract_params: dict | None = None):
    def deco(cls):
        tt = task_types or getattr(cls, "task_types", ())
        _register(ESTIMATORS, "estimator", name, cls, task_types=tuple(tt), fake=fake,
                  contract_params=contract_params or {})
        return cls
    return deco


def register_model_class(name: str):
    def deco(cls):
        if not (inspect.isclass(cls) and issubclass(cls, ModelClass)):
            raise TypeError("model classes must subclass ModelClass")
        cls.name = name
        _register(MODEL_CLASSES, "model class", name, cls)
        return cls
    return deco


def load_all():
    """Import every module under modeling.steps / estimators / model_classes so their
    decorators run."""
    global _LOADED
    if _LOADED:
        return
    for pkg_name in ("modeling.steps", "modeling.estimators", "modeling.model_classes"):
        pkg = importlib.import_module(pkg_name)
        for info in pkgutil.iter_modules(pkg.__path__):
            importlib.import_module(f"{pkg_name}.{info.name}")
    _LOADED = True


def _construct(obj, params: dict, seed: int | None):
    params = dict(params or {})
    try:
        sig = inspect.signature(obj)
        if seed is not None and "seed" in sig.parameters and "seed" not in params:
            params["seed"] = seed
    except (TypeError, ValueError):
        pass
    return obj(**params)


def make_step(spec: dict, seed: int | None = None):
    name = spec["name"]
    if name not in STEPS:
        raise KeyError(f"unknown step '{name}' (registered: {sorted(STEPS)})")
    entry = STEPS[name]
    if entry["is_function"]:
        return FunctionStep(entry["obj"], name=name, **(spec.get("params") or {}))
    return _construct(entry["obj"], spec.get("params") or {}, seed)


def make_estimator(spec: dict, task_type: str, seed: int | None = None):
    name = spec["name"]
    if name not in ESTIMATORS:
        raise KeyError(f"unknown estimator '{name}' (registered: {sorted(ESTIMATORS)})")
    entry = ESTIMATORS[name]
    if entry["task_types"] and task_type not in entry["task_types"]:
        raise ValueError(f"estimator '{name}' does not support task type '{task_type}'")
    params = dict(spec.get("params") or {})
    cls = entry["obj"]
    if "task_type" in inspect.signature(cls).parameters:
        params.setdefault("task_type", task_type)
    return _construct(cls, params, seed)


def build(config: dict, *, task_type: str, inner_split: InnerSplitSpec | None = None) -> ModelClass:
    """Build an unfitted ModelClass from an experiment config."""
    load_all()
    seed = config.get("seed", 0)
    mc_name = config.get("model_class", "tabular")
    if mc_name not in MODEL_CLASSES:
        raise KeyError(f"unknown model class '{mc_name}' (registered: {sorted(MODEL_CLASSES)})")
    steps = [make_step(s, seed) for s in (config.get("steps") or [])]
    est_spec = config["estimator"]
    estimator = make_estimator(est_spec, task_type, seed)
    es_cfg = est_spec.get("early_stopping")
    es = EarlyStoppingConfig(**es_cfg) if es_cfg else None
    if inner_split is not None:
        inner_split.seed = seed
    return MODEL_CLASSES[mc_name]["obj"](steps=steps, estimator=estimator, task_type=task_type,
                                        early_stopping=es, inner_split=inner_split, seed=seed, config=config)
