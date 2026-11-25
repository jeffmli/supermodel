"""The generic tabular family: any registered steps + any registered estimator,
assembled entirely from an experiment config."""
from __future__ import annotations

from modeling.base import ModelClass
from modeling.registry import register_model_class


@register_model_class("tabular")
class Tabular(ModelClass):
    """No structural changes: fit steps in order, then the estimator (with inner-split
    early stopping when configured). Custom families subclass ModelClass and override
    fit/predict while keeping the same interface and inner-split rule."""
