"""Kind registry and per-kind config validation."""
import pytest

from supermodel import config as C, kinds
from test_config import cfg as supervised_cfg  # tests dir is on sys.path under pytest's prepend mode


def custom_cfg(**patch):
    c = {"project": {"id": "p"}, "kind": "custom",
         "evaluation": {"primary": "goal_error", "direction": "lower", "secondary": []},
         "keep_rule": {"k": 1.0, "min_sd": 0.001}, "run": {"timeout_s": 60}}
    c.update(patch)
    return c


def test_missing_kind_is_supervised():
    c = supervised_cfg()
    assert "kind" not in c and C.kind_name(c) == "supervised"
    assert kinds.for_config(c).name == "supervised"


def test_section_hashes_unchanged_without_kind():
    c = supervised_cfg()
    assert set(C.section_hashes(c)) == {"task", "split", "holdout", "metric", "keep_rule", "promote"}


def test_kind_and_evaluation_hashed_when_present():
    assert {"kind", "evaluation"} <= set(C.section_hashes(custom_cfg()))


def test_custom_config_valid_without_task_or_data():
    C.validate(custom_cfg(), complete=True)


@pytest.mark.parametrize("extra", ["task", "split", "holdout", "metric"])
def test_custom_rejects_supervised_sections(extra):
    with pytest.raises(C.ConfigError, match=rf"^{extra}: not used by kind 'custom'"):
        C.validate(custom_cfg(**{extra: {}}), complete=False)


def test_supervised_rejects_evaluation():
    with pytest.raises(C.ConfigError, match=r"^evaluation: not used by kind 'supervised'"):
        C.validate({**supervised_cfg(), "evaluation": {}}, complete=False)


def test_supervised_still_requires_data():
    c = supervised_cfg()
    del c["data"]
    with pytest.raises(C.ConfigError, match=r"^data: section is required"):
        C.validate(c, complete=False)


def test_unset_kind_blank_config():
    blank = {"project": {"id": "p"}, "kind": "unset", "keep_rule": {"k": 1.0}, "run": {"timeout_s": 60}}
    C.validate(blank, complete=False)
    with pytest.raises(C.ConfigError, match=r"^kind: not set; describe what you want to build"):
        C.validate(blank, complete=True)
    with pytest.raises(kinds.KindNotSet):
        kinds.for_config(blank)


def test_unset_kind_allows_no_kind_sections():
    with pytest.raises(C.ConfigError, match=r"^task: not used by kind 'unset'"):
        C.validate({"kind": "unset", "task": {}}, complete=False)


def test_unknown_kind_named():
    with pytest.raises(C.ConfigError, match=r"^kind: must be one of"):
        C.validate(custom_cfg(kind="bayes"), complete=False)


@pytest.mark.parametrize("patch,field", [
    ({"evaluation": {"direction": "lower"}}, "evaluation.primary"),
    ({"evaluation": {"primary": "x", "direction": "up"}}, "evaluation.direction"),
    ({"evaluation": {"primary": "x", "direction": "lower", "secondary": "y"}}, "evaluation.secondary"),
])
def test_custom_evaluation_fields_named(patch, field):
    with pytest.raises(C.ConfigError, match=rf"^{field}:"):
        C.validate(custom_cfg(**patch), complete=True)


def test_primary_and_direction_helpers():
    assert (C.primary_name(custom_cfg()), C.direction(custom_cfg())) == ("goal_error", "lower")
    s = supervised_cfg()
    assert (C.primary_name(s), C.direction(s)) == (s["metric"]["primary"], s["metric"]["direction"])


def test_registry():
    assert kinds.NAMES == ("supervised", "custom")
    assert kinds.get("custom").pinned_sections == ("evaluation",)
    assert kinds.get("supervised").pinned_sections == ("task", "split", "holdout", "metric")
