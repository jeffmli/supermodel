"""Layer 1: supermodel.yaml schema validation, suggested markers, canonical section hashes."""
import copy

import pytest
import yaml

from supermodel import config as C

BASE = {
    "project": {"id": "p1"},
    "task": {"type": "classification", "target": "y", "id_cols": ["user_id"]},
    "data": {"source": "data/x.parquet"},
    "split": {"policy": "stratified_group", "group_col": "user_id", "stratify_col": "y", "n_folds": 5, "seed": 42},
    "holdout": {"method": "stratified_group", "frac": 0.15, "seed": 42},
    "metric": {"primary": "roc_auc", "aggregation": "fold_mean", "direction": "higher", "secondary": ["log_loss"]},
    "keep_rule": {"k": 1.0},
    "promote": {"tolerance": 0.01, "max_holdout_reads": 5},
    "run": {"timeout_s": 60},
}


def cfg(**patch):
    c = copy.deepcopy(BASE)
    for dotted, v in patch.items():
        sec, _, key = dotted.partition("__")
        if v is None:
            c[sec].pop(key, None) if key else c.pop(sec)
        elif key:
            c[sec][key] = v
        else:
            c[sec] = v
    return c


def test_valid_config_passes():
    C.validate(cfg(), complete=True)


@pytest.mark.parametrize("policy,field", [
    ("group", "group_col"), ("stratified_group", "group_col"), ("time", "val_window"), ("time", "time_col"),
    ("predefined", "fold_col"),
])
def test_missing_required_split_field_is_named(policy, field):
    full = {"random": {"n_folds": 5, "seed": 1}, "stratified": {"n_folds": 5, "seed": 1, "stratify_col": "y"},
            "group": {"n_folds": 5, "group_col": "g"},
            "stratified_group": {"n_folds": 5, "seed": 1, "group_col": "g", "stratify_col": "y"},
            "time": {"time_col": "t", "scheme": "expanding", "n_folds": 3, "val_window": "30d", "gap": "7d", "min_train": "90d"},
            "predefined": {"fold_col": "f"}}[policy]
    split = {"policy": policy, **full}
    split.pop(field)
    holdout = {"method": "last_window", "window": "30d"} if policy == "time" else \
        ({"method": "group", "frac": 0.2, "seed": 1} if policy in ("group", "stratified_group") else
         {"method": "random", "frac": 0.2, "seed": 1})
    with pytest.raises(C.ConfigError, match=f"split.{field}"):
        C.validate(cfg(split=split, holdout=holdout), complete=True)


@pytest.mark.parametrize("patch,field", [
    ({"metric": None}, "metric"), ({"metric__primary": None}, "metric.primary"),
    ({"metric__direction": "lower"}, "metric.direction"), ({"metric__primary": "accuracyy"}, "metric.primary"),
    ({"holdout__frac": 0}, "holdout.frac"), ({"holdout__method": "random"}, "holdout.method"),
    ({"split__n_folds": "5"}, "split.n_folds"), ({"holdout__frac": "0.15"}, "holdout.frac"),
    ({"keep_rule__k": -1}, "keep_rule.k"), ({"task__type": "clustering"}, "task.type"),
    ({"split__foldz": 3}, "split.foldz"), ({"promote__tolerance": "1e-3"}, "promote.tolerance"),
])
def test_type_and_presence_errors_name_the_field(patch, field):
    with pytest.raises(C.ConfigError, match=field.replace(".", r"\.")):
        C.validate(cfg(**patch), complete=True)


def test_time_policy_requires_last_window_holdout():
    split = {"policy": "time", "time_col": "t", "scheme": "expanding", "n_folds": 3, "val_window": "30d",
             "gap": "7d", "min_train": "90d"}
    with pytest.raises(C.ConfigError, match="last_window"):
        C.validate(cfg(split=split, holdout={"method": "random", "frac": 0.1, "seed": 1}), complete=True)


def test_yaml_1e3_is_a_string_and_rejected():
    text = yaml.safe_dump(cfg()).replace("tolerance: 0.01", "tolerance: 1e-3")
    with pytest.raises(C.ConfigError, match="promote.tolerance"):
        C.validate(C.parse(text), complete=True)


def test_suggested_markers_block_freeze(tmp_path):
    text = yaml.safe_dump(cfg(), sort_keys=False).replace("split:", "split:  # suggested: confirm before freeze — why")
    (tmp_path / "supermodel.yaml").write_text(text)
    with pytest.raises(C.ConfigError, match="suggested"):
        C.validate_for_freeze(tmp_path)
    (tmp_path / "supermodel.yaml").write_text(text.replace("  # suggested: confirm before freeze — why", ""))
    C.validate_for_freeze(tmp_path)


def test_section_hash_ignores_comments_data_and_run():
    a = C.section_hashes(C.parse(yaml.safe_dump(cfg())))
    text = "# a comment\n" + yaml.safe_dump(cfg(data={"source": "elsewhere.csv"}, run={"timeout_s": 5}))
    assert C.section_hashes(C.parse(text)) == a
    b = C.section_hashes(cfg(metric__secondary=["pr_auc"]))
    assert b["metric"] != a["metric"] and b["split"] == a["split"]


def test_feature_and_meta_columns():
    c = cfg()
    cols = ["user_id", "f1", "f2", "y"]
    assert C.feature_columns(cols, c) == ["f1", "f2"]
    assert C.meta_columns(c) == ["row_id", "user_id"]
    c["task"]["features"] = ["f1", "user_id"]  # explicitly listed meta column becomes a feature
    assert C.feature_columns(cols, c) == ["f1", "user_id"]
    c["task"]["features"] = ["y"]
    with pytest.raises(C.ConfigError):
        C.feature_columns(cols, c)


def test_defaults_fill_what_has_a_sensible_value():
    c = C.validate({"project": {"id": "p"}, "data": {"source": "x.csv"},
                    "task": {"type": "classification", "target": "y", "time_col": "t"},
                    "split": {"policy": "stratified"}, "holdout": {"method": "stratified"},
                    "metric": {"primary": "roc_auc"}}, complete=True)
    assert c["split"] == {"policy": "stratified", "n_folds": 5, "seed": 42, "stratify_col": "y"}
    assert c["holdout"]["frac"] == 0.15 and c["metric"]["direction"] == "higher"
    assert c["keep_rule"] == {"k": 1.0} and "max_holdout_reads" in c["promote"]


@pytest.mark.parametrize("split", [{"val_window": "30d"}, {"val_size": 500}, {"val_size": 0.2}, {"period_col": "season"}])
def test_time_folds_sized_by_window_rows_or_period(split):
    c = cfg(split={"policy": "time", "time_col": "t", **split}, holdout={"method": "last_window", "frac": 0.1})
    C.validate(c, complete=True)
    assert c["split"]["scheme"] == "expanding" and c["split"]["gap"] == 0


def test_time_fold_sizes_are_exclusive():
    c = cfg(split={"policy": "time", "time_col": "t", "val_window": "30d", "val_size": 100},
            holdout={"method": "last_window", "window": "30d"})
    with pytest.raises(C.ConfigError, match="only one of"):
        C.validate(c, complete=True)


def test_notes_section_is_allowed():
    C.validate({**cfg(), "notes": {"anything": ["the modeler", "wants to keep"]}}, complete=True)
