import numpy as np
import pandas as pd
import pytest
from prometheus_client import generate_latest

from exporter import create_registry
from run_experiment import (
    fairness,
    load_data,
    make_scenarios,
    split_data,
)


def test_fairness_known_confusion_matrices():
    data = pd.DataFrame(
        {"sex": ["female"] * 4 + ["male"] * 4, "target": [1, 1, 0, 0] * 2}
    )
    value = fairness(data, np.array([1, 0, 1, 0, 1, 1, 1, 0]))
    assert value["groups"]["female"]["confusion_matrix"] == [[1, 1], [1, 1]]
    assert value["groups"]["male"]["tpr"] == 1
    assert value["demographic_parity_difference"] == 0.25
    assert value["equal_opportunity_difference"] == 0.5
    assert value["equalized_odds_difference"] == 0.5


def test_undefined_tpr_is_not_zero():
    data = pd.DataFrame(
        {"sex": ["female", "female", "male", "male"], "target": [0, 0, 1, 0]}
    )
    value = fairness(data, [0, 1, 1, 0])
    assert value["groups"]["female"]["tpr"] is None
    assert value["equal_opportunity_difference"] is None
    assert value["equalized_odds_difference"] is None


def test_split_and_drift_do_not_leak_or_relabel():
    data, _ = load_data()
    train, reference, baseline = split_data(data)
    assert (len(train), len(reference), len(baseline)) == (500, 200, 300)
    assert not set(train.index) & (set(reference.index) | set(baseline.index))
    assert not set(reference.index) & set(baseline.index)
    current = make_scenarios(baseline)["drifted"]
    assert current.index.is_unique and set(current.index) <= set(
        baseline.index
    )
    assert current.target.equals(baseline.loc[current.index, "target"])
    assert ((current.age - baseline.loc[current.index, "age"]) == 5).all()
    assert len(current) == 129 and current.target.eq(0).sum() == 90


def test_exporter_uses_computed_f1_and_switches_window(results):
    registry, select = create_registry(results)
    for name in ("baseline", "drifted"):
        select(name)
        assert (
            registry.get_sample_value("ml_model_f1")
            == results["scenarios"][name]["f1"]
        )
        assert (
            registry.get_sample_value("ml_window_rows")
            == results["scenarios"][name]["n"]
        )
        assert (
            registry.get_sample_value("ml_active_scenario", {"scenario": name})
            == 1
        )
    assert b"# TYPE ml_model_f1 gauge" in generate_latest(registry)
    with pytest.raises(ValueError):
        select("unknown")


def test_empty_group_has_no_f1():
    value = fairness(
        pd.DataFrame({"sex": ["male", "male"], "target": [1, 0]}), [1, 0]
    )
    assert value["groups"]["female"]["n"] == 0
    assert value["groups"]["female"]["f1"] is None
    assert value["demographic_parity_difference"] is None


def test_evidently_detects_age_and_target_drift(results):
    baseline = results["scenarios"]["baseline"]["drift"]
    drifted = results["scenarios"]["drifted"]["drift"]
    assert not baseline["age"]["detected"]
    assert not baseline["target"]["detected"]
    assert drifted["age"]["detected"]
    assert drifted["target"]["detected"]
