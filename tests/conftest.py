"""Результаты эксперимента создаются во временной папке pytest."""

import json
from unittest.mock import patch

import pytest

import run_experiment


@pytest.fixture(scope="session")
def results(tmp_path_factory):
    output = tmp_path_factory.mktemp("experiment")
    with patch.object(run_experiment, "OUT", output):
        run_experiment.main()
    return json.loads((output / "results.json").read_text(encoding="utf-8"))
