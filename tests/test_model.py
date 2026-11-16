"""The BehaviorSpace experiments stored in the model file."""

import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

MODEL = Path(__file__).resolve().parent.parent / "model" / "restaurant-ecosystem.nlogox"
SWEPT = {"num-customers", "softmax-variance"}
GRID = {
    "num-customers": [1] + list(range(10, 251, 10)),
    "softmax-variance": list(range(0, 21, 2)),
}


@pytest.fixture(scope="module")
def root():
    return ET.parse(MODEL).getroot()


def interface_variables(root):
    widgets = root.find("widgets")
    return {w.get("variable") for w in widgets if w.get("variable")}


def experiment(root, name):
    for exp in root.find("experiments"):
        if exp.get("name") == name:
            return exp
    raise KeyError(name)


def values(exp):
    return {
        s.get("variable"): [float(v.get("value")) if v.get("value") not in ("true", "false") else v.get("value")
                            for v in s.findall("value")]
        for s in exp.find("constants").findall("enumeratedValueSet")
    }


def test_2025_experiment_fixes_only_the_swept_settings(root):
    exp = values(experiment(root, "experiment1"))
    assert set(exp) == SWEPT
    for name, grid in GRID.items():
        assert exp[name] == grid


def test_2026_experiment_fixes_every_setting(root):
    exp = experiment(root, "sweep-2026")
    assert exp.get("repetitions") == "20"
    assert exp.get("timeLimit") == "10000"
    assert exp.find("setup").text.split() == ["random-seed", "behaviorspace-run-number", "setup"]
    settings = values(exp)
    assert set(settings) == interface_variables(root)
    for name, grid in GRID.items():
        assert settings[name] == grid
    for name in set(settings) - SWEPT:
        assert len(settings[name]) == 1, name
    assert settings["grid-size"] == [128]
