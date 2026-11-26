"""Checks behind the choice of fixed settings for the 2026 sweep."""

import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd
import pytest

from analysis import calibrate, sweep

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "model" / "restaurant-ecosystem.nlogox"


def setup_file_values(path):
    root = ET.parse(path).getroot()
    return {s.get("variable"): [v.get("value") for v in s.findall("value")]
            for s in root.iter("enumeratedValueSet")}


def saved_interface_values():
    """Slider, input and switch values as saved in the model file."""
    saved = {}
    for widget in ET.parse(MODEL).getroot().find("widgets"):
        name = widget.get("variable")
        if widget.tag == "slider":
            saved[name] = widget.get("default")
        elif widget.tag == "input":
            saved[name] = widget.text
        elif widget.tag == "switch":
            saved[name] = widget.get("on")
    return saved


def same_number(a, b):
    try:
        return float(a) == float(b)
    except ValueError:
        return a == b


def test_saved_settings_check_uses_the_saved_sliders():
    check = setup_file_values(ROOT / "model" / "check-saved-settings.xml")
    swept = {"num-customers", "softmax-variance", "grid-size"}
    for name, value in saved_interface_values().items():
        if name not in swept:
            assert same_number(check[name][0], value), name
    assert check["grid-size"] == ["128"]


def test_saved_settings_stop_every_run_at_tick_72():
    runs = pd.read_csv(ROOT / "data" / "check-saved-settings" / "runs.csv")
    assert len(runs) == 25
    assert sorted(runs[sweep.CUSTOMERS].unique()) == [1, 50, 110, 120, 250]
    assert (runs[sweep.VARIANCE] == 0).all()
    assert (runs[sweep.FINAL_STEP] == 72).all()
    assert (runs[sweep.INFLUENCERS_AT_STEP_1] == 6).all()


@pytest.fixture(scope="module")
def calibration():
    folder = ROOT / "data" / "calibration-2026"
    return pd.read_csv(folder / "runs.csv"), pd.read_csv(folder / "scores.csv")


def test_calibration_grid(calibration):
    runs, scores = calibration
    path = ROOT / "model" / "calibration-2026.xml"
    assert ET.parse(path).getroot().find("experiment").get("repetitions") == "20"
    setup = setup_file_values(path)
    assert setup["maintenance-cost"] == ["70", "71", "72"]
    assert setup["influencer-price"] == ["800", "1000", "1500", "2000"]
    assert setup["num-customers"] == ["10", "50"]
    assert setup["softmax-variance"] == ["4", "10", "20"]
    assert setup["grid-size"] == ["128"]
    varied = {"maintenance-cost", "influencer-price", "num-customers", "softmax-variance", "grid-size"}
    for name, value in saved_interface_values().items():
        if name not in varied:
            assert same_number(setup[name][0], value), name

    cells = runs.groupby(["maintenance-cost", "influencer-price", sweep.CUSTOMERS, sweep.VARIANCE]).size()
    assert len(cells) == 12 * 6
    assert (cells == 20).all()
    assert len(scores) == 12
    assert (scores["tests"] == 12).all()


def test_calibration_scores_match_runs(calibration):
    runs, scores = calibration
    assert len(runs) == 12 * 6 * 20
    reference = pd.read_csv(ROOT / "data" / "sweep-2025" / "runs.csv")
    rebuilt = calibrate.score(runs, reference, alpha=0.05)
    pd.testing.assert_frame_equal(rebuilt, scores, check_dtype=False, atol=1e-12)


def test_calibration_results_quoted_in_readme(calibration):
    _, scores = calibration
    assert (scores["tests_rejected"] == 0).sum() == 3
    final_step = f"mean_ks_{sweep.FINAL_STEP}"
    closest = scores.loc[scores[final_step].idxmin()]
    assert (closest["maintenance-cost"], closest["influencer-price"]) == (70, 800)
    assert round(closest[final_step], 2) == 0.19


def test_best_candidate_is_used_in_the_2026_experiment(calibration):
    _, scores = calibration
    best = scores.iloc[0]
    assert (best["maintenance-cost"], best["influencer-price"]) == (70, 800)
    assert best["tests_rejected"] == 0
    assert (scores[scores["influencer-price"] >= 1500]["tests_rejected"] >= 4).all()

    root = ET.parse(MODEL).getroot()
    sweep_2026 = next(e for e in root.find("experiments") if e.get("name") == "sweep-2026")
    fixed = {s.get("variable"): [v.get("value") for v in s.findall("value")]
             for s in sweep_2026.find("constants").findall("enumeratedValueSet")}
    assert fixed["maintenance-cost"] == ["70"]
    assert fixed["influencer-price"] == ["800"]
    saved = saved_interface_values()
    for name in set(saved) - {"num-customers", "softmax-variance", "maintenance-cost", "influencer-price"}:
        assert same_number(fixed[name][0], saved[name]), name
