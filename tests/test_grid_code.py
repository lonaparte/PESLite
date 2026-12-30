"""Grid-code checks use normal PESLite cases and recorded terminal measurements."""

import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

from peslite.addons.functions.grid_code import Limit, evaluate, grid_strength, run, settle
from peslite.control.blocks import phases


def recording(params, t):
    # A balanced terminal with a linear current ramp and fixed lagging component.
    plant = {}
    rotation = np.exp(1j * params.base.w0 * t)
    for port, wave in (("u_g", rotation * params.base.v_phase_peak),
                       ("i_c", rotation * (10 * t - 0.25j) * params.base.i_phase_peak)):
        for phase, values in zip("abc", zip(*(phases(value) for value in wave))):
            plant[f"vsc.{port}_{phase}"] = values
    return SimpleNamespace(params=params, t=t, plant=plant, ctrl={}, states={},
                           summary={"vsc.tripped": 0, "other.tripped": 1})


def test_grid_code_uses_time_weighted_terminal_power_and_unit_trip(gfl):
    t = np.array([0, .003, .007, .012, .018, .021, .025, .030, .036, .043, .048])
    result = recording(gfl(), t)
    checks = {
        "voltage": Limit("v", .023, .044, .99, 1.01),
        "reactive": Limit("q", .023, .044, .24, .26),
        "ramp": Limit("p", .023, .044, .12, .35, target=.4),
    }
    report = evaluate(result, unit="vsc", checks=checks)
    assert report["status"] == "pass"
    power = report["checks"]["ramp"]
    assert power["min"] == pytest.approx(.13)
    assert power["max"] == pytest.approx(.34)
    assert power["response"]["metrics"]["target"]["value"] == .4

    result.summary.update({"vsc.tripped": 1, "vsc.trip_time": .034, "vsc.trip_cause": "overcurrent"})
    report = evaluate(result, unit="vsc", checks=checks)
    assert report["status"] == "fail"
    assert report["trip_time"] == .034
    assert report["trip_cause"] == "overcurrent"


def test_current_ceiling_reports_first_violation(gfl):
    result = recording(gfl(), np.arange(51) * .001)
    report = evaluate(result, unit="vsc", checks={"ceiling": Limit("i", .02, .05, maximum=.4)})
    assert report["status"] == "fail"
    assert report["checks"]["ceiling"]["first_violation"] == pytest.approx(.042)


@pytest.mark.parametrize("times", [np.arange(30) * .001, np.arange(6) * .012, np.arange(11, 51) * .001])
def test_incomplete_or_sparse_windows_cannot_pass(gfl, times):
    report = evaluate(recording(gfl(), times), unit="vsc", checks={"v": Limit("v", .02, .04, 0)})
    assert report["status"] == "inconclusive"


def test_missing_recording_cannot_pass(gfl):
    result = recording(gfl(), np.arange(51) * .001)
    result.plant.clear()
    report = evaluate(result, unit="vsc", checks={"p": Limit("p", .02, .04, 0)})
    assert report["status"] == "inconclusive"
    assert "not recorded" in report["checks"]["p"]["reason"]


def test_grid_strength_uses_unit_rating_and_preserves_input(gfl):
    original = gfl(**{"units.vsc.s_base": 1e6})
    params = grid_strength(original, "vsc", "grid", scr=4, xr=8)
    source = params.sources["grid"]
    x = params.base.w0 * source.l
    assert x / source.r == pytest.approx(8)
    assert math.hypot(source.r, x) == pytest.approx(690**2 / 1e6 / 4)
    assert params.sources["grid"] != original.sources["grid"]


def test_named_grid_cases_use_normal_source_events(gfl, tmp_path):
    params = gfl(**{"simulation.t_end": .045, "events.connect_vsc.t": 0,
                    "events.connect_vsc.ramp": .02, "units.vsc.bridge.model": "averaging",
                    "simulation.output.signals": False})
    cases = {name: params.replace(**{"events.disturbance": {
        "type": "set", "t": .022, "set": {path: value},
    }}) for name, path, value in (("dip", "sources.grid.v_pu", .95),
                                  ("frequency", "sources.grid.f", 49.9),
                                  ("phase", "sources.grid.angle", .01))}
    report = run(cases, unit="vsc", checks={"voltage": Limit("v", .023, .045, .75, 1.25)},
                 out_dir=tmp_path)
    assert json.loads((tmp_path / "report.json").read_text()) == report
    assert set(report) == set(cases)
    for name in cases:
        assert report[name]["status"] == "pass"
        assert (tmp_path / name / "plant.csv").is_file()
        assert not cases[name].simulation.output.signals
    assert report["dip"]["checks"]["voltage"]["min"] < report["phase"]["checks"]["voltage"]["min"]


@pytest.mark.long
def test_grid_test_resumes_from_a_confirmed_operating_point(gfl, tmp_path):
    params = gfl(**{"simulation.t_end": .9, "events.connect_vsc.t": 0,
                    "events.connect_vsc.ramp": .05, "units.vsc.bridge.model": "averaging",
                    "units.vsc.dclink.source.i_pu": .3,
                    "units.vsc.ctrl.loops.DCVoltageControl.feedforward": .3})
    with pytest.raises(ValueError, match="unconfirmed operating point"):
        settle(params, .01, out_dir=tmp_path / "ramp")
    ready = settle(params, .8, out_dir=tmp_path / "settled")
    assert ready.simulation.initial.t == pytest.approx(.8)
    dip = ready.replace(**{"events.dip": {"type": "set", "t": .84,
                                         "set": {"sources.grid.v_pu": .95}}})
    report = run({"dip": dip}, unit="vsc", checks={"power": Limit("p", .84, .9, .25, .35)},
                 out_dir=tmp_path)
    assert report["dip"]["status"] == "pass"
