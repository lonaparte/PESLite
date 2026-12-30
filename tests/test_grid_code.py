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


def _screened(gfl, *, voltage=1., current=1., phase=0., duration=1.2, trip=None,
              frequency=None, final=1., ripple=0.):
    from peslite.addons.functions.grid_code import grid_code

    params = gfl(**{"base.f0": 60.0})
    t = np.arange(int((duration + 2.3) * 200)) / 200
    result = SimpleNamespace(params=params, t=t, plant={}, ctrl={}, states={},
                             summary={"vsc.tripped": 0})
    disturbed = (t >= .1) & (t < round(.1 + duration, 6))
    angle = params.base.w0 * t + np.deg2rad(phase) * (t >= .1)
    if frequency:
        angle += 2 * np.pi * (frequency - params.base.f0) * np.clip(t - .1, 0, duration)
    wave = np.exp(1j * angle)
    for port, level, scale in (("u_g", voltage, params.base.v_phase_peak),
                               ("i_c", current, params.base.i_phase_peak)):
        vector = wave * np.where(disturbed, level, 1.) * scale
        if port == "i_c":
            vector[t >= .1 + duration] *= (final + ripple * np.sin(2 * np.pi * 20 * t[t >= .1 + duration]))
        for phase_name, values in zip("abc", phases(vector)):
            result.plant[f"vsc.{port}_{phase_name}"] = values
    if trip is not None:
        result.summary.update({"vsc.tripped": 1, "vsc.trip_time": trip})
    return grid_code(params, "all").finish(result)


def test_nominal_run_is_not_evidence_of_ride_through(gfl):
    report = _screened(gfl)
    assert report["checks"]["terminal_voltage"]["status"] == "pass"
    assert report["status"] == "inconclusive"
    assert set(report["standards"]) == {"IEEE 1547.1-2020", "IEEE 2800.2-2026"}
    for profile in report["standards"].values():
        assert profile["source"] and profile["reference"]
        for row in profile["checks"].values():
            assert row["limit"]["clause"]
            assert row["status"] == "inconclusive" and row["reason"]


@pytest.mark.parametrize("current,status", [(.8, "pass"), (.79, "fail")])
def test_retention_uses_pre_event_current_and_category_duration(gfl, current, status):
    report = _screened(gfl, voltage=.5, duration=.7, current=current)
    rows = report["standards"]["IEEE 1547.1-2020"]["checks"]
    assert rows["low_voltage_I"]["status"] == status
    assert rows["low_voltage_I"]["minimum_current_ratio"] == pytest.approx(current)
    assert rows["low_voltage_II"]["status"] == "inconclusive"


@pytest.mark.parametrize("duration,trip,status", [(1.2, None, "pass"), (1.2, .5, "fail"),
                                                  (1.19, None, "inconclusive")])
def test_observed_voltage_duration_and_trip(gfl, duration, trip, status):
    report = _screened(gfl, voltage=.25, duration=duration, trip=trip)
    row = report["standards"]["IEEE 2800.2-2026"]["checks"]["low_voltage"]
    assert row["status"] == status


@pytest.mark.parametrize("angle,current,status", [(-20, .79, "fail"), (20, .8, "pass"),
                                                   (25, 1., "inconclusive")])
def test_phase_step_uses_the_matching_angle_and_recovery_limit(gfl, angle, current, status):
    reports = _screened(gfl, phase=angle, current=current)["standards"]
    assert reports["IEEE 1547.1-2020"]["checks"]["phase_change"]["status"] == status
    other = reports["IEEE 2800.2-2026"]["checks"]["phase_change"]
    assert other["status"] == ("pass" if angle == 25 else "inconclusive")


@pytest.mark.parametrize("frequency,name", [(57., "low_frequency"), (61.8, "high_frequency")])
def test_frequency_hold_times_are_independent(gfl, frequency, name):
    profiles = _screened(gfl, frequency=frequency, duration=300)["standards"]
    assert profiles["IEEE 1547.1-2020"]["checks"][name]["status"] == "pass"
    assert profiles["IEEE 2800.2-2026"]["checks"][name]["status"] == "inconclusive"


@pytest.mark.parametrize("final,ripple,failed", [(1., 0., None), (.8, 0., "operating_point"),
                                                  (1., .15, "oscillation")])
def test_engineering_checks_never_change_a_standard_verdict(gfl, final, ripple, failed):
    report = _screened(gfl, voltage=.25, final=final, ripple=ripple)
    assert report["standards"]["IEEE 2800.2-2026"]["checks"]["low_voltage"]["status"] == "pass"
    if failed:
        assert report["response"]["checks"][failed]["status"] == "fail"
    else:
        assert report["response"]["status"] == "pass"
