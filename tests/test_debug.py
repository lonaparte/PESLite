"""File-backed control-graph debugging through the ordinary PESLite runtime."""

import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import peslite
import pytest

from conftest import EXAMPLES
from peslite.addons.functions.debug import (
    DebugOperation, DebugPlan, StepTrace, _analyses, _stage_response, debug_loops, execute_debug,
    loop_stages, parse_debug_text, parse_operation, prepare_debug, read_debug_plan, zoom_plan,
)
from peslite.solver.model import ConfigError


MODEL = EXAMPLES / "gfl-example.pes"


def _bypass(*, policy="continue", probes=None, operations=()):
    return DebugPlan(
        model=str(MODEL.resolve()), state_policy=policy,
        operations=(
            DebugOperation("disconnect", source="vsc.CurrentLoop.u_dq",
                           target="vsc.ThreePhaseModulation.u_dq"),
            DebugOperation("connect", source="Test.out",
                           target="vsc.ThreePhaseModulation.u_dq"),
            *operations,
        ),
        sources={"Test": {"type": "sine", "amplitude": 0.01, "frequency": 500.0}},
        probes=probes or {"effective": "vsc.ThreePhaseModulation.u_dq"},
    )


def _short_params():
    return peslite.load(MODEL, **{
        "simulation.t_end": 0.0005,
        "simulation.energy_check": "off",
        "simulation.progress.enable": 0,
        "simulation.solver.linearisations": 0,
    })


def test_plan_round_trip_and_strict_sections():
    plan = replace(_bypass(
        operations=(DebugOperation("set", path="simulation.t_end", value=0.002),),
        probes={"effective": "vsc.ThreePhaseModulation.u_dq",
                "integral": "state.vsc.ctrl.CurrentLoop.integral_pu"},
    ), event_policy="omit_future",
        record={"start": 0.001, "stop": 0.002, "solver_steps": True})
    assert parse_debug_text(plan.to_text()) == plan

    with pytest.raises(ConfigError, match="duplicate @probe"):
        parse_debug_text("model: case.pes\n@probe\na: A.out\n@probe\nb: B.out\n")
    with pytest.raises(ConfigError, match="state_policy"):
        parse_debug_text("model: case.pes\nstate_policy: discard\n")
    with pytest.raises(ConfigError, match="event_policy"):
        parse_debug_text("model: case.pes\nevent_policy: guess\n")


def test_accepted_step_trace_restores_rejected_rows(tmp_path):
    trace = StepTrace(0.0, 1.0, ("a", "b"))
    trace.begin_interval(0.0, np.array([1.0, 2.0]))
    checkpoint = trace.checkpoint()
    trace.accept(0.5, np.array([3.0, 4.0]))
    trace.restore(checkpoint)
    trace.accept(1.0, np.array([5.0, 6.0]))

    assert [time for time, _state in trace.rows] == [0.0, 1.0]
    assert trace.write(tmp_path / "steps.csv") == 2
    assert (tmp_path / "steps.csv").read_text().splitlines()[-1] == "1,5,6"


def test_native_debug_views_and_cli_assignments_share_one_operation_model():
    plan = parse_debug_text("""model: case.pes

@debug
Test: sine
  amplitude: 0.02
  frequency: 500.0

@vsc
- CurrentLoop.u_dq -> ThreePhaseModulation.u_dq
+ Test.out -> ThreePhaseModulation.u_dq
~ CurrentLoop.bandwidth = 250.0
""")

    assert plan.sources == {
        "Test": {"type": "sine", "amplitude": 0.02, "frequency": 500.0},
    }
    assert {operation.scope for operation in plan.operations} == {"vsc"}
    assert parse_debug_text(plan.to_text()) == plan
    assert parse_operation("CurrentLoop.bandwidth=250.0") == DebugOperation(
        "set", path="CurrentLoop.bandwidth", value=250.0,
    )


@pytest.mark.parametrize(
    "name", ("gfl-debug-example.pesdbg", "buck-control-injection-example.pesdbg"),
)
def test_bundled_debug_plans_use_the_generic_overlay(name):
    path = EXAMPLES / "debug" / name
    plan = read_debug_plan(path)
    model = (path.parent / plan.model).resolve()

    prepared = prepare_debug(peslite.load(model), plan, directory=path.parent)

    assert prepared.watch


def test_plan_normalization_keeps_only_the_latest_value_and_round_trips_matrices():
    matrix = [list(range(30)), list(range(30, 60))]
    plan = DebugPlan(operations=(
        DebugOperation("set", path="simulation.t_end", value=0.001),
        DebugOperation("set", path="simulation.t_end", value=0.002),
    ))
    prepared = prepare_debug(_short_params(), plan, directory=MODEL.parent)

    assert prepared.parameter_overrides["simulation.t_end"] == 0.002
    assert [item.path for item in prepared.operations].count("simulation.t_end") == 1
    saved = DebugPlan(operations=(
        DebugOperation("set", path="units.vsc.ctrl.loops.MPC.tracking_weight", value=matrix),
    )).to_text()
    assert parse_debug_text(saved).operations[-1].value == matrix


def test_programmatic_and_cli_plan_names_follow_file_validation():
    plan = replace(_bypass(), probes={"invalid.alias": "vsc.CurrentLoop.u_dq"})
    with pytest.raises(ConfigError, match="simple names"):
        prepare_debug(_short_params(), plan, directory=MODEL.parent)


def test_overlay_reuses_parameter_replacement_and_the_typed_control_graph():
    original = _short_params()
    plan = _bypass(
        policy="freeze",
        operations=(DebugOperation("set", path="simulation.t_end", value=0.0006),),
    )
    prepared = prepare_debug(original, plan, directory=MODEL.parent)

    assert original.simulation.t_end == pytest.approx(0.0005)
    assert prepared.params.simulation.t_end == pytest.approx(0.0006)
    assert prepared.parameter_overrides == {"simulation.t_end": 0.0006}
    assert original.unit("vsc").ctrl._control_overlay is None

    graph = peslite.Simulation(prepared.params).system.units["vsc"].ctrl.graph
    assert graph.connections["ThreePhaseModulation.u_dq"] == "debug.Test"
    assert graph._frozen == {"CurrentLoop"}
    assert graph.probe_names == ("effective.re", "effective.im", "effective.abs")

    scoped = prepare_debug(original, DebugPlan(operations=(
        DebugOperation("set", path="CurrentLoop.bandwidth", value=250.0, scope="vsc"),
    )))
    assert scoped.parameter_overrides == {
        "units.vsc.ctrl.loops.CurrentLoop.bandwidth": 250.0,
    }


def test_reference_event_keeps_frozen_loops_and_refreshes_input_probes():
    params = _short_params().replace(events={
        "step": {"type": "set", "t": 0.0002, "set": {"units.vsc.ctrl.references.iq_ref_pu": 0.1}},
    })
    plan = _bypass(policy="freeze", probes={"reference": "vsc.CurrentLoop.iq_ref"})
    simulation = peslite.Simulation(prepare_debug(params, plan).params)
    graph = simulation.unit().ctrl.graph
    initial = graph.nodes["CurrentLoop"].get_state()
    assert graph.probe_values(None)["reference"] == 0.0
    simulation.run(out_dir=None)
    assert graph.probe_values(None)["reference"] == 0.1
    assert "CurrentLoop" not in graph.updated
    assert graph.nodes["CurrentLoop"].get_state() == initial


def test_frozen_equation_loop_compiles_in_continuous_control_graph():
    params = peslite.load(MODEL, **{
        "simulation.t_end": 0.0005,
        "simulation.energy_check": "off",
        "simulation.progress.enable": 0,
        "simulation.solver.linearisations": 0,
        "units.vsc.bridge.model": "averaging",
    })
    plan = DebugPlan(
        state_policy="freeze",
        operations=(
            DebugOperation("disconnect", source="vsc.SRFPLL.frame",
                           target="vsc.CurrentLoop.frame"),
            DebugOperation("connect", source="Test.out", target="vsc.CurrentLoop.frame"),
        ),
        sources={"Test": 0.0},
    )
    prepared = prepare_debug(params, plan, directory=MODEL.parent)
    controller = peslite.Simulation(prepared.params).unit("vsc").ctrl

    assert controller.continuous
    assert controller.graph._frozen == {"SRFPLL"}


def test_invalid_overlay_is_rejected_before_simulation():
    plan = DebugPlan(operations=(
        DebugOperation("connect", source="Test.out",
                       target="vsc.ThreePhaseModulation.u_dq"),
    ), sources={"Test": 0.1})
    with pytest.raises(ConfigError, match="already connected"):
        prepare_debug(_short_params(), plan, directory=MODEL.parent)


def test_loop_gain_analysis_applies_the_feedback_sign_at_a_generic_cut():
    time = np.arange(0.0, 1.0, 0.001)
    after = np.cos(math.tau * 20.0 * time)
    before = -3.0 * after
    plan = DebugPlan(analyses={
        "return_ratio": {
            "type": "loop_gain", "input": "after", "output": "before",
            "frequency": 20.0,
        },
    })

    report = _analyses(plan, None, {
        "t": time.tolist(), "before": before.tolist(), "after": after.tolist(),
    })
    point = report["return_ratio"]["result"]["return_ratio"]["value"][0]

    assert point == {"real": pytest.approx(3.0), "imag": pytest.approx(0.0)}


def test_tracking_policy_uses_the_loop_tracking_law():
    model = EXAMPLES / "gfm-psc-example.pes"
    params = peslite.load(model, **{
        "simulation.t_end": 0.0005,
        "simulation.energy_check": "off",
        "simulation.progress.enable": 0,
    })
    plan = DebugPlan(
        state_policy="tracking",
        operations=(
            DebugOperation("disconnect", source="vsc.PSC.theta",
                           target="vsc.ThreePhaseModulation.theta"),
            DebugOperation("connect", source="Test.out",
                           target="vsc.ThreePhaseModulation.theta"),
        ),
        sources={"Test": 0.0},
    )
    prepared = prepare_debug(params, plan, directory=model.parent)
    graph = peslite.Simulation(prepared.params).system.units["vsc"].ctrl.graph
    assert graph._tracking == {"PSC"}
    assert graph.connections["ThreePhaseModulation.theta"] == "debug.Test"


def test_debug_run_records_control_signals_states_and_only_two_artifacts(tmp_path):
    plan = _bypass(
        probes={"original": "vsc.CurrentLoop.u_dq",
                "injected": "vsc.Test.out",
                "effective": "vsc.ThreePhaseModulation.u_dq",
                "integral": "state.vsc.ctrl.CurrentLoop.integral_pu"},
        operations=(DebugOperation("set", path="CurrentLoop.bandwidth", value=210.0),),
    )
    plan = replace(plan, checks={
        "bounded": {"signal": "effective.abs", "metric": "max",
                    "operator": "<=", "value": 0.02},
    })
    run, report = execute_debug(MODEL, _short_params(), "", plan, output=tmp_path)

    assert report["status"] == "passed"
    assert report["checks"]["bounded"]["passed"] is True
    assert report["metrics"]["bounded"]["metric"] == "max"
    assert report["error"] is None
    assert report["evidence"]["sample_count"] == len(report["data"]["t"])
    assert {"original.re", "injected.re", "effective.re", "integral.re"} <= report["data"].keys()
    assert report["plan"]["probes"]["effective"] == "vsc.ThreePhaseModulation.u_dq"
    assert report["simulation"]["summary"]["status"] == "completed"
    assert report["plan"]["effective_configuration"]["simulation"]["t_end"] == 0.0005
    assert {path.name for path in run.iterdir()} == {"debug.pesdbg", "report.json"}
    assert "~ units.vsc.ctrl.loops.CurrentLoop.bandwidth = 210.0" in (
        run / "debug.pesdbg"
    ).read_text(encoding="utf-8")
    assert json.loads((run / "report.json").read_text(encoding="utf-8"))["status"] == "passed"


def test_debug_configuration_failure_writes_the_same_structured_report(tmp_path):
    plan = DebugPlan(operations=(
        DebugOperation("connect", source="Test.out",
                       target="vsc.ThreePhaseModulation.u_dq"),
    ), sources={"Test": 0.1})

    run, report = execute_debug(MODEL, _short_params(), "", plan, output=tmp_path)

    assert report["status"] == "error"
    assert report["error"]["stage"] == "configuration"
    assert report["diagnostics"] == [{
        "severity": "error", "code": "debug_configuration_error",
        "stage": "configuration",
        "message": "debug target 'vsc.ThreePhaseModulation.u_dq' is already connected; "
                   "disconnect it first",
    }]
    assert report["evidence"] == {"sample_count": 0, "signals": [], "analyses": []}
    assert {path.name for path in run.iterdir()} == {"debug.pesdbg", "report.json"}
    saved = json.loads((run / "report.json").read_text(encoding="utf-8"))
    assert saved["error"] == report["error"]


def test_debug_cli_failure_returns_the_saved_report(tmp_path, monkeypatch, capsys):
    from peslite import cli

    monkeypatch.setattr(cli, "_RESULTS", tmp_path / "output")
    plan_path = tmp_path / "invalid.pesdbg"
    plan_path.write_text(DebugPlan(
        model=str(MODEL.resolve()),
        operations=(DebugOperation(
            "connect", source="Test.out", target="vsc.ThreePhaseModulation.u_dq",
        ),),
        sources={"Test": 0.1},
    ).to_text(), encoding="utf-8")

    code = peslite.main([
        "debug", str(MODEL), "--plan", str(plan_path),
        "--set", "simulation.t_end=0.0005", "--json",
    ])
    payload = json.loads(capsys.readouterr().out)

    assert code == payload["exit_code"] == 2
    assert payload["error"]["code"] == "debug_configuration_error"
    report_path = Path(payload["output"]["summary"])
    assert payload["error"]["path"] == str(report_path)
    assert json.loads(report_path.read_text(encoding="utf-8"))["status"] == "error"


def test_debug_cli_json_and_history_use_the_same_run(tmp_path, monkeypatch, capsys):
    from peslite import cli

    monkeypatch.setattr(cli, "_RESULTS", tmp_path / "output")
    plan_path = tmp_path / "control.pesdbg"
    plan_path.write_text(_bypass().to_text(), encoding="utf-8")

    assert peslite.main(["debug", str(MODEL), "CurrentLoop.bandwidth=210.0",
                         "--plan", str(plan_path),
                         "--set", "simulation.t_end=0.0005",
                         "--set", "simulation.energy_check=off",
                         "--set", "simulation.solver.linearisations=0", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["command"] == "debug" and payload["debug"]["status"] == "passed"
    report = Path(payload["output"]["summary"])
    assert report.name == "report.json" and report.is_file()
    assert json.loads(report.read_text(encoding="utf-8"))["plan"]["parameter_overrides"] == {
        "units.vsc.ctrl.loops.CurrentLoop.bandwidth": 210.0,
    }

    assert peslite.main(["debug", str(MODEL),
                         "--set", "simulation.t_end=0.0005",
                         "--set", "simulation.energy_check=off",
                         "--set", "simulation.solver.linearisations=0", "--json"]) == 0
    inherited = json.loads(capsys.readouterr().out)
    inherited_plan = Path(inherited["output"]["files"][0]).read_text(encoding="utf-8")
    assert "- vsc.CurrentLoop.u_dq -> vsc.ThreePhaseModulation.u_dq" in inherited_plan

    assert peslite.main(["debug", "ls", str(MODEL), "--json"]) == 0
    history = json.loads(capsys.readouterr().out)
    assert len(history["runs"]) == 2
    assert str(report) in {entry["report"] for entry in history["runs"]}

    first = history["runs"][0]["id"]
    assert peslite.main(["debug", "rm", str(MODEL), first, "--json"]) == 0
    removed = json.loads(capsys.readouterr().out)
    assert [entry["id"] for entry in removed["removed"]] == [first]
    assert not Path(removed["removed"][0]["directory"]).exists()

    assert peslite.main(["debug", "rm", str(MODEL), "--all", "--json"]) == 0
    removed = json.loads(capsys.readouterr().out)
    assert len(removed["removed"]) == 1
    debug_root = tmp_path / "output" / MODEL.stem / "debug"
    assert debug_root.is_dir() and not any(debug_root.iterdir())


def test_recording_and_zoom_reuse_the_saved_run_and_accepted_step_stream(tmp_path):
    plan = replace(_bypass(), checks={
        "intentional_failure": {
            "signal": "effective.abs", "metric": "max",
            "operator": "<", "value": 0.0,
        },
    })
    source, report = execute_debug(MODEL, _short_params(), "", plan, output=tmp_path)
    assert report["status"] == "failed"

    zoom = zoom_plan(source, _short_params())
    run, zoomed = execute_debug(MODEL, _short_params(), "", zoom, output=tmp_path)

    assert zoomed["status"] == "passed"
    assert zoomed["record"]["source"] == source.name
    assert zoomed["record"]["artifacts"]["steps"]["rows"] > 1
    assert {"steps.csv", "snapshot.json"} <= {path.name for path in run.iterdir()}


def test_zoom_rejects_a_model_changed_after_the_saved_run(tmp_path):
    model = tmp_path / "case.pes"
    model.write_text(MODEL.read_text(encoding="utf-8"), encoding="utf-8")
    params = peslite.load(model, **{
        "simulation.t_end": 0.0005,
        "simulation.energy_check": "off",
        "simulation.progress.enable": 0,
        "simulation.solver.linearisations": 0,
    })
    run, _report = execute_debug(model, params, "", DebugPlan(), output=tmp_path)
    model.write_text(model.read_text(encoding="utf-8") + "\n# changed\n", encoding="utf-8")

    with pytest.raises(ConfigError, match="changed after this debug run"):
        zoom_plan(run, params, finding="missing")


def test_event_policy_and_phasor_source_use_generic_plan_validation():
    params = peslite.load(MODEL)
    prepared = prepare_debug(params, DebugPlan(event_policy="omit_future"))
    assert len(prepared.params.events) < len(params.events)
    assert all(event.t <= params.simulation.initial.t for event in prepared.params.events.values())

    buck = peslite.load(EXAMPLES / "buck-example.pes")
    phasor = DebugPlan(
        operations=(
            DebugOperation("disconnect", source="converter.references.voltage",
                           target="converter.DCVoltageControl.reference"),
            DebugOperation("connect", source="converter.Test.out",
                           target="converter.DCVoltageControl.reference"),
        ),
        sources={"Test": {"type": "phasor", "amplitude": 1.0, "frequency": 50.0}},
    )
    with pytest.raises(ConfigError, match="requires a complex target"):
        prepare_debug(buck, phasor)


def test_loop_experiments_are_declared_once_and_run_through_debug_plans(tmp_path):
    model = EXAMPLES / "buck-example.pes"
    params = peslite.load(model, **{
        "simulation.energy_check": "off",
        "simulation.progress.enable": 0,
        "simulation.solver.linearisations": 0,
    })
    simulation = peslite.Simulation(params)
    stages = loop_stages(simulation)
    assert [stage.name for stage in stages] == [
        "converter.InductorCurrentControl.current",
        "converter.DCVoltageControl.voltage",
    ]

    source, report = execute_debug(model, params, "", DebugPlan(), output=tmp_path)
    assert report["status"] == "passed"
    group, result = debug_loops(
        model, params, "", source, periods=40, overshoot=100.0,
        settling_band=0.1, timeout=10.0,
    )
    assert result["schema"] == "peslite.debug.loops/v1"
    assert result["order"] == [stage.name for stage in stages]
    assert result["verdict"] == "pass"
    assert result["stages"] and Path(result["stages"][0]["directory"]).is_dir()
    stage_report = json.loads(
        (Path(result["stages"][0]["directory"]) / "report.json").read_text(encoding="utf-8")
    )
    assert stage_report["plan"]["effective_configuration"]["simulation"]["solver"]["method"] \
        == params.simulation.solver.method
    assert (group / "loops.json").is_file()


def test_loop_experiment_coordinates_cover_dq_phase_and_grid_forming_controls():
    gfl = loop_stages(peslite.Simulation(peslite.load(MODEL)))
    gfm = loop_stages(peslite.Simulation(peslite.load(EXAMPLES / "gfm-psc-example.pes")))
    vsg = loop_stages(peslite.Simulation(peslite.load(EXAMPLES / "gfm-vsg-example.pes")))
    matching = loop_stages(peslite.Simulation(peslite.load(EXAMPLES / "gfm-matching-example.pes")))
    mpc_dc = loop_stages(peslite.Simulation(peslite.load(EXAMPLES / "mpc-buck-example.pes")))
    mpc_ac = loop_stages(peslite.Simulation(peslite.load(EXAMPLES / "mpc-vsc-example.pes")))
    assert [stage.channel.coordinate for stage in gfl] == ["d", "q", "scalar", "phase"]
    assert [stage.channel.name for stage in gfm] == ["active_power"]
    assert [stage.channel.name for stage in vsg] == ["active_power", "reactive_power"]
    assert [stage.channel.name for stage in matching] == ["reactive_power"]
    assert all(stage.channel.behavior == "incremental" for stage in (*gfm, *vsg, *matching))
    assert [stage.channel.coordinate for stage in mpc_dc] == ["scalar"]
    assert [stage.channel.coordinate for stage in mpc_ac] == ["d", "q", "phase"]

    d_stage = gfl[0]
    time, reference, response = _stage_response(d_stage, {
        "t": [0.0, 1.0],
        "reference": [1.0, 1.0], "response.re": [0.0, -1.0],
        "response.im": [1.0, 0.0], "frame": [math.pi / 2.0, math.pi],
    }, 0.5)
    assert time == pytest.approx([0.0, 1.0])
    assert reference == pytest.approx([1.0, 1.0])
    assert response == pytest.approx([1.0, 1.0])

    phase_stage = gfl[-1]
    time, reference, response = _stage_response(phase_stage, {
        "t": [math.nan, 0.0, 1.0, 2.0],
        "reference.re": [math.nan, 1.0, 0.0, -1.0],
        "reference.im": [math.nan, 0.0, 1.0, 0.0],
        "response": [math.nan, 0.2, math.pi / 2.0 + 0.2, math.pi + 0.2],
    }, 1.5)
    assert time == pytest.approx([0.0, 1.0, 2.0])
    assert response - reference == pytest.approx([0.0, 0.0, 0.0])


def test_rewired_reference_uses_the_same_graph_read_path_during_logging(tmp_path):
    model = EXAMPLES / "buck-example.pes"
    params = peslite.load(model, **{
        "simulation.t_end": 0.0002,
        "simulation.energy_check": "off",
        "simulation.progress.enable": 0,
    })
    plan = DebugPlan(
        operations=(
            DebugOperation("disconnect", source="converter.references.voltage",
                           target="converter.DCVoltageControl.reference"),
            DebugOperation("connect", source="converter.StageStep.out",
                           target="converter.DCVoltageControl.reference"),
        ),
        sources={"StageStep": 0.5},
        probes={"reference": "converter.StageStep.out"},
    )
    _directory, report = execute_debug(model, params, "", plan, output=tmp_path)
    assert report["status"] == "passed"
    assert report["data"]["reference"][-1] == pytest.approx(0.5)


def test_control_update_recording_observes_without_changing_the_final_state(tmp_path):
    model = EXAMPLES / "buck-example.pes"
    params = peslite.load(model, **{
        "simulation.t_end": 0.0002,
        "simulation.energy_check": "off",
        "simulation.progress.enable": 0,
    })
    common = {"start": 0.0, "stop": 0.0002, "solver_steps": False, "snapshot": False}
    plain_dir, plain = execute_debug(
        model, params, "", DebugPlan(probes={"duty": "converter.InductorCurrentControl.duty"},
                                      record=common),
        output=tmp_path / "plain",
    )
    sampled_dir, sampled = execute_debug(
        model, params, "", DebugPlan(probes={"duty": "converter.InductorCurrentControl.duty"},
                                      record={**common, "control_updates": True}),
        output=tmp_path / "sampled",
    )
    assert plain_dir.is_dir() and sampled_dir.is_dir()
    assert sampled["simulation"]["final_states"] == plain["simulation"]["final_states"]
    assert sampled["evidence"]["sample_count"] >= plain["evidence"]["sample_count"]


@pytest.mark.long
def test_phase_loop_experiment_removes_the_common_rotating_phase(tmp_path):
    params = peslite.load(MODEL, **{
        "simulation.energy_check": "off",
        "simulation.progress.enable": 0,
        "simulation.solver.linearisations": 0,
    })
    source, report = execute_debug(MODEL, params, "", DebugPlan(), output=tmp_path)
    assert report["status"] == "passed"
    _group, result = debug_loops(
        MODEL, params, "", source, stage_names=("vsc.SRFPLL.phase",),
        periods=40, overshoot=100.0, settling_band=0.2,
        skip_events=True, timeout=30.0,
    )
    assert result["verdict"] == "pass"
    assert result["stages"][0]["coordinate"] == "phase"


def test_debug_rm_removes_the_whole_run_directory_only(tmp_path, monkeypatch, capsys):
    from peslite import cli

    monkeypatch.setattr(cli, "_RESULTS", tmp_path / "output")
    case = cli._RESULTS / MODEL.stem
    run = case / "debug" / "261120T1030-000"
    run.mkdir(parents=True)
    (run / "debug.pesdbg").write_text("", encoding="utf-8")
    (run / "report.json").write_text("{}", encoding="utf-8")
    (run / "evidence.csv").write_text("t,value\n", encoding="utf-8")
    ordinary = case / "summary.json"
    ordinary.write_text("{}", encoding="utf-8")

    assert peslite.main([
        "debug", "rm", str(MODEL), run.name, "--json",
    ]) == 0
    payload = json.loads(capsys.readouterr().out)

    assert payload["removed"][0]["id"] == run.name
    assert not run.exists()
    assert run.parent.is_dir()
    assert ordinary.is_file()


def test_debug_rm_rejects_unknown_runs(tmp_path, monkeypatch, capsys):
    from peslite import cli

    monkeypatch.setattr(cli, "_RESULTS", tmp_path / "output")
    code = peslite.main(["debug", "rm", str(MODEL), "unknown", "--json"])
    payload = json.loads(capsys.readouterr().out)

    assert code == 2
    assert payload["error"]["code"] == "configuration_error"
    assert "unknown debug run IDs" in payload["error"]["message"]
