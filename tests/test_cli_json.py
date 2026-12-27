"""Structured simulation commands and lifecycle status."""

import json
import warnings
from pathlib import Path

import pytest

import peslite


def _command(capsys, *args):
    code = peslite.main([*args, "--json"])
    captured = capsys.readouterr()
    assert captured.err == ""
    return code, json.loads(captured.out)


def test_json_warnings_preserve_first_occurrence_per_command(capsys):
    from peslite import cli

    def invoke():
        for text in ("second", "first", "second"):
            warnings.warn(text)
        return 0

    for _ in range(2):
        assert cli._json_command("export", invoke) == 0
        diagnostics = json.loads(capsys.readouterr().out)["diagnostics"]
        assert [item["message"] for item in diagnostics] == ["second", "first"]


def test_ls_reports_only_simulation_results_in_the_current_output(tmp_path, monkeypatch,
                                                                  capsys):
    from peslite import cli

    output = tmp_path / "output"
    monkeypatch.setattr(cli, "_RESULTS", output)
    completed = output / "gfl-example"
    completed.mkdir(parents=True)
    (completed / "summary.json").write_text(json.dumps({
        "status": "completed", "t_stop": 0.5, "wall_time": 1.25,
    }), encoding="utf-8")
    (output / "not-a-result").mkdir()

    code, payload = _command(capsys, "ls")

    assert code == 0 and payload["command"] == "ls"
    assert payload["output"]["directory"] == str(output.resolve())
    assert payload["results"] == [{
        "name": "gfl-example",
        "directory": str(completed.resolve()),
        "summary": str((completed / "summary.json").resolve()),
        "status": "completed", "t_stop": 0.5, "wall_time": 1.25, "error": None,
    }]


def test_validate_assembles_without_running_or_writing(capsys, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    code, payload = _command(capsys, "validate", "gfl-example")

    assert code == payload["exit_code"] == 0
    assert payload["schema"] == "peslite.cli/v1"
    assert payload["command"] == "validate" and payload["status"] == "ok"
    assert payload["output"] is None and payload["simulation"] is None
    assert payload["validation"]["status"] == "valid"
    assert payload["validation"]["units"] == ["vsc"]
    assert payload["validation"]["state_count"] > 0
    assert not (tmp_path / "output").exists()


def test_public_model_validation_returns_the_checked_unrun_assembly(monkeypatch):
    def unexpected_run(*_args, **_kwargs):
        raise AssertionError("model validation started a simulation")

    monkeypatch.setattr(peslite.Simulation, "run", unexpected_run)
    simulation = peslite.validate_model(peslite.load("examples/gfl-example.pes"))

    assert simulation.result is None
    assert "vsc.dclink.u_C" in simulation.state_names()


def test_parameter_export_reuses_the_checked_model(monkeypatch, tmp_path):
    from peslite.assembly.exporter import EXPORTERS, ExportResult

    def export_checked(simulation, out_dir, name, variables, clone, **_options):
        assert simulation.result is None and simulation.state_names()
        assert name == "checked" and variables == () and clone is True
        return ExportResult("test", out_dir, ())

    monkeypatch.setitem(EXPORTERS, "test", export_checked)
    result = peslite.export(
        peslite.load("examples/gfl-example.pes"), "test", tmp_path, name="checked",
    )

    assert result.format == "test" and result.out_dir == tmp_path


def test_inspect_states_returns_the_registered_names(capsys):
    code, payload = _command(capsys, "inspect", "gfl-example", "--states")

    expected = peslite.Simulation(peslite.load("examples/gfl-example.pes")).state_names()
    assert code == 0
    assert payload["state_count"] == len(payload["states"])
    assert payload["states"] == expected
    assert "vsc.dclink.u_C" in payload["states"]


def test_inspect_defaults_to_every_view_and_accepts_combinations(capsys):
    code, payload = _command(capsys, "inspect", "gfl-example")
    assert code == 0
    assert {"resolved", "states", "ph_report", "groups"} <= payload.keys()

    code, payload = _command(capsys, "inspect", "gfl-example", "--resolved", "--states")
    assert code == 0
    assert "resolved" in payload and "states" in payload and "ph_report" not in payload


def test_inspect_human_output_defaults_to_every_view(capsys):
    assert peslite.main(["inspect", "gfl-example"]) == 0
    output = capsys.readouterr().out
    assert "Resolved configuration:" in output
    assert "States:" in output
    assert "Port-Hamiltonian report:" in output
    assert "Electrical groups:" in output


def test_inspect_exports_the_existing_electrical_groups_without_running(capsys, monkeypatch):
    def unexpected_run(*_args, **_kwargs):
        raise AssertionError("inspection started a simulation")

    monkeypatch.setattr(peslite.Simulation, "run", unexpected_run)
    code, payload = _command(capsys, "inspect", "two-converters-example", "--groups", "--states",
                             "--set", "simulation.solver.circuit_model=nodal")
    assert code == 0 and payload["groups"]
    report = payload["groups"][0]
    assert report["circuit_model"] == "nodal"
    assert report["groups"] and report["interface"]["nodes"]
    assert "states" in payload and "resolved" not in payload and "ph_report" not in payload


def test_run_json_is_the_only_stdout_and_uses_absolute_result_paths(capsys, tmp_path):
    out = tmp_path / "result"
    code, payload = _command(
        capsys, "run", "gfl-example", "--pwm-averaging",
        "--set", "simulation.t_end=0.001",
        "--set", "simulation.solver.linearisations=0",
        "--out", str(out),
    )

    assert code == payload["exit_code"] == 0
    assert payload["command"] == "run" and payload["status"] == "ok"
    assert payload["simulation"]["status"] == "completed"
    assert payload["simulation"]["t_stop"] == pytest.approx(0.001)
    assert payload["simulation"]["rhs_evaluations"] > 0
    assert payload["output"]["directory"] == str(out.resolve())
    assert payload["output"]["summary"] == str((out / "summary.json").resolve())
    assert all(Path(path).is_absolute() for path in payload["output"]["files"])
    assert payload["physical_validation"] == "not_performed"
    assert json.loads((out / "summary.json").read_text(encoding="utf-8"))["status"] == "completed"


def test_expected_trip_is_a_successful_run_with_diagnostics(capsys, tmp_path):
    code, payload = _command(
        capsys, "run", "gfl-example",
        "--set", "units.vsc.protection.overcurrent.limit_pu=0.001",
        "--set", "events.connect_vsc.t=0",
        "--set", "events.connect_vsc.ramp=0",
        "--set", "simulation.t_end=0.002",
        "--out", str(tmp_path / "trip"),
    )

    assert code == 0 and payload["status"] == "ok" and payload["error"] is None
    assert payload["simulation"]["status"] == "stopped"
    assert payload["simulation"]["tripped"] is True
    assert any(item["code"] == "unit_warning" for item in payload["diagnostics"])


def test_a_finished_run_is_reported_from_its_summary(capsys, tmp_path):
    from peslite import cli

    summary = {"status": "stopped", "t_stop": 0.25, "tripped": 1, "stop_reason": None,
               "vsc.trip_cause": "overcurrent", "vsc.alarms": ["undervoltage"],
               "load.trip_cause": None, "load.alarms": [],
               "initial_state_adjustments": [{"name": "vsc.i", "requested": 1.0, "actual": 0.0}]}
    assert cli.report_run(summary, 1.26, "output/case", "RHS = 12") == 0
    captured = capsys.readouterr()
    assert captured.err.splitlines() == [
        "warning: initial state 'vsc.i' requested 1.0 but started at 0.0",
        "warning: vsc: tripped: overcurrent", "warning: vsc: undervoltage"]
    assert captured.out == "Stopped: t = 0.25 s, wall = 1.3 s, RHS = 12, tripped, output = output/case\n"
    assert cli.report_run({"status": "timed_out", "t_stop": 0.1}, 2.0, "out", "cached simulator") == 5
    assert capsys.readouterr().out == "Timed Out: t = 0.1 s, wall = 2.0 s, cached simulator, output = out\n"

    # The run command and a model selected for it report and name their results in this way.
    out = tmp_path / "result"
    assert peslite.main(["run", "gfl-example", "--pwm-averaging", "--out", str(out),
                         "--set", "simulation.t_end=0.001",
                         "--set", "simulation.solver.linearisations=0"]) == 0
    line = capsys.readouterr().out.splitlines()[-1]
    assert line.startswith("Completed: t = 0.001 s, wall = ") and ", RHS = " in line
    assert line.endswith(f", output = {out}")
    config = Path("examples/gfl-example.pes")
    assert cli.case_name(config) == "gfl-example"
    assert cli.case_name(config, "pwm_averaging") == "gfl-example-pwm-averaging"


def test_adjusted_initial_state_uses_the_common_diagnostic_channel(capsys, tmp_path):
    code, payload = _command(
        capsys, "run", "boost-example", "--switching",
        "--set", "simulation.initial.states.converter.branch_f.i=4.225",
        "--set", "simulation.t_end=1e-5",
        "--set", "simulation.solver.dt=5e-8",
        "--set", "simulation.output.period=1e-6",
        "--set", "simulation.output.signals=0",
        "--out", str(tmp_path / "initial"),
    )

    assert code == 0
    adjustments = payload["diagnostics"]
    diagnostic = next(item for item in adjustments
                      if item["code"] == "initial_state_adjustment")
    assert "converter.branch_f.i" in diagnostic["message"]
    summary = json.loads((tmp_path / "initial" / "summary.json").read_text(encoding="utf-8"))
    assert summary["initial_state_adjustments"] == [{
        "name": "converter.branch_f.i", "requested": 4.225, "actual": 0.0,
    }]


def test_json_configuration_error_has_a_stable_envelope(capsys):
    code, payload = _command(
        capsys, "validate", "gfl-example", "--set", "simulation.t_end=invalid",
    )

    assert code == payload["exit_code"] == 2
    assert payload["status"] == "error"
    assert payload["error"]["code"] == "configuration_error"
    assert payload["config"].endswith("gfl-example.pes")
    assert payload["output"] is None and payload["simulation"] is None
    assert peslite.main([
        "validate", "gfl-example", "--set", "simulation.t_end=invalid"
    ]) == 2
    captured = capsys.readouterr()
    assert captured.err.startswith("peslite validate: error: ")
    assert "Traceback" not in captured.err
    assert payload["error"]["message"] in captured.err


def test_json_malformed_configuration_is_an_input_error(capsys, tmp_path):
    config = tmp_path / "broken.pes"
    config.write_text("simulation: [\n", encoding="utf-8")

    code, payload = _command(capsys, "validate", str(config))

    assert code == payload["exit_code"] == 2
    assert payload["error"]["code"] == "configuration_error"
    assert "line 2" in payload["error"]["message"]


def test_command_options_are_not_abbreviated(capsys):
    with pytest.raises(SystemExit, match="2"):
        peslite.main(["validate", "gfl-example", "--jso"])

    captured = capsys.readouterr()
    assert "unrecognized arguments: --jso" in captured.err


def test_timeout_closes_output_and_reports_the_partial_run(capsys, tmp_path):
    out = tmp_path / "limited"
    code, payload = _command(
        capsys, "run", "gfl-example", "--timeout", "1e-12", "--out", str(out),
    )

    assert code == payload["exit_code"] == 5
    assert payload["status"] == "error"
    assert payload["simulation"]["status"] == "timed_out"
    assert payload["error"]["code"] == "timeout"
    saved = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert saved["status"] == "timed_out"
    assert "wall-time limit" in saved["stop_reason"]


def test_rhs_limit_uses_the_same_lifecycle_path(capsys, tmp_path):
    code, payload = _command(
        capsys, "run", "gfl-example", "--max-rhs", "1",
        "--set", "simulation.solver.linearisations=0", "--out", str(tmp_path / "limited"),
    )

    assert code == 5
    assert payload["simulation"]["status"] == "stopped"
    assert payload["simulation"]["rhs_evaluations"] >= 1
    assert payload["error"]["code"] == "resource_limit"


def test_export_uses_the_same_structured_command_interface(capsys, tmp_path):
    out = tmp_path / "export"
    code, payload = _command(capsys, "export", "buck-open-loop-example", "--out", str(out))

    assert code == 0 and payload["command"] == "export"
    assert payload["export"]["format"] == "cpp"
    assert payload["output"]["directory"] == str(out.resolve())
    assert (out / "peslite.cpp").is_file()


def test_export_reports_what_it_wrote_and_why_it_could_not(capsys, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert peslite.main(["export", "buck-example", "common"]) == 0
    captured = capsys.readouterr()
    assert "warning: common keeps detected structure-sensitive parameters" in captured.err
    assert captured.out == f"wrote {Path('export/buck-example/peslite.cpp')}\n"
    for arguments, problem in ((["missing-example"], "configuration not found: missing-example"),
                               (["buck-example", "no.such.parameter"], "no.such.parameter")):
        with pytest.raises(SystemExit, match="2"):
            peslite.main(["export", *arguments])
        captured = capsys.readouterr()
        assert captured.err.startswith("usage: peslite export")
        assert "peslite export: error: " in captured.err and problem in captured.err
    assert peslite.main(["export", "buck-example", "--set", "simulation.t_end=invalid"]) == 2
    assert capsys.readouterr().err.startswith("peslite export: error: ")


def test_wasm_target_is_explicit_and_needs_no_native_compiler_fallback(capsys, tmp_path, monkeypatch):
    monkeypatch.delenv("WASI_SDK_PATH", raising=False)
    monkeypatch.setenv("PATH", str(tmp_path))
    args = ("export", "buck-open-loop-example", "--wasm", "--out", str(tmp_path / "out"))
    code, payload = _command(capsys, *args, "--imperix")
    assert code == 2 and "--imperix" in payload["error"]["message"]
    code, payload = _command(capsys, *args)
    assert code == 4 and payload["error"]["code"] == "export_error"
    assert "WASI_SDK_PATH" in payload["error"]["message"]
    assert not (tmp_path / "out").exists()
