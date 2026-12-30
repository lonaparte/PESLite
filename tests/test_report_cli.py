"""The optional CLI report uses the addon once and produces one named JSON document."""

import json
import shutil
from types import SimpleNamespace

import peslite
import pytest

from conftest import EXAMPLES
from peslite.assembly import addons as addon_assembly


def _args(out, *options):
    return ["buck-example", "--out", str(out),
            "--set", "simulation.t_end=0.001",
            "--set", "simulation.energy_check=off",
            "--set", "simulation.progress.enable=0", *options]


def _replace_report_resolver(monkeypatch, resolver):
    def import_addon(name, category):
        assert (name, category) == ("online_analysis", "function")
        return SimpleNamespace(small_signal_stability=resolver("small_signal_stability"))

    monkeypatch.setattr(addon_assembly, "import_addon", import_addon)


def test_report_runs_the_main_simulation_once_and_preserves_config_metadata(tmp_path, monkeypatch):
    run, primary = peslite.Simulation.run, []

    def record(self, *args, **kwargs):
        if kwargs.get("info") is not None:
            primary.append(kwargs["info"])
        return run(self, *args, **kwargs)

    monkeypatch.setattr(peslite.Simulation, "run", record)
    assert peslite.main(_args(tmp_path, "--report")) == 0
    path = tmp_path / "buck-example_report.json"
    payload = json.loads(path.read_text())
    assert set(payload) == {"small_signal_stability"}
    assert payload["small_signal_stability"]["checks"] == 2
    assert payload["small_signal_stability"]["changes"]
    assert len(primary) == 1
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["config"] == str((EXAMPLES / "buck-example.pes").resolve())
    assert not list(tmp_path.glob("*.md"))
    assert list(tmp_path.glob("*_report.json")) == [path]


def test_report_name_comes_from_the_input_file_not_the_output_directory(tmp_path):
    source = tmp_path / "my-converter.v2.pes"
    shutil.copyfile(EXAMPLES / "buck-example.pes", source)
    out = tmp_path / "different-output-name"
    args = _args(out, "--report")
    args[0] = str(source)
    assert peslite.main(args) == 0
    assert (out / "my-converter.v2_report.json").is_file()
    assert not (out / "different-output-name_report.json").exists()


@pytest.mark.parametrize("preset", ["--switching", "--pwm-averaging", "--averaging"])
def test_report_filename_does_not_change_with_the_bridge_preset(tmp_path, preset):
    assert peslite.main(_args(tmp_path, preset, "--report")) == 0
    assert (tmp_path / "buck-example_report.json").is_file()


def test_missing_addon_warns_and_continues_the_ordinary_simulation(tmp_path, monkeypatch):
    def absent(_name):
        raise addon_assembly.AddonUnavailableError("report provider is unavailable")

    _replace_report_resolver(monkeypatch, absent)
    with pytest.warns(RuntimeWarning, match="addon is unavailable.*skipping this section"):
        assert peslite.main(_args(tmp_path, "--report")) == 0
    assert (tmp_path / "summary.json").is_file()
    assert not list(tmp_path.glob("*_report.json"))


def test_addon_without_a_report_entry_point_warns_and_continues(tmp_path, monkeypatch):
    _replace_report_resolver(monkeypatch, lambda _name: None)
    with pytest.warns(RuntimeWarning, match="addon is unavailable"):
        assert peslite.main(_args(tmp_path, "--report")) == 0
    assert (tmp_path / "summary.json").is_file()
    assert not list(tmp_path.glob("*_report.json"))


def test_an_installed_addons_missing_dependency_is_not_misreported_as_an_absent_addon(tmp_path, monkeypatch):
    def broken(_name):
        raise ModuleNotFoundError("missing analysis dependency", name="analysis_dependency")

    _replace_report_resolver(monkeypatch, broken)
    with pytest.raises(ModuleNotFoundError, match="missing analysis dependency"):
        peslite.main(_args(tmp_path, "--report"))
    assert not (tmp_path / "summary.json").exists()


def test_report_runtime_errors_do_not_fall_back_to_running_the_simulation_again(tmp_path, monkeypatch):
    def broken(*args, **kwargs):
        raise ValueError("report implementation failed")

    _replace_report_resolver(monkeypatch, lambda _name: lambda params: addon_assembly.Report(broken))
    with pytest.warns(RuntimeWarning, match="report implementation failed"):
        assert peslite.main(_args(tmp_path, "--report")) == 0
    payload = json.loads((tmp_path / "buck-example_report.json").read_text())
    assert payload["small_signal_stability"] == {
        "status": "error", "error": "report implementation failed",
    }
    assert (tmp_path / "summary.json").is_file()


def test_without_the_flag_the_addon_is_not_imported(tmp_path, monkeypatch, capsys):
    def forbidden(_name):
        raise AssertionError("normal CLI runs must not import the report addon")

    _replace_report_resolver(monkeypatch, forbidden)
    assert peslite.main(_args(tmp_path)) == 0
    assert not list(tmp_path.glob("*_report.json"))
    assert "ph_verdict" not in json.loads((tmp_path / "summary.json").read_text())

    capsys.readouterr()
    assert peslite.main(["inspect", "buck-example", "--ph-report",
                         "--set", "simulation.energy_check=off"]) == 0
    assert "port-hamiltonian" in capsys.readouterr().out.lower()


def test_report_can_be_combined_with_the_existing_plot_workflow(tmp_path, monkeypatch):
    plotted = []
    monkeypatch.setattr(peslite.SimulationResult, "plot", lambda self, *args, **kwargs: plotted.append(args))
    assert peslite.main(_args(tmp_path, "--report", "--plot", "output.u_C")) == 0
    assert plotted == [(["output.u_C"],)]
    assert (tmp_path / "buck-example_report.json").is_file()


@pytest.mark.parametrize("missing_addon", [False, True])
def test_a_new_run_clears_its_previous_report_but_preserves_unrelated_files(tmp_path, monkeypatch,
                                                                          missing_addon):
    assert peslite.main(_args(tmp_path, "--report")) == 0
    report = tmp_path / "buck-example_report.json"
    assert report.is_file()
    unrelated = tmp_path / "other-case_report.json"
    unrelated.write_text('{"other": true}\n', encoding="utf-8")
    if missing_addon:
        _replace_report_resolver(monkeypatch, lambda _name: None)
        with pytest.warns(RuntimeWarning, match="addon is unavailable"):
            assert peslite.main(_args(tmp_path, "--report")) == 0
    else:
        assert peslite.main(_args(tmp_path)) == 0
    assert not report.exists()
    assert unrelated.read_text(encoding="utf-8") == '{"other": true}\n'


def test_python_runs_use_the_same_report_file_lifecycle(tmp_path):
    from peslite.addons.functions.online_analysis import small_signal_report

    params = peslite.load(EXAMPLES / "buck-example.pes", **{
        "simulation.t_end": 0.001, "simulation.energy_check": "off",
    })
    small_signal_report(peslite.Simulation(params), name="my-case", out_dir=tmp_path)
    path = tmp_path / "my-case_report.json"
    assert path.is_file()
    peslite.Simulation(params).run(name="my-case", out_dir=tmp_path)
    assert not path.exists()


def _grid_args(tmp_path, **options):
    plan = tmp_path / "requirements.json"
    plan.write_text(json.dumps({
        "unit": "vsc",
        "checks": {"voltage": {"signal": "v", "start": .02, "end": .025, "minimum": 1.5}},
        **options,
    }))
    return ["gfl-example", "--out", str(tmp_path), "--set", "simulation.progress.enable=0",
            "--set", "simulation.t_end=0.025", "--set", "simulation.output.signals=0",
            "--set", "units.vsc.bridge.model=averaging",
            "--set", "simulation.energy_check=off"], f"grid_code:{plan}"


def test_grid_report_uses_bundled_limits_unless_a_file_is_named(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    args, _ = _grid_args(tmp_path)
    path = tmp_path / "gfl-example_report.json"
    assert peslite.main([*args, "--report=grid_code"]) == 0
    report = json.loads(path.read_text())["grid_code"]
    assert report["unit"] == "vsc"
    assert "standards" not in report
    assert report["checks"]["terminal_voltage"]["status"] == "inconclusive"
    for name in ("all", "grid_code_defaults", "ieee_1547_1_2020"):
        shutil.copyfile("requirements.json", f"{name}.json")
    assert peslite.main([*args, "--report=grid_code:all"]) == 0
    report = json.loads(path.read_text())["grid_code"]
    assert set(report["standards"]) == {"IEEE 1547.1-2020", "IEEE 2800.2-2026"}
    assert report["checks"]["terminal_voltage"]["status"] == "inconclusive"
    assert peslite.main([*args, "--report=grid_code:requirements.json"]) == 0
    custom = json.loads(path.read_text())["grid_code"]
    assert set(custom["checks"]) == {"voltage"}
    assert "standards" not in custom


def test_named_grid_profiles_prefer_user_files_and_combine_in_one_run(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    args, _ = _grid_args(tmp_path)
    path = tmp_path / "gfl-example_report.json"
    first = "--report=grid_code:ieee_1547_1_2020"
    second = "--report=grid_code:ieee_2800_2_2026.json"
    assert peslite.main([*args, first, second]) == 0
    report = json.loads(path.read_text())["grid_code"]
    assert set(report["standards"]) == {"IEEE 1547.1-2020", "IEEE 2800.2-2026"}
    assert not report["checks"] and "response" not in report

    shutil.copyfile("requirements.json", "ieee_1547_1_2020.json")
    assert peslite.main([*args, first, second]) == 0
    report = json.loads(path.read_text())["grid_code"]
    assert set(report["standards"]) == {"IEEE 2800.2-2026"}
    assert set(report["checks"]) == {"voltage"}

    (tmp_path / "ieee_1547_1_2020.json").write_text("invalid")
    assert peslite.main([*args, first]) == 2
    assert peslite.main([*args, "--report=grid_code:./ieee_2800_2_2026.json"]) == 2


def test_select_sections_in_one_run(tmp_path, monkeypatch, capsys):
    args, grid = _grid_args(tmp_path)
    calls = []
    run = peslite.Simulation.run

    def counted(self, **kwargs):
        if kwargs.get("info"):
            calls.append(self)
        return run(self, **kwargs)

    monkeypatch.setattr(peslite.Simulation, "run", counted)
    assert peslite.main(["--report", *args, f"--report={grid}", "--json"]) == 0
    output = json.loads(capsys.readouterr().out)["output"]
    path = tmp_path / "gfl-example_report.json"
    assert str(path) in output["files"]
    payload = json.loads(path.read_text())
    assert len(calls) == 1
    assert payload["small_signal_stability"]["checks"] == 2
    assert payload["grid_code"]["status"] == "fail"
    assert payload["grid_code"]["checks"]["voltage"]["first_violation"] == pytest.approx(.02)


def test_grid_report_does_not_run_online_analysis(tmp_path, monkeypatch):
    args, grid = _grid_args(tmp_path)
    run = peslite.Simulation.run

    def offline(self, **kwargs):
        assert kwargs.get("observe") is None
        return run(self, **kwargs)

    monkeypatch.setattr(peslite.Simulation, "run", offline)
    assert peslite.main([*args, f"--report={grid}"]) == 0
    assert set(json.loads((tmp_path / "gfl-example_report.json").read_text())) == {"grid_code"}


@pytest.mark.parametrize("failure", ["missing", "observe", "finish"])
def test_one_section_failure_preserves_the_other(tmp_path, monkeypatch, failure):
    args, grid = _grid_args(tmp_path)
    original = addon_assembly.import_addon

    def broken(*args, **kwargs):
        raise RuntimeError("test analysis failure")

    def provider(name, category):
        if name != "online_analysis":
            return original(name, category)
        if failure == "missing":
            raise addon_assembly.AddonUnavailableError(name)
        return SimpleNamespace(small_signal_stability=lambda params: addon_assembly.Report(
            broken, observe=broken if failure == "observe" else None, times=(0.0,)))

    monkeypatch.setattr(addon_assembly, "import_addon", provider)
    with pytest.warns(RuntimeWarning, match="--report"):
        assert peslite.main([*args, f"--report=small_signal_stability,{grid}"]) == 0
    report = json.loads((tmp_path / "gfl-example_report.json").read_text())
    assert report["grid_code"]["status"] == "fail"
    if failure == "missing":
        assert "small_signal_stability" not in report
    else:
        assert report["small_signal_stability"]["status"] == "error"


@pytest.mark.parametrize("selection", ["unknown", "grid_code:missing.json",
                                      "small_signal_stability,small_signal_stability"])
def test_invalid_report_request_stops_before_simulation(tmp_path, selection, capsys):
    assert peslite.main(_args(tmp_path, "--json", "--report=" + selection)) == 2
    error = json.loads(capsys.readouterr().out)["error"]
    assert error["code"] == "configuration_error"
    assert selection.split(",")[0] in error["message"]
    assert not (tmp_path / "summary.json").exists()


@pytest.mark.parametrize("options", [{"unit": "unknown"}, {"checks": {}},
                                    {"checks": {"test": {"signal": "p", "start": 2,
                                                         "end": 1, "minimum": 0}}}])
def test_bad_grid_settings_are_rejected_before_running(tmp_path, options, capsys):
    args, grid = _grid_args(tmp_path, **options)
    assert peslite.main([*args, f"--report={grid}", "--json"]) == 2
    assert "grid_code" in json.loads(capsys.readouterr().out)["error"]["message"]
    assert not (tmp_path / "summary.json").exists()


def test_online_settings_and_watch_validation(tmp_path, capsys):
    settings = tmp_path / "online.json"
    args = _args(tmp_path, f"--report=small_signal_stability:{settings}", "--json")
    settings.write_text(json.dumps({"watch": ["unknown.signal"]}))
    assert peslite.main(args) == 2
    assert "unknown watch" in json.loads(capsys.readouterr().out)["error"]["message"]
    assert not (tmp_path / "summary.json").exists()
    settings.write_text(json.dumps({"interval": .0005, "watch": ["output.u"]}))
    assert peslite.main(args) == 0
    payload = json.loads((tmp_path / "buck-example_report.json").read_text())
    assert payload["small_signal_stability"]["checks"] == 3


def test_missing_declared_dependency_skips_its_report(tmp_path, monkeypatch):
    args, grid = _grid_args(tmp_path)
    original = addon_assembly.import_addon

    def missing(name, category):
        if name == "grid_code":
            raise ModuleNotFoundError(name="peslite.addons.functions.offline_analysis")
        return original(name, category)

    monkeypatch.setattr(addon_assembly, "import_addon", missing)
    with pytest.warns(RuntimeWarning, match="grid_code requires .*offline_analysis"):
        assert peslite.main([*args, f"--report={grid}"]) == 0
    assert (tmp_path / "summary.json").is_file()
    assert not (tmp_path / "plant.csv").exists()
    assert not list(tmp_path.glob("*_report.json"))
