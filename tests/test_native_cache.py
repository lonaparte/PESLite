"""Exported C++ runs reuse builds without sharing simulation parameters."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import numpy as np
import pytest

import peslite
from peslite import cli
from peslite.assembly import cpp
from peslite.assembly.cpp import _compiler, _CppExport, _RuntimeParameter, compile_source
from peslite.assembly.syntax import from_dict
from peslite.cli import _export_main
from conftest import EXAMPLES


pytestmark = [pytest.mark.long, pytest.mark.serial]


def _case():
    return from_dict({
        "base": {"s_base": 1.0},
        "buses": {"node": {"phases": 1, "c": 1e-3}},
        "elements": {"load": {"type": "resistor", "bus": "node", "r": 2.0}},
        "simulation": {
            "t_end": 1e-4,
            "initial": {"states": {"node.u_C": 1.0}},
            "energy_check": "off", "progress": {"enable": False},
            "solver": {"type": "fixed", "method": "rk4", "dt": 1e-6},
            "output": {"period": 1e-5, "states": True, "energy": False},
        },
    })


def test_compiler_preserves_driver_name(tmp_path, monkeypatch):
    target = tmp_path / "clang"
    target.touch()
    driver = tmp_path / "compiler directory" / "clang++"
    driver.parent.mkdir()
    driver.symlink_to(target)
    monkeypatch.setattr(shutil, "which", lambda command: str(driver))
    assert _compiler("clang++") == (str(driver),)
    monkeypatch.setattr(shutil, "which", lambda command: command)
    assert _compiler(str(driver)) == (str(driver),)
    assert _compiler(f'"{driver}" -Wall') == (str(driver), "-Wall")
    assert _compiler([str(driver), "-Iinclude dir"]) == (str(driver), "-Iinclude dir")


@pytest.fixture
def case(tmp_path, monkeypatch):
    if shutil.which("c++") is None:
        pytest.skip("a C++ compiler is required")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setattr(cli, "_RESULTS", tmp_path / "output")
    case = tmp_path / "case.pes"
    peslite.dump(_case(), case)
    return case


def test_export_run_replays_adjustable_defaults(case, monkeypatch):
    args = [str(case), "simulation.t_end", "--run", "--json"]
    first = _export_main(args)
    tuned = [*args, "--set", "simulation.t_end=2e-4"]
    changed = _export_main(tuned)
    assert not first.payload["export"]["run"]["build_cache_hit"]
    assert changed.payload["export"]["run"]["build_cache_hit"]
    assert changed.payload["simulation"]["t_stop"] == pytest.approx(2e-4)
    results = cli._RESULTS / case.stem
    files = [results / name for name in ("simulation.pes", "states.csv")]
    replayed = [file.read_bytes() for file in files]
    assert _export_main(args).payload["simulation"]["t_stop"] == pytest.approx(1e-4)

    # A regular file in place of the cache directory forces an independent build.
    monkeypatch.setenv("XDG_CACHE_HOME", str(case))
    fresh = _export_main(tuned)
    assert not fresh.payload["export"]["run"]["build_cache_hit"]
    assert [file.read_bytes() for file in files] == replayed


def test_export_run_reports_the_run_as_the_run_command_does(case, capsys):
    for build in ("compiled", "cached"):
        assert _export_main([str(case), "simulation.t_end", "--run"]) == 0
        wrote, completed = capsys.readouterr().out.splitlines()
        assert wrote == f"wrote {Path('export/case/peslite.cpp')}"
        assert completed.startswith("Completed: t = 0.0001 s, wall = ")
        assert completed.endswith(f" s, {build} simulator, output = {cli._RESULTS / 'case'}")


def require_wasm():
    if not os.environ.get("WASI_SDK_PATH") and not shutil.which("wasm32-wasip1-clang++"):
        pytest.skip("set WASI_SDK_PATH to test WebAssembly export")
    if not shutil.which("node"):
        pytest.skip("Node.js is required to run the WASI module")


def test_wasm_export_and_cached_run_preserve_standalone_defaults(tmp_path, monkeypatch):
    require_wasm()
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setattr(cli, "_RESULTS", tmp_path / "output")
    case = tmp_path / "case.pes"
    params = _case().replace(**{"simulation.output.precision": 17})
    peslite.dump(params, case)
    out = tmp_path / "module with spaces"
    exported = peslite.export(params, "wasm", out, name=case.stem, variables=("simulation.t_end",))
    module = out / "peslite.wasm"
    assert exported.format == "wasm" and module in exported.files
    assert module.read_bytes()[:4] == b"\0asm"
    args = [str(case), "simulation.t_end", "--wasm", "--out", str(out), "--run", "--json"]
    first = _export_main(args)
    assert first.payload["export"]["format"] == "wasm"
    assert first.payload["export"]["run"]["build_cache_hit"]
    assert first.payload["simulation"]["t_stop"] == pytest.approx(1e-4)
    python_out = tmp_path / "python"
    peslite.Simulation(params).run(out_dir=python_out)

    def states(directory):
        return np.loadtxt(directory / "states.csv", delimiter=",", skiprows=1)

    np.testing.assert_allclose(states(cli._RESULTS / case.stem), states(python_out),
                               rtol=1e-12, atol=1e-14)
    changed = _export_main([*args, "--set", "simulation.t_end=2e-4"])
    assert not changed.payload["export"]["run"]["build_cache_hit"]
    assert changed.payload["simulation"]["t_stop"] == pytest.approx(2e-4)


def test_large_parameter_sets_keep_the_same_build_identity(tmp_path):
    source = tmp_path / "peslite.cpp"

    def inputs(offset):
        variables = tuple(_RuntimeParameter.named(f"elements.load{i}.r", i + offset)
                          for i in range(1500))
        source.write_text("\n".join(item.declaration(item.default) for item in variables),
                          encoding="utf-8")
        return _CppExport("cpp", tmp_path, (source,), variables=variables).build_inputs()

    original, _ = inputs(1.0)
    changed, assignments = inputs(2.0)
    assert changed == original
    assert len(assignments) > 24 * 1024
    assert assignments.decode().splitlines() == [
        f"elements.load{i}.r={i + 2.0}" for i in range(1500)
    ]


def test_common_cache_distinguishes_controller_gains_from_compiled_inputs(tmp_path):
    p = peslite.load(EXAMPLES / "gfl-example.pes", **{"units.vsc.bridge.model": "switching"})
    gain = "units.vsc.ctrl.loops.CurrentLoop.bandwidth"

    def inputs(name="run", **changes):
        result = peslite.export(p.replace(**changes), "cpp", tmp_path, name=name, variables=("common",))
        return result.build_inputs()

    original, _ = inputs()
    tuned, assignments = inputs("renamed", **{gain: 350.0})
    assert tuned == original
    assert f"{gain}=350.0".encode() in assignments.splitlines()
    assert b"sources.grid.f=" not in assignments
    for path, value in (("buses.pcc.c", p.buses["pcc"].c / 10),
                        ("events.connect_vsc.t", 0.15), ("units.vsc.pwm.f_sw", 10000.0)):
        changed, _ = inputs(**{path: value})
        assert changed != original, path


def test_export_run_reuses_the_generated_program(case, tmp_path):
    renamed = case.with_name("renamed.pes")
    shutil.copyfile(case, renamed)
    first = _export_main([str(case), "--run", "--out", "first", "--json"])
    second = _export_main([str(renamed), "--run", "--out", "second", "--json"])
    changed = _export_main([
        str(case), "--run", "--out", "changed", "--json",
        "--set", "elements.load.r=3.0",
    ])

    assert first.code == second.code == changed.code == 0
    assert not first.payload["export"]["run"]["build_cache_hit"]
    assert second.payload["export"]["run"]["build_cache_hit"]
    assert not changed.payload["export"]["run"]["build_cache_hit"]
    assert first.payload["simulation"]["status"] == "completed"
    assert first.payload["simulation"]["t_stop"] == pytest.approx(1e-4)
    assert (tmp_path / "first" / "peslite.cpp").is_file()
    assert "output/renamed" in (tmp_path / "second" / "peslite.cpp").read_text(encoding="utf-8")
    assert (tmp_path / "output" / "renamed" / "summary.json").is_file()
    assert (tmp_path / "output" / "case" / "summary.json").is_file()


@pytest.mark.parametrize("suffix", sorted({".exe", cpp._EXECUTABLE_SUFFIX}))
def test_build_cache_evicts_least_recently_used_program(case, tmp_path, monkeypatch, suffix):
    monkeypatch.setattr(cpp, "_EXECUTABLE_SUFFIX", suffix)
    cache = tmp_path / "builds"
    source = tmp_path / "test.cpp"

    def build(number):
        source.write_text(f"int main() {{ return {number}; }}", encoding="utf-8")
        return compile_source(source, cache_dir=cache)

    first = build(1).executable
    assert first.suffix == suffix
    second = build(2).executable
    unrelated = cache / "notes"
    unrelated.write_text("keep", encoding="utf-8")
    linked = cache / ("a" * 64 + suffix)
    linked.symlink_to(first)
    os.utime(first, (1, 1))
    os.utime(second, (2, 2))
    assert build(1).cache_hit
    monkeypatch.setattr(cpp, "_BUILD_CACHE_BYTES", first.stat().st_size + second.stat().st_size)
    third = build(3).executable
    assert first.is_file() and third.is_file()
    assert not second.exists()
    assert unrelated.is_file() and linked.is_symlink()


@pytest.mark.parametrize("reason", ["unavailable", "oversize", "publish"])
def test_uncached_build_runs_and_is_cleaned_up(case, tmp_path, monkeypatch, reason):
    source = tmp_path / "test.cpp"
    source.write_text("int main() { return 0; }", encoding="utf-8")
    cache = tmp_path / "builds"
    if reason == "unavailable":
        cache.touch()
    elif reason == "oversize":
        monkeypatch.setattr(cpp, "_BUILD_CACHE_BYTES", 1)
    else:
        def denied(*args):
            raise PermissionError
        monkeypatch.setattr(os, "replace", denied)
    build = compile_source(source, cache_dir=cache)
    assert not build.cache_hit
    assert build.run(tmp_path).returncode == 0
    assert not build.executable.parent.exists()
