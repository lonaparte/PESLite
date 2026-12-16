"""Exported C++ runs reuse builds without sharing simulation parameters."""

from __future__ import annotations

import shutil

import pytest

import peslite
from peslite import cli
from peslite.assembly.cpp import _compiler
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
    driver = tmp_path / "clang++"
    driver.symlink_to(target)
    monkeypatch.setattr(shutil, "which", lambda command: str(driver))
    assert _compiler("clang++") == (str(driver),)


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


def test_export_run_replays_adjustable_defaults(case):
    args = [str(case), "simulation.t_end", "--run", "--json"]
    first = _export_main(args)
    changed = _export_main([*args, "--set", "simulation.t_end=2e-4"])
    assert not first.payload["export"]["run"]["build_cache_hit"]
    assert changed.payload["export"]["run"]["build_cache_hit"]
    assert changed.payload["simulation"]["t_stop"] == pytest.approx(2e-4)
    assert _export_main(args).payload["simulation"]["t_stop"] == pytest.approx(1e-4)


def test_common_cache_distinguishes_controller_gains_from_compiled_bounds(tmp_path):
    p = peslite.load(EXAMPLES / "gfl-example.pes", **{"units.vsc.bridge.model": "switching"})
    gain = "units.vsc.ctrl.loops.CurrentLoop.bandwidth"

    def inputs(**changes):
        result = peslite.export(p.replace(**changes), "cpp", tmp_path, variables=("common",))
        return result.build_inputs()

    original, _ = inputs()
    tuned, arguments = inputs(**{gain: 350.0})
    assert tuned == original
    assert f"--set={gain}=350.0" in arguments
    assert not any("--set=sources.grid.f=" in arg for arg in arguments)
    changed, _ = inputs(**{"buses.pcc.c": p.buses["pcc"].c / 10})
    assert changed != original


def test_export_run_reuses_the_generated_program(case, tmp_path):
    first = _export_main([str(case), "--run", "--out", "first", "--json"])
    second = _export_main([str(case), "--run", "--out", "second", "--json"])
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
    assert (tmp_path / "output" / "case" / "summary.json").is_file()
