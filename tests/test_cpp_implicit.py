"""Native implicit integration over the same AC, DC and coupled-link netlists."""

import numpy as np
import pytest

import peslite
from peslite.assembly.cpp import _implicit_solver, _mode_jacobian
from conftest import EXAMPLES
from test_cpp_export import _compiler, _final_csv, _run_generated

pytestmark = pytest.mark.long


def test_native_implicit_factor_assembles_only_required_blocks():
    source = _implicit_solver(
        "radau", "integrate", "", "1e-6", "1e-9", "1e-6", "",
        n_states=5, groups=((0, 1), (2, 3)), interface=(4,),
    )
    assert "stage_entry" in source
    assert "std::vector<double> matrix(n * n)" not in source


def test_native_modes_are_found_by_their_values_on_every_target():
    """No hash of std::size_t width, which has 32 bits in WebAssembly, stands for a mode."""
    source = _mode_jacobian(2, "")
    assert "std::map<StructuralMode, std::size_t> implicit_slots;" in source
    assert "hash" not in source


def test_native_radau_group_interface_matches_python(tmp_path):
    params = peslite.load(EXAMPLES / "two-converters-example.pes", **{
        "events.connect_vsc_1.t": 0.0,
        "events.connect_vsc_2.t": 0.0,
        "simulation.solver.type": "fixed",
        "simulation.solver.method": "radau",
        "simulation.solver.circuit_model": "nodal",
        "simulation.solver.rtol": 1e-8,
        "simulation.solver.atol": 1e-9,
        "simulation.solver.linearisations": 0,
        "simulation.t_end": 2e-4,
        "simulation.progress.enable": 0,
        "simulation.energy_check": "off",
        "simulation.output.states": True,
        "simulation.output.signals": False,
        "simulation.output.energy": False,
    })
    structure = peslite.System(params).model.linear_structure()
    assert len(structure.groups) > 1 and structure.interface.size
    _compare_native(params, tmp_path)


def _compare_native(params, tmp_path, *, variables=(), rtol=1e-8, atol=1e-9,
                    tables=("states.csv",)):
    compiler = _compiler()
    if compiler is None:
        pytest.skip("no C++17 compiler installed")
    _source, native, python = _run_generated(params, tmp_path / "native", compiler, variables=variables)
    expected = None
    for table in tables:
        actual, expected = _final_csv(native / table), _final_csv(python / table)
        assert actual.keys() == expected.keys()
        np.testing.assert_allclose(
            list(actual.values()), list(expected.values()), rtol=rtol, atol=atol,
            err_msg=table,
        )
    return expected


@pytest.mark.parametrize("case,duration", [("gfl-example", 2e-4), ("buck-example", 2e-4),
                                          ("wpt-example", 2e-5)])
@pytest.mark.parametrize("form", ["device", "statewise", "nodal"])
@pytest.mark.parametrize("method", ["RK4", "trapezoidal", "radau"])
def test_native_solver_netlist_matches_python(case, duration, form, method, tmp_path):
    changes = {
        "simulation.solver.type": "fixed",
        "simulation.solver.method": method,
        "simulation.solver.circuit_model": form,
        "simulation.solver.rtol": 1e-8,
        "simulation.solver.atol": 1e-9,
        "simulation.solver.linearisations": 0,
        "simulation.t_end": duration,
        "simulation.progress.enable": 0,
        "simulation.energy_check": "off",
        "simulation.output.states": True,
        "simulation.output.signals": False,
        "simulation.output.energy": False,
    }
    if case == "gfl-example":
        changes.update({"events.connect_vsc.t": 0.0, "events.connect_vsc.ramp": 0.005})
    params = peslite.load(EXAMPLES / (case + ".pes"), **changes)
    _compare_native(params, tmp_path)


@pytest.mark.parametrize("case", ["wpt-phase-shift-example", "wpt-scc-example"])
@pytest.mark.parametrize("form", ["device", "statewise", "nodal"])
@pytest.mark.parametrize("method", ["trapezoidal", "radau"])
def test_native_implicit_switching_commutations(case, form, method, tmp_path):
    params = peslite.load(EXAMPLES / (case + ".pes"), **{
        "simulation.solver.type": "fixed", "simulation.solver.method": method,
        "simulation.solver.circuit_model": form,
        "simulation.solver.rtol": 1e-8, "simulation.solver.atol": 1e-9,
        "simulation.solver.linearisations": 0, "simulation.t_end": 6e-5,
        "simulation.progress.enable": 0, "simulation.energy_check": "off",
        "simulation.output.states": True,
        "simulation.output.signals": case == "wpt-scc-example",
        "simulation.output.energy": False,
    })
    # Hybrid trajectories can amplify cross-language factorization roundoff after a commutation.
    final = _compare_native(
        params, tmp_path, rtol=2e-5, atol=1e-9,
        tables=("states.csv", "plant.csv") if case == "wpt-scc-example" else ("states.csv",),
    )
    selected = (value for name, value in final.items()
                if (name != "t" if case == "wpt-scc-example"
                    else name.startswith("charger.link.")))
    assert max(map(abs, selected)) > 0.1


def test_native_export_traces_amplitude_normalised_pll(tmp_path):
    params = peslite.load(EXAMPLES / "gfl-example.pes", **{
        "simulation.t_end": 2e-4,
        "simulation.progress.enable": False,
        "simulation.energy_check": "off",
        "units.vsc.ctrl.loops.SRFPLL": {
            "bandwidth": 20.0,
            "normalisation": "amplitude",
        },
    })
    _compare_native(params, tmp_path, rtol=1e-10, atol=1e-11)


@pytest.mark.parametrize(("case", "options", "stiff"), [
    ("gfl", {"simulation.t_end": 0.005, "simulation.solver.rtol": 1e-8,
             "simulation.solver.atol": 1e-10}, False),
    ("cable-gfl", {"simulation.t_end": 0.002, "simulation.solver.rtol": 1e-4,
                   "simulation.solver.atol": 1e-6, "elements.cable1.sections": 8,
                   "elements.cable1.length_km": 5.0}, True),
])
def test_native_auto_matches_python(case, options, stiff, tmp_path):
    params = peslite.load(EXAMPLES / f"{case}-example.pes", **{
        "simulation.solver.type": "adaptive", "simulation.solver.method": "auto",
        "simulation.solver.linearisations": 0, "simulation.progress.enable": 0,
        "simulation.energy_check": "off", "simulation.output.states": True, **options,
    })
    simulation = peslite.Simulation(params)
    simulation.run(out_dir=tmp_path / "probe")
    assert simulation.solver.exponential is stiff and simulation.solver.switches == int(stiff)
    # Cross-backend differences must stay within 1% of the requested step tolerances.
    _compare_native(params, tmp_path, rtol=simulation.solver.rtol * 0.01,
                    atol=simulation.solver.atol * 0.01)
    text = (tmp_path / "native" / "peslite.cpp").read_text(encoding="utf-8")
    assert "integrate_exponential" in text and "integrate_dp45" in text


def test_native_export_keeps_python_adaptive_methods_explicit(tmp_path):
    params = peslite.load(EXAMPLES / "gfl-example.pes", **{
        "simulation.solver.type": "adaptive", "simulation.solver.method": "BDF",
    })
    with pytest.raises(TypeError, match="supported solver"):
        peslite.export(params, "cpp", tmp_path / "unsupported")


def test_native_adaptive_commutation_requires_a_finite_observation_step(tmp_path):
    params = peslite.load(EXAMPLES / "wpt-phase-shift-example.pes", **{
        "simulation.solver.type": "adaptive",
        "simulation.solver.method": "DP45",
        "simulation.solver.max_step": float("inf"),
    })
    with pytest.raises(ValueError, match="max_step must be finite"):
        peslite.export(params, "cpp", tmp_path / "unbounded")


def test_native_fixed_explicit_reuses_the_stiff_mode_fallback(tmp_path):
    params = peslite.load(EXAMPLES / "boost-example.pes").replace(**{
        "units.converter.bridge.model": "switching",
        "units.converter.bridge.switch_resistance": 1e-6,
        "units.converter.bridge.diode_resistance": 1e-6,
        "units.converter.ctrl": {
            "type": "open_loop",
            "period": 50e-6,
            "computation": 0.0,
            "loops": {"DutyModulation": {}},
            "references": {"duty": 0.5},
        },
        "simulation.initial.states.converter.dclink.u_C": 0.0,
        "simulation.solver.type": "fixed",
        "simulation.solver.method": "RK4",
        "simulation.solver.dt": 0.125e-6,
        "simulation.t_end": 1e-4,
        "simulation.progress.enable": False,
        "simulation.energy_check": "off",
        "simulation.output.states": True,
        "simulation.output.signals": False,
        "simulation.output.energy": False,
    })
    compiler = _compiler()
    if compiler is None:
        pytest.skip("no C++17 compiler installed")
    source, native, python = _run_generated(params, tmp_path / "native", compiler)
    assert "integrate_stiff" in source.read_text(encoding="utf-8")
    actual = _final_csv(native / "states.csv")
    expected = _final_csv(python / "states.csv")
    np.testing.assert_allclose(
        list(actual.values()), list(expected.values()), rtol=2e-8, atol=2e-9
    )
    assert actual["converter.dclink.u_C"] > 0.0


@pytest.mark.parametrize("method", ["radau", "RK4"])
def test_native_stiff_cable_matches_python(method, tmp_path):
    params = peslite.load(EXAMPLES / "cable-gfl-example.pes", **{
        "elements.cable1.sections": 10,
        "elements.cable1.length_km": 5.0,
        "simulation.solver.type": "fixed",
        "simulation.solver.method": method,
        "simulation.solver.circuit_model": "statewise",
        "simulation.solver.rtol": 1e-8,
        "simulation.solver.atol": 1e-9,
        "simulation.t_end": 5e-4,
        "simulation.progress.enable": 0,
        "simulation.energy_check": "off",
        "simulation.output.states": True,
        "simulation.output.signals": False,
        "simulation.output.energy": False,
    })
    _compare_native(params, tmp_path)


@pytest.mark.parametrize("method", ["trapezoidal", "radau"])
@pytest.mark.parametrize("variables", [(), ("common",), ("all",)])
def test_native_implicit_parameters_and_events(method, variables, tmp_path):
    params = peslite.load(EXAMPLES / "buck-example.pes", **{
        "simulation.solver.method": method,
        "simulation.t_end": 2e-4, "simulation.progress.enable": 0,
        "simulation.energy_check": "off", "simulation.solver.linearisations": 0,
        "simulation.output.states": True, "simulation.output.signals": False,
        "simulation.output.energy": False,
        "events.load_step": {"type": "set", "t": 1e-4, "set": {"elements.load.r": 12.0}},
    })
    _compare_native(params, tmp_path, variables=variables)
