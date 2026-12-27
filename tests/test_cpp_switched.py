"""Deterministic native lowering of independent run-time switch clusters."""

import csv
import json
import subprocess

import numpy as np
import pytest

import peslite
from peslite.assembly.syntax import from_dict
from conftest import EXAMPLES
from test_cpp_parameters import _compile, _compiler

pytestmark = pytest.mark.long


def _interleaved(units: int, *, t_end: float = 0.004) -> dict:
    """Open-loop interleaved Buck converters with independently switched filter branches."""
    tree = {
        "base": {"s_base": 500.0, "v_ll_rms": 230.0, "f0": 50.0},
        "buses": {"output": {"phases": 1, "c": 100e-6 * units}},
        "elements": {"load": {"type": "resistor", "bus": "output", "r": 2.0 / units}},
        "units": {},
        "simulation": {
            "t_end": t_end,
            "solver": {"type": "fixed", "method": "RK4", "dt": 2.5e-6,
                       "linearisations": 0},
            "output": {"period": 5e-5, "signals": True, "precision": 17},
            "progress": {"enable": False},
            "energy_check": "off",
        },
    }
    for index in range(units):
        tree["units"][f"conv{index}"] = {
            "type": "dc_converter",
            "bus": "output",
            "filter": {"l_f": 0.5e-3, "r_f": 0.05},
            "dclink": {"vdc_ref": 48.0, "source": {"type": "voltage"}},
            "pwm": {"f_sw": 20000.0, "carrier_phase": index / units},
            "bridge": {"model": "switching"},
            "ctrl": {"type": "open_loop", "loops": {"DutyModulation": {}},
                     "references": {"duty": 0.4}},
        }
    return tree


def _rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def test_independent_switches_grow_locally_and_export_deterministically(tmp_path):
    sizes = {}
    for units in (2, 4, 8):
        first = tmp_path / f"units-{units}-first"
        second = tmp_path / f"units-{units}-second"
        params = from_dict(_interleaved(units))
        peslite.export(params, "cpp", first)
        peslite.export(params, "cpp", second)
        source = (first / "peslite.cpp").read_bytes()
        assert source == (second / "peslite.cpp").read_bytes()
        sizes[units] = len(source)
    assert sizes[8] < 4 * sizes[4] < 16 * sizes[2]


def test_independent_switch_clusters_match_the_python_run(tmp_path):
    params = from_dict(_interleaved(4, t_end=0.0004))
    executable = _compile(params, tmp_path / "native", variables=())
    subprocess.run([str(executable), str(tmp_path / "cpp-output")], check=True, timeout=30)
    peslite.Simulation(params).run(out_dir=tmp_path / "python-output")
    for name in ("states.csv", "plant.csv"):
        native = _rows(tmp_path / "cpp-output" / name)
        python = _rows(tmp_path / "python-output" / name)
        assert [row["t"] for row in native] == [row["t"] for row in python]
        columns = [key for key in python[0] if key != "t"]
        actual = np.array([[float(row[key]) for key in columns] for row in native])
        expected = np.array([[float(row[key]) for key in columns] for row in python])
        np.testing.assert_allclose(actual, expected, rtol=2e-9, atol=2e-9, err_msg=name)


def test_inline_and_table_networks_match_through_commutations(tmp_path, monkeypatch):
    from peslite.assembly import cpp

    tree = _interleaved(1, t_end=0.002)
    tree["units"]["conv0"]["bridge"]["lower_controlled"] = False
    tree["elements"]["load"]["r"] = 200.0
    params = from_dict(tree)
    for mode in ("inline", "table"):
        if mode == "table":
            monkeypatch.setattr(cpp, "_NETWORK_INLINE_BUDGET", 0)
        project = tmp_path / mode
        executable = _compile(params, project, variables=())
        source = (project / "peslite.cpp").read_text(encoding="utf-8")
        assert "_physical(" in source
        assert ("physical_offsets" in source) == (mode == "table")
        subprocess.run([executable, project / "output"], check=True, timeout=30)
    for name in ("states.csv", "plant.csv"):
        assert (tmp_path / "inline/output" / name).read_bytes() == (
            tmp_path / "table/output" / name
        ).read_bytes()


def test_a_sampled_unit_acts_only_at_its_own_native_boundaries(tmp_path):
    """Dispatching every native unit at every boundary gives the same run."""
    import re

    compiler = _compiler()
    if compiler is None:
        pytest.skip("no C++17 compiler installed")
    project = tmp_path / "native"
    peslite.export(from_dict(_interleaved(3, t_end=0.0004)), "cpp", project)
    due = (project / "peslite.cpp").read_text(encoding="utf-8")
    every, guards = re.subn(r"const bool (due_\w+) = [^;]*;", r"const bool \1 = true;", due)
    assert guards == 3 and due.count("if (due_") == 9
    for name, source in (("due", due), ("every", every)):
        (project / f"{name}.cpp").write_text(source, encoding="utf-8")
        subprocess.run([compiler, "-O2", "-DNDEBUG", "-std=c++17", str(project / f"{name}.cpp"),
                        "-o", str(project / name)], check=True, timeout=60)
        subprocess.run([str(project / name), str(tmp_path / f"{name}-output")],
                       check=True, timeout=30)
    for name in ("states.csv", "plant.csv"):
        assert ((tmp_path / "due-output" / name).read_bytes()
                == (tmp_path / "every-output" / name).read_bytes())


@pytest.mark.parametrize("method", ["exponential", "auto"])
@pytest.mark.parametrize("diode", [False, True])
def test_native_exponential_steps_match_the_python_run(tmp_path, diode, method):
    """Compare native and Python integration across committed switching edges."""
    compiler = _compiler()
    if compiler is None:
        pytest.skip("no C++17 compiler installed")
    tree = _interleaved(1 if diode else 2, t_end=0.0004)
    tree["simulation"]["solver"] = {"type": "adaptive", "method": method,
                                    "rtol": 1e-6, "atol": 1e-9}
    if diode:
        tree["units"]["conv0"]["bridge"]["lower_controlled"] = False
        tree["elements"]["load"]["r"] = 200.0
        tree["simulation"]["solver"]["max_step"] = 1e-5  # native commutation probe
    params = from_dict(tree)
    project = tmp_path / "native"
    peslite.export(params, "cpp", project)
    executable = project / "peslite"
    subprocess.run([compiler, "-O2", "-DNDEBUG", "-std=c++17", str(project / "peslite.cpp"),
                    "-o", str(executable)], check=True, timeout=60)
    subprocess.run([str(executable), str(tmp_path / "cpp-output")], check=True, timeout=30)
    simulation = peslite.Simulation(params)
    simulation.run(out_dir=tmp_path / "python-output")
    if method == "auto":
        assert not simulation.solver.exponential and simulation.solver.switches == 0
    for name in ("states.csv", "plant.csv"):
        native = _rows(tmp_path / "cpp-output" / name)
        python = _rows(tmp_path / "python-output" / name)
        assert [row["t"] for row in native] == [row["t"] for row in python]
        columns = [key for key in python[0] if key != "t"]
        actual = np.array([[float(row[key]) for key in columns] for row in native])
        expected = np.array([[float(row[key]) for key in columns] for row in python])
        # Commutation is located independently on the two adaptive time grids.
        np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12, err_msg=name)


@pytest.mark.parametrize("example, method, t_end", [
    ("wpt-example", "exponential", 0.0002),  # a phase-shift ratio held per interval
    ("buck-example", "auto", 0.01),  # an averaged branch with an equation of its own
])
def test_native_exponential_steps_measure_the_same_jacobian_as_python(tmp_path, example, method, t_end):
    """Both runs take every Jacobian column from the right-hand side they integrate and key
    it by the discrete mode alone: they evaluate it equally often and agree to rounding."""
    compiler = _compiler()
    if compiler is None:
        pytest.skip("no C++17 compiler installed")
    params = peslite.load(EXAMPLES / f"{example}.pes", **{
        "simulation.solver.type": "adaptive", "simulation.solver.method": method,
        "simulation.solver.rtol": 1e-6, "simulation.solver.atol": 1e-9,
        "simulation.solver.linearisations": 0, "simulation.progress.enable": 0,
        "simulation.t_end": t_end, "simulation.output.precision": 17,
    })
    project = tmp_path / "native"
    peslite.export(params, "cpp", project)
    executable = project / "peslite"
    subprocess.run([compiler, "-O2", "-DNDEBUG", "-std=c++17", str(project / "peslite.cpp"),
                    "-o", str(executable)], check=True, timeout=120)
    subprocess.run([str(executable), str(tmp_path / "cpp-output")], check=True, timeout=60)
    result = peslite.Simulation(params).run(out_dir=tmp_path / "python-output")
    summary = json.loads((tmp_path / "cpp-output" / "summary.json").read_text(encoding="utf-8"))
    assert summary["n_rhs"] == result.n_rhs
    native = _rows(tmp_path / "cpp-output" / "states.csv")
    python = _rows(tmp_path / "python-output" / "states.csv")
    assert [row["t"] for row in native] == [row["t"] for row in python]
    columns = [key for key in python[0] if key != "t"]
    actual = np.array([[float(row[key]) for key in columns] for row in native])
    expected = np.array([[float(row[key]) for key in columns] for row in python])
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12 * np.abs(expected).max())
