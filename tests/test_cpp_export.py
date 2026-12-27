"""Standalone C++ export: API, CLI layout and numerical smoke tests."""

from __future__ import annotations

import csv
import json
import math
import re
import shutil
import subprocess
from dataclasses import field
from pathlib import Path

import pytest
import numpy as np
import yaml

import peslite
from conftest import EXAMPLES
from peslite.assembly.syntax import from_dict, read_tree, to_dict
from peslite.components import Bag, Port
from peslite.assembly.elements import Element
from peslite.solver import BlackBoxSubsystem
from test_measurement_network import load_case

pytestmark = pytest.mark.long


class _ConditionalState(Bag):
    __slots__ = ("i",)


class _ConditionalInput(Bag):
    __slots__ = ("u",)


class _ConditionalOutput(Bag):
    __slots__ = ("i",)


class _ConditionalModel:
    state_names = ("i",)
    outputs_need_inputs = False

    def __init__(self, inductance, resistance_low, resistance_high, threshold):
        self.inductance = inductance
        self.resistance_low = resistance_low
        self.resistance_high = resistance_high
        self.threshold = threshold
        self.state = _ConditionalState(i=0j)
        self.input = _ConditionalInput(u=0j)
        self.output = _ConditionalOutput(i=0j)
        self.port = Port(
            self, "power", voltage=self.input.u, current=self.output.i, scale=1.5,
            effort="input.u", flow="output.i"
        )

    def set_outputs(self, t):
        self.output.i = self.state.i

    def rhs(self, t):
        resistance = (self.resistance_high
                      if abs(self.state.i) > self.threshold else self.resistance_low)
        return ((self.input.u - resistance * self.state.i) / self.inductance,)


class _ConditionalElement(Element):
    type = "test_conditional_element"

    class Params:
        bus: str = field(metadata={"connection": True, "runtime": False})
        inductance: float
        resistance_low: float
        resistance_high: float
        threshold: float

    def __init__(self, name, cfg, buses, p):
        self.name, self.cfg = name, cfg
        self.model = _ConditionalModel(
            cfg.inductance, cfg.resistance_low, cfg.resistance_high, cfg.threshold
        )

    def subsystems(self):
        return {self.name: self.model}

    def connections(self):
        return {}

    def port_bindings(self):
        return ((self.cfg.bus, self.model.port),)

    def signals(self):
        return {f"{self.name}.i": self.model.output.i,
                f"{self.name}.i_mag": abs(self.model.output.i)}


class _BlackBoxElement(Element):
    type = "test_black_box"

    class Params:
        decay: float
        initial: float
        native: bool = True

    def __init__(self, name, cfg, buses, p):
        self.name = name
        self.model = BlackBoxSubsystem(
            lambda _t, state, _inputs: state,
            inputs=(),
            outputs=("y",),
            state={"x": cfg.initial},
            rhs=lambda _t, state, _inputs: -cfg.decay * state,
            feedthrough=(),
            cpp_export=cfg.native,
            observer=True,
        )

    def subsystems(self):
        return {self.name: self.model}

    def connections(self):
        return {}

    def port_bindings(self):
        return ()

    def signals(self):
        return {f"{self.name}.y": self.model.output.y}


class _DiscreteBlackBoxElement(Element):
    type = "test_discrete_black_box"

    class Params:
        period: float = field(metadata={"structural": True})
        increment: float
        initial: float

    def __init__(self, name, cfg, buses, p):
        self.name = name
        self.model = BlackBoxSubsystem(
            lambda _t, state, _inputs: state,
            inputs=(),
            outputs=("y",),
            state={"hidden": cfg.initial},
            update=lambda _t, state, _inputs: state + cfg.increment,
            period=cfg.period,
            feedthrough=(),
            observer=True,
        )
        self.lag = BlackBoxSubsystem(
            lambda _t, state, _inputs: state,
            inputs=("y",),
            outputs=("z",),
            state={"z": 0.0},
            rhs=lambda _t, state, inputs: inputs - state,
            feedthrough=(),
            observer=True,
        )

    def subsystems(self):
        return {self.name: self.model, f"{self.name}.lag": self.lag}

    def connections(self):
        return {(self.lag, "y"): (self.model, "y")}

    def port_bindings(self):
        return ()

    def signals(self):
        return {f"{self.name}.y": self.model.output.y}


def _compiler() -> str | None:
    return next((path for name in ("c++", "g++", "clang++")
                 if (path := shutil.which(name)) is not None), None)


def _summary(path: Path) -> dict:
    return json.loads((path / "summary.json").read_text(encoding="utf-8"))


def _final_csv(path: Path) -> dict[str, float]:
    with path.open(newline="", encoding="utf-8") as stream:
        return {key: float(value) for key, value in list(csv.DictReader(stream))[-1].items()}


def _run_generated(params, project: Path, compiler: str, *, variables=()):
    peslite.export(params, "cpp", project, name=project.name, variables=variables)
    source = project / "peslite.cpp"
    executable = project / "peslite"
    subprocess.run(
        [compiler, "-O3", "-DNDEBUG", "-std=c++17", str(source), "-o", str(executable)],
        check=True,
    )
    cpp_out, python_out = project / "cpp-output", project / "python-output"
    subprocess.run([str(executable), str(cpp_out)], check=True)
    peslite.Simulation(params).run(out_dir=python_out)
    return source, cpp_out, python_out


@pytest.mark.parametrize("case", ["port-injection", "series-port-injection", "reference-signal",
                                  "gfl"])
def test_native_time_signals_match_python(tmp_path, case):
    compiler = _compiler()
    if not compiler:
        pytest.skip("a C++17 compiler is required")
    tree = read_tree(EXAMPLES / f"{case}-example.pes")
    tree["simulation"]["t_end"] = 0.004
    tree["simulation"]["output"].update(precision=17, signals=True)
    if case == "gfl":
        tree["events"] = {}
        tree["units"]["vsc"]["bridge"] = {"model": "averaging"}
        tree["simulation"]["solver"] = {"type": "fixed", "method": "rk4", "dt": 1e-5}
        tree["elements"] = {"stimulus": {
            "type": "port_injection", "kind": "current", "bus": "pcc", "axis": "q",
            "amplitude": 5.0, "frequency": 75.0, "frame_frequency": 50.0,
            "tones": [120.0], "tone_amplitudes": [2.0], "tone_phases": [0.3],
        }}
        tree["signals"] = {"profile": {"time": [0.0, 0.001, 0.003],
                                       "value": [1.0, 1.01, 0.99], "interpolation": "pchip"}}
        tree["units"]["vsc"]["ctrl"]["references"] = {"vdc_ref_pu": "signals.profile"}
    if case == "reference-signal":
        tree["events"] = {"override": {"type": "set", "t": 0.003,
                                       "set": {"units.converter.ctrl.references.duty": 0.3}}}
    _, native, python = _run_generated(from_dict(tree), tmp_path / case, compiler,
                                       variables=("common",))
    for path in python.glob("*.csv"):
        expected = np.genfromtxt(path, delimiter=",", names=True)
        actual = np.genfromtxt(native / path.name, delimiter=",", names=True)
        assert actual.dtype.names == expected.dtype.names
        for column in expected.dtype.names:
            np.testing.assert_allclose(actual[column], expected[column], rtol=2e-8, atol=2e-8,
                                       err_msg=f"{path.name}: {column}")


@pytest.mark.parametrize(("outside", "error"), [
    ("error", "outside the table interval"), ("linear", "controller references.duty"),
])
def test_native_reference_limits_follow_runtime_duration(tmp_path, outside, error):
    compiler = _compiler()
    if not compiler:
        pytest.skip("a C++17 compiler is required")
    tree = read_tree(EXAMPLES / "reference-signal-example.pes")
    tree["signals"]["duty_profile"] = {"time": [0.0, 0.001], "value": [0.3, 0.8],
                                       "extrapolation": outside}
    tree["simulation"]["t_end"] = 0.0005
    _, native, _ = _run_generated(from_dict(tree), tmp_path / "table", compiler,
                                   variables=("simulation.t_end",))
    command = [native.parent / "peslite", native, "--set"]
    subprocess.run([*command, "simulation.t_end=0.001"], check=True)
    failed = subprocess.run([*command, "simulation.t_end=0.002"], capture_output=True, text=True)
    assert failed.returncode != 0 and error in failed.stderr


def test_native_reference_table_boundaries(tmp_path):
    from peslite.assembly.cpp import _REFERENCE_TABLE, _RUNTIME_SUPPORT, _reference_table
    from peslite.solver import TableSignal
    from peslite.solver.timing import TIME_EPS

    compiler = _compiler()
    if not compiler:
        pytest.skip("a C++17 compiler is required")
    tables = [TableSignal([0.25, 0.5, 1.0], [1.0, -0.5, 2.0], repeat=repeat,
                          interpolation=mode, extrapolation=outside)
              for mode in ("linear", "zero_order_hold", "cubic", "pchip")
              for outside in ("hold", "zero", "linear") for repeat in (True, False)]
    tables.append(TableSignal([0.5], [2.0]))
    times = (0.0, 0.25, 0.3, 0.5 - TIME_EPS / 2, 0.5, 0.65, 1.0, 1.25, 2.5)
    source = tmp_path / "tables.cpp"
    executable = tmp_path / "tables"
    lines = ["#include <algorithm>", "#include <cmath>", "#include <iostream>",
             "#include <stdexcept>", "#include <string_view>", f"constexpr double time_eps = {TIME_EPS};",
             _RUNTIME_SUPPORT, _REFERENCE_TABLE, "int main() {", "std::cout.precision(17);",
             f"const double times[] = {{{', '.join(map(str, times))}}};"]
    for i, table in enumerate(tables):
        lines += [_reference_table(f"r{i}", table),
                  f"for (auto t : times) std::cout << r{i}(t) << std::endl;"]
    source.write_text("\n".join([*lines, "}"]), encoding="utf-8")
    subprocess.run([compiler, "-std=c++17", str(source), "-o", str(executable)], check=True)
    values = subprocess.check_output([executable], text=True)
    np.testing.assert_allclose(np.fromstring(values, sep=" "),
                               [table(t) for table in tables for t in times], atol=1e-14, rtol=1e-14)


def _quick(mode: str):
    solver = ("adaptive", "DP45") if mode == "averaging" else ("fixed", "rk4")
    return peslite.load(EXAMPLES / "gfl-example.pes").replace(**{
        "units.vsc.bridge.model": mode,
        "simulation.solver.type": solver[0],
        "simulation.solver.method": solver[1],
        "simulation.solver.subsystems": {},
        "simulation.t_end": 0.202,
        "simulation.output.period": 1e-3,
        "simulation.energy_check": "off",
    })


def test_generated_cpp_retains_only_consumed_observations_and_reuses_step_storage(tmp_path):
    sources = []
    for signals in (False, True):
        project = tmp_path / str(signals).lower()
        params = _quick("switching").replace(**{
            "simulation.t_end": 1.0e-3,
            "simulation.output.signals": signals,
            "simulation.output.energy": False,
        })
        peslite.export(params, "cpp", project, name="case")
        sources.append((project / "peslite.cpp").read_text(encoding="utf-8"))

    pattern = re.compile(r"\b(?:double|Complex) (obs_[A-Za-z0-9_]+)\{\};")
    private, public = ({name for name in pattern.findall(source)} for source in sources)
    assert private < public
    for source, names in zip(sources, (private, public)):
        assert all(len(re.findall(rf"\b{re.escape(name)}\b", source)) >= 3 for name in names)

    assert "std::vector<std::tuple<double, int, double>> u_vsc_carrier_edges;" in sources[0]
    assert "auto& edges = u_vsc_carrier_edges;" in sources[0]
    assert "edges.clear();" in sources[0]
    assert "std::vector<std::tuple<double, int, double>> edges;" not in sources[0]
    assert "State k0, k1, k2, k3, x;" in sources[0]
    assert "State k0{}" not in sources[0]


def test_sampled_measurements_reuse_the_parameterized_unit_adapter(monkeypatch):
    from peslite.assembly.cpp import (_CppGenerator, _ModelGenerator, _make_unit_generator,
                                      _prepare_export)

    sim = peslite.Simulation(_quick("pwm_averaging"))
    original = sim.units["vsc"]
    original_cfg, original_ctrl = original.cfg, original.ctrl
    variables = ("base.v_ll_rms", "units.vsc.dclink.vdc_ref")
    prepared, initializations = _prepare_export(sim, variables, False)
    backend = _CppGenerator(prepared, "test", variables, initializations)
    model = _ModelGenerator(prepared, backend.runtime, zoh_initial=backend.zoh_initial)
    unit = prepared.units["vsc"]
    generator = _make_unit_generator("vsc", unit, model)
    original = type(unit).control_inputs_from
    calls = []

    def observe_adapter(self, values):
        calls.append((self.cfg, self.ctrl))
        return original(self, values)

    monkeypatch.setattr(type(unit), "control_inputs_from", observe_adapter)
    inputs = generator._sampled_control_inputs()
    assert len(calls) == 1
    assert calls[0][0] is generator.cfg
    assert calls[0][1] is generator.ctrl
    assert sim.units["vsc"].cfg is original_cfg and sim.units["vsc"].ctrl is original_ctrl
    members = backend.runtime._parameter_members
    dependencies = {
        name: tuple(sorted({members[symbol]
                            for symbol in backend.runtime.expression_symbols(value.code)
                            if symbol in members}))
        for name, value in inputs.items()
    }
    assert dependencies["meas.u_g"] == ("base.v_ll_rms",)
    assert dependencies["meas.i_c"] == ("base.v_ll_rms",)
    assert dependencies["meas.u_dc"] == ("units.vsc.dclink.vdc_ref",)
    assert generator.cfg.dc_base.i.default == pytest.approx(
        unit.cfg.base.s_base / unit.cfg.dclink.vdc_ref)


def test_export_preserves_system_factories_without_mutating_the_caller(tmp_path):
    compiler = _compiler()
    if compiler is None:
        pytest.skip("no C++17 compiler installed")
    calls = []

    def make_system(params):
        system = peslite.System(params)
        branch = system.units["vsc"].branch_f
        branch.set_parameters(l=1.8 * branch.L, r=branch.R)
        calls.append(system)
        return system

    simulation = peslite.Simulation(_quick("pwm_averaging"), parts={"system": make_system})
    initial = simulation.system.model.get_initial_values().copy()
    peslite.export(simulation, "cpp", tmp_path, name="factory")
    assert len(calls) == 2 and calls[0] is simulation.system
    np.testing.assert_array_equal(simulation.system.model.get_initial_values(), initial)
    assert simulation.result is None
    executable = tmp_path / "peslite"
    subprocess.run([compiler, "-O3", "-std=c++17", str(tmp_path / "peslite.cpp"),
                    "-o", str(executable)], check=True)
    subprocess.run([str(executable), str(tmp_path / "native")], check=True)
    expected = simulation.run(out_dir=tmp_path / "python").final_states()
    actual = _final_csv(tmp_path / "native" / "states.csv")
    np.testing.assert_allclose([actual[key] for key in expected], list(expected.values()),
                               rtol=2e-9, atol=2e-8)


@pytest.mark.parametrize("mode", ("switching", "pwm_averaging"))
@pytest.mark.parametrize("compensation", (False, True), ids=("uncompensated", "compensated"))
def test_generated_cpp_matches_current_directed_pwm_dead_time(mode, compensation, tmp_path):
    compiler = _compiler()
    if compiler is None:
        pytest.skip("no C++17 compiler installed")
    params = _quick(mode).replace(**{
        "units.vsc.pwm.dead_time": 1.0e-6,
        "units.vsc.pwm.dead_time_compensation": compensation,
        "simulation.t_end": 0.2003,
        "simulation.output.period": 5.0e-6,
        "simulation.output.signals": True,
    })

    source, cpp_out, python_out = _run_generated(
        params, tmp_path / f"dead-time-{mode}-{compensation}", compiler,
        variables=("all",) if compensation else (),
    )

    for filename in ("states.csv", "plant.csv"):
        actual = np.genfromtxt(cpp_out / filename, delimiter=",", names=True)
        expected = np.genfromtxt(python_out / filename, delimiter=",", names=True)
        assert actual.dtype.names == expected.dtype.names
        for column in expected.dtype.names:
            np.testing.assert_allclose(actual[column], expected[column], rtol=2e-7, atol=2e-7,
                                       equal_nan=True, err_msg=f"{mode}:{filename}:{column}")
    text = source.read_text(encoding="utf-8")
    assert ("DeadTimeSequenceState" in text) == (mode == "switching")


def test_generated_cpp_matches_dc_dead_time_compensation(tmp_path):
    compiler = _compiler()
    if compiler is None:
        pytest.skip("no C++17 compiler installed")
    params = peslite.load(EXAMPLES / "buck-example.pes").replace(**{
        "units.converter.bridge.type": "full_bridge",
        "units.converter.bridge.lower_controlled": True,
        "units.converter.pwm.dead_time": 1.0e-6,
        "units.converter.pwm.dead_time_compensation": True,
        "units.converter.ctrl.references.voltage": 12.0,
        "simulation.t_end": 0.002,
        "simulation.output.signals": True,
        "simulation.energy_check": "off",
    })

    _source, cpp_out, python_out = _run_generated(
        params, tmp_path / "dc-dead-time-compensation", compiler,
    )

    for filename in ("states.csv", "plant.csv"):
        actual = _final_csv(cpp_out / filename)
        expected = _final_csv(python_out / filename)
        assert actual.keys() == expected.keys()
        np.testing.assert_allclose(
            [actual[name] for name in actual],
            [expected[name] for name in expected],
            rtol=2e-8,
            atol=2e-8,
        )


def test_export_rejects_unrebuildable_instances_before_creating_files(tmp_path):
    params = _quick("pwm_averaging")
    simulation = peslite.Simulation(params, system=peslite.System(params))
    destination = tmp_path / "export"
    with pytest.raises(TypeError, match="supplied instances"):
        peslite.export(simulation, "cpp", destination)
    assert not destination.exists()


def test_export_rejects_a_silently_changed_solver_factory(tmp_path):
    from peslite.solver.integrators import FixedStepSolver

    simulation = peslite.Simulation(_quick("pwm_averaging"), parts={
        "solver": lambda params: FixedStepSolver(params.simulation.solver.dt * 2.0),
    })
    with pytest.raises(TypeError, match="solver replacement"):
        peslite.export(simulation, "cpp", tmp_path / "export")


def test_export_does_not_silently_lower_a_controller_subclass_as_its_parent(tmp_path):
    class ModifiedController(peslite.VSCController):
        def __call__(self, t, measurement):
            raise RuntimeError("replacement controller boundary")

    simulation = peslite.Simulation(_quick("pwm_averaging"), parts={
        "vsc.ctrl": lambda cfg: peslite.make_controller(
            cfg, implementation=ModifiedController,
        ),
    })
    destination = tmp_path / "export"
    with pytest.raises(TypeError, match="ModifiedController.*no generator"):
        peslite.export(simulation, "cpp", destination)
    assert not destination.exists()


def test_export_rejects_a_changed_modulator_instead_of_using_its_parent(tmp_path):
    from peslite.components.pwm import CarrierComparison

    class ModifiedCarrier(CarrierComparison):
        def __call__(self, t, span, duties, theta=None, omega=None):
            return super().__call__(t, span, 1.0 - duties, theta, omega)

    simulation = peslite.Simulation(_quick("switching"), parts={
        "vsc.modulator": lambda cfg: ModifiedCarrier(cfg.pwm.f_sw),
    })
    destination = tmp_path / "export"
    with pytest.raises(TypeError, match="modulator.*no native adapter"):
        peslite.export(simulation, "cpp", destination)
    assert not destination.exists()


@pytest.mark.parametrize("minimum_interval", [0.0, 2e-6, 20e-6])
def test_native_adapters_accept_inherited_behavior_and_read_modulator_settings(minimum_interval, tmp_path):
    from peslite.components.pwm import CarrierComparison
    from peslite.solver.integrators import FixedStepSolver

    class InheritedController(peslite.VSCController):
        def describe(self):
            return 'Presentation-only controller description'

    class InheritedCarrier(CarrierComparison):
        pass

    class InheritedSolver(FixedStepSolver):
        pass

    compiler = _compiler()
    if compiler is None:
        pytest.skip("no C++17 compiler installed")
    params = _quick("switching").replace(**{
        "simulation.t_end": 2e-4,
        "events.connect_vsc.t": 0.0,
        "events.connect_vsc.ramp": 0.0,
    })
    simulation = peslite.Simulation(params, parts={
        "vsc.ctrl": lambda cfg: peslite.make_controller(
            cfg, implementation=InheritedController,
        ),
        "vsc.modulator": lambda cfg: InheritedCarrier(cfg.pwm.f_sw, min_interval=minimum_interval),
        "solver": lambda cfg: InheritedSolver(cfg.simulation.solver.dt, cfg.simulation.solver.method),
    })
    destination = tmp_path / "inherited"
    peslite.export(simulation, "cpp", destination)
    executable = destination / "native"
    subprocess.run([compiler, "-O3", "-std=c++17", str(destination / "peslite.cpp"),
                    "-o", str(executable)], check=True)
    subprocess.run([str(executable), str(destination / "output")], check=True)
    expected = simulation.run(out_dir=tmp_path / "python").final_states()
    actual = _final_csv(destination / "output/states.csv")
    np.testing.assert_allclose([actual[key] for key in expected], list(expected.values()),
                               rtol=2e-9, atol=2e-8)


@pytest.mark.parametrize('location', ['instance', 'class'])
def test_native_dp45_uses_coefficients_from_the_actual_solver(location, tmp_path):
    from peslite.solver.integrators import DormandPrince45

    compiler = _compiler()
    if compiler is None:
        pytest.skip('no C++17 compiler installed')

    class TunedDP45(DormandPrince45):
        _e = tuple(16.0 * value for value in DormandPrince45._e)

    def solver_factory(cfg):
        settings = cfg.simulation.solver
        cls = TunedDP45 if location == 'class' else DormandPrince45
        solver = cls(settings.rtol, settings.atol, settings.max_step)
        if location == 'instance':
            solver._e = TunedDP45._e
        return solver

    params = _quick('averaging').replace(**{
        'simulation.t_end': 0.004,
        'events.connect_vsc.t': 0.0,
        'events.connect_vsc.ramp': 0.0,
        'simulation.solver.linearisations': 0,
    })
    simulation = peslite.Simulation(params, parts={'solver': solver_factory})
    project = tmp_path / location
    peslite.export(simulation, 'cpp', project)
    source = (project / 'peslite.cpp').read_text(encoding='utf-8')
    for index, coefficient in enumerate(TunedDP45._e, 1):
        if coefficient:
            assert f'{float(coefficient)!r} * k{index}[i]' in source
    executable = project / 'native'
    subprocess.run([compiler, '-O3', '-std=c++17', str(project / 'peslite.cpp'),
                    '-o', str(executable)], check=True)
    subprocess.run([str(executable), str(project / 'output')], check=True)
    result = simulation.run(out_dir=tmp_path / 'python')
    actual, expected = _final_csv(project / 'output/states.csv'), result.final_states()
    np.testing.assert_allclose([actual[key] for key in expected], list(expected.values()),
                               rtol=2e-9, atol=2e-8)
    assert _summary(project / 'output')['n_rhs'] == result.n_rhs


@pytest.mark.parametrize("method", ["euler", "heun"])
def test_fixed_solver_lowering_uses_the_shared_tableau(method, tmp_path):
    compiler = _compiler()
    if compiler is None:
        pytest.skip("no C++17 compiler installed")
    params = _quick("pwm_averaging").replace(**{
        "simulation.solver.method": method,
        "simulation.solver.dt": 2e-6,
        "simulation.t_end": 0.2002,
    })
    _source, native, python = _run_generated(params, tmp_path / method, compiler)
    actual, expected = _final_csv(native / "states.csv"), _final_csv(python / "states.csv")
    np.testing.assert_allclose(list(actual.values()), list(expected.values()),
                               rtol=2e-9, atol=2e-8)


def test_native_continuous_control_feedback_checks_convergence(tmp_path):
    from test_control import _AffineFeedback  # noqa: F401 - Register the feedback loop used below.
    from peslite.assembly.syntax import read_tree

    compiler = _compiler()
    if compiler is None:
        pytest.skip("no C++17 compiler installed")
    tree = read_tree(EXAMPLES / "gfl-example.pes")
    tree["units"]["vsc"]["bridge"] = {"model": "averaging"}
    tree["units"]["vsc"]["ctrl"] = {
        "loops": {"_AffineFeedback[a]": {"gain": 0.25, "bias": 1.0},
                  "_AffineFeedback[b]": {"gain": 0.5, "bias": 2.0}},
        "connections": {"_AffineFeedback[a].x": "_AffineFeedback[b].y",
                        "_AffineFeedback[b].x": "_AffineFeedback[a].y"},
        "outputs": {"u_dq": "_AffineFeedback[a].y", "theta": "references.theta",
                    "omega": "references.omega"},
        "references": {"theta": 0.0, "omega": 2.0 * math.pi * 50.0},
    }
    tree["simulation"].update(t_end=1e-4, energy_check="off")
    tree["simulation"]["solver"].update(type="fixed", method="rk4", dt=1e-6,
                                        subsystems={}, linearisations=0)
    source, native, python = _run_generated(from_dict(tree), tmp_path / "feedback", compiler)
    generated = source.read_text()
    assert "if (!control_converged) fail(" in generated
    assert "class CsvStream" in generated and "CsvStream states" in generated
    actual, expected = _final_csv(native / "states.csv"), _final_csv(python / "states.csv")
    np.testing.assert_allclose(list(actual.values()), list(expected.values()),
                               rtol=2e-9, atol=2e-8)


@pytest.mark.parametrize("mode", ["switching", "pwm_averaging", "averaging"])
@pytest.mark.parametrize("link", ["ss", "lcc"])
def test_native_named_load_step_and_rms_match_python(mode, link, tmp_path):
    compiler = _compiler()
    if compiler is None:
        pytest.skip("no C++17 compiler installed")
    tree = load_case(mode, link=link)
    tree["simulation"]["output"].update(states=True, signals=True, energy=True)
    for side in ("primary", "secondary"):
        rms = tree["units"]["charger"][side]["meas"]["rms"]
        rms.update(voltage=rms["current"], power=rms["current"])
    if link == "lcc":
        tree["units"]["charger"]["secondary"]["meas"].update(
            sources={"power": "load.power"}, average=["power"],
        )
        # An independent ADC clock publishes its held conversions next to the RMS signals.
        tree["units"]["charger"]["primary"]["meas"]["offset"] = 0.25e-6
    tree["events"] = {"step": {"type": "set", "t": 15e-6, "set": {"elements.load.r": 3.0}}}
    source, native, python = _run_generated(from_dict(tree), tmp_path / "loaded", compiler)
    assert "_rocof_window;" not in source.read_text()
    for filename in ("states.csv", "plant.csv", "energy.csv"):
        actual = np.genfromtxt(native / filename, delimiter=",", names=True)
        expected = np.genfromtxt(python / filename, delimiter=",", names=True)
        assert set(actual.dtype.names) == set(expected.dtype.names)
        for column in expected.dtype.names:
            np.testing.assert_allclose(actual[column], expected[column],
                                       rtol=2e-6, atol=2e-6, equal_nan=True,
                                       err_msg=f"{filename}:{column}")


@pytest.mark.parametrize("mode", ["switching", "pwm_averaging"])
def test_native_initialization_reuses_same_time_held_input_refresh(mode, tmp_path):
    compiler = _compiler()
    if compiler is None:
        pytest.skip("no C++17 compiler installed")
    tree = load_case(mode, rms=False)
    tree["simulation"].update(t_end=10e-6, initial={"t": 0.4e-6, "states": {
        "charger.primary.pwm.on": True,
        "charger.primary.pwm.d_left": 0.8, "charger.primary.pwm.d_right": 0.2,
        "charger.secondary.pwm.on": True,
        "charger.secondary.pwm.d_left": 0.2, "charger.secondary.pwm.d_right": 0.8,
    }})
    tree["simulation"]["output"].update(states=True, signals=True, record_every=1)
    for side in ("primary", "secondary"):
        tree["units"]["charger"][side]["meas"] = {"average": ["voltage"]}
    _, native, python = _run_generated(from_dict(tree), tmp_path / "initial", compiler)
    for side in ("primary", "secondary"):
        filename = f"ctrl.charger.{side}.csv"
        a = np.genfromtxt(native / filename, delimiter=",", names=True)
        b = np.genfromtxt(python / filename, delimiter=",", names=True)
        assert a.dtype.names == b.dtype.names
        for name in a.dtype.names:
            np.testing.assert_allclose(a[name], b[name], rtol=2e-6, atol=2e-6,
                                       equal_nan=True, err_msg=f"{filename}:{name}")


@pytest.mark.parametrize("mode", ["switching", "pwm_averaging", "averaging", "mixed"])
@pytest.mark.parametrize("side", ["primary", "secondary"])
def test_native_rms_trip_matches_python_on_either_independent_side(mode, side, tmp_path):
    compiler = _compiler()
    if compiler is None:
        pytest.skip("no C++17 compiler installed")
    tree = load_case("pwm_averaging" if mode == "mixed" else mode)
    if mode == "mixed":
        tree["units"]["charger"]["primary"]["bridge"]["model"] = "averaging"
    tree["simulation"]["output"].update(states=True, signals=True)
    tree["units"]["charger"][side]["protection"] = {
        "rms_current": {"enable": True, "limit_pu": 0.001},
        "hold": 4.5e-6 if mode == "mixed" else 0.0,
    }
    _, native, python = _run_generated(from_dict(tree), tmp_path / "trip", compiler)
    a, b = _summary(native), _summary(python)
    for field in ("trip_cause", "trip_time", "tripped", "rms_current_first_t", "alarms"):
        key = f"charger.{side}.{field}"
        assert a[key] == b[key]


def test_native_loaded_example_regulates_power_across_the_load_step(tmp_path):
    compiler = _compiler()
    if compiler is None:
        pytest.skip("no C++17 compiler installed")
    params = peslite.load(EXAMPLES / "wpt-load-example.pes", **{"simulation.output.precision": 17})
    _, native, python = _run_generated(params, tmp_path / "load-example", compiler)
    actual, expected = (
        np.genfromtxt(directory / "ctrl.charger.primary.csv", delimiter=",", names=True,
                      deletechars="") for directory in (native, python)
    )
    assert expected["power"][0] == pytest.approx(500.0)
    for channel in ("t", "power", "PowerControl.power", "modulation", "duty"):
        np.testing.assert_allclose(actual[channel], expected[channel], rtol=2e-7, atol=2e-8,
                                   err_msg=channel)
    for output in (native, python):
        with (output / "plant.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        for start, end in ((0.0025, 0.003), (0.0055, 0.006)):
            powers = [float(row["load.power"]) for row in rows if start <= float(row["t"]) < end]
            assert sum(powers) / len(powers) == pytest.approx(500.0, rel=0.02)
        summary = _summary(output)
        assert not summary["charger.primary.tripped"]
        assert not summary["charger.secondary.tripped"]


def test_native_power_measurement_can_select_another_named_port(tmp_path):
    compiler = _compiler()
    if compiler is None:
        pytest.skip("no C++17 compiler installed")
    tree = load_case("averaging", link="lcc")
    tree["simulation"]["output"].update(states=True, signals=True)
    tree["units"]["charger"]["secondary"]["meas"]["sources"] = {
        "power": "charger.primary.dc.power",
    }
    _, native, python = _run_generated(from_dict(tree), tmp_path / "port", compiler)
    a, b = _final_csv(native / "states.csv"), _final_csv(python / "states.csv")
    np.testing.assert_allclose(list(a.values()), list(b.values()), rtol=2e-6, atol=2e-6)


@pytest.mark.parametrize("mode, method", [("switching", "spwm"), ("pwm_averaging", "spwm"),
                                          ("averaging", "spwm"), ("switching", "svpwm")])
def test_native_vsc_uses_the_same_measurement_binding_and_rms(mode, method, tmp_path):
    compiler = _compiler()
    if compiler is None:
        pytest.skip("no C++17 compiler installed")
    params = peslite.load(EXAMPLES / "gfl-example.pes").replace(**{
        "units.vsc.bridge.model": mode,
        "units.vsc.pwm.method": method,
        "units.vsc.meas.sources": {"u_g": "grid.voltage", "i_c": "vsc.branch_f.i"},
        "units.vsc.meas.rms": {"i_c": 1e-3},
        "units.vsc.protection.overcurrent.enable": False,
        "units.vsc.protection.undervoltage.enable": False,
        "units.vsc.protection.overvoltage.enable": False,
        "events.connect_vsc.t": 0.0,
        "events.connect_vsc.ramp": 0.0,
        "simulation.t_end": 1.5e-3,
        "simulation.solver.dt": 2e-6,
        "simulation.solver.linearisations": 0,
        "simulation.solver.subsystems": {},
        "simulation.output.period": 0.1e-3,
        "simulation.output.signals": True,
    })
    _, native, python = _run_generated(params, tmp_path / "vsc-rms", compiler)
    for filename in ("states.csv", "plant.csv"):
        a, b = _final_csv(native / filename), _final_csv(python / filename)
        assert a.keys() == b.keys()
        np.testing.assert_allclose(list(a.values()), list(b.values()), rtol=2e-6, atol=2e-6)


def _quick_gfm(mode: str):
    solver = ("adaptive", "DP45") if mode == "averaging" else ("fixed", "rk4")
    return peslite.load(EXAMPLES / "gfm-psc-example.pes").replace(**{
        "units.vsc.bridge.model": mode,
        "units.vsc.ctrl.loops.PSC.power_filter.enable": 1,
        "units.vsc.ctrl.loops.PSC.power_filter.bandwidth": 5.0,
        "events.connect_vsc.t": 0.0,
        "events.connect_vsc.ramp": 0.0,
        "simulation.solver.type": solver[0],
        "simulation.solver.method": solver[1],
        "simulation.solver.subsystems": {},
        "simulation.t_end": 0.004,
        "simulation.output.period": 1e-3,
        "simulation.output.signals": True,
        "simulation.energy_check": "off",
    })


def test_python_export_api_uses_export_run(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = peslite.export(_quick("pwm_averaging"), "cpp")
    assert result.out_dir == Path("export/run")
    assert tuple(path.name for path in result.files) == ("peslite.cpp",)
    assert tuple(path.name for path in result.out_dir.iterdir()) == ("peslite.cpp",)
    assert "Standalone C++17" in (result.out_dir / "peslite.cpp").read_text()


def test_cli_export_preserves_mode_name_and_emits_one_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert peslite.main(["export", str(EXAMPLES / "gfl-example.pes"), "--averaging"]) == 0
    project = tmp_path / "export/gfl-example-averaging"
    source = project / "peslite.cpp"
    assert tuple(project.iterdir()) == (source,)
    text = source.read_text()
    assert "void integrate(double& t, double target)" in text
    assert "integrate_fixed" not in text
    assert "integrate_adaptive" not in text


def test_cli_export_all_variables(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert peslite.main(["export", str(EXAMPLES / "gfl-example.pes"), "all"]) == 0
    source = (tmp_path / "export/gfl-example/peslite.cpp").read_text()
    assert "param_simulation_t_end" in source
    assert "param_units_vsc_ctrl_references_p_ref_pu" in source
    assert '"__PESLITE_RUNTIME_PARAMETER_1__"' in source
    assert '"__PESLITE_RUNTIME_PARAMETER_10__"' in source


def test_export_rejects_a_non_variable_parameter(tmp_path):
    with pytest.raises(ValueError, match="is not variable"):
        peslite.export(_quick("pwm_averaging"), "cpp", tmp_path,
                       variables=["units.vsc.bridge.model"])


@pytest.mark.parametrize("mode", ("switching", "pwm_averaging", "averaging"))
def test_generated_cpp_runs_all_bridge_modes(mode, tmp_path):
    compiler = _compiler()
    if compiler is None:
        pytest.skip("no C++17 compiler installed")
    params = _quick(mode).replace(**{"simulation.output.signals": True})
    project = tmp_path / mode
    _source, cpp_out, python_out = _run_generated(params, project, compiler)

    expected = _final_csv(python_out / "states.csv")
    actual = _final_csv(cpp_out / "states.csv")
    assert actual.keys() == expected.keys()
    assert _summary(cpp_out).keys() == _summary(python_out).keys()
    scale = max(1.0, max(abs(value) for value in expected.values()))
    tolerance = 2e-5 if mode == "averaging" else 2e-8
    assert max(abs(actual[key] - expected[key]) for key in expected) <= tolerance * scale

    python_signals = _final_csv(python_out / "plant.csv")
    cpp_signals = _final_csv(cpp_out / "plant.csv")
    assert python_signals.keys() == cpp_signals.keys()
    assert {f"{path}_{phase}" for path in ("pcc.u", "vsc.u_g", "vsc.i_c") for phase in "abc"} <= python_signals.keys()
    assert not any(name.startswith(("pcc.v_", "vsc.v_", "vsc.i_conv_")) for name in python_signals)
    signal_scale = max(1.0, max(abs(value) for value in python_signals.values()))
    assert max(abs(cpp_signals[key] - python_signals[key]) for key in python_signals) <= tolerance * signal_scale


@pytest.mark.parametrize("mode", ("switching", "pwm_averaging", "averaging"))
def test_generated_cpp_runs_gfm_function_owned_power_filter(mode, tmp_path):
    compiler = _compiler()
    if compiler is None:
        pytest.skip("no C++17 compiler installed")
    params = _quick_gfm(mode)
    _source, cpp_out, python_out = _run_generated(params, tmp_path / mode, compiler)

    expected = _final_csv(python_out / "states.csv")
    actual = _final_csv(cpp_out / "states.csv")
    assert actual.keys() == expected.keys()
    scale = max(1.0, max(abs(value) for value in expected.values()))
    tolerance = 2e-5 if mode == "averaging" else 2e-8
    assert max(abs(actual[key] - expected[key]) for key in expected) <= tolerance * scale
    expected = _final_csv(python_out / "ctrl.vsc.csv")
    actual = _final_csv(cpp_out / "ctrl.vsc.csv")
    assert max(abs(actual[key] - expected[key]) for key in ("id_pu", "iq_pu", "vd_pu", "vq_pu")) <= tolerance


def test_generated_cpp_keeps_filtering_power_of_a_stopped_gfm(tmp_path):
    """A stopped continuous synchronization law holds only its own dynamic states."""
    compiler = _compiler()
    if compiler is None:
        pytest.skip("no C++17 compiler installed")
    params = _quick_gfm("averaging").replace(**{
        "units.vsc.ctrl.loops.PSC.power_filter.bandwidth": 50.0,
        "events.stop_vsc": {"type": "disconnect", "target": "vsc", "t": 0.01},
        "simulation.t_end": 0.02,
    })
    _source, cpp_out, python_out = _run_generated(params, tmp_path / "stop", compiler)

    def rows(path):
        with path.open(newline="", encoding="utf-8") as stream:
            return {float(row["t"]): row for row in csv.DictReader(stream)}

    expected, actual = rows(python_out / "states.csv"), rows(cpp_out / "states.csv")
    assert actual.keys() == expected.keys()
    p, v_int = "vsc.ctrl.PSC.p_pu", "vsc.ctrl.PSC.v_int_pu"
    stopped, end = expected[0.01], expected[0.02]
    assert abs(float(end[p])) < 0.1 * abs(float(stopped[p]))
    assert float(end[v_int]) == pytest.approx(float(stopped[v_int]), rel=1e-3)
    for t, row in expected.items():
        for key in (p, "vsc.ctrl.PSC.q_pu", "vsc.ctrl.PSC.theta", v_int):
            assert float(actual[t][key]) == pytest.approx(
                float(row[key]), rel=1e-4, abs=1e-7
            ), (t, key)


@pytest.mark.parametrize("bridge_type,source,reference,load", (
    ("half_bridge", 48.0, 24.0, 6.0),
    ("half_bridge", 48.0, 24.0, 600.0),
    ("full_bridge", 48.0, 12.0, 6.0),
))
@pytest.mark.parametrize("mode", ("switching", "pwm_averaging", "averaging"))
def test_generated_cpp_uses_public_ports_for_scalar_converters(
        bridge_type, source, reference, load, mode, tmp_path):
    compiler = _compiler()
    if compiler is None:
        pytest.skip("no C++17 compiler installed")
    changes = {
        "units.converter.bridge.type": bridge_type,
        "units.converter.bridge.lower_controlled": bridge_type == "full_bridge",
        "units.converter.dclink.vdc_ref": source,
        "units.converter.dclink.source.v": source,
        "elements.load.r": load,
        "units.converter.bridge.model": mode,
        "units.converter.ctrl.references.voltage": reference,
        "simulation.t_end": 0.004,
        "simulation.output.states": True,
        "simulation.output.signals": True,
        "simulation.output.energy": False,
        "simulation.energy_check": "off",
    }
    if mode == "averaging":
        changes.update({
            "simulation.solver.type": "adaptive",
            "simulation.solver.method": "DP45",
            "simulation.solver.max_step": 1e-4,
        })
    params = peslite.load(EXAMPLES / "buck-example.pes").replace(**changes)
    project = tmp_path / f"{bridge_type}-{mode}"
    _source_path, cpp_out, python_out = _run_generated(params, project, compiler)

    expected = _final_csv(python_out / "states.csv")
    actual = _final_csv(cpp_out / "states.csv")
    assert actual.keys() == expected.keys()
    assert _summary(cpp_out).keys() == _summary(python_out).keys()
    scale = max(1.0, max(abs(value) for value in expected.values()))
    # Repeated light-load diode zero crossings are independently root-located by the two
    # runtimes; their accumulated difference remains below six parts per million.
    tolerance = 6e-6 if bridge_type == "half_bridge" and load >= 600.0 else 2e-8
    assert max(abs(actual[key] - expected[key]) for key in expected) <= tolerance * scale
    assert _summary(cpp_out)["converter.max_current_pu"] == pytest.approx(
        _summary(python_out)["converter.max_current_pu"], rel=tolerance
    )


def test_generated_cpp_reuses_common_adc_and_protection_for_dc_converter(tmp_path):
    compiler = _compiler()
    if compiler is None:
        pytest.skip("no C++17 compiler installed")
    params = peslite.load(EXAMPLES / "buck-example.pes").replace(**{
        "units.converter.meas.average": ["current", "voltage", "vin"],
        "units.converter.meas.window": 50.0e-6,
        "units.converter.protection.overcurrent.enable": 1,
        "units.converter.protection.overcurrent.limit_pu": 0.05,
        # The trip lands inside the start-up ramp, so the stop command must also clear it.
        "events.start": {"type": "connect", "target": "converter", "t": 0.0, "ramp": 0.01},
        "simulation.stop_on_trip": 0,
        "simulation.t_end": 0.001,
        "simulation.output.states": True,
        "simulation.output.signals": False,
        "simulation.output.energy": False,
        "simulation.energy_check": "off",
    })
    _source, cpp_out, python_out = _run_generated(
        params, tmp_path / "dc-common-runtime", compiler
    )

    actual = _final_csv(cpp_out / "states.csv")
    expected = _final_csv(python_out / "states.csv")
    assert actual.keys() == expected.keys()
    assert max(abs(actual[key] - expected[key]) for key in actual) < 1e-8
    assert _summary(cpp_out).keys() == _summary(python_out).keys()
    assert _summary(cpp_out)["converter.trip_cause"] == "overcurrent"


def test_generated_cpp_matches_independent_control_adc_and_pwm_offsets(tmp_path):
    compiler = _compiler()
    if compiler is None:
        pytest.skip("no C++17 compiler installed")
    params = peslite.load(EXAMPLES / "gfl-example.pes").replace(**{
        "units.vsc.ctrl.offset": 10.0e-6,
        "units.vsc.meas.period": 25.0e-6,
        "units.vsc.meas.offset": 5.0e-6,
        "units.vsc.meas.average": ["u_g", "i_c"],
        "units.vsc.meas.window": 25.0e-6,
        "events.connect_vsc.t": 0.0,
        "events.connect_vsc.ramp": 0.5e-3,
        "simulation.t_end": 0.001,
        "simulation.output.period": 50.0e-6,
        "simulation.output.states": True,
        "simulation.output.signals": True,
        "simulation.output.energy": False,
        "simulation.energy_check": "off",
    })
    _source, cpp_out, python_out = _run_generated(
        params, tmp_path / "independent-clock-offsets", compiler
    )

    for filename in ("states.csv", "plant.csv"):  # plant.csv includes the *_raw_pu logs
        actual = _final_csv(cpp_out / filename)
        expected = _final_csv(python_out / filename)
        assert actual.keys() == expected.keys()
        np.testing.assert_allclose(
            [actual[name] for name in actual],
            [expected[name] for name in expected],
            rtol=2e-8,
            atol=2e-9,
        )


@pytest.mark.parametrize("mode", ("switching", "pwm_averaging", "averaging"))
def test_generated_cpp_matches_python_for_adaptive_dcm(mode, tmp_path):
    compiler = _compiler()
    if compiler is None:
        pytest.skip("no C++17 compiler installed")
    params = peslite.load(EXAMPLES / "buck-example.pes").replace(**{
        "units.converter.bridge.model": mode,
        "elements.load.r": 600.0,
        "simulation.solver.type": "adaptive",
        "simulation.solver.method": "DP45",
        "simulation.solver.max_step": 1e-4,
        "simulation.t_end": 0.005,
        "simulation.output.period": 5e-6,
        "simulation.output.states": True,
        "simulation.output.signals": False,
        "simulation.output.energy": False,
        "simulation.energy_check": "off",
    })
    _source, cpp_out, python_out = _run_generated(
        params, tmp_path / f"adaptive-{mode}", compiler
    )

    expected = _final_csv(python_out / "states.csv")
    actual = _final_csv(cpp_out / "states.csv")
    scale = max(1.0, max(abs(value) for value in expected.values()))
    assert max(abs(actual[key] - expected[key]) for key in expected) <= 2e-8 * scale


@pytest.mark.parametrize(("example", "mode"), (
    ("boost-example.pes", "switching"),
    ("boost-example.pes", "pwm_averaging"),
    ("boost-example.pes", "averaging"),
    ("buck-boost-example.pes", "switching"),
    ("buck-boost-example.pes", "pwm_averaging"),
    ("buck-boost-example.pes", "averaging"),
))
def test_generated_cpp_matches_open_dc_converter_compositions(
        example, mode, tmp_path):
    compiler = _compiler()
    if compiler is None:
        pytest.skip("no C++17 compiler installed")
    params = peslite.load(EXAMPLES / example)
    changes = {
        f"units.{name}.bridge.model": mode
        for name in params.units
    }
    changes.update({
        "simulation.solver.type": "adaptive" if mode == "averaging" else "fixed",
        "simulation.solver.method": "DP45" if mode == "averaging" else "rk4",
        "simulation.t_end": 0.002,
        "simulation.output.states": True,
        "simulation.output.signals": False,
        "simulation.output.energy": False,
        "simulation.energy_check": "off",
    })
    if mode == "averaging":
        changes["simulation.solver.max_step"] = 1.0e-4
    params = params.replace(**changes)
    project = tmp_path / f"{Path(example).stem}-{mode}"
    _source, cpp_out, python_out = _run_generated(params, project, compiler)

    expected = _final_csv(python_out / "states.csv")
    actual = _final_csv(cpp_out / "states.csv")
    assert actual.keys() == expected.keys()
    scale = max(1.0, max(abs(value) for value in expected.values()))
    # Independent floating-point step decisions can differ at a DCM boundary while the resulting
    # open-converter trajectories remain within two tenths of a part per million.
    assert max(abs(actual[key] - expected[key]) for key in expected) <= 2e-7 * scale


@pytest.mark.parametrize("mode", ("switching", "pwm_averaging", "averaging"))
def test_generated_cpp_matches_composite_wpt_with_independent_clocks(mode, tmp_path):
    compiler = _compiler()
    if compiler is None:
        pytest.skip("no C++17 compiler installed")
    changes = {
        "units.charger.primary.bridge.model": mode,
        "units.charger.secondary.bridge.model": mode,
        "simulation.t_end": 20.0e-6,
        "simulation.output.energy": False,
        "simulation.energy_check": "off",
    }
    if mode == "averaging":
        changes.update({
            "simulation.solver.type": "adaptive",
            "simulation.solver.method": "DP45",
            "simulation.solver.max_step": 50.0e-9,
        })
    params = peslite.load(EXAMPLES / "wpt-example.pes").replace(**changes)
    source, cpp_out, python_out = _run_generated(
        params, tmp_path / f"wpt-{mode}", compiler
    )

    assert "class Commutation" not in source.read_text(encoding="utf-8")
    expected = _final_csv(python_out / "states.csv")
    actual = _final_csv(cpp_out / "states.csv")
    assert actual.keys() == expected.keys()
    scale = max(1.0, max(abs(value) for value in expected.values()))
    assert max(abs(actual[key] - expected[key]) for key in expected) <= 2e-8 * scale
    assert _final_csv(cpp_out / "plant.csv").keys() == _final_csv(
        python_out / "plant.csv"
    ).keys()


@pytest.mark.parametrize("case", ("ss", "lcc"))
@pytest.mark.parametrize("mode", ("switching", "pwm_averaging", "averaging"))
def test_generated_cpp_matches_wpt_power_feedback_and_reference_step(case, mode, tmp_path):
    compiler = _compiler()
    if compiler is None:
        pytest.skip("no C++17 compiler installed")
    params = peslite.load(EXAMPLES / f"wpt-{case}-example.pes").replace(**{
        "units.charger.primary.bridge.model": mode,
        "units.charger.secondary.bridge.model": mode,
        "events.power_step.t": 40.0e-6,
        "simulation.t_end": 80.0e-6,
        "simulation.output.period": 1.0e-6,
        "simulation.output.record_every": 1,
        "simulation.output.precision": 17,
        "simulation.output.energy": False,
        "simulation.energy_check": "off",
    })
    _source, cpp_out, python_out = _run_generated(
        params, tmp_path / f"wpt-power-{case}-{mode}", compiler,
    )
    for filename in ("states.csv", "plant.csv", "ctrl.charger.primary.csv",
                     "ctrl.charger.secondary.csv"):
        with (python_out / filename).open(newline="", encoding="utf-8") as stream:
            expected = list(csv.DictReader(stream))
        with (cpp_out / filename).open(newline="", encoding="utf-8") as stream:
            actual = list(csv.DictReader(stream))
        assert len(actual) == len(expected)
        for left, right in zip(actual, expected):
            assert left.keys() == right.keys()
            for key in left:
                assert bool(left[key]) == bool(right[key]), (filename, key)
                if left[key]:
                    actual_value, expected_value = float(left[key]), float(right[key])
                    if np.isnan(expected_value):
                        assert np.isnan(actual_value), (filename, key)
                    else:
                        assert actual_value == pytest.approx(
                            expected_value, rel=2e-7, abs=2e-8,
                        ), (filename, key)


@pytest.mark.parametrize("case", ("buck", "boost", "buck-boost"))
@pytest.mark.parametrize("mode", ("switching", "pwm_averaging", "averaging"))
def test_generated_cpp_uses_electrical_port_power_in_scalar_feedback(case, mode, tmp_path):
    compiler = _compiler()
    if compiler is None:
        pytest.skip("no C++17 compiler installed")
    params = peslite.load(EXAMPLES / f"{case}-example.pes").replace(**{
        "units.converter.bridge.model": mode,
        "units.converter.meas.average": ["power"],
        "units.converter.ctrl": {
            "type": "resonant",
            "references": {"modulation": 0.5, "frequency": 2000.0, "phase": 0.3,
                           "power": -120.0 if case == "boost" else 120.0},
            "loops": {
                "ResonantModulation": {},
                "PowerControl": {"kp": 0.001, "ki": 0.1, "minimum": 0.0, "maximum": 0.9},
            },
            "connections": {
                "PowerControl.reference": "references.power",
                "PowerControl.power": "meas.power",
                "PowerControl.feedforward": "references.modulation",
                "ResonantModulation.modulation": "PowerControl.modulation",
            },
        },
        "simulation.t_end": 100.0e-6,
        "simulation.solver.type": "fixed",
        "simulation.solver.method": "rk4",
        "simulation.solver.dt": 0.5e-6,
        "simulation.solver.linearisations": 0,
        "simulation.output.period": 5.0e-6,
        "simulation.output.record_every": 1,
        "simulation.output.states": True,
        "simulation.output.signals": True,
        "simulation.output.energy": False,
        "simulation.energy_check": "off",
    })
    source, cpp_out, python_out = _run_generated(
        params, tmp_path / f"port-power-{case}-{mode}", compiler,
    )
    for filename in ("states.csv", "plant.csv", "ctrl.converter.csv"):
        actual = np.genfromtxt(cpp_out / filename, delimiter=",", names=True)
        expected = np.genfromtxt(python_out / filename, delimiter=",", names=True)
        assert actual.dtype.names == expected.dtype.names
        for column in actual.dtype.names:
            scale = max(1.0, float(np.nanmax(np.abs(expected[column]))))
            np.testing.assert_allclose(actual[column], expected[column], rtol=2e-7,
                                       atol=2e-8 * scale, err_msg=f"{filename}:{column}")
    if mode == "averaging":
        # One declaration and one snapshot assignment, with no RHS-time log write.
        assert source.read_text(encoding="utf-8").count("u_converter_log_power =") == 2


def test_generated_cpp_matches_composite_wpt_switching_events(tmp_path):
    compiler = _compiler()
    if compiler is None:
        pytest.skip("no C++17 compiler installed")
    from peslite.assembly.syntax import read_tree
    tree = read_tree(EXAMPLES / "wpt-example.pes")
    for side in ("primary", "secondary"):
        tree["units"]["charger"][side]["bridge"] = {"model": "pwm_averaging"}
    tree["events"] = {
        "stop": {"type": "disconnect", "target": "charger", "t": 8.0e-6},
        "restart": {
            "type": "connect",
            "target": "charger",
            "t": 12.0e-6,
            "ramp": 2.0e-6,
        },
    }
    tree["simulation"]["t_end"] = 20.0e-6
    tree["simulation"]["energy_check"] = "off"
    tree["simulation"]["output"].update({"states": 1, "energy": 0})
    params = from_dict(tree)
    _source, cpp_out, python_out = _run_generated(
        params, tmp_path / "wpt-events", compiler
    )

    expected = _final_csv(python_out / "states.csv")
    actual = _final_csv(cpp_out / "states.csv")
    assert actual.keys() == expected.keys()
    scale = max(1.0, max(abs(value) for value in expected.values()))
    assert max(abs(actual[key] - expected[key]) for key in expected) <= 2e-8 * scale


def test_generated_cpp_runs_custom_cable_equations_with_a_range_bound(tmp_path):
    compiler = _compiler()
    if compiler is None:
        pytest.skip("no C++17 compiler installed")
    params = peslite.load(EXAMPLES / "cable-gfl-example.pes", **{
        "units.vsc.bridge.model": "pwm_averaging",
        "simulation.t_end": 0.01,
        "simulation.solver.linearisations": 0,
        "simulation.energy_check": "strict",
        "simulation.output.signals": 1,
    })
    project = tmp_path / "cable"
    source, cpp_out, python_out = _run_generated(params, project, compiler)

    stability = next(
        line for line in source.read_text(encoding="utf-8").splitlines()
        if "explicit_circuit_step_allowed(explicit_step_modes_0" in line
    )
    region, exact_fallback = stability.split("&& !explicit_circuit_step_allowed", 1)
    assert "selected[0]" in region
    assert "<= selected[2]" in region
    assert "selected[2] <=" in region
    assert "selected[2] ==" not in region
    assert "selected[2]" in exact_fallback

    expected = _final_csv(python_out / "states.csv")
    actual = _final_csv(cpp_out / "states.csv")
    assert actual.keys() == expected.keys()
    assert max(abs(actual[key] - expected[key]) for key in expected) <= 2e-8 * max(
        1.0, max(abs(value) for value in expected.values())
    )
    expected_plant = _final_csv(python_out / "plant.csv")
    actual_plant = _final_csv(cpp_out / "plant.csv")
    assert actual_plant.keys() == expected_plant.keys()
    assert {"cable1.i1_a", "cable1.i2_a"} <= actual_plant.keys()


def test_generated_cpp_bergeron_history_matches_python(tmp_path):
    compiler = _compiler()
    if compiler is None:
        pytest.skip("no C++17 compiler installed")
    params = peslite.load(EXAMPLES / "cable-gfl-example.pes", **{
        "elements.cable1.model": "bergeron",
        "elements.cable1.g_per_km": 0.0,
        "elements.cable1.r_per_km": 0.0,
        "units.vsc.bridge.model": "averaging",
        "simulation.t_end": 2.0e-4,
        "simulation.solver.type": "fixed",
        "simulation.solver.method": "rk4",
        "simulation.solver.dt": 5.0e-6,
        "simulation.solver.linearisations": 0,
        "simulation.energy_check": "warn",
        "simulation.output.period": 25.0e-6,
        "simulation.output.signals": 1,
        "simulation.output.energy": 1,
    })
    source, cpp_out, python_out = _run_generated(
        params, tmp_path / "bergeron", compiler,
    )

    generated = source.read_text(encoding="utf-8")
    assert "class DelayHistory" in generated
    assert "accepted_history_0.value(" in generated
    expected = _final_csv(python_out / "states.csv")
    actual = _final_csv(cpp_out / "states.csv")
    assert actual.keys() == expected.keys()
    np.testing.assert_allclose(
        list(actual.values()), list(expected.values()), rtol=2e-8, atol=2e-9,
    )
    expected_plant = _final_csv(python_out / "plant.csv")
    actual_plant = _final_csv(cpp_out / "plant.csv")
    for name in ("cable1.i1_a", "cable1.i2_a"):
        assert actual_plant[name] == pytest.approx(expected_plant[name], rel=2e-8, abs=2e-9)
    expected_energy = _final_csv(python_out / "energy.csv")
    actual_energy = _final_csv(cpp_out / "energy.csv")
    assert actual_energy.keys() == expected_energy.keys()
    for name in ("energy_J", "power_dissipated_W", "cable1.energy_J"):
        assert actual_energy[name] == pytest.approx(
            expected_energy[name], rel=2e-8, abs=2e-9,
        )


def test_generated_cpp_runs_black_box_outputs_and_peslite_state_equations(tmp_path):
    compiler = _compiler()
    if compiler is None:
        pytest.skip("no C++17 compiler installed")
    params = from_dict({
        "base": {"s_base": 1.0},
        "elements": {
            "model": {"type": "test_black_box", "decay": 4.0, "initial": 3.0},
        },
        "simulation": {
            "t_end": 0.02,
            "solver": {"type": "fixed", "method": "rk4", "dt": 1.0e-4,
                       "linearisations": 0},
            "output": {"period": 1.0e-3, "signals": True},
            "energy_check": "strict",
        },
    })

    source, cpp_out, python_out = _run_generated(params, tmp_path / "black-box", compiler)

    cpp_state = _final_csv(cpp_out / "states.csv")
    python_state = _final_csv(python_out / "states.csv")
    assert cpp_state["model.x"] == pytest.approx(python_state["model.x"], rel=2e-10)
    assert cpp_state["model.x"] == pytest.approx(3.0 * np.exp(-0.08), rel=1e-10)
    cpp_plant = _final_csv(cpp_out / "plant.csv")
    python_plant = _final_csv(python_out / "plant.csv")
    assert cpp_plant["model.y"] == pytest.approx(python_plant["model.y"], rel=2e-10)
    text = source.read_text(encoding="utf-8")
    assert "dy[0]" in text and "model.y" in text


def test_cpp_export_reports_a_subsystem_without_a_native_generator(tmp_path):
    params = from_dict({
        "base": {"s_base": 1.0},
        "elements": {
            "model": {
                "type": "test_black_box", "decay": 4.0, "initial": 3.0, "native": False,
            },
        },
        "simulation": {
            "t_end": 0.01,
            "solver": {"type": "fixed", "method": "rk4", "dt": 1.0e-4},
            "energy_check": "off",
        },
    })

    with pytest.raises(TypeError, match=r"subsystem.*no native generator.*model"):
        peslite.export(params, "cpp", tmp_path / "unsupported")


@pytest.mark.parametrize(("initial", "t_end", "expected"), [
    ({}, 2.1e-3, 3.0),
    ({"t": 2.0e-3, "states": {"model.hidden": 7.0}}, 3.1e-3, 8.0),
    ({"t": 0.0, "states": {"model.lag.z": 0.5}}, 2.1e-3, 3.0),
    (None, 3.01e-4, 7.0),
])
def test_generated_cpp_runs_discrete_black_box_state_updates(tmp_path, initial, t_end, expected):
    compiler = _compiler()
    if compiler is None:
        pytest.skip("no C++17 compiler installed")
    model = {"type": "test_discrete_black_box", "increment": 1.0, "initial": 0.0}
    if initial is None:
        params = peslite.load(EXAMPLES / "buck-example.pes").replace(**{
            "elements.model": {**model, "period": 5.0e-5},
            "units.converter.meas.sources": {"voltage": "model.y"},
            "simulation.t_end": t_end,
            "simulation.output.signals": True,
            "simulation.output.record_every": 1,
            "simulation.energy_check": "off",
        })
    else:
        params = from_dict({
            "base": {"s_base": 1.0},
            "elements": {"model": {**model, "period": 1.0e-3}},
            "simulation": {
                "t_end": t_end,
                "initial": initial,
                "solver": {"type": "fixed", "method": "rk4", "dt": 1.0e-4,
                           "linearisations": 0},
                "output": {"period": 1.0e-3, "signals": True},
                "energy_check": "strict",
            },
        })

    source, cpp_out, python_out = _run_generated(
        params, tmp_path / f"discrete-black-box-{expected:g}", compiler
    )

    cpp_state = _final_csv(cpp_out / "states.csv")
    python_state = _final_csv(python_out / "states.csv")
    assert cpp_state["model.hidden"] == pytest.approx(expected)
    assert cpp_state["model.hidden"] == pytest.approx(python_state["model.hidden"])
    cpp_plant = _final_csv(cpp_out / "plant.csv")
    python_plant = _final_csv(python_out / "plant.csv")
    assert cpp_plant["model.y"] == pytest.approx(python_plant["model.y"])
    text = source.read_text(encoding="utf-8")
    assert "sense_model_" in text and "actuate_model_" in text
    assert "update_discrete" not in text
    if initial is None:
        for out in (cpp_out, python_out):
            log = np.genfromtxt(out / "ctrl.converter.csv", delimiter=",", names=True)
            np.testing.assert_array_equal(log["voltage"], np.arange(7.0))


def test_generic_cpp_fallback_lowers_custom_equations_and_state_branches(tmp_path):
    compiler = _compiler()
    if compiler is None:
        pytest.skip("no C++17 compiler installed")
    from peslite.assembly.syntax import read_tree
    tree = read_tree(EXAMPLES / "gfl-example.pes")
    tree["elements"] = {"conditional": {
        "type": "test_conditional_element",
        "bus": "pcc",
        "inductance": 0.01,
        "resistance_low": 10.0,
        "resistance_high": 20.0,
        "threshold": 50.0,
    }}
    tree["simulation"]["t_end"] = 0.002
    tree["simulation"]["solver"]["linearisations"] = 0
    tree["simulation"]["energy_check"] = "off"
    tree["simulation"].setdefault("output", {})["signals"] = 1
    case = tmp_path / "conditional.pes"
    case.write_text(yaml.safe_dump(tree, sort_keys=False), encoding="utf-8")
    params = peslite.load(case)
    project = tmp_path / "conditional"
    source_path, cpp_out, python_out = _run_generated(params, project, compiler)
    source = source_path.read_text(encoding="utf-8")
    assert "std::abs" in source and "?" in source
    assert "20.0" in source and "10.0" in source

    expected = _final_csv(python_out / "states.csv")
    actual = _final_csv(cpp_out / "states.csv")
    assert actual.keys() == expected.keys()
    assert max(abs(actual[key] - expected[key]) for key in expected) <= 2e-8 * max(
        1.0, max(abs(value) for value in expected.values())
    )
    expected_plant = _final_csv(python_out / "plant.csv")
    actual_plant = _final_csv(cpp_out / "plant.csv")
    assert actual_plant.keys() == expected_plant.keys()
    assert "conditional.i_mag" in actual_plant


def test_cpp_export_rejects_an_already_run_simulation(tmp_path):
    simulation = peslite.Simulation(_quick("pwm_averaging"))
    simulation.run(out_dir=tmp_path / "output")
    with pytest.raises(RuntimeError, match="already-run"):
        simulation.export("cpp", tmp_path / "export")


@pytest.mark.parametrize("flags", [(), ("-fno-exceptions",)], ids=["default", "no-exceptions"])
def test_generated_cpp_runtime_parameters(tmp_path, flags):
    compiler = _compiler()
    if compiler is None:
        pytest.skip("no C++17 compiler installed")
    params = _quick("pwm_averaging")
    project = tmp_path / "runtime-parameters"
    peslite.export(params, "cpp", project, variables=[
        "simulation.t_end", "simulation.output.precision",
        "units.vsc.ctrl.references.p_ref_pu",
    ])
    executable = project / "peslite"
    subprocess.run([compiler, "-O3", "-DNDEBUG", "-std=c++17", *flags,
                    str(project / "peslite.cpp"), "-o", str(executable)], check=True)

    listed = subprocess.run([executable, "--list-params"], check=True,
                            capture_output=True, text=True).stdout
    assert "simulation.t_end" in listed
    assert "simulation.output.precision" in listed
    assert "units.vsc.ctrl.references.p_ref_pu" in listed

    output = project / "changed-output"
    subprocess.run([executable,
                    "--set", "simulation.t_end=0.204",
                    "--set", "simulation.output.precision=7",
                    "--set", "units.vsc.ctrl.references.p_ref_pu=0.25",
                    "--out", output], check=True)
    resolved = peslite.load(output / "simulation.pes")
    assert resolved.simulation.t_end == pytest.approx(0.204)
    assert resolved.simulation.output.precision == 7
    assert resolved.unit("vsc").ctrl.references.p_ref_pu == pytest.approx(0.25)

    config = project / "runtime.pes"
    peslite.dump(params.replace(**{
        "simulation.t_end": 0.203,
        "units.vsc.ctrl.references.p_ref_pu": 0.4,
    }), config)
    configured_output = project / "configured-output"
    configured = subprocess.run([
        executable, "--config", config,
        "--set", "simulation.t_end=0.205",
        "--out", configured_output,
    ], capture_output=True, text=True)
    assert configured.returncode == 0
    assert "warning:" in configured.stderr
    configured_params = peslite.load(configured_output / "simulation.pes")
    assert configured_params.simulation.t_end == pytest.approx(0.205)
    assert configured_params.unit("vsc").ctrl.references.p_ref_pu == pytest.approx(0.4)

    viewed = project / "viewed.pes"
    viewed.write_text(config.read_text(encoding="utf-8").replace(
        "@circuit\n",
        "@circuit  # system\ngrid -- pcc -- vsc\n"
        "@vsc\nPLL.theta -> Current.theta\nCurrent -> PWM\n",
        1,
    ), encoding="utf-8")
    viewed_output = project / "viewed-output"
    viewed_run = subprocess.run([
        executable, "--config", viewed,
        "--set", "simulation.t_end=0.204", "--set", "-", "--out", viewed_output,
    ], input="simulation.t_end=0.201\n" * 1500 + "simulation.t_end=0.205\n",
       capture_output=True, text=True)
    assert viewed_run.returncode == 0
    assert to_dict(peslite.load(viewed_output / "simulation.pes")) == to_dict(configured_params)

    rejected = subprocess.run(
        [executable, "--set", "units.vsc.ctrl.references.q_ref_pu=0.2"],
        capture_output=True, text=True,
    )
    assert rejected.returncode == 1
    assert "parameter 'units.vsc.ctrl.references.q_ref_pu' is not variable" in rejected.stderr

    rejected = subprocess.run([executable, "--set", "-"], input="simulation.t_end=1\nunknown=2\n",
                              capture_output=True, text=True)
    assert rejected.returncode == 1
    assert "parameter 'unknown' is not variable" in rejected.stderr

    for value in ("abc", "1.0x", "1e500", "1e-500", "''"):
        rejected = subprocess.run([executable, "--set", f"simulation.t_end={value}"],
                                  capture_output=True, text=True)
        assert rejected.returncode == 1
        assert rejected.stderr.startswith("peslite: invalid numeric value")

    rejected = subprocess.run([executable, "--out", config], capture_output=True, text=True)
    assert rejected.returncode == 1
    assert "cannot create output directory" in rejected.stderr


def test_output_stages_share_symbolic_network_elimination(monkeypatch, tmp_path):
    from peslite.assembly import cpp

    counts = {"factorizations": 0, "traces": 0}
    factor = cpp._SymbolicFactors.__init__
    trace = cpp._ModelGenerator._trace_dynamic_netlist

    def counted_factor(self, *args, **kwargs):
        counts["factorizations"] += 1
        factor(self, *args, **kwargs)

    def counted_trace(self, *args, **kwargs):
        counts["traces"] += 1
        return trace(self, *args, **kwargs)

    monkeypatch.setattr(cpp._SymbolicFactors, "__init__", counted_factor)
    monkeypatch.setattr(cpp._ModelGenerator, "_trace_dynamic_netlist", counted_trace)
    params = peslite.load(EXAMPLES / "cable-gfl-example.pes", **{
        "simulation.progress.enable": False,
        "simulation.energy_check": "off",
    })
    peslite.export(params, "cpp", tmp_path)
    assert 0 < counts["factorizations"] < counts["traces"]


def test_source_phasor_cache_returns_the_uncached_waveform(tmp_path, monkeypatch):
    """Each AC source reuses its last exact angle; the run is bit-identical without the cache."""
    from peslite.assembly import cpp

    compiler = _compiler()
    if compiler is None:
        pytest.skip("a C++17 compiler is required")
    params = peslite.load(EXAMPLES / "gfl-example.pes").replace(**{
        "simulation.t_end": 0.004,
        "units.vsc.bridge.model": "switching",
        "events.connect_vsc.t": 0.0,
        "events.connect_vsc.ramp": 0.0,
    })

    def run(name):
        project = tmp_path / name
        peslite.export(params, "cpp", project)
        executable = project / "peslite"
        subprocess.run([compiler, "-O2", "-DNDEBUG", "-std=c++17", str(project / "peslite.cpp"),
                        "-o", str(executable)], check=True, timeout=120)
        subprocess.run([str(executable), "--out", str(tmp_path / f"{name}-output")],
                       check=True, timeout=60)
        return (project / "peslite.cpp").read_text(encoding="utf-8")

    cached = run("cached")
    assert "LastValue<Complex> waveform_0" in cached
    assert "waveform_0.evaluate(" in cached
    monkeypatch.setattr(
        cpp._ModelGenerator, "source_output_lines",
        lambda self, source: [f"{self.value(source.output, field)} = {value.code};"
                              for field, value in self._source_equations(source).items()],
    )
    assert "waveform_0.evaluate(" not in run("direct")
    tables = sorted(path.name for path in (tmp_path / "cached-output").glob("*.csv"))
    assert "states.csv" in tables
    assert tables == sorted(path.name for path in (tmp_path / "direct-output").glob("*.csv"))
    for name in tables:
        assert ((tmp_path / "cached-output" / name).read_bytes()
                == (tmp_path / "direct-output" / name).read_bytes())
