"""Electrical netlist primitives and assembled circuit-model parity."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.linalg import expm

import peslite
from conftest import EXAMPLES, QUIET
from peslite.assembly.elements import (Circuit, NetlistBuilder, NetworkView, _live_statements,
                                      _ModeStructure, bind_device, compile_network)
from peslite.assembly.syntax import from_dict
from peslite.components.source import ACVoltageSource
from peslite.solver import FixedStepSolver
from peslite.solver import netlist as nl
from peslite.solver.netlist import (Capacitor, CurrentSource, Diode, Inductor, Netlist, Node,
                                    Resistor, StateSpace, Switch, Transformer, VoltageSource)


FORMS = ("statewise", "nodal")
CIRCUIT_MODELS = ("statewise", "nodal")


def test_source_rate_uses_one_shared_central_difference_interval():
    evaluated = []

    def value(t):
        evaluated.append(t)
        return t * t

    source = SimpleNamespace(derivative=None, value=value)
    actual = Netlist.source_rate(source, 2.0)

    assert len(evaluated) == 2
    assert actual == pytest.approx(4.0)


@pytest.mark.parametrize("form", ("device", *FORMS))
def test_source_rates_use_the_representable_time_interval(form):
    net = Netlist(form)
    a, b = Node(), Node()
    net.add(VoltageSource(a, None, lambda t: t), Capacitor(a, None, 1e-3, [0]),
            CurrentSource(None, b, lambda t: t), Inductor(b, None, 1e-3, [1]))
    t = 1e6
    np.testing.assert_allclose(net.evaluate(t, np.array([t, t])), [1., 1.], rtol=1e-14)


def test_switch_plan_reads_live_bindings_and_callbacks_after_assembly():
    net = Netlist()
    builder = NetlistBuilder(net)
    record = SimpleNamespace(open=False, gain=1)
    node = Node()
    assert net.switch_positions() == ()
    net.add(Switch(node, None, builder.value(record, "open", invert=True)))
    assert net.mode().closed == (True,)
    net.add(Switch(node, None, builder.value(record, "gain", factor=-2)),
            Switch(node, None, lambda: record.open))
    assert net.mode().closed == (True, True, False)
    record.open, record.gain = True, 0
    assert net.mode().closed == (False, False, True)


@pytest.mark.parametrize("form", ("device", *FORMS))
def test_held_source_uses_zero_rate_unless_a_derivative_is_supplied(form):
    net = Netlist(form)
    builder = NetlistBuilder(net)
    record = SimpleNamespace(voltage=2.0 + 1j, rate=1.0 - 3j)
    a, b = Node(2), Node(2)
    value = builder.value(record, "voltage")
    net.add(VoltageSource(a, None, value), Capacitor(a, None, 1e-3, [0, 1]),
            VoltageSource(b, None, value, builder.value(record, "rate")),
            Capacitor(b, None, 1e-3, [2, 3]))
    # No distinct central-difference samples are representable at this time.
    t = 1e10
    expected = [0.0, 0.0, 1.0, -3.0]
    np.testing.assert_array_equal(net.rates(t), expected)
    np.testing.assert_array_equal(net.source_rates(t), expected)
    np.testing.assert_allclose(net.evaluate(t, np.array([2., 1., 2., 1.])), expected)


def test_shifted_network_retries_an_inaccurate_factorization(monkeypatch):
    original = nl.splu
    calls = []

    def factor(matrix, **options):
        calls.append(options)
        if len(calls) == 1:
            return SimpleNamespace(solve=np.zeros_like)
        return original(matrix, **options)

    monkeypatch.setattr(nl, "splu", factor)
    lu = nl._factor(nl.sp.identity(3), "test", prefer_diagonal=True)
    np.testing.assert_array_equal(lu.solve(np.ones(3)), np.ones(3))
    assert len(calls) == 2


def test_symbolic_solve_uses_a_free_reference_only_for_a_proven_gauge():
    matrix = [[1.0, -1.0], [2.0, -2.0]]
    right = [3.0, 6.0]
    reference = np.asarray(matrix)

    with pytest.raises(ValueError, match="singular at column 1"):
        nl._symbolic_solve(matrix, right, reference)

    solution = nl._symbolic_solve(matrix, right, reference, gauge=True)
    np.testing.assert_allclose(np.asarray(matrix) @ solution, right)
    assert solution[1] == 0.0


def test_symbolic_solve_keeps_pivots_off_declared_varying_entries():
    ratio, parameter, first, second = (
        nl._Symbolic.value(name) for name in ("ratio", "parameter", "first", "second")
    )
    solution = nl._symbolic_solve(
        [[ratio, 1.0], [parameter, 0.0]],
        [first, second],
        np.array([[10.0, 1.0], [1.0, 0.0]]),
        {(0, 0)},
    )
    _shared, expressions = nl._symbolic_source(solution)
    assert expressions[0] == "(second / parameter)"
    assert "/ ratio" not in " ".join(expressions)


def test_symbolic_solve_propagates_varying_entries_through_elimination():
    ratio, parameter, first, second, third = (
        nl._Symbolic.value(name)
        for name in ("ratio", "parameter", "first", "second", "third")
    )
    solution = nl._symbolic_solve(
        [[1.0, ratio, 0.0], [1.0, 1.0, 1.0], [0.0, parameter, 0.0]],
        [first, second, third],
        np.array([[1.0, -9.0, 0.0], [1.0, 1.0, 1.0], [0.0, 1.0, 0.0]]),
        {(0, 1)},
    )
    shared, expressions = nl._symbolic_source(solution)
    source = "\n".join((*shared, *expressions))
    assert "third / parameter" in source
    assert "/ (1 + (-(ratio)))" not in source


def test_symbolic_dag_renders_backend_specific_scalar_operations():
    x, y, z = (nl._Symbolic.value(name) for name in ("x", "y", "z"))
    condition = (x < y) & (y <= 3.0)
    expressions = (
        (x + 2.0) * y / 3.0,
        np.maximum(x, y),
        np.minimum(x, y),
        np.where(condition, x, y),
        z.real + z.imag,
    )
    python_shared, python_results = nl._symbolic_source(expressions)
    cpp_shared, cpp_results = nl._symbolic_source(expressions, language="cpp")

    namespace = {"x": 1.0, "y": 2.0, "z": 3.0 + 4.0j}
    exec("\n".join(python_shared), {}, namespace)
    assert tuple(eval(value, {}, namespace) for value in python_results) == pytest.approx(
        (2.0, 2.0, 1.0, 1.0, 7.0)
    )
    cpp = "\n".join((*cpp_shared, *cpp_results))
    assert "std::max" in cpp and "std::min" in cpp
    assert " ? " in cpp and " && " in cpp
    assert "std::real" in cpp and "std::imag" in cpp


def _affine(A, b, initial, t):
    size = len(initial)
    augmented = np.zeros((size + 1, size + 1))
    augmented[:size, :size] = A
    augmented[:size, size] = b
    return (expm(augmented * t) @ np.append(initial, 1.0))[:size]


@pytest.mark.parametrize("form", ("device", *FORMS))
def test_behavioral_current_state_is_one_physical_branch(form):
    net = Netlist(form)
    node = Node()
    state = net.add(nl.CurrentState(node, None, [0], lambda _t: 2.0))
    net.add(Resistor(node, None, 4.0), nl.Dissipation(lambda _t: 3.0))

    derivative = net.evaluate(0.0, np.array([1.5]))

    np.testing.assert_allclose(derivative, [2.0])
    np.testing.assert_allclose(net.branch_current(state), [1.5])
    np.testing.assert_allclose(net.branch_voltage(state), [-6.0])
    assert net.dissipated_power() == pytest.approx(12.0)


@pytest.mark.parametrize("kind", ("current", "voltage"))
def test_required_source_rate_must_be_declared_instead_of_assumed_zero(kind):
    net = Netlist("device")
    node = Node()
    if kind == "current":
        source = CurrentSource(
            node, None, lambda _t: 1.0, rate_available=False, name="behavior"
        )
        storage = Inductor(node, None, 1.0e-3, [0], name="inductor")
    else:
        source = VoltageSource(
            node, None, lambda _t: 1.0, rate_available=False, name="behavior"
        )
        storage = Capacitor(node, None, 1.0e-3, [0], name="capacitor")
    net.add(source, storage)

    with pytest.raises(ValueError, match="no declared total derivative"):
        net.topology()


@pytest.mark.parametrize("form", FORMS)
def test_netlist_rc_rl_and_rlc_match_closed_state_equations(form):
    voltage, resistance, inductance, capacitance = 10.0, 2.0, 1e-3, 1e-4
    cases = []

    net = Netlist(form)
    source, output = Node(), Node()
    net.add(VoltageSource(source, None, lambda _t: voltage),
            Resistor(source, output, resistance),
            Capacitor(output, None, capacitance, [0]))
    cases.append((net, np.array([[-1 / (resistance * capacitance)]]),
                  np.array([voltage / (resistance * capacitance)]), np.array([1.0])))

    net = Netlist(form)
    source, output = Node(), Node()
    net.add(VoltageSource(source, None, lambda _t: voltage),
            Resistor(source, output, resistance),
            Inductor(output, None, inductance, [0]))
    cases.append((net, np.array([[-resistance / inductance]]),
                  np.array([voltage / inductance]), np.array([0.5])))

    net = Netlist(form)
    source, middle, output = Node(), Node(), Node()
    net.add(VoltageSource(source, None, lambda _t: voltage),
            Resistor(source, middle, resistance),
            Inductor(middle, output, inductance, [0]),
            Capacitor(output, None, capacitance, [1]))
    cases.append((
        net,
        np.array([[-resistance / inductance, -1 / inductance], [1 / capacitance, 0.0]]),
        np.array([voltage / inductance, 0.0]),
        np.array([1.0, -2.0]),
    ))

    for net, A, b, initial in cases:
        np.testing.assert_allclose(net.state_space().A, A, rtol=1e-13, atol=1e-13)
        solver = FixedStepSolver(1e-6, "RK4")
        t_end = 5e-4
        actual = solver(net.evaluate, 0.0, t_end, initial).y
        np.testing.assert_allclose(actual, _affine(A, b, initial, t_end), rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("form", FORMS)
def test_netlist_node_without_capacitance_is_algebraic(form):
    net = Netlist(form)
    source, middle, output = Node(), Node(), Node()
    net.add(VoltageSource(source, None, lambda _t: 12.0),
            Resistor(source, middle, 3.0), Resistor(middle, output, 5.0),
            Capacitor(output, None, 1e-3, [0]))
    derivative = net.evaluate(0.0, np.array([4.0]))
    assert derivative[0] == pytest.approx((12.0 - 4.0) / (8.0e-3), rel=1e-14)
    assert net.node_voltage(middle)[0] == pytest.approx(9.0, rel=1e-14)


@pytest.mark.parametrize("form", ("device", *FORMS))
def test_selected_netlist_outputs_match_the_full_equations(form):
    net = Netlist(form)
    source, output = Node(), Node()
    resistor = Resistor(source, output, 2.0)
    net.add(VoltageSource(source, None, lambda _t: 10.0), resistor,
            Capacitor(output, None, 1e-3, [0]))
    selected = [net.output_slice("node_voltage", output).start,
                net.output_slice("branch_current", resistor).start]
    derivative, values = net.evaluate_with_outputs(0.0, np.array([4.0]), selected)
    np.testing.assert_allclose(derivative, [3_000.0], rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(values, net.outputs()[selected], rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(
        net.evaluate_outputs(0.0, np.array([4.0]), selected), values,
        rtol=0.0, atol=1e-12,
    )


def test_grouped_nodal_selected_outputs_reuse_the_network_factorization():
    simulation = peslite.Simulation(peslite.load(
        EXAMPLES / "two-converters-example.pes",
        **QUIET,
        **{"simulation.solver.circuit_model": "nodal"},
    ))
    circuit, = simulation.system.circuits
    circuit.receive()
    net, states, selected = circuit.netlist, circuit._states(), circuit.output_indices
    topology = net.topology()

    assert topology._layout is not None
    expected = net.evaluate_with_outputs(0.0, states, selected)[1]
    np.testing.assert_allclose(
        net.evaluate_outputs(0.0, states, selected), expected,
        rtol=1e-12, atol=1e-12,
    )


def test_a_small_nodal_network_is_factorized_whole():
    simulation = peslite.Simulation(peslite.load(
        EXAMPLES / "wpt-ss-example.pes",
        **QUIET,
        **{"simulation.solver.circuit_model": "nodal"},
    ))
    circuit, = simulation.system.circuits
    circuit.receive()
    topology = circuit.netlist.topology()

    assert circuit.netlist._grouping_used()
    assert topology.n_z <= nl._DENSE_GROUP
    assert topology._layout is None


def _numeric_input_reach(topology):
    """Measure which source and ratio values affect derivatives and output rows."""
    net, state_space = topology._store[0], topology.state_space
    effects = []
    state_ratios = []
    for source, offset in net._sources:
        columns = slice(offset, offset + net._branch(source).dim)
        effects.append((
            np.hstack((state_space.B[:, columns], state_space.B1[:, columns])),
            np.hstack((state_space.D[:, columns], state_space.D1[:, columns])),
        ))
    rng = np.random.default_rng(7)
    for index, ratio in enumerate(topology.mode.ratios):
        ratios = list(topology.mode.ratios)
        ratios[index] = np.asarray(ratio) + 0.1 + 0.05 * rng.standard_normal(np.shape(ratio))
        other = topology.with_ratios(nl.Mode(
            topology.mode.closed, topology.mode.conducting, ratios,
        ))
        matrix = other.M.toarray() if hasattr(other.M, "toarray") else np.asarray(other.M)
        other.lu = nl._DenseSolve(matrix, "network")
        changed = other.state_space
        effects.append((
            np.hstack((changed.A - state_space.A, changed.B - state_space.B,
                       changed.B1 - state_space.B1)),
            np.hstack((changed.C - state_space.C, changed.D - state_space.D,
                       changed.D1 - state_space.D1)),
        ))
        state_ratios.append(np.abs(changed.A - state_space.A).max(initial=0.0))
    scale = max(
        np.abs(matrix).max(initial=0.0)
        for matrix in (state_space.A, state_space.B, state_space.C, state_space.D)
    )
    threshold = 1e-9 * max(scale, 1.0)
    return (
        np.asarray([np.abs(rows).max(initial=0.0) > threshold
                    for rows, _outputs in effects]),
        np.asarray([np.abs(rows).max(axis=1, initial=0.0) > threshold
                    for _derivatives, rows in effects]),
        np.asarray(state_ratios) > threshold,
    )


@pytest.mark.long
@pytest.mark.parametrize("form", FORMS)
def test_large_numeric_stage_dependencies_follow_the_network_structure(
        form, monkeypatch):
    symbolic_calls = 0
    original = nl._symbolic_solve

    def counted(*args, **kwargs):
        nonlocal symbolic_calls
        symbolic_calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(nl, "_symbolic_solve", counted)
    simulation = peslite.Simulation(peslite.load(
        EXAMPLES / "cable-gfl-example.pes",
        **QUIET,
        **{
            "elements.cable1.sections": 24,
            "simulation.solver.circuit_model": form,
        },
    ))
    assert symbolic_calls == 0
    for circuit in simulation.system.circuits:
        topology = circuit.netlist.topology()
        assert topology.n_z > nl._DENSE_GROUP
        structural = topology.input_reach()
        assert structural is not None
        derivatives, outputs, state_ratios = structural
        numeric_derivatives, numeric_outputs, numeric_state_ratios = _numeric_input_reach(topology)
        np.testing.assert_array_equal(derivatives, numeric_derivatives)
        assert np.all(outputs | ~numeric_outputs)
        assert np.all(state_ratios | ~numeric_state_ratios)
    assert not simulation.system.model.algebraic_loops


def test_generated_equations_keep_only_statements_used_by_the_requested_values():
    statements = ["    a = f(t)", "    b = g(t)", "    c = 2.0 * a", "    d = b + c"]
    assert _live_statements(statements, ["c + 1.0"]) == (
        ["    a = f(t)", "    c = 2.0 * a"], {"f", "t"},
    )
    assert _live_statements(statements, ["d"]) == (statements, {"f", "g", "t"})
    assert _live_statements(["    x, y = pair(t)"], ["1.0"])[0] == ["    x, y = pair(t)"]


def test_selected_scalar_outputs_follow_a_dynamic_transformer_mode():
    ratio = [np.float64(0.5)]
    net = Netlist("device")
    primary, secondary, common = Node(), Node(), Node()
    transformer = Transformer(primary, common, secondary, common, lambda: ratio[0])
    voltage = VoltageSource(secondary, None, lambda _t: 12.0)
    net.add(transformer, voltage, CurrentSource(primary, None, lambda _t: 5.0),
            VoltageSource(common, None, lambda _t: 0.0), Resistor(primary, None, 4.0))
    selected = [net.output_slice("node_voltage", primary).start,
                net.output_slice("branch_current", voltage).start]
    evaluate = net.scalar_evaluators()[2](selected)
    np.testing.assert_allclose(evaluate(0.0, ()),
                               np.asarray(net.evaluate_scalar_outputs(0.0, ()))[selected],
                               rtol=0.0, atol=1e-12)
    ratio[0] = np.float64(0.25)
    np.testing.assert_allclose(evaluate(0.0, ()),
                               np.asarray(net.evaluate_scalar_outputs(0.0, ()))[selected],
                               rtol=0.0, atol=1e-12)


def test_causal_transformer_reduction_supports_a_shared_voltage_reference():
    ratio = [0.5]
    net = Netlist("device")
    primary, secondary, common = Node(), Node(), Node()
    transformer = Transformer(primary, common, secondary, common, lambda: ratio[0])
    voltage = VoltageSource(secondary, None, lambda _t: 12.0)
    reference = VoltageSource(common, None, lambda _t: 2.0)
    net.add(transformer, voltage, CurrentSource(primary, None, lambda _t: 5.0), reference)
    selected = [net.output_slice("node_voltage", primary).start,
                net.output_slice("branch_current", voltage).start,
                net.output_slice("branch_current", reference).start]
    evaluate = net.scalar_evaluators()[2](selected)
    np.testing.assert_allclose(evaluate(0.0, ()), [7.0, -2.5, -2.5], rtol=0.0, atol=1e-12)
    ratio[0] = 0.25
    np.testing.assert_allclose(evaluate(0.0, ()), [4.5, -1.25, -3.75], rtol=0.0, atol=1e-12)


def test_dynamic_transformer_reports_coverage_by_its_declared_ratio_bounds():
    ratio = [0.5]
    transformer = Transformer(Node(), None, Node(), None, lambda: ratio[0], bounds=(0.0, 1.0))

    assert transformer.within_bounds(transformer.ratio())
    ratio[0] = 1.1
    assert not transformer.within_bounds(transformer.ratio())


def test_coefficient_producer_can_guarantee_its_assembled_range():
    record = SimpleNamespace(ratio=0.5)
    source = NetlistBuilder(Netlist("device")).value(
        record, "ratio", guaranteed_range=(0.0, 1.0),
    )
    transformer = Transformer(Node(), None, Node(), None, source)

    assert transformer.range_guaranteed
    np.testing.assert_allclose(transformer.bounds, (np.array([[0.0]]), np.array([[1.0]])))
    record.ratio = 2.0
    assert not transformer.within_bounds(transformer.ratio())
    with pytest.raises(ValueError, match="declared twice"):
        Transformer(Node(), None, Node(), None, source, bounds=(0.0, 1.0))


def test_custom_ac_waveform_remains_the_source_of_its_declared_netlist():
    class CustomSource(ACVoltageSource):
        def set_outputs(self, t):
            self.output.voltage = 40.0 + t

    source = CustomSource(2.0 * np.pi * 50.0, 325.0, phases=1)
    declaration = compile_network(source)
    assert declaration is not None
    bind_device("source", source, declaration)
    source.set_outputs(2.0)
    assert source.output.voltage == 42.0


@pytest.mark.parametrize("form", FORMS)
def test_dynamic_transformer_update_matches_a_directly_factorized_ratio(form):
    def circuit(ratio):
        net = Netlist(form)
        primary, middle, secondary = Node(), Node(), Node()
        net.add(Transformer(primary, None, secondary, None, ratio),
                VoltageSource(secondary, None, lambda _t: 12.0),
                Resistor(primary, middle, 2.0), Inductor(middle, None, 1e-3, [0]))
        return net

    ratio = [0.2]
    dynamic = circuit(lambda: ratio[0])
    dynamic.state_space()
    base = dynamic.topology()
    selected = base.selected_outputs((0,))
    ratio[0] = 0.7
    updated = dynamic.state_space()
    topology = dynamic.topology()
    assert isinstance(topology.lu, nl._RatioUpdate)
    assert topology.selected_outputs((0,)) is selected
    right = np.arange(1.0, topology.n_z + 1.0)
    np.testing.assert_allclose(
        topology.M @ topology.lu.solve(right), right, rtol=1e-12, atol=1e-12,
    )
    np.testing.assert_allclose(
        topology.M.T @ topology.lu.solve_transpose(right), right,
        rtol=1e-12, atol=1e-12,
    )
    direct = circuit(((0.7,),)).state_space()
    for field in StateSpace.__dataclass_fields__:
        np.testing.assert_allclose(getattr(updated, field), getattr(direct, field),
                                   rtol=1e-13, atol=1e-13)


def test_scalar_reduction_does_not_treat_parallel_branches_as_a_series_path():
    net = Netlist("device")
    source, middle, return_node = Node(), Node(), Node()
    net.add(
        VoltageSource(source, None, lambda _t: 10.0),
        VoltageSource(return_node, None, lambda _t: 0.0),
        Resistor(source, middle, 2.0),
        Resistor(source, middle, 2.0),
        Inductor(middle, return_node, 1e-3, [0]),
    )
    derivatives, _outputs, _selected_outputs = net.scalar_evaluators()
    assert derivatives(0.0, (1.0,))[0] == pytest.approx(9_000.0)


@pytest.mark.parametrize("form", ("device", *FORMS))
def test_commutation_margin_tracks_conduction_changes_at_the_same_time(form):
    circuit = Circuit(form)
    circuit.netlist = net = Netlist(form)
    circuit.gather = list  # No energy storage in this circuit.
    circuit.locate_commutations = True
    source, load = Node(), Node()
    diode = Diode(source, load)
    net.add(VoltageSource(source, None, lambda _t: 10.0), diode, Resistor(load, None, 2.0))

    net.evaluate(circuit.t, np.empty(0))
    assert circuit.commutation_margin() == pytest.approx(-10.0)
    net.set_conducting(diode, True)
    assert circuit.commutation_margin() == pytest.approx(5.0)
    net.set_conducting(diode, False)
    assert circuit.commutation_margin() == pytest.approx(-10.0)


def test_diode_state_relation_is_proved_from_compiled_network_equations():
    net = Netlist("device")
    source, middle, winding, switched, load = Node(), Node(), Node(), Node(), Node()
    diode = Diode(source, middle)
    closed = False
    net.add(
        VoltageSource(source, None, lambda _t: 10.0),
        diode,
        Resistor(middle, winding, 2.0),
        Inductor(winding, None, 1e-3, [0]),
        VoltageSource(switched, None, lambda _t: 1.0),
        Switch(switched, load, lambda: closed),
        Resistor(load, None, 1.0),
    )

    net.set_conducting(diode, True)
    relations = net.state_diode_relations()
    assert relations == ((0, ((0, 1.0),)),)
    assert net.state_diode_relations() is relations

    closed = True
    assert net.state_diode_relations() is relations
    assert len(net._state_diode_structures[0]) == 2

    parallel = Netlist("device")
    source, middle, winding = Node(), Node(), Node()
    parallel.add(
        VoltageSource(source, None, lambda _t: 10.0),
        Diode(source, middle),
        Resistor(middle, winding, 2.0),
        Inductor(winding, None, 1e-3, [0]),
    )
    parallel.add(CurrentSource(middle, None, lambda _t: 1.0))
    parallel.set_conducting(parallel._diodes[0], True)
    assert parallel.state_diode_relations() == ()


@pytest.mark.parametrize("circuit_model, frozen", [("device", False), ("statewise", True)])
def test_circuit_freezes_only_when_its_runtime_has_not_bound_the_topology(
        circuit_model, frozen):
    simulation = peslite.Simulation(peslite.load(
        EXAMPLES / "buck-example.pes",
        **QUIET,
        **{
            "simulation.solver.circuit_model": circuit_model,
            "units.converter.bridge.model": "switching",
        },
    ))
    circuit, = simulation.system.circuits

    circuit.freeze_topology()
    # A frozen mode makes its ratio copy on the first topology request.
    assert (circuit.netlist._frozen_mode is not None) is frozen
    circuit.release_topology()


def _final(example: str, changes: dict, circuit_model: str,
           out_dir: Path) -> tuple[peslite.Simulation, dict]:
    params = peslite.load(
        EXAMPLES / f"{example}.pes",
        **QUIET,
        **{"simulation.t_end": 2e-4, "simulation.solver.circuit_model": circuit_model},
    )
    # Every converter connects at once, so the short run exercises its circuit.
    params = params.replace(**{
        f"events.{name}.{key}": value for name, event in params.events.items()
        if event.type == "connect" for key, value in (("t", 0.0), ("ramp", 5e-3))
    }, **changes)
    simulation = peslite.Simulation(params)
    return simulation, simulation.run(out_dir=out_dir).final_states()


_SWITCHING = {"simulation.t_end": 1e-3, "simulation.solver.subsystems": {}}


@pytest.mark.parametrize("example, changes", [
    ("gfl-example", {}), ("buck-open-loop-example", {}), ("boost-example", {}),
    ("buck-boost-example", {}), ("wpt-example", {}), ("wpt-scc-example", {}),
    ("cable-gfl-example", {}), ("two-converters-example", {}), ("gfm-vsg-example", {}),
    ("boost-example", {**_SWITCHING, "units.converter.bridge.model": "switching"}),
    ("buck-example", {**_SWITCHING, "simulation.t_end": 2e-3, "elements.load.r": 200.0,
                      "units.converter.bridge.model": "switching"}),
    ("gfl-example", {**_SWITCHING, "units.vsc.bridge.model": "switching"}),
    ("two-converters-example", {**_SWITCHING, "simulation.t_end": 5e-4,
                                "units.vsc_1.bridge.model": "switching",
                                "units.vsc_2.bridge.model": "switching"}),
], ids=lambda value: value if isinstance(value, str) else
       "-".join(sorted({str(v) for k, v in value.items() if k.endswith("bridge.model")})) or "default")
def test_rk4_netlist_circuit_models_match_device_equations(example, changes, tmp_path):
    reference_sim, reference = _final(example, changes, "device", tmp_path / "device")
    expected = np.asarray(list(reference.values()), dtype=float)
    scale = np.maximum(np.abs(expected), max(np.max(np.abs(expected)), 1.0) * 1e-12)
    for circuit_model in CIRCUIT_MODELS:
        simulation, result = _final(example, changes, circuit_model, tmp_path / circuit_model)
        np.testing.assert_array_equal(simulation.system.model.state_labels(),
                                      reference_sim.system.model.state_labels())
        actual = np.asarray(list(result.values()), dtype=float)
        assert np.max(np.abs(actual - expected) / scale) < 1e-9


def test_device_netlist_equations_are_inlined_into_the_model_program():
    params = peslite.load(
        EXAMPLES / "gfl-example.pes", **QUIET,
        **{"events.connect_vsc.t": 0.0, "events.connect_vsc.ramp": 5e-3},
    )
    source = peslite.Simulation(params).system.model.compiled_source

    assert ".rhs(t)  # pcc" not in source
    assert ".rhs(t)  # grid.branch" not in source
    assert "# pcc" in source and "# grid.branch" in source


@pytest.mark.parametrize("circuit_model", CIRCUIT_MODELS)
def test_numeric_circuit_stages_keep_the_declared_equation_dependencies(circuit_model):
    simulation = peslite.Simulation(peslite.load(
        EXAMPLES / "buck-example.pes",
        **QUIET,
        **{"simulation.solver.circuit_model": circuit_model},
    ))
    circuit, = simulation.system.circuits

    assert all(stage.method != "solve" for stage in circuit.output_stages)
    assert not simulation.system.model.algebraic_loops
    assert "_circuit_numeric_output" not in simulation.system.model.compiled_source


@pytest.mark.parametrize("example", [
    "buck-example", "boost-example", "buck-boost-example",
])
def test_continuously_varying_device_ratios_do_not_create_algebraic_loops(example):
    simulation = peslite.Simulation(peslite.load(
        EXAMPLES / f"{example}.pes", **QUIET,
    ))

    assert not simulation.system.model.algebraic_loops


def _derivative_row(net, element):
    return net._branches[net._ports[id(element)][0]].x


def _owned_devices(structure, owners, row):
    return sorted(variable for cluster in owners[row] for variable in structure.clusters[cluster])


def test_binary_mode_clusters_include_switches_and_diodes_from_connections():
    net = Netlist("statewise")
    bus, left, right, source = Node(), Node(), Node(), Node()
    capacitor = Capacitor(bus, None, 1e-4, [0])
    inductors = [
        Inductor(source, left, 1e-3, [1]),
        Inductor(source, right, 2e-3, [2]),
    ]
    net.add(
        VoltageSource(source, None, lambda _t: 48.0), capacitor, *inductors,
        Switch(left, bus, lambda: True), Diode(right, bus), Resistor(bus, None, 4.0),
    )
    structure = _ModeStructure(
        net, (("closed", 0), ("conducting", 0)), nl.Mode((True,), (True,), ()),
    )
    owners = structure.equation_owners(net)

    assert structure.clusters == [[0], [1]]
    assert _owned_devices(structure, owners, _derivative_row(net, capacitor)) == [0, 1]
    assert _owned_devices(structure, owners, _derivative_row(net, inductors[0])) == [0]
    assert _owned_devices(structure, owners, _derivative_row(net, inductors[1])) == [1]


def test_short_device_loop_owns_every_changed_equation_row():
    net = Netlist("statewise")
    bus, middle, source = Node(), Node(), Node()
    net.add(
        VoltageSource(source, None, lambda _t: 48.0),
        Capacitor(bus, None, 1e-4, [0]),
        Inductor(source, middle, 1e-3, [1]),
        Diode(middle, bus),
        Diode(None, middle),
        Resistor(bus, None, 4.0),
    )
    structure = _ModeStructure(
        net, (("conducting", 0), ("conducting", 1)),
        nl.Mode((), (False, False), ()),
    )
    owners = structure.equation_owners(net)

    def rows(conducting):
        space = net._compiled(nl.Mode((), conducting, ())).state_space
        return np.vstack((
            np.hstack((space.A, space.B, space.B1)),
            np.hstack((space.C, space.D, space.D1)),
        ))

    changed = np.flatnonzero(np.any(
        rows((True, True)) != rows((False, False)), axis=1,
    ))
    assert structure.clusters == [[0, 1]]
    assert all(owners[row] == [0] for row in changed)


def test_singular_diode_recovery_preserves_the_gated_device():
    net = Netlist("device")
    source, middle = Node(), Node()
    net.add(
        VoltageSource(source, None, lambda _t: 1.0),
        Diode(source, middle),
        Diode(middle, None),
    )
    mode = nl.Mode((), (True, True), ())

    assert net.resolved_topology(mode, (True, False)).mode.conducting == (True, False)
    assert net.resolved_topology(mode, (False, True)).mode.conducting == (False, True)


def test_export_planning_covers_default_device_circuits_and_diode_modes():
    direct = peslite.Simulation(peslite.load(
        EXAMPLES / "gfl-example.pes", **QUIET,
        **{"units.vsc.bridge.model": "pwm_averaging"},
    ))
    direct.system.plan_export()
    circuit, = direct.system.circuits
    decompositions = tuple(value for value in circuit._mode_decompositions.values() if value)
    assert decompositions
    # The grid connection is fixed, the converter breaker can still trip.
    variable, = decompositions[-1].variables
    assert variable[0] == "closed"
    switch = circuit.netlist._switches[variable[1]]
    assert switch.closed.record is direct.system.units["vsc"].branch_f

    diode = peslite.Simulation(peslite.load(
        EXAMPLES / "buck-example.pes", **QUIET,
        **{"units.converter.bridge.model": "switching"},
    ))
    diode.system.plan_export()
    circuit, = diode.system.circuits
    variables, = (key[0] for key in circuit._mode_decompositions)
    assert set(variables) == {
        ("closed", 0), ("conducting", 0), ("conducting", 1),
    }
    solve = next(stage for stage in circuit.output_stages if stage.rhs)
    assert set(solve.inputs) == set(circuit.inputs)

    numeric = peslite.Simulation(peslite.load(
        EXAMPLES / "buck-example.pes", **QUIET,
        **{
            "units.converter.bridge.model": "switching",
            "simulation.solver.circuit_model": "statewise",
        },
    ))
    numeric.system.plan_export()
    circuit, = numeric.system.circuits
    solve = next(stage for stage in circuit.output_stages if stage.rhs)
    assert set(solve.inputs) == set(circuit.inputs)


def test_device_ratio_spectral_bound_avoids_exact_mode_spectra(
        monkeypatch, tmp_path):
    count = 0
    original = nl._DenseSolve.__init__

    def counting(self, *args, **kwargs):
        nonlocal count
        count += 1
        original(self, *args, **kwargs)

    monkeypatch.setattr(nl._DenseSolve, "__init__", counting)
    params = peslite.load(EXAMPLES / "gfl-example.pes", **QUIET, **{
        "events.connect_vsc.t": 0.0,
        "events.connect_vsc.ramp": 1e-3,
        "simulation.t_end": 0.002,
        "simulation.solver.circuit_model": "device",
    })
    simulation = peslite.Simulation(params)
    initial = count
    initial_structures = sum(
        len(circuit.netlist._structures) for circuit in simulation.system.circuits
    )
    simulation.run(out_dir=tmp_path)
    modes = simulation.solver._mode_eigenvalues
    new_structures = sum(
        len(circuit.netlist._structures) for circuit in simulation.system.circuits
    ) - initial_structures
    assert not modes
    assert not simulation.solver._stability_results
    assert count - initial <= new_structures


def test_transformer_ratio_range_bound_covers_the_full_declared_box():
    simulation = peslite.Simulation(peslite.load(
        EXAMPLES / "gfl-example.pes", **QUIET, **{
            "simulation.solver.circuit_model": "device",
        },
    ))
    circuit, = simulation.system.circuits
    topology = circuit.netlist.topology()
    bound = topology._ratio_range_spectral_bound()
    assert bound is not None
    rng = np.random.default_rng(8317)
    for _ in range(20):
        ratios = tuple(
            rng.uniform(lower, upper)
            for transformer in circuit.netlist._transformers
            for lower, upper in (transformer.bounds,)
        )
        mode = nl.Mode(topology.mode.closed, topology.mode.conducting, ratios)
        matrix = circuit.netlist._compiled(mode).state_space.A
        scale = topology._stability_scale()
        scaled = scale[:, None] * matrix / scale[None, :]
        assert np.linalg.norm(scaled, 2) <= bound[1] * (1.0 + 1e-12)
        assert np.max(np.abs(np.linalg.eigvals(matrix))) <= bound[1] * (1.0 + 1e-12)


def test_symmetrizing_scale_bounds_a_stiff_cable_by_its_spectral_radius():
    """Balancing keeps the cable's rigorous matrix-norm bound close to its spectral radius."""
    simulation = peslite.Simulation(peslite.load(
        EXAMPLES / "cable-gfl-example.pes", **QUIET, **{
            "simulation.solver.circuit_model": "device",
        },
    ))
    circuit, = simulation.system.circuits
    matrix = circuit.netlist.topology().state_space.A
    scale = nl._symmetrizing_scale(matrix)
    radius = np.max(np.abs(np.linalg.eigvals(matrix)))
    bound = nl._scaled_norm(matrix, scale, scale)
    assert np.all(scale > 0.0)
    assert radius <= bound * (1.0 + 1e-12)
    assert bound < 1.1 * radius < 0.05 * np.linalg.norm(matrix, "fro")


@pytest.mark.parametrize("circuit_model", ["device", "statewise", "nodal"])
def test_cable_ratio_modes_are_certified_without_spectra(circuit_model, monkeypatch, tmp_path):
    """A declared ratio range avoids exact spectra for every covered control sample."""
    count = 0
    eigvals = np.linalg.eigvals

    def counting(matrix):
        nonlocal count
        count += 1
        return eigvals(matrix)

    monkeypatch.setattr(np.linalg, "eigvals", counting)
    params = peslite.load(EXAMPLES / "cable-gfl-example.pes", **QUIET, **{
        "simulation.t_end": 0.005,
        "simulation.solver.circuit_model": circuit_model,
    })
    simulation = peslite.Simulation(params)
    simulation.run(out_dir=tmp_path)
    (circuit,) = simulation.system.circuits
    topology = circuit.netlist.topology()
    bound = topology._ratio_range_spectral_bound()
    assert bound is not None
    assert params.simulation.solver.dt * bound[1] <= 2.6
    assert (topology.mode.key[:2], bound[1]) in (
        circuit.netlist.ratio_range_spectral_bounds()
    )
    assert count == 0


def test_transformer_ratio_outside_the_declared_box_uses_its_exact_mode():
    simulation = peslite.Simulation(peslite.load(
        EXAMPLES / "gfl-example.pes", **QUIET, **{
            "simulation.solver.circuit_model": "device",
        },
    ))
    circuit, = simulation.system.circuits
    topology = circuit.netlist.topology()
    ratios = tuple(
        upper + 1.0 if index == 0 else (lower + upper) / 2.0
        for index, transformer in enumerate(circuit.netlist._transformers)
        for lower, upper in (transformer.bounds,)
    )
    mode = nl.Mode(topology.mode.closed, topology.mode.conducting, ratios)
    outside = circuit.netlist._compiled(mode)

    bound = outside.state_matrix_spectral_bound()
    assert bound is not None
    assert bound[0] == outside.state_matrix_key()


@pytest.mark.parametrize("example", [
    "gfl-example", "buck-example", "wpt-scc-example",
])
def test_device_stability_matrix_matches_the_current_netlist_mode(example):
    simulation = peslite.Simulation(peslite.load(
        EXAMPLES / f"{example}.pes", **QUIET,
    ))
    for circuit in simulation.system.circuits:
        circuit.receive()
        _key, build = circuit.linear_mode()
        np.testing.assert_allclose(
            build(), circuit.netlist.topology().state_space.A,
            rtol=1e-10, atol=1e-9,
        )


@pytest.mark.long
def test_transformed_device_runtime_is_stable_at_grazing_commutations(tmp_path):
    params = peslite.load(
        EXAMPLES / "wpt-phase-shift-example.pes",
        **QUIET,
        **{"simulation.t_end": 6e-4},
    )
    result = peslite.Simulation(params).run(out_dir=tmp_path)
    assert all(np.isfinite(value) for value in result.final_states().values())


@pytest.mark.long
@pytest.mark.parametrize("example", ["wpt-phase-shift-example", "wpt-scc-example"])
def test_switching_wpt_netlists_match_device_equations(example, tmp_path):
    def run(circuit_model):
        params = peslite.load(
            EXAMPLES / f"{example}.pes",
            **QUIET,
            **{"simulation.t_end": 1e-4,
               "simulation.solver.circuit_model": circuit_model},
        )
        result = peslite.Simulation(params).run(out_dir=tmp_path / circuit_model)
        return np.asarray(list(result.final_states().values()), dtype=float)

    reference = run("device")
    for circuit_model in CIRCUIT_MODELS:
        np.testing.assert_allclose(run(circuit_model), reference, rtol=1e-9, atol=2e-6)


@pytest.mark.parametrize("circuit_model", CIRCUIT_MODELS)
def test_switching_bridge_with_device_capacitance_is_native(circuit_model, tmp_path):
    changes = {
        "simulation.t_end": 1e-8,
        "simulation.solver.dt": 1e-10,
        "simulation.progress.enable": 0,
        "simulation.solver.linearisations": 0,
        "units.vsc.bridge.model": "switching",
        "units.vsc.bridge.parallel_capacitance": 1e-7,
        "units.vsc.bridge.switch_resistance": 0.01,
        "units.vsc.bridge.diode_resistance": 0.01,
    }
    reference = peslite.Simulation(peslite.load(
        EXAMPLES / "gfl-example.pes", **changes
    )).run(out_dir=tmp_path / "device").final_states()
    simulation = peslite.Simulation(peslite.load(
        EXAMPLES / "gfl-example.pes",
        **changes,
        **{"simulation.solver.circuit_model": circuit_model},
    ))
    bridge = simulation.system.model.subsystems[
        simulation.system.model.names.index("vsc.bridge")
    ]
    assert isinstance(bridge, NetworkView)
    actual = simulation.run(out_dir=tmp_path / circuit_model).final_states()
    np.testing.assert_allclose(list(actual.values()), list(reference.values()), rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("circuit_model", CIRCUIT_MODELS)
def test_averaged_bridge_mixture_publishes_the_same_outputs(circuit_model, tmp_path):
    changes = {
        "simulation.t_end": 1e-8,
        "simulation.solver.dt": 1e-10,
        "simulation.solver.method": "radau",
        "simulation.solver.rtol": 1e-9,
        "simulation.solver.atol": 1e-11,
        "simulation.progress.enable": 0,
        "simulation.solver.linearisations": 0,
        "units.vsc.bridge.model": "averaging",
        "units.vsc.bridge.parallel_capacitance": 1e-7,
        "units.vsc.bridge.switch_resistance": 0.01,
        "units.vsc.bridge.diode_resistance": 0.01,
    }

    def run(form):
        simulation = peslite.Simulation(peslite.load(
            EXAMPLES / "gfl-example.pes",
            **changes,
            **{"simulation.solver.circuit_model": form},
        ))
        simulation.run(out_dir=tmp_path / form)
        bridge = simulation.unit().bridge.output
        return bridge.u_c, bridge.i_dc, bridge.i_device

    np.testing.assert_allclose(
        run(circuit_model), run("device"), rtol=1e-9, atol=1e-9
    )


@pytest.mark.parametrize("circuit_model", CIRCUIT_MODELS)
def test_assembled_netlist_preserves_component_views(circuit_model):
    simulation = peslite.Simulation(peslite.load(
        EXAMPLES / "two-converters-example.pes",
        **QUIET,
        **{"simulation.solver.circuit_model": circuit_model},
    ))
    circuit, = simulation.system.circuits
    assert isinstance(circuit, Circuit) and circuit.netlist.form == circuit_model
    views = [subsystem for subsystem in simulation.system.model.subsystems
             if isinstance(subsystem, NetworkView)]
    assert views and all(view.state is view.component.state for view in views)
    assert simulation.ph_report.verdict == "port-hamiltonian"


@pytest.mark.parametrize("form", ("device", *FORMS))
def test_resistive_bridge_power_follows_switching_without_storage(form, tmp_path):
    simulation = peslite.Simulation(from_dict({
        "base": {"s_base": 5000.0, "v_ll_rms": 400.0, "f0": 50.0},
        "units": {"conv": {
            "type": "dc_converter",
            "dclink": {"vdc_ref": 400.0, "source": {"type": "voltage"}},
            "bridge": {"type": "full_bridge", "model": "switching"},
            "pwm": {"f_sw": 50e3},
            "ctrl": {"type": "phase_shift", "computation": 0.0,
                     "loops": {"PhaseShiftModulation": {}},
                     "references": {"width": 0.6, "frequency": 50e3}},
        }},
        "elements": {"load": {"type": "resistor", "bus": "conv.power", "r": 10.0}},
        "simulation": {
            "t_end": 40e-6, "energy_check": "strict",
            "solver": {"circuit_model": form, "dt": 1e-7, "phs_check_step": 1},
            "output": {"period": 5e-7, "record_every": 1, "signals": True, "energy": True},
        },
    }))
    model = simulation.system.model
    assert model.n_states == 0
    y = model.get_initial_values()
    for q in (1.0, 0.0, -1.0):
        model.set_zoh_input("conv.q", q)
        power = (400.0 * q) ** 2 / 10.0
        assert model.energy_powers(0.0, y) == pytest.approx((power, power))

    result = simulation.run(out_dir=tmp_path)
    power = result.plant["load.power"]
    assert set(power) == {0.0, 16000.0}
    np.testing.assert_allclose(result.energy["power_supplied_W"], power)
    np.testing.assert_allclose(result.energy["power_dissipated_W"], power)


def test_energy_audit_evaluates_device_circuit_power_once(monkeypatch):
    simulation = peslite.Simulation(peslite.load(
        EXAMPLES / "gfl-example.pes", **QUIET,
        **{"simulation.solver.circuit_model": "device"},
    ))
    model = simulation.system.model
    circuit, = simulation.system.circuits
    assert sum(map(bool, circuit._loss_elements.values())) > 1
    evaluate = circuit.netlist.evaluate_scalar_raw
    calls = 0

    def counted(*args, **kwargs):
        nonlocal calls
        calls += 1
        return evaluate(*args, **kwargs)

    monkeypatch.setattr(circuit.netlist, "evaluate_scalar_raw", counted)
    model.energy_balance(0.0, model.get_initial_values())
    assert calls == 1


@pytest.mark.parametrize("circuit_model", CIRCUIT_MODELS)
@pytest.mark.parametrize("example", [path.stem for path in sorted(EXAMPLES.glob("*.pes"))])
def test_every_example_builds_with_an_electrical_netlist(example, circuit_model):
    simulation = peslite.Simulation(peslite.load(
        EXAMPLES / f"{example}.pes",
        **QUIET,
        **{"simulation.solver.circuit_model": circuit_model},
    ))
    assert simulation.system.circuits


def test_device_outputs_evaluate_each_published_value_once():
    """A node voltage published to the circuit and to every port at that node is one value."""
    simulation = peslite.Simulation(peslite.load(EXAMPLES / "gfl-example.pes", **QUIET))
    source = simulation.system.model.compiled_source
    outputs = source[source.index("def _outputs("):source.index("def _zoh_outputs(")]
    values = [line.split(" = ", 1)[1].split("  #")[0] for line in outputs.splitlines()
              if " = " in line and line.split(" = ", 1)[0].strip().startswith("_")
              and "(" in line.split(" = ", 1)[1]]
    published = [value for value in values if "1j" in value or "*" in value]
    assert published and len(published) == len(set(published))


def test_projection_parts_use_their_own_scale():
    """An unrelated large state must not hide a physical jump in another KKT block."""
    import scipy.sparse as sp

    projector = nl._Projector(
        sp.identity(2, format="csr"), sp.identity(2, format="csr"),
        sp.csr_matrix((2, 0)), sp.csr_matrix((2, 0)), np.array([0, 1]),
    )
    assert [states for states, _rows, _inputs in projector.blocks] == [(0,), (1,)]
    state = np.array([1.0e-11, 100.0])
    assert projector.changed_states(state, [0.0, 100.0]) == [True, False]
    assert projector.significant(state, np.array([0.0, 100.0]), 0.0)
    assert not projector.significant(state, state.copy(), 0.0)


def test_symbolic_factors_replay_the_joint_elimination():
    ratio = nl._Symbolic.value("ratio")
    matrix = [
        [2.0, ratio, 0.0, 1.0],
        [1.0, 3.0, -ratio, 0.0],
        [0.0, 1.0, 4.0, ratio],
        [ratio, 0.0, 1.0, 5.0],
    ]
    reference = np.array([
        [2.0, 0.5, 0.0, 1.0], [1.0, 3.0, -0.5, 0.0],
        [0.0, 1.0, 4.0, 0.5], [0.5, 0.0, 1.0, 5.0],
    ])
    varying = {(0, 1), (1, 2), (2, 3), (3, 0)}
    factors = nl._SymbolicFactors(matrix, reference, varying)
    for leaves in (("a", "b", "c", "d"), ("x", "x", "0", "y")):
        right = [0.0 if leaf == "0" else nl._Symbolic.value(leaf) for leaf in leaves]
        joint = nl._symbolic_solve(matrix, right, reference, varying)
        assert nl._symbolic_source(factors.solve(right)) == nl._symbolic_source(joint)
    with pytest.raises(ValueError):
        factors.solve([0.0, 0.0, 0.0])


@pytest.mark.parametrize("shift", [2.5e-5, 1.0e-5 + 4.0e-6j])
def test_shifted_network_retains_source_rates_and_coupled_states(shift):
    net = Netlist("nodal")
    a, b, c, supply = Node(), Node(), Node(), Node()
    net.add(VoltageSource(supply, None, lambda t: 10.0 + t), Switch(supply, a, lambda: True),
            Capacitor(a, None, 1e-6, [0]), Resistor(a, b, 2.0),
            Inductor(branches=[(b, None), (c, None)], state=[2, 1],
                     L=[[1e-3, 0.1e-3], [0.1e-3, 2e-3]]),
            Resistor(c, None, 3.0))
    topology = net.topology()
    solve = topology.shifted_state_solver(shift)
    assert topology._state_space is None
    r = np.array([3.0, -0.5, 0.1])
    space = topology.state_space
    matrix = np.eye(3) - shift * space.A
    np.testing.assert_allclose(solve(r), np.linalg.solve(matrix, r), atol=1e-12)
    u, du = np.array([5.0]), np.array([7.0])
    x, dx = solve(r, np.concatenate((u, du)))
    np.testing.assert_allclose(x, r + shift * dx)
    np.testing.assert_allclose(dx, space.A @ x + space.B @ u + space.B1 @ du, atol=1e-10)


@pytest.mark.parametrize("grounded", [False, True])
@pytest.mark.parametrize("dim", [1, 2])
def test_shifted_network_merges_short_chains_and_preserves_reference(grounded, dim):
    net = Netlist("nodal")
    a, b, c, d = (Node(dim) for _ in range(4))
    reference = None if grounded else Node(dim)
    net.add(Resistor(a, b, 0.0), Switch(b, c, lambda: True),
            Inductor(c, d, 1e-3, list(range(dim))),
            Capacitor(d, a, 1e-5, list(range(dim, 2 * dim))),
            Switch(c, reference, lambda: True))
    top = net.topology()
    r = np.arange(1., 2 * dim + 1.)
    shift = 2.5e-5
    solve = top.shifted_state_solver(shift)
    expected = np.linalg.solve(np.eye(r.size) - shift * top.state_space.A, r)
    np.testing.assert_allclose(solve(r), expected, atol=1e-12)


def test_network_inputs_share_voltage_and_current_waveforms_and_preserve_custom_laws():
    from peslite.assembly.elements import circuit_structure, lower
    from peslite.components.source import ACCurrentSource, DCCurrentSource, DCVoltageSource
    from peslite.solver.model import Model

    ac = ACVoltageSource(300.0, 20.0)
    dc = DCVoltageSource(12.0)
    current = ACCurrentSource(310.0, 5.0, phases=1)
    held = DCCurrentSource(1.0)
    custom = ACCurrentSource(320.0, 2.0, phi=lambda t: 0.1 * t * t, phases=1)
    parts = dict(ac=ac, dc=dc, current=current, held=held, custom=custom)
    ports = {"a": [ac.emf_port], "b": [dc.emf_port, current.port, held.port, custom.port]}
    declarations = {id(sub): compile_network(sub) for sub in parts.values()}
    subs, links, zoh, circuit = lower("nodal", parts, {}, {}, ports, declarations)
    model = Model(subs, links, zoh, linear_structure=lambda m: circuit_structure(m, [circuit]))
    y = model.get_initial_values()
    net = circuit.netlist
    inputs = None
    for level in (1.0, 3.0):
        held.set_parameters(current=level)
        model.sync(0.0, y)
        if inputs is not None:
            assert not inputs.unchanged(0.03)
        inputs = circuit._structure_plan.step_inputs(model)
        for t in (0.001, 0.03):
            values = inputs(t).copy()
            assert inputs.unchanged(t)
            model.sync(t, y)
            np.testing.assert_allclose(values, net.inputs(t), rtol=1e-14, atol=1e-14)
    custom.phase = lambda t: 0.5 * t
    assert not inputs.unchanged(t)


def test_symbolic_elimination_in_markowitz_order_solves_and_keeps_fill_low():
    """The export's symbolic elimination, ordered by the fewest live entries with the export's pivot rule, gives the
    system's solution; on an arrow matrix (one dense row and column) it eliminates the hub last: no fill, where the
    natural order fills the whole matrix."""
    rng = np.random.default_rng(5)
    for n in (1, 4, 17):
        matrix = rng.uniform(-1.0, 1.0, (n, n)) * (rng.uniform(size=(n, n)) < 0.3) + np.diag(rng.uniform(2.0, 3.0, n) * n)
        right = rng.uniform(-1.0, 1.0, n)
        factors = nl._SymbolicFactors(matrix.tolist(), matrix)
        assert np.allclose(factors.solve(right.tolist()), np.linalg.solve(matrix, right), rtol=1e-12, atol=1e-14)
    n = 30
    arrow = np.eye(n) * 4.0
    arrow[0, :] = arrow[:, 0] = 1.0
    arrow[0, 0] = float(n)
    factors = nl._SymbolicFactors(arrow.tolist(), arrow)
    assert factors.fill() == n - 1   # (each leaf row eliminated from the hub's row, one entry each)
    assert np.allclose(factors.solve([1.0] * n), np.linalg.solve(arrow, np.ones(n)))
