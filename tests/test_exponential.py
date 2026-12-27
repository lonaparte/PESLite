"""Adaptive exponential Rosenbrock integration: phi functions, exact switched-linear intervals,
stiffness without a stability check, and error control where the model is not affine."""

import math

import numpy as np
import pytest
from scipy.linalg import expm

import peslite
from peslite.assembly.syntax import from_dict
from peslite.solver.integrators import (ExponentialSolver, _TAYLOR_THETA, phi_action,
                                        phi_matrices, taylor_plan)
from test_cpp_switched import _interleaved


def _augmented(J, h, vectors):
    """``sum_k h^k phi_k(hJ) v_k`` from one exponential of the block matrix."""
    n, order = J.shape[0], len(vectors) - 1
    block = np.zeros((n + order, n + order))
    block[:n, :n] = h * J
    for k in range(1, order + 1):
        block[:n, n + order - k] = h ** k * vectors[k]
    block[n:, n:] = np.diag(np.ones(order - 1), 1)
    start = np.concatenate([vectors[0], np.eye(order)[-1]]) if order else vectors[0]
    return (expm(block) @ start)[:n]


@pytest.mark.parametrize("scale", [1e-3, 1.0, 60.0, 3e4])
def test_phi_functions_are_accurate_at_any_step_norm(scale):
    rng = np.random.default_rng(3)
    J = scale * (rng.normal(size=(5, 5)) - 3.0 * np.eye(5))
    vectors = [rng.normal(size=5) for _ in range(4)]
    expected = _augmented(J, 1.0, vectors)
    tolerance = 1e-12 * np.abs(expected).max()
    assert np.abs(phi_action(J, 1.0, vectors) - expected).max() <= tolerance
    matrices = phi_matrices(J, 1.0, 3)
    dense = sum(matrix @ vector for matrix, vector in zip(matrices, vectors))
    assert np.abs(dense - expected).max() <= tolerance


@pytest.mark.parametrize("norm", [1e-6, 0.3, 4.0, 9.9, 10.0, 1234.5])
def test_taylor_plan_keeps_each_substep_inside_its_bound(norm):
    degree, steps = taylor_plan(norm)
    bound = dict(_TAYLOR_THETA)[degree]
    assert norm / steps <= bound
    assert steps == max(1, math.ceil(norm / _TAYLOR_THETA[-1][1]))


def _exponential(tree, rtol=1e-6, **solver):
    tree["simulation"]["solver"] = {"type": "adaptive", "method": "exponential",
                                    "rtol": rtol, "atol": 1e-9, **solver}
    return from_dict(tree)


@pytest.mark.parametrize("cycles", [1, 2, 5])
def test_periodic_forcing_is_resolved_inside_a_step(cycles):
    """At a cosine peak both the initial slope and the change over whole periods vanish."""
    solver = ExponentialSolver(rtol=1e-6, atol=1e-9)
    end = cycles / 50
    omega = 2 * math.pi * 50
    solver.advance(lambda t, y: -y / 0.01, -end, 0.0, np.zeros(1))
    solver.parameters_changed()
    result = solver.advance(lambda t, y: (100 * math.cos(omega * t) - y) / 0.01,
                            0.0, end, np.zeros(1))
    expected = 100 * (1 - math.exp(-end / 0.01)) / (1 + (omega * 0.01) ** 2)
    assert result.y[0] == pytest.approx(expected, rel=2e-6)


@pytest.mark.long
def test_exponential_grid_current_matches_the_analytic_solution(tmp_path):
    from test_cpp_export import _compiler, _final_csv, _run_generated

    compiler = _compiler()
    if compiler is None:
        pytest.skip("no C++17 compiler installed")
    params = _exponential({
        "base": {"s_base": 1000, "v_ll_rms": 230, "f0": 50},
        "buses": {"node": {"phases": 1}},
        "elements": {"load": {"type": "resistor", "r": 1, "bus": "node"}},
        "sources": {"grid": {"bus": "node", "l": 0.01, "r": 0, "v": 100}},
        "simulation": {"t_end": 0.02, "output": {"period": 0.02, "states": True},
                       "progress": {"enable": False}, "energy_check": "off"},
    }, linearisations=0)
    _, native, python = _run_generated(params, tmp_path / "periodic", compiler)
    expected = 100 * (1 - math.exp(-2)) / (1 + math.pi ** 2)
    for output in (python, native):
        assert _final_csv(output / "states.csv")["grid.branch.i"] == pytest.approx(expected, rel=2e-6)


def test_a_switched_linear_interval_is_one_exact_step(tmp_path):
    """Between boundaries the interleaved Buck is affine: the result does not depend on the
    tolerance, agrees with a fine fixed-step reference, and every interval is a single step."""
    runs = {}
    for rtol in (1e-4, 1e-10):
        simulation = peslite.Simulation(_exponential(_interleaved(2, t_end=0.0004), rtol))
        runs[rtol] = simulation.run(out_dir=tmp_path / f"exp-{rtol}")
        assert isinstance(simulation.solver, ExponentialSolver)
        assert simulation.solver.n_rejected == 0
    fine = _interleaved(2, t_end=0.0004)
    fine["simulation"]["solver"]["dt"] = 2.5e-8
    reference = peslite.Simulation(from_dict(fine)).run(out_dir=tmp_path / "rk4")
    for name, values in runs[1e-4].states.items():
        assert np.array_equal(values, runs[1e-10].states[name]), name
        expected = reference.states[name]
        assert np.allclose(values, expected, rtol=0.0, atol=1e-9 * max(1.0, np.abs(expected).max())), name


def test_a_nanosecond_snubber_needs_no_small_step(tmp_path):
    """A 1 ns series R-C across the output is far outside every explicit stability region; the
    exponential step stays exact and whole-interval without any stiffness test."""
    tree = _interleaved(1, t_end=0.0004)
    tree["elements"]["snubber"] = {"type": "series_rlc", "bus": "output", "r": 0.1, "c": 10e-9}
    simulation = peslite.Simulation(_exponential(tree))
    result = simulation.run(out_dir=tmp_path / "exp")
    assert simulation.solver.n_rejected == 0
    stiff = _interleaved(1, t_end=0.0004)
    stiff["elements"]["snubber"] = tree["elements"]["snubber"]
    stiff["simulation"]["solver"] = {"type": "fixed", "method": "radau", "dt": 1e-8,
                                     "rtol": 1e-10, "atol": 1e-12}
    reference = peslite.Simulation(from_dict(stiff)).run(out_dir=tmp_path / "radau")
    for name in ("output.u_C", "conv0.branch_f.i"):
        expected = reference.states[name]
        assert np.allclose(result.states[name], expected, rtol=0.0,
                           atol=1e-7 * np.abs(expected).max()), name


def test_steps_follow_the_tolerance_where_the_model_is_not_affine(gfl, tmp_path):
    """Grid sources, a PLL and averaged bridges are neither linear nor time invariant: the
    estimate shortens the steps and the result converges to a tight reference."""
    reference = peslite.Simulation(gfl(**{
        "simulation.solver.type": "adaptive", "simulation.solver.method": "DP45",
        "simulation.solver.rtol": 1e-12, "simulation.solver.atol": 1e-13,
        "simulation.output.precision": 17,
    })).run(out_dir=tmp_path / "reference")
    errors = {}
    for rtol in (1e-5, 1e-8):
        simulation = peslite.Simulation(gfl(**{
            "simulation.solver.type": "adaptive", "simulation.solver.method": "exponential",
            "simulation.solver.rtol": rtol, "simulation.solver.atol": 1e-12,
            "simulation.output.precision": 17,
        }))
        result = simulation.run(out_dir=tmp_path / f"exp-{rtol}")
        errors[rtol] = max(
            float(np.max(np.abs(result.states[name] - values)) / max(1e-9, np.max(np.abs(values))))
            for name, values in reference.states.items()
        )
    # The tolerance bounds each step; over the run the error stays within a few of it.
    assert errors[1e-8] < 5e-8
    assert errors[1e-8] < 0.01 * errors[1e-5]


def test_diode_turn_off_is_located_on_exact_steps(tmp_path):
    tree = _interleaved(1, t_end=0.0004)
    tree["units"]["conv0"]["bridge"]["lower_controlled"] = False
    tree["elements"]["load"]["r"] = 200.0  # discontinuous conduction
    result = peslite.Simulation(_exponential(tree)).run(out_dir=tmp_path / "exp")
    fine = _interleaved(1, t_end=0.0004)
    fine["units"]["conv0"]["bridge"]["lower_controlled"] = False
    fine["elements"]["load"]["r"] = 200.0
    fine["simulation"]["solver"]["dt"] = 2.5e-8
    reference = peslite.Simulation(from_dict(fine)).run(out_dir=tmp_path / "rk4")
    for name in ("output.u_C", "conv0.branch_f.i"):
        expected = reference.states[name]
        assert np.allclose(result.states[name], expected, rtol=0.0,
                           atol=1e-9 * np.abs(expected).max()), name


def test_an_exact_interval_spends_no_evaluation_on_checks():
    """Once the time derivative was zero, an exact interval costs its start and its stage only."""
    A = np.array([[-3.0, 40.0], [-40.0, -3.0]])
    b = np.array([5.0, 0.0])
    calls = 0

    def rhs(_t, y):
        nonlocal calls
        calls += 1
        return A @ y + b

    solver = ExponentialSolver(rtol=1e-8, atol=1e-11)
    y = np.array([1.0, 0.0])
    y = solver.advance(rhs, 0.0, 0.01, y).y
    counts = []
    for k in range(1, 6):
        before = calls
        y = solver.advance(rhs, 0.01 * k, 0.01 * (k + 1), y).y
        counts.append(calls - before)
    exact = expm(0.06 * A) @ (np.array([1.0, 0.0]) + np.linalg.solve(A, b)) - np.linalg.solve(A, b)
    np.testing.assert_allclose(y, exact, rtol=1e-13, atol=1e-13)
    assert counts == [2] * 5 and solver.n_rhs == calls


def test_a_held_coefficient_outside_the_mode_identity_is_caught_by_the_step_residual():
    """The cached Jacobian goes stale when a held gain changes; the first step's residual shows it
    and only then is the cached matrix checked, so every interval is still exact."""
    gain = 2.0
    calls = 0

    def rhs(_t, y):
        nonlocal calls
        calls += 1
        return np.array([-gain * y[0] + y[1], -y[1]])

    solver = ExponentialSolver(rtol=1e-8, atol=1e-11)
    y = np.array([1.0, 1.0])
    t = 0.0
    for gain in (2.0, 2.0, 7.0, 7.0, 0.5):
        before = calls
        y = solver.advance(rhs, t, t + 0.1, y).y
        A = np.array([[-gain, 1.0], [0.0, -1.0]])
        if t > 0.0:
            np.testing.assert_allclose(y, expm(0.1 * A) @ previous, rtol=1e-13, atol=1e-14)
            # Unchanged: start and stage. Changed: the time derivative (zero), one probe, two
            # columns of a tangent and a secant each, and the stage again with the new matrix.
            assert calls - before == (2 if gain == last else 2 + 1 + 1 + 2 * 2 + 1)
        previous, last, t = y.copy(), gain, t + 0.1
    assert solver.n_steps == 5
