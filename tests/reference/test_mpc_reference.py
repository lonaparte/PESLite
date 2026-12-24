"""Cross-check each closed-loop decision and the following measured current."""

from itertools import product

import numpy as np
import pytest

import peslite
from conftest import EXAMPLES
from peslite.addons.control.mpc import PredictiveCurrentControl, ThreePhasePredictiveCurrentControl
from test_export_conformance import assert_exported_trajectory

pytestmark = [pytest.mark.long, pytest.mark.mpc_reference, pytest.mark.serial]


def _weight(value, size):
    weight = np.asarray(value, dtype=float)
    return weight if weight.ndim == 2 else np.eye(size) * weight


def _quadprog(qp):
    """Solve the exact condensed problem using quadprog's lower-bound convention."""
    import quadprog

    rows = np.vstack((np.eye(qp.linear.size), qp.constraint_matrix))
    limits = np.r_[qp.lower, qp.constraint_lower, -qp.upper, -qp.constraint_upper]
    keep = np.isfinite(limits)
    try:
        plan, cost, *_ = quadprog.solve_qp(
            (qp.hessian + qp.hessian.T) / 2, -qp.linear,
            np.vstack((rows, -rows))[keep].T, limits[keep],
        )
    except ValueError as error:
        if "constraints are inconsistent" in str(error):
            return None
        raise
    return plan, cost + qp.constant


def _uncondensed(cfg, weights, moves, state, reference, previous, models):
    """Use explicit states and the original weights, independently of condensing."""
    import cvxpy as cp

    plan = cp.Variable((moves, previous.size))
    constraints = [plan >= cfg.input_min, plan <= cfg.input_max]
    cost = 0
    for k, model in enumerate(models):
        action = plan[min(k, moves - 1)]
        following = cp.Variable(state.shape)
        constraints.append(following == model.A @ state + model.B @ action + model.offset)
        output = model.C @ following
        if cfg.current_min is not None:
            constraints.append(output >= cfg.current_min)
        if cfg.current_max is not None:
            constraints.append(output <= cfg.current_max)
        errors = (output - reference[k], action, action - previous)
        cost += sum(cp.quad_form(e, w) for e, w in zip(errors, weights))
        state, previous = following, action
    problem = cp.Problem(cp.Minimize(cost), constraints)
    problem.solve(solver="CLARABEL", tol_gap_abs=1e-12, tol_gap_rel=1e-12, tol_feas=1e-12)
    if problem.status == cp.INFEASIBLE:
        return None
    assert problem.status == cp.OPTIMAL
    return plan.value.ravel(), problem.value


def _enumerate(cfg, weights, moves, state, reference, previous, models):
    """Evaluate every switching plan, preferring fewer changes for equal costs."""
    actions = [np.array(a) for a in product((0., 1.), repeat=previous.size)
               if all(cfg.input_min <= value <= cfg.input_max for value in a)]
    best = None
    pruned = set()
    for plan in product(actions, repeat=moves):
        x, last, cost = state, previous, 0.
        for k, model in enumerate(models):
            u = plan[min(k, moves - 1)]
            x = model.A @ x + model.B @ u + model.offset
            y = model.C @ x
            tol = cfg.feasibility_tolerance
            if cfg.current_min is not None and np.any(y < cfg.current_min - tol):
                pruned.add("current_min")
                break
            if cfg.current_max is not None and np.any(y > cfg.current_max + tol):
                pruned.add("current_max")
                break
            errors = (y - reference[k], u, u - last)
            cost += sum(e @ w @ e for e, w in zip(errors, weights))
            last = u
        else:
            changes = np.count_nonzero(plan[0] != previous)
            tie = 32 * np.finfo(float).eps * max(1., abs(cost))
            if (best is None or cost < best[0] - tie
                    or (abs(cost - best[0]) <= tie and changes < best[1])):
                best = cost, changes, plan[0]
    return best, pruned


def _record(simulation, loop, tmp_path, monkeypatch):
    """Observe the actual solver inputs without evaluating the predictor twice."""
    cfg, strategy = loop.cfg, loop.strategy
    steps, problems = [], []
    solve = strategy.solve

    if cfg.algorithm == "ccs":
        pytest.importorskip("quadprog")
        pytest.importorskip("cvxpy")
        backend = strategy.optimizer.backend

        def record_problem(qp):
            problems.append(qp)
            return backend(qp)

        monkeypatch.setattr(strategy.optimizer, "backend", record_problem)

    def record_step(state, reference, previous, models):
        result = solve(state, reference, previous, models)
        steps.append((state, np.asarray(reference), np.array(previous), models, result))
        return result

    monkeypatch.setattr(strategy, "solve", record_step)
    run = simulation.run(out_dir=tmp_path)
    assert len(steps) == round(run.summary["t_stop"] / loop.T) + int(not run.tripped)
    if cfg.algorithm == "ccs":
        assert len(problems) == len(steps)
    return run, steps, problems


def _check_decisions(loop, steps, problems):
    cfg = loop.cfg
    exercised = set()
    moves = cfg.control_horizon or cfg.prediction_horizon
    weights = (_weight(cfg.tracking_weight, loop.n_current),
               _weight(cfg.input_weight, loop.n_input), _weight(cfg.rate_weight, loop.n_input))
    for step, (state, reference, previous, models, result) in enumerate(steps):
        inputs = (cfg, weights, moves, state, reference, previous, models)
        if result.success:
            assert np.all((cfg.input_min <= result.action) & (result.action <= cfg.input_max))
        else:
            assert result.status == "infeasible", (step, result.status)
            exercised.add(result.status)
        if cfg.algorithm == "ccs":
            for optimum, atol, rtol in (
                (_quadprog(problems[step]), 1e-8, 1e-9), (_uncondensed(*inputs), 1e-5, 1e-8),
            ):
                assert result.success == (optimum is not None), step
                if optimum is not None:
                    expected, cost = optimum
                    np.testing.assert_allclose(result.inputs[:moves].ravel(), expected,
                                               rtol=0, atol=atol, err_msg=f"step {step}")
                    assert result.objective == pytest.approx(cost, rel=rtol, abs=rtol), step
            if result.success:
                for key, values, bounds in (
                    ("input", result.inputs, (cfg.input_min, cfg.input_max)),
                    ("current", result.states[1:, :loop.n_current], (cfg.current_min, cfg.current_max)),
                ):
                    if any(b is not None and np.any(abs(values - b) <= 1e-8) for b in bounds):
                        exercised.add(key)
        else:
            best, pruned = _enumerate(*inputs)
            assert result.success == (best is not None), step
            exercised.update(pruned)
            if best is not None:
                cost, switches, expected = best
                np.testing.assert_array_equal(result.action, expected, err_msg=f"step {step}")
                assert result.objective == pytest.approx(cost, rel=1e-12, abs=1e-12), step
                if switches:
                    exercised.add("switching")
    return exercised


@pytest.mark.parametrize("name, overrides, end, required", [
    ("buck", {}, None, {"input"}),
    ("buck", {"current_max": 4.5}, None, {"input", "current", "infeasible"}),
    ("vsc-matrices", {}, None, {"input"}),
    ("vsc-matrices", {"prediction_horizon": 5, "control_horizon": 2,
                      "current_min": -12., "current_max": 12.}, 0.015,
     {"input", "current", "infeasible", "overcurrent"}),
    ("vsc", {}, None, {"switching"}),
    ("vsc", {"current_min": -12., "current_max": 12.}, 0.0185,
     {"switching", "current_min", "current_max"}),
], ids=["buck", "buck-limit", "matrix", "held-limit", "finite", "finite-limit"])
def test_mpc_decisions(name, overrides, end, required, tmp_path, monkeypatch, record_property):
    params = peslite.load(EXAMPLES / f"mpc-{name}-example.pes")
    (label, unit), = params.units.items()
    types = (PredictiveCurrentControl.Params, ThreePhasePredictiveCurrentControl.Params)
    control, = (key for key, cfg in unit.ctrl.loops.items() if isinstance(cfg, types))
    changes = {f"units.{label}.ctrl.loops.{control}.{key}": val for key, val in overrides.items()}
    if end is not None:
        changes["simulation.t_end"] = end
    case = params.replace(**{"simulation.output.precision": 17, **changes})
    simulation = peslite.Simulation(case)
    loop = simulation.unit().ctrl.graph.nodes[control]
    run, steps, problems = _record(simulation, loop, tmp_path, monkeypatch)
    exercised = _check_decisions(loop, steps, problems)
    assert bool(run.tripped) == ("overcurrent" in required)
    if run.tripped:
        exercised.add(run.summary[f"{label}.trip_cause"])
    assert required <= exercised

    record_property("decisions", len(steps))
    measured = np.array([s[0][:loop.n_current] for s in steps])
    errors = [np.max(abs(result.states[1, :loop.n_current] - actual))
              for (*_, result), actual in zip(steps, measured[1:]) if result.success]
    relative = np.asarray(errors) / np.max(np.abs(measured))
    record_property("mean_prediction_error", float(relative.mean()))
    record_property("max_prediction_error", float(relative.max()))
    assert relative.max() <= 0.01

    # Unmodified examples already run in the export conformance suite.
    if changes:
        assert_exported_trajectory(case, tmp_path, tmp_path / "exported")
