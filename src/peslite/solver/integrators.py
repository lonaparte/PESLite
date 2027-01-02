"""The solver interface ``solver(f, t0, t1, y0) -> SolverStep`` and the single-rate integrators.

Fixed-step explicit Runge-Kutta (Euler, Heun, RK4), fixed-step implicit trapezoidal and Radau,
SciPy's adaptive methods, DP45 and exponential Rosenbrock all land exactly on the interval end.
RK4 runs on Python floats when ``f``'s
object offers ``rhs_list(t, v)``, with the same result as on arrays; on a non-finite value the
interval is recomputed on arrays.
"""

from __future__ import annotations

import cmath
import contextlib
import contextvars
import functools
import linecache
import math
import warnings
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable, Optional, Protocol, Sequence, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from ..defaults import (DEFAULT_SOLVER_ATOL, DEFAULT_SOLVER_MAX_STEP, DEFAULT_SOLVER_RTOL,
                        DEFAULT_SOLVER_WARM_START)
from .model import ConfigError, SpectralBound, _component_plan, commutation_tolerance
from .netlist import FORMS as CIRCUIT_MODELS, _DENSE_GROUP, _lru

__all__ = ["RHS", "SolverStep", "Solver", "FIXED_METHODS", "ADAPTIVE_METHODS", "EXPLICIT_FIXED_METHODS",
           "IMPLICIT_FIXED_METHODS", "IMPLICIT_ADAPTIVE_METHODS", "CIRCUIT_MODELS", "TABLEAUS", "combine",
           "canonical_method", "integrator", "make_solver", "FixedStepSolver", "AdaptiveSolver", "DormandPrince45", "AutoSolver",
           "ExponentialSolver", "phi_action", "phi_matrices",
           "ImplicitSolver", "LinearSystem", "Structure", "linear_system", "ModeJacobian",
           "subintervals"]


_ACCEPTED_STEP = contextvars.ContextVar("peslite_accepted_step", default=None)


@contextlib.contextmanager
def _accepted_steps(observer):
    """Install one optional accepted-step observer for the current integration call."""
    token = _ACCEPTED_STEP.set(observer)
    try:
        yield
    finally:
        _ACCEPTED_STEP.reset(token)


def _accepted(t: float, y) -> None:
    observer = _ACCEPTED_STEP.get()
    if observer is not None:
        observer.accept(t, np.asarray(y, dtype=float))


def _accepted_checkpoint():
    observer = _ACCEPTED_STEP.get()
    return None if observer is None else observer.checkpoint()


def _accepted_checkpoint_at(t: float):
    observer = _ACCEPTED_STEP.get()
    return None if observer is None else observer.checkpoint_at(t)


def _accepted_restore(checkpoint) -> None:
    observer = _ACCEPTED_STEP.get()
    if observer is not None and checkpoint is not None:
        observer.restore(checkpoint)

RHS = Callable[[float, NDArray[np.float64]], NDArray[np.float64]]


@dataclass
class SolverStep:
    """Result of integrating one interval; ``y`` is the state at ``t``."""

    t: float
    y: NDArray[np.float64]
    n_rhs: int = 0


@dataclass
class _GuardedStep:
    """First internal solver step that makes a scalar guard negative.

    ``(previous_t, previous_y, previous_margin)`` is the last accepted nonnegative point and
    ``(t, y, margin)`` the first negative point. If no crossing occurs, both points are the final
    state and ``crossed`` is false. A missing ``previous_margin`` means the first step crossed.
    """

    t: float
    y: NDArray[np.float64]
    margin: float
    previous_t: float
    previous_y: NDArray[np.float64]
    previous_margin: float | None
    crossed: bool
    n_rhs: int = 0

    @classmethod
    def at(cls, guard: Callable[[float, NDArray[np.float64]], float], t: float,
           y: NDArray[np.float64], n_rhs: int) -> "_GuardedStep":
        """The guard observed at a single instant (an empty interval)."""
        margin = float(guard(t, y))
        return cls(t, y, margin, t, y, margin, margin < 0.0, n_rhs)


class _GuardWatch:
    """Observe a guard at accepted steps: the first negative margin after the last valid point."""

    def __init__(self, guard: Callable[[float, NDArray[np.float64]], float],
                 t: float, y: NDArray[np.float64]) -> None:
        self.guard = guard
        self.last: tuple[float, NDArray[np.float64], float | None] = (t, y, None)
        self.crossing: tuple[float, NDArray[np.float64], float] | None = None

    def accept(self, t: float, y: NDArray[np.float64]) -> bool:
        """Observe an accepted step; true when its margin is negative."""
        margin = float(self.guard(t, y))
        if margin < 0.0:
            self.crossing = t, y, margin
            return True
        self.last = t, y, margin
        return False

    def result(self, t: float, y: NDArray[np.float64], n_rhs: int) -> _GuardedStep:
        """The crossing step, or the settled state ``y`` at the interval end ``t``."""
        if self.crossing is not None:
            return _GuardedStep(*self.crossing, *self.last, True, n_rhs)
        margin = self.last[2]
        if margin is None:
            margin = float(self.guard(t, y))
        return _GuardedStep(t, y, margin, t, y, margin, False, n_rhs)


@runtime_checkable
class Solver(Protocol):
    """Integrate ``y' = f(t, y)`` from ``t0`` to ``t1`` and return ``SolverStep``.

    A solver which defers part of the integration may additionally provide
    ``settle(t, y) -> y``. The simulation calls it immediately before the model
    changes at an event. A solver which caches model parameters may provide
    ``parameters_changed()``; it is called after ``set`` events. Both hooks are
    optional and are discovered with :func:`getattr`.
    """

    def __call__(self, f: RHS, t0: float, t1: float, y0: NDArray[np.float64]) -> SolverStep: ...


class _Advancing:
    """A solver whose call integrates one interval through ``advance``."""

    def __call__(self, f: RHS, t0: float, t1: float, y0: NDArray[np.float64]) -> SolverStep:
        return self.advance(f, t0, t1, y0)


EXPLICIT_FIXED_METHODS = ("euler", "heun", "RK4")
IMPLICIT_FIXED_METHODS = ("trapezoidal", "radau")
FIXED_METHODS = EXPLICIT_FIXED_METHODS + IMPLICIT_FIXED_METHODS
ADAPTIVE_METHODS = ("RK23", "RK45", "DOP853", "radau", "BDF", "LSODA", "DP45", "auto",
                    "exponential")
IMPLICIT_ADAPTIVE_METHODS = ("radau", "BDF", "LSODA")
MULTISTEP_ADAPTIVE_METHODS = ("BDF", "LSODA")


def canonical_method(method: str, solver_type: str | None = None) -> str:
    """Return the canonical spelling of a solver method, leaving an unknown value unchanged."""
    if not isinstance(method, str):
        return method
    if isinstance(solver_type, str) and solver_type.casefold() == "fixed":
        methods = FIXED_METHODS
    elif isinstance(solver_type, str) and solver_type.casefold() == "adaptive":
        methods = ADAPTIVE_METHODS
    else:
        methods = FIXED_METHODS + ADAPTIVE_METHODS
    folded = method.casefold()
    return next((name for name in methods if name.casefold() == folded), method)


# explicit Runge-Kutta tableaus: (c, a_rows, b); a_rows[j - 1] holds the coefficients of stage j
TABLEAUS: dict[str, tuple[tuple[float, ...], tuple[tuple[float, ...], ...], tuple[float, ...]]] = {
    "euler": ((0.0,), (), (1.0,)),
    "heun": ((0.0, 1.0), ((1.0,),), (0.5, 0.5)),
    "RK4": ((0.0, 0.5, 0.5, 1.0), ((0.5,), (0.0, 0.5), (0.0, 0.0, 1.0)), (1 / 6, 1 / 3, 1 / 3, 1 / 6)),
}

# The closed left half-disk of radius 2.6 is inside classical RK4's absolute-stability region: by the
# maximum principle |R(z)| on it is largest on its boundary, at most 0.982 on the arc and at most
# one on the imaginary segment (|R(iy)| <= 1 for |y| <= 2 sqrt(2)). Euler and Heun touch the
# imaginary axis only at zero, so they have no positive half-disk bound.
_STABILITY_HALF_DISK = {"RK4": 2.6}


def combine(method: str, y: NDArray[np.float64], h: float, ks: list) -> NDArray[np.float64]:
    """The final combination of an explicit RK step of ``method`` from its stage derivatives ``ks``."""
    if method == "RK4":
        return y + (h / 6.0) * (ks[0] + 2.0 * (ks[1] + ks[2]) + ks[3])
    if method == "heun":
        return y + 0.5 * h * (ks[0] + ks[1])
    if method == "euler":
        return y + h * ks[0]
    total = None
    for weight, derivative in zip(TABLEAUS[method][2], ks):
        if weight:
            total = (weight * derivative if total is None
                     else total + weight * derivative)
    return y if total is None else y + h * total


def stage_state(y: NDArray[np.float64], h: float, row: tuple[float, ...], ks: list) -> NDArray[np.float64]:
    """The state at which a stage is evaluated: ``y + h * sum(a_j k_j)`` over the nonzero coefficients."""
    acc = None
    for coef, k in zip(row, ks):
        if coef == 0.0:
            continue
        acc = coef * h * k if acc is None else acc + coef * h * k
    return y + acc


def integrator(method: str, dt: float, rtol: float = DEFAULT_SOLVER_RTOL,
               atol: float = DEFAULT_SOLVER_ATOL,
               max_step: float = DEFAULT_SOLVER_MAX_STEP,
               warm_start: bool = DEFAULT_SOLVER_WARM_START, *,
               model=None, solver_type: str | None = None) -> Solver:
    """Return the single-rate integrator of ``method``: fixed-step with maximum step ``dt`` (s),
    the built-in ``"DP45"`` or a SciPy method.

    Implicit methods use the state partition supplied by the assembled model.
    """
    adaptive = isinstance(solver_type, str) and solver_type.casefold() == "adaptive"
    if method in EXPLICIT_FIXED_METHODS and not adaptive:
        return FixedStepSolver(dt, method, rtol=rtol, atol=atol, model=model)
    if method == "DP45":
        return DormandPrince45(rtol, atol, max_step)
    if method == "auto":
        return AutoSolver(rtol, atol, max_step, model=model)
    if method == "exponential":
        return ExponentialSolver(rtol, atol, max_step, linear_system(model, exact=False))
    if method in IMPLICIT_FIXED_METHODS and not adaptive:
        return ImplicitSolver(dt, method, rtol, atol, linear_system(model))
    return AdaptiveSolver(method, rtol, atol, max_step, warm_start, model=model)


def make_solver(cfg: Any, model: Any = None, ratings: Any = None):
    """Return the single-rate or multirate integrator selected by solver settings."""
    solver_type = cfg.type
    method = cfg.method
    if solver_type == "fixed" and cfg.subsystems:
        from .multirate import MultirateSolver, own_schedule, parse_step

        if model is None:
            raise ConfigError(
                "simulation.solver.subsystems needs the model whose subsystems it names"
            )
        try:
            parsed = {name: parse_step(value) for name, value in cfg.subsystems.items()}
            if any(own_schedule(ratio, own, method) for ratio, own in parsed.values()):
                if method not in EXPLICIT_FIXED_METHODS:
                    raise ConfigError(
                        "simulation.solver.subsystems needs an explicit system method, got "
                        f"{method!r}"
                    )
                return MultirateSolver(
                    model, cfg.subsystems, cfg.dt, method, cfg.sweeps,
                    cfg.rtol, cfg.atol, ratings,
                )
            unknown = [name for name in parsed if not model.select(name)]
            if unknown:
                raise KeyError(
                    f"unknown subsystem(s) or namespace(s) {unknown}; "
                    f"this model has {model.names}"
                )
        except (KeyError, ValueError) as exc:
            raise ConfigError(f"simulation.solver.subsystems: {exc.args[0]}") from None
    return integrator(
        method, cfg.dt, cfg.rtol, cfg.atol, cfg.max_step, cfg.warm_start,
        model=model, solver_type=solver_type,
    )


def subintervals(span: float, step: float) -> int:
    """Return equal pieces that cover ``span`` without exceeding ``step``."""
    return max(1, int(math.ceil(span / step - 1e-9)))


def _fixed_step_layout(span: float, dt: float, max_step: float) -> tuple[int, float]:
    """Return the equal-step count and width for one fixed-step interval."""
    if span <= 0.0:
        return 0, 0.0
    step = min(dt, max_step)
    if step <= 0.0:
        raise ValueError("max_step must be positive")
    count = subintervals(span, step)
    return count, span / count


_S6 = math.sqrt(6.0)
# name -> (A, c, e0): stage equations Z = h A F(Z) + h e0 f(t0, y0), y1 = y0 + Z[-1]
_TABLEAUX: dict[str, tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]] = {
    "trapezoidal": (np.array([[0.5]]), np.array([1.0]), np.array([0.5])),
    "radau": (np.array([[(88 - 7 * _S6) / 360, (296 - 169 * _S6) / 1800, (-2 + 3 * _S6) / 225],
                        [(296 + 169 * _S6) / 1800, (88 + 7 * _S6) / 360, (-2 - 3 * _S6) / 225],
                        [(16 - _S6) / 36, (16 + _S6) / 36, 1 / 9]]),
              np.array([(4 - _S6) / 10, (4 + _S6) / 10, 1.0]),
              np.zeros(3)),
}
if tuple(_TABLEAUX) != IMPLICIT_FIXED_METHODS:
    raise RuntimeError("implicit method names and tableaus do not match")

_NEWTON_ITERATIONS = 8
_THETA_MAX = 0.5  # contraction above which the Jacobian is refreshed
_NEWTON_SCALE = 1e-3  # Newton error target relative to atol + rtol |y|
_MAX_SPLITS = 12
_MODE_CACHE = 64  # topologies kept per group
_PROBE_RTOL = 1e-6
_JACOBIAN_STEP = 1.5e-8
_LU = None


def _lu_backend():
    """Load SciPy's reusable LU functions only when an implicit step is first solved."""
    global _LU
    if _LU is None:
        from scipy.linalg import lu_factor, lu_solve

        _LU = lu_factor, lu_solve
    return _LU


def _increment(y: NDArray[np.float64]) -> NDArray[np.float64]:
    return _JACOBIAN_STEP * np.maximum(np.abs(y), 1.0)


def _difference_rounding(J: NDArray[np.float64], y: NDArray[np.float64], scale: tuple,
                         f0: NDArray[np.float64],
                         f1: NDArray[np.float64], j: int, step: float,
                         quotient: NDArray[np.float64]) -> NDArray[np.float64]:
    """Round-off bound of the difference quotient ``(f(y + step e_j) - f(y)) / step`` of an affine f.

    Per row, f = J x + b is evaluated with an error of at most ``gamma_m S`` (the bound of a sum of
    m products, Higham 3.1): S the sum of the magnitudes of its terms, ``sum_k |J_ik x_k| + |b_i|``,
    where ``|b_i| <= |f_i| + sum_k |J_ik x_k|``, and m the row's terms and b. That error, at y and at
    y + step, over the step; the step as the state holds it (``y_j + step`` rounded: the quotient is
    off by ``|J_ij| u |y_j + step| / step``); and the subtraction and the division, ``2 u`` of the
    quotient. What cancels inside f enters through S: the terms, not their sum."""
    u = _UNIT_ROUNDOFF
    magnitude, terms = scale   # (|J| |y| and the terms per row, the same for every column of a call)
    moved = magnitude + np.abs(J[:, j]) * (abs(y[j] + step) - abs(y[j]))
    gamma = terms * u / (1.0 - terms * u)
    errors = gamma * ((np.abs(f0) + 2.0 * magnitude) + (np.abs(f1) + 2.0 * moved))
    return (errors / step + np.abs(J[:, j]) * u * abs(y[j] + step) / step
            + 2.0 * u * np.abs(quotient))


class Structure:
    """State partition for block elimination: ``groups`` interior index arrays and
    ``interface`` indices. Interior states of different groups never appear in each other's
    derivatives; each group couples to the others only through ``interface``."""

    def __init__(self, groups: Sequence[NDArray[np.intp]], interface: NDArray[np.intp],
                 labels: Sequence[str] = ()) -> None:
        self.groups = [np.asarray(g, dtype=np.intp) for g in groups if len(g)]
        self.interface = np.asarray(interface, dtype=np.intp)
        self.networks = ()
        self.labels = list(labels) if labels else [f"group {k}" for k in range(len(self.groups))]

    @classmethod
    def single(cls, n: int) -> "Structure":
        return cls([np.arange(n)], np.zeros(0, dtype=np.intp), ["system"])

    def merge(self, a: int, b: int) -> None:
        """Merge group ``b`` into group ``a`` (a numerically detected direct coupling)."""
        self.groups[a] = np.sort(np.concatenate([self.groups[a], self.groups[b]]))
        self.labels[a] = f"{self.labels[a]} + {self.labels[b]}"
        del self.groups[b], self.labels[b]


class _Block:
    """Jacobian columns of one group (or of the interface) and their per-topology cache."""

    def __init__(self, cols: NDArray[np.intp], n: int, seed: int) -> None:
        self.cols = cols
        rng = np.random.default_rng(seed)
        self.direction = np.zeros(n)
        self.direction[cols] = rng.uniform(0.5, 1.5, cols.size) * rng.choice((-1.0, 1.0), cols.size)
        self.cache: "OrderedDict[int, tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]]" = OrderedDict()
        self.version = 0
        self._revision = 0

    def touch(self) -> None:
        """Assign a new identity to the active matrix contents."""
        self._revision += 1
        self.version = self._revision

    def store(self, columns: NDArray[np.float64], signature: NDArray[np.float64],
              exact: NDArray[np.float64]) -> None:
        self.touch()
        self.cache[self.version] = (columns.copy(), signature.copy(), exact.copy())
        while len(self.cache) > _MODE_CACHE:
            self.cache.popitem(last=False)

    def find(self, probe: NDArray[np.float64], exact: NDArray[np.float64]
             ) -> Optional[tuple[int, NDArray[np.float64]]]:
        for key, (columns, signature, stored_exact) in reversed(self.cache.items()):
            if _same(probe, signature) and np.array_equal(exact, stored_exact):
                self.cache.move_to_end(key)
                return key, columns
        return None


def _coupled(J: NDArray[np.float64], rows: NDArray[np.intp], cols: NDArray[np.intp]) -> bool:
    """Whether the derivatives of ``rows`` depend on ``cols`` beyond finite-difference noise."""
    scale = np.max(np.abs(J[rows]), axis=1, initial=0.0)
    return bool(np.any(np.abs(J[np.ix_(rows, cols)]) > 1e-6 * scale[:, None]))


def _affine_direction(n: int) -> NDArray[np.float64]:
    """A fixed direction with no zero entry for probing affine Jacobian columns (generated C++
    uses the same values)."""
    return np.array([0.5 + math.fmod(0.6180339887498949 * (j + 1), 1.0) for j in range(n)])


def _same(a: NDArray[np.float64], b: NDArray[np.float64]) -> bool:
    scale = max(float(np.max(np.abs(a), initial=0.0)), float(np.max(np.abs(b), initial=0.0)))
    return float(np.max(np.abs(a - b), initial=0.0)) <= _PROBE_RTOL * scale + 1e-300


class LinearSystem:
    """Jacobian storage and Newton-matrix solves, independent of circuit representation.

    ``structure``: the groups (``Structure.single`` for one dense block); ``cache``: keep each
    block's columns per topology and recognize a topology again by a directional probe.
    ``exact_blocks`` yields state indices, their exact matrix, exact columns and columns which need
    no finite difference; separating the last two retains feedback outside an exact netlist block.
    """

    def __init__(self, structure: Optional[Structure] = None, cache: bool = False,
                 mode_key: Optional[Callable[[], Any]] = None,
                 exact_blocks: Optional[Callable[[], Sequence[tuple]]] = None) -> None:
        self.structure = structure
        self.cache = cache
        self.mode_key = mode_key
        self.exact_blocks = exact_blocks
        self.J: Optional[NDArray[np.float64]] = None
        # Take a column as the secant over a unit-scale increment where it agrees with the tangent:
        # exact for a state entering affinely, which an exponential step needs to be exact.
        self.affine_columns = False
        self.nonaffine = np.zeros(0, dtype=bool)  # finite-difference columns that failed that test
        self.n_rhs = 0
        self.n_jacobians = 0  # Jacobian columns formed by finite differences
        self.n_factorizations = 0
        self._blocks: list[_Block] = []
        self._factors: dict[Any, Any] = {}
        self._parts: dict[Any, Any] = {}  # per-group factorizations, reused while their entries hold
        self._network = None
        self._mode: Any = None
        # Per exact mode identity: the Jacobian and its ``nonaffine`` columns.
        self._modes: "OrderedDict[Any, tuple[NDArray[np.float64], NDArray[np.bool_]]]" = OrderedDict()
        self._exact = np.zeros(0, dtype=bool)

    # ---------------------------------------------------------------- Jacobian
    def invalidate(self) -> None:
        """Forget every Jacobian and factorization (parameters changed)."""
        self.J = self._network = None
        self._factors.clear()
        self._parts.clear()
        self._mode = None
        self._modes.clear()
        for block in self._blocks:
            block.cache.clear()
            block.touch()

    def _setup(self, n: int) -> None:
        self._factors.clear()
        self._parts.clear()
        if (self.structure is None or len(self.structure.groups) < 2
                or sum(g.size for g in self.structure.groups) + self.structure.interface.size != n):
            self.structure = Structure.single(n)
        parts = list(self.structure.groups)
        if self.structure.interface.size:
            parts.append(self.structure.interface)
        self._blocks = [_Block(cols, n, seed) for seed, cols in enumerate(parts)]
        self._exact = np.zeros(n, dtype=bool)
        self.nonaffine = np.zeros(n, dtype=bool)

    def _refresh_exact(self, *, clear: bool = False) -> bool:
        """Place exact netlist blocks into ``J``; return whether any stored coefficient changed."""
        if self.J is None or self.exact_blocks is None:
            return False
        previous = self.J.copy() if not clear else None
        if clear:
            self.J.fill(0.0)
        self._exact[:] = False
        for block in self.exact_blocks():
            indices, matrix = block[:2]
            indices = np.asarray(indices, dtype=np.intp)
            matrix = np.asarray(matrix, dtype=float)
            if matrix.shape != (indices.size, indices.size):
                raise ValueError("an exact linear block must be square on its state indices")
            entries = indices if len(block) == 2 else np.asarray(block[2], dtype=np.intp)
            positions = {int(index): position for position, index in enumerate(indices)}
            try:
                columns = [positions[int(index)] for index in entries]
            except KeyError:
                raise ValueError("exact block columns must belong to its state indices") from None
            self.J[np.ix_(indices, entries)] = matrix[:, columns]
            skipped = entries if len(block) < 4 else np.asarray(block[3], dtype=np.intp)
            if any(int(index) not in positions for index in skipped):
                raise ValueError("skipped exact columns must belong to their state block")
            self._exact[skipped] = True
        changed = previous is not None and not np.array_equal(previous, self.J)
        if changed:
            for block in self._blocks:
                if np.any(self._exact[block.cols]):
                    block.touch()
        return changed

    def _columns(self, f: RHS, t: float, y: NDArray[np.float64], f0: NDArray[np.float64],
                 cols: NDArray[np.intp], *, tangent: bool = False) -> NDArray[np.float64]:
        """Finite-difference columns; ``tangent`` skips the affinity test of known nonaffine ones.

        A column is affine where the wide secant and the tangent differ by no more than the
        nonlinearity tolerance and their round-off (`_difference_rounding`)."""
        out = np.empty((y.size, cols.size))
        dy = _increment(y)
        affine_test = self.affine_columns and not tangent
        shifted, widened, wides = [], [], []
        for k, j in enumerate(cols):
            yp = y.copy()
            yp[j] += dy[j]
            shifted.append(f(t, yp))
            out[:, k] = (shifted[k] - f0) / dy[j]
            if affine_test:
                wides.append(max(abs(float(y[j])), 1.0))
                yp[j] = y[j] + wides[k]
                widened.append(f(t, yp))
        if affine_test:
            # (the Jacobian the rows are made of: these columns' tangents, the others as held)
            J = np.zeros((y.size, y.size)) if self.J is None or self.J.shape != (y.size, y.size) else self.J.copy()
            J[:, cols] = out
            J[~np.isfinite(J)] = 0.0
            scale = np.abs(J) @ np.abs(y), np.count_nonzero(J, axis=1) + 1
            for k, j in enumerate(cols):
                secant = (widened[k] - f0) / wides[k]
                allowance = (_difference_rounding(J, y, scale, f0, shifted[k], j, dy[j], out[:, k])
                             + _difference_rounding(J, y, scale, f0, widened[k], j, wides[k], secant))
                affine = bool(np.all(np.abs(secant - out[:, k])
                                     <= _AFFINE_COLUMN_RTOL * (np.abs(secant) + np.abs(out[:, k]))
                                     + allowance))
                if affine:
                    out[:, k] = secant
                self.nonaffine[j] = not affine
        calls = cols.size * (2 if affine_test else 1)
        self.n_rhs += calls
        self.n_jacobians += cols.size
        return out

    def _bind_networks(self, f, t, y, f0, *, direct=False):
        """Only Newton's matrix partition depends on network size."""
        plans = [p for p in self.structure.networks if direct or p.states.size > _DENSE_GROUP]
        if not plans:
            return False
        indices, topologies = zip(*(plan.implicit_block() for plan in plans))
        if any(top.gauge_singular for top in topologies):
            return False
        key = topologies, self.mode_key() if self.mode_key is not None else None
        if self._network is not None and self._network[0] == key:
            return True
        rest = np.setdiff1d(np.arange(y.size), np.concatenate(indices))
        columns = self._columns(f, t, y, f0, rest) if rest.size else None
        self._network = key, indices, rest, columns
        self._factors.clear()
        return True

    def ensure(self, f: RHS, t: float, y: NDArray[np.float64], f0: NDArray[np.float64]) -> None:
        """Form the Jacobian at ``(t, y)`` unless one is held."""
        if not self._blocks or self._blocks[0].direction.size != y.size:
            self._setup(y.size)
        mode = self.mode_key() if self.mode_key is not None else None
        if self.J is not None and self.J.shape[0] == y.size and mode == self._mode:
            self._refresh_exact()
            return
        if mode is not None and mode in self._modes:
            J, nonaffine = self._modes[mode]
            self.J, self.nonaffine = J.copy(), nonaffine.copy()
            for block in self._blocks:
                block.touch()
            self._refresh_exact()
            self._store_mode(mode)
            return
        self.J = np.zeros((y.size, y.size))   # (zero until formed: the affinity test reads its rows)
        self._refresh_exact(clear=True)
        for block in self._blocks:
            self._refresh_block(f, t, y, f0, block)
        self._refresh_exact()
        self._check_structure()
        self._store_mode(mode)

    def update(self, f: RHS, t: float, y: NDArray[np.float64], f0: NDArray[np.float64]) -> None:
        """The iteration stopped contracting: find the current topology or form ``J`` again."""
        if self._network is not None:
            self._network = None
            self._bind_networks(f, t, y, f0)
            return
        if self.J is None:
            return self.ensure(f, t, y, f0)
        self._refresh_exact()
        mode = self.mode_key() if self.mode_key is not None else None
        if mode is not None:
            for block in self._blocks:
                self._refresh_block(f, t, y, f0, block)
            self._refresh_exact()
            self._store_mode(mode)
        elif not (self.cache and self.lookup(f, t, y, f0)):
            # the equations are nonlinear within the topology, or nothing is cached
            for block in self._blocks:
                self._refresh_block(f, t, y, f0, block)
        self._check_structure()

    def _store_mode(self, mode: Any) -> None:
        """Keep a Jacobian under an assembly-provided exact mode identity."""
        if mode is None or self.J is None:
            return
        self._mode = mode
        self._modes[mode] = self.J.copy(), self.nonaffine.copy()
        self._modes.move_to_end(mode)
        while len(self._modes) > _MODE_CACHE:
            self._modes.popitem(last=False)

    def verify_affine(self, f: RHS, t: float, y: NDArray[np.float64],
                      f0: NDArray[np.float64]) -> bool:
        """Compare the affine finite-difference columns with one wide secant along a fixed
        direction and form them again at ``(t, y)`` if a held coefficient changed them; whether
        they changed. The mode identity leaves out continuously varying coefficients."""
        columns = np.flatnonzero(~self._exact & ~self.nonaffine)
        if not columns.size:
            return False
        direction = np.zeros(y.size)
        direction[columns] = _affine_direction(y.size)[columns]
        wide = max(1.0, float(np.max(np.abs(y[columns]))))
        probe = (f(t, y + wide * direction) - f0) / wide
        self.n_rhs += 1
        if _same(probe, self.J @ direction):
            return False
        # (known affine: a held coefficient changes their values, not their affinity; each is its
        # wide secant again, one evaluation, and the step residual still guards them)
        self.J[:, columns] = self._secants(f, t, y, f0, columns)
        self._store_mode(self.mode_key() if self.mode_key is not None else None)
        return True

    def _secants(self, f: RHS, t: float, y: NDArray[np.float64], f0: NDArray[np.float64],
                 cols: NDArray[np.intp]) -> NDArray[np.float64]:
        """Columns known to enter affinely: each the secant over its unit-scale increment."""
        out = np.empty((y.size, cols.size))
        for k, j in enumerate(cols):
            yp = y.copy()
            wide = max(abs(float(y[j])), 1.0)
            yp[j] = y[j] + wide
            out[:, k] = (f(t, yp) - f0) / wide
        self.n_rhs += cols.size
        self.n_jacobians += cols.size
        return out

    def refresh_nonaffine(self, f: RHS, t: float, y: NDArray[np.float64],
                          f0: NDArray[np.float64]) -> bool:
        """Form again at ``(t, y)`` the finite-difference columns which did not enter affinely;
        whether there were any."""
        columns = np.flatnonzero(self.nonaffine)
        if not columns.size:
            return False
        self.J[:, columns] = self._columns(f, t, y, f0, columns, tangent=True)
        return True

    def lookup(self, f: RHS, t: float, y: NDArray[np.float64], f0: NDArray[np.float64]) -> bool:
        """Probe every block; take a changed one from its cache or form it. Whether any changed."""
        changed = self._refresh_exact()
        for block in self._blocks:
            finite = block.cols[~self._exact[block.cols]]
            if not finite.size:
                continue
            probe = self._probe(f, t, y, f0, block)
            if _same(probe, self.J[:, finite] @ block.direction[finite]):
                continue
            exact = block.cols[self._exact[block.cols]]
            found = block.find(probe, self.J[:, exact])
            if found is not None:
                block.version, columns = found
                self.J[:, finite] = columns
            else:
                self._refresh_block(f, t, y, f0, block, probe)
            changed = True
        self._refresh_exact()
        return changed

    def _probe(self, f: RHS, t: float, y: NDArray[np.float64], f0: NDArray[np.float64],
               block: _Block) -> NDArray[np.float64]:
        step = 1e-7 * max(1.0, float(np.max(np.abs(y[block.cols]), initial=0.0)))
        direction = block.direction.copy()
        direction[self._exact] = 0.0
        self.n_rhs += 1
        return (f(t, y + step * direction) - f0) / step

    def _refresh_block(self, f: RHS, t: float, y: NDArray[np.float64], f0: NDArray[np.float64],
                       block: _Block, probe: Optional[NDArray[np.float64]] = None) -> None:
        finite = block.cols[~self._exact[block.cols]]
        columns = self._columns(f, t, y, f0, finite)
        self.J[:, finite] = columns
        if self.cache:
            exact = block.cols[self._exact[block.cols]]
            block.store(
                columns,
                columns @ block.direction[finite] if probe is None else probe,
                self.J[:, exact],
            )
        else:
            block.touch()

    def _check_structure(self) -> None:
        """Merge groups whose interior states turn out to be coupled directly."""
        s = self.structure
        if s is None or len(s.groups) < 2:
            return
        merged = False
        a = 0
        while a < len(s.groups):
            b = a + 1
            while b < len(s.groups):
                ga, gb = s.groups[a], s.groups[b]
                if _coupled(self.J, ga, gb) or _coupled(self.J, gb, ga):
                    s.merge(a, b)
                    merged = True
                else:
                    b += 1
            a += 1
        if merged:
            self._setup(self.J.shape[0])
            self._refresh_exact()
            if self.cache:
                for block in self._blocks:
                    finite = block.cols[~self._exact[block.cols]]
                    exact = block.cols[self._exact[block.cols]]
                    block.store(
                        self.J[:, finite],
                        self.J[:, finite] @ block.direction[finite],
                        self.J[:, exact],
                    )

    # ---------------------------------------------------------------- solves
    def factor(self, h: float, method: str) -> "_Factor":
        key = (h, method, tuple(block.version for block in self._blocks))
        factor = self._factors.get(key)
        if factor is None:
            if len(self._factors) > 16:
                self._factors.clear()
            factor = self._factors[key] = _Factor(self.J, self.structure, _TABLEAUX[method][0], h,
                                                  self, method)
        return factor


class _ShiftFactor:
    """Factor ``I - shift J`` group by group onto the interface."""

    def __init__(self, J: NDArray[np.float64], structure: Structure, shift: complex,
                 owner: LinearSystem, key: tuple) -> None:
        lu_factor, self._lu_solve = _lu_backend()
        self.groups = structure.groups
        self.interface = structure.interface
        iface = self.interface
        n_i = iface.size
        self.parts = []
        dtype = complex if np.iscomplexobj(shift) else float
        schur = np.eye(n_i, dtype=dtype) - shift * J[np.ix_(iface, iface)] if n_i else None
        for k, g in enumerate(self.groups):
            entries = (J[np.ix_(g, g)], J[np.ix_(g, iface)], J[np.ix_(iface, g)])
            part_key = (*key, k, g.size)
            held = owner._parts.get(part_key)
            if held is not None and all(np.array_equal(a, b) for a, b in zip(held[0], entries)):
                part = held[1]
            else:
                lu = lu_factor(np.eye(g.size, dtype=dtype) - shift * entries[0], check_finite=False)
                owner.n_factorizations += 1
                if n_i:
                    M_ig = -shift * entries[2]
                    W = self._lu_solve(lu, -shift * entries[1], check_finite=False)
                    part = (g, lu, W, M_ig, M_ig @ W)
                else:
                    part = (g, lu, None, None, None)
                if len(owner._parts) > 64:
                    owner._parts.clear()
                owner._parts[part_key] = (tuple(a.copy() for a in entries), part)
            if n_i:
                schur -= part[4]
            self.parts.append(part[:4])
        self.schur = lu_factor(schur, check_finite=False) if n_i else None
        if n_i:
            owner.n_factorizations += 1

    def solve(self, r: NDArray) -> NDArray:
        """Solve one shifted state system."""
        lu_solve = self._lu_solve
        x = np.empty_like(r)
        if self.schur is None:
            for g, lu, _w, _m in self.parts:
                x[g] = lu_solve(lu, r[g], check_finite=False)
            return x
        iface = self.interface
        rhs_i = r[iface].copy()
        partial = []
        for g, lu, W, M_ig in self.parts:
            y_g = lu_solve(lu, r[g], check_finite=False)
            rhs_i -= M_ig @ y_g
            partial.append(y_g)
        x_i = lu_solve(self.schur, rhs_i, check_finite=False)
        x[iface] = x_i
        for (g, _lu, W, _m), y_g in zip(self.parts, partial):
            x[g] = y_g - W @ x_i
        return x


class _NetworkShift:
    """Eliminate the remaining states first. Their equations do not read network states."""

    def __init__(self, shift, owner):
        (topologies, _mode), indices, self.rest, columns = owner._network
        self.solvers = [(index, top.shifted_state_solver(shift))
                        for index, top in zip(indices, topologies)]
        owner.n_factorizations += len(self.solvers)
        if self.rest.size:
            factor, self.solve_rest = _lu_backend()
            self.coupling = shift * columns
            self.lu = factor(np.eye(self.rest.size) - self.coupling[self.rest], check_finite=False)
            owner.n_factorizations += 1

    def solve(self, r):
        x = np.empty_like(r)
        if self.rest.size:
            x[self.rest] = self.solve_rest(self.lu, r[self.rest], check_finite=False)
            r = r + self.coupling @ x[self.rest]
        for index, solve in self.solvers:
            x[index] = solve(r[index])
        return x

    def step(self, r, inputs):
        x, dx = np.empty_like(r), np.empty_like(r)
        for (index, solve), source in zip(self.solvers, inputs):
            x[index], dx[index] = solve(r[index], source)
        return x, dx


class _Factor:
    """Diagonalize a real RK tableau and solve once per real mode or conjugate pair.

    Three-stage Radau uses one real and one complex shifted state system. Both use the
    netlist-derived group/interface partition and cached Schur elimination.
    """

    def __init__(self, J: NDArray[np.float64], structure: Structure, A: NDArray[np.float64],
                 h: float, owner: LinearSystem, method: str) -> None:
        values, vectors = np.linalg.eig(A)
        self.s = A.shape[0]
        self.real: list[tuple[int, _ShiftFactor]] = []
        self.pairs: list[tuple[int, int, _ShiftFactor]] = []
        pending = set(range(self.s))
        factor_index = 0
        while pending:
            stage = min(pending)
            pending.remove(stage)
            value = values[stage]
            partner = None
            if abs(value.imag) <= 1e-14 * max(1.0, abs(value.real)):
                shift: complex | float = h * float(value.real)
            else:
                partner = next(
                    (index for index in pending
                     if abs(values[index] - value.conjugate())
                     <= 1e-12 * max(1.0, abs(value))),
                    None,
                )
                if partner is None:
                    raise RuntimeError("a real implicit tableau has an unpaired complex eigenvalue")
                pending.remove(partner)
                # Eigenvectors have arbitrary phases. Pair them before transforming real residuals.
                vectors[:, partner] = vectors[:, stage].conjugate()
                shift = h * value
            factor = (_NetworkShift(shift, owner) if owner._network is not None else
                      _ShiftFactor(J, structure, shift, owner, (h, method, factor_index)))
            factor_index += 1
            if partner is None:
                self.real.append((stage, factor))
            else:
                self.pairs.append((stage, partner, factor))
        self.vectors = vectors
        self.inverse = np.linalg.inv(vectors)

    def solve(self, r: NDArray[np.float64]) -> NDArray[np.float64]:
        """Solve ``(I - h A kron J) x = r`` in the tableau eigenbasis."""
        transformed = self.inverse @ np.asarray(r, dtype=complex)
        for stage, factor in self.real:
            transformed[stage] = factor.solve(transformed[stage].real)
        for stage, partner, factor in self.pairs:
            transformed[stage] = factor.solve(transformed[stage])
            transformed[partner] = transformed[stage].conjugate()
        result = self.vectors @ transformed
        return np.asarray(result.real, dtype=float)


class ImplicitSolver(_Advancing):
    """Fixed-step ``trapezoidal`` or ``radau`` with maximum step ``dt`` (s), equal sub-steps that
    land exactly on the interval end, and a simplified Newton iteration to ``1e-3 (atol + rtol |y|)``.

    ``linear``: the :class:`LinearSystem` of the circuit model (a dense one by default).
    """

    def __init__(self, dt: float, method: str = "trapezoidal",
                 rtol: float = DEFAULT_SOLVER_RTOL, atol: float = DEFAULT_SOLVER_ATOL,
                 linear: Optional[LinearSystem] = None) -> None:
        if method not in _TABLEAUX:
            raise ValueError(f"unknown implicit method {method!r}")
        self.dt = float(dt)
        self.method = method
        self.rtol, self.atol = float(rtol), float(atol)
        self.linear = linear if linear is not None else linear_system()
        self._A, self._c, self._e0 = _TABLEAUX[method]
        self.n_rhs = 0
        self._endpoint = None

    def parameters_changed(self) -> None:
        self._endpoint = None
        self.linear.invalidate()

    def _direct_inputs(self, model):
        plans = self.linear.structure.networks
        if self.method == "trapezoidal" and sum(p.states.size for p in plans) == model.n_states:
            inputs = [p.step_inputs(model) for p in plans]
            if all(inputs):
                return inputs
        return None

    def _continue_network(self, f, t, y):
        """Reuse the last direct derivative only if the equations and inputs still match."""
        previous, time, state, rates, inputs, network = self._endpoint
        self._endpoint = None
        if (f != previous or t != time or network is not self.linear._network
                or not np.array_equal(y, state)):
            return None, None
        if all(read.unchanged(t) for read in inputs):
            return rates, inputs
        return None, None

    def advance(self, f: RHS, t0: float, t1: float, y0: NDArray[np.float64], *,
                max_step: float = math.inf) -> SolverStep:
        """Integrate with an optional per-call maximum step without changing configuration."""
        n, h = _fixed_step_layout(t1 - t0, self.dt, max_step)
        if n == 0:
            return SolverStep(t1, y0, 0)
        y = np.array(y0, dtype=float)
        lin = self.linear
        before = lin.n_rhs
        f0 = inputs = None
        if self._endpoint is not None:
            f0, inputs = self._continue_network(f, t0, y)
        if f0 is None:
            f0 = f(t0, y)
            self.n_rhs += 1
            model = getattr(f, "__self__", None)
            network = False
            if (lin.structure is not None and lin.structure.networks and model is not None
                    and f == getattr(model, "rhs", None)):
                inputs = self._direct_inputs(model)
                network = lin._bind_networks(f, t0, y, f0, direct=inputs is not None)
            if not network:
                inputs = None
                if lin._network is not None:
                    lin.invalidate()
                lin.ensure(f, t0, y, f0)
        # Recover nominal grid steps lost to timestamp subtraction. A genuine
        # shorter interval keeps its own step and factorization.
        nominal = min(self.dt, max_step)
        span = t1 - t0
        if (abs(span - n * nominal) <= max(math.ulp(t0), math.ulp(t1))
                and math.isclose(span, n * nominal, rel_tol=1e-12)):
            h = nominal
        direct = lin.factor(h, self.method).real[0][1] if inputs else None
        start = t0
        for k in range(1, n + 1):
            end = t1 if k == n else t0 + k * h
            if direct is None:
                y, f0 = self._step(f, start, end, y, h, f0, 0)
            else:
                y, f0 = direct.step(y + (h * 0.5) * f0, [read(end) for read in inputs])
                _accepted(end, y)
            start = end
        if direct is not None:
            self._endpoint = f, t1, y.copy(), f0, inputs, lin._network
        self.n_rhs += lin.n_rhs - before
        return SolverStep(t1, y, self.n_rhs)

    def _step(self, f: RHS, t: float, end: float, y: NDArray[np.float64], h: float,
              f0: NDArray[np.float64], depth: int) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        # Both implicit tableaus have a final stage at the exact step boundary.
        times = [t + c * h for c in self._c[:-1]] + [end]
        for _attempt in range(2):
            result = self._newton(f, times, y, h, f0)
            if result is not None:
                _accepted(end, result[0])
                return result
            self.linear.update(f, t, y, f0)
        if depth >= _MAX_SPLITS:
            raise RuntimeError(f"{self.method}: the Newton iteration does not converge at t = {t:.12g} s")
        mid = t + 0.5 * h
        y_mid, f_mid = self._step(f, t, mid, y, 0.5 * h, f0, depth + 1)
        return self._step(f, mid, end, y_mid, 0.5 * h, f_mid, depth + 1)

    def _newton(self, f: RHS, times: list[float], y: NDArray[np.float64], h: float,
                f0: NDArray[np.float64]) -> Optional[tuple[NDArray[np.float64], NDArray[np.float64]]]:
        A, c, e0 = self._A, self._c, self._e0
        s = c.size
        factor = self.linear.factor(h, self.method)
        explicit = h * np.outer(e0, f0)
        Z = (h * c)[:, None] * f0[None, :]
        scale = _NEWTON_SCALE * (self.atol + self.rtol * np.maximum(np.abs(y), np.abs(y + Z[-1])))
        previous = None
        for _ in range(_NEWTON_ITERATIONS):
            F = np.array([f(t, y + Z[i]) for i, t in enumerate(times)])
            self.n_rhs += s
            G = Z - h * (A @ F) - explicit
            dZ = -factor.solve(G)
            if not np.all(np.isfinite(dZ)):
                return None
            norm = float(np.max(np.abs(dZ) / scale))
            if previous is None:
                # accept the predictor only if its residual is negligible whatever the matrix
                if norm <= 1e-2 and float(np.max(np.abs(G) / scale)) <= 1e-2:
                    return y + Z[-1], F[-1]
            else:
                theta = norm / previous if previous > 0.0 else 0.0
                if theta >= _THETA_MAX:
                    return None
                if norm / (1.0 - theta) <= 1.0:
                    return y + Z[-1], F[-1]
            previous = norm
            Z = Z + dZ
        return None


class ModeJacobian:
    """``jac(t, y)`` for SciPy's implicit methods from the shared Jacobian cache."""

    def __init__(self, f: Optional[RHS], linear: LinearSystem) -> None:
        self.f = f
        self.linear = linear
        self._calls = 0

    def bind(self, f: RHS) -> None:
        """Use the actual integrated RHS, discarding caches if the callable changed."""
        if f != self.f:
            self.linear.invalidate()
            self.f = f

    @property
    def n_rhs(self) -> int:
        """Right-hand-side evaluations made for the Jacobians."""
        return self._calls + self.linear.n_rhs

    def __call__(self, t: float, y: NDArray[np.float64]) -> NDArray[np.float64]:
        y = np.asarray(y, dtype=float)
        f0 = self.f(t, y)
        self._calls += 1
        previous_mode = self.linear._mode
        self.linear.ensure(self.f, t, y, f0)
        if previous_mode == self.linear._mode and self.linear.lookup(self.f, t, y, f0):
            self.linear._check_structure()
        return self.linear.J.copy()


def linear_system(model: Any = None, *, exact: bool = True) -> LinearSystem:
    """Use the assembled state partition when supplied, otherwise one dense block; ``exact=False``
    measures every column on the right-hand side instead of taking the netlist's exact blocks."""
    structure = getattr(model, "linear_structure", None)
    mode_key = getattr(model, "linear_mode_key", None)
    exact_blocks = getattr(model, "linear_blocks", None) if exact else None
    return LinearSystem(
        structure() if callable(structure) else None,
        cache=True,
        mode_key=mode_key if callable(mode_key) else None,
        exact_blocks=exact_blocks if callable(exact_blocks) else None,
    )


class FixedStepSolver(_Advancing):
    """Explicit RK with a maximum step ``dt`` (s); sub-steps are equal within an interval.

    ``method``: ``"euler"``, ``"heun"`` or ``"RK4"``.
    """

    def __init__(self, dt: float, method: str = "RK4", *,
                 rtol: float = DEFAULT_SOLVER_RTOL,
                 atol: float = DEFAULT_SOLVER_ATOL, model=None) -> None:
        if method not in TABLEAUS:
            raise ValueError(f"unknown fixed-step method {method!r}")
        self.dt = float(dt)
        self.method = method
        self.rtol, self.atol = float(rtol), float(atol)
        self.model = model
        self._implicit = None
        self._stability_results: OrderedDict[tuple[object, float], bool] = OrderedDict()
        self._mode_eigenvalues: OrderedDict[object, NDArray[np.complex128]] = OrderedDict()
        self._block_components: OrderedDict[
            tuple, tuple[tuple[int, ...], ...] | None
        ] = OrderedDict()
        self._block_eigenvalues: OrderedDict[tuple, NDArray[np.complex128]] = OrderedDict()
        self._stable_bound_key: tuple[object, object, float] | None = None
        self.n_rhs = 0

    def parameters_changed(self) -> None:
        """Discard the lazy stiff-mode factors after a parameter event."""
        self._stability_results.clear()
        self._mode_eigenvalues.clear()
        self._stable_bound_key = None
        if self._implicit is not None:
            self._implicit.parameters_changed()

    def _eigenvalues(self, matrix: NDArray[np.float64]) -> NDArray[np.complex128]:
        """Return exact eigenvalues while reusing unchanged diagonal SCC blocks."""
        matrix = np.asarray(matrix)
        if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
            raise ValueError("a linear mode must be a square matrix")
        pattern = matrix != 0.0
        pattern_key = matrix.shape, np.packbits(pattern).tobytes()
        if pattern_key not in self._block_components:
            self._block_components[pattern_key] = None
            self._block_components.move_to_end(pattern_key)
            while len(self._block_components) > 64:
                self._block_components.popitem(last=False)
            return np.linalg.eigvals(matrix)
        components = self._block_components[pattern_key]
        if components is None:
            dependencies = tuple(
                tuple(map(int, np.flatnonzero(pattern[row])))
                for row in range(matrix.shape[0])
            )
            components = _component_plan(dependencies)
            self._block_components[pattern_key] = components
            self._block_components.move_to_end(pattern_key)
            while len(self._block_components) > 64:
                self._block_components.popitem(last=False)
        else:
            self._block_components.move_to_end(pattern_key)
        if len(components) == 1 and len(components[0]) == matrix.shape[0]:
            return np.linalg.eigvals(matrix)
        values = []
        for component in components:
            selected = np.asarray(component, dtype=np.intp)
            block = np.ascontiguousarray(matrix[np.ix_(selected, selected)])
            if block.shape == (1, 1):
                values.append(np.asarray((complex(block[0, 0]),)))
                continue
            values.append(_lru(self._block_eigenvalues, (block.shape, block.dtype.str, block.tobytes()),
                               lambda: _block_eigenvalues(block), 256))
        return np.concatenate(values) if values else np.empty(0, dtype=complex)

    def _explicit_step_allowed(
        self,
        step: float,
        modes: Sequence[tuple],
        bounds: Sequence[SpectralBound | None] | None = None,
    ) -> bool:
        """Check assembled linear modes against this Runge-Kutta stability region."""
        _c, rows, weights = TABLEAUS[self.method]
        radius = _STABILITY_HALF_DISK.get(self.method, 0.0)
        for (key, build), bound in zip(modes, (None,) * len(modes) if bounds is None else bounds):
            if key not in self._mode_eigenvalues and bound is not None and step * bound.maximum <= radius:
                continue
            eigenvalues = _lru(self._mode_eigenvalues, key, lambda: self._eigenvalues(build()), 64)
            scale = np.maximum(1.0, np.abs(eigenvalues))
            z = step * eigenvalues[eigenvalues.real <= 1e-12 * scale]
            stages = [np.ones_like(z)]
            for row in rows:
                stages.append(1.0 + z * sum(
                    coefficient * value for coefficient, value in zip(row, stages)
                ))
            amplification = 1.0 + z * sum(
                coefficient * value for coefficient, value in zip(weights, stages)
            )
            if np.any(np.abs(amplification) > 1.0 + 1e-10):
                return False
        return True

    def _stiff(self, step: float) -> bool:
        check = getattr(self.model, "solver_check", None)
        if check is None:
            return False
        bound_key = (
            self.model.plan_revision,
            self.model.equation_revision,
            step,
        ) if (hasattr(self.model, "plan_revision")
              and hasattr(self.model, "equation_revision")) else None
        if bound_key is not None and self._stable_bound_key == bound_key:
            return False
        radius = _STABILITY_HALF_DISK.get(self.method, 0.0)
        bounds = check.spectral_bounds()
        if bounds and radius and all(
            bound is not None and step * bound.maximum <= radius for bound in bounds
        ):
            self._stable_bound_key = bound_key
            return False
        modes = check.exact_modes()
        if not bounds:
            bounds = (None,) * len(modes)
        if len(bounds) != len(modes):
            raise RuntimeError("solver bounds and exact modes describe different circuits")
        identities = tuple(
            ("spectral_bound", bound.identity)
            if bound is not None and step * bound.maximum <= radius
            else ("mode", mode[0])
            for mode, bound in zip(modes, bounds)
        )
        return not _lru(self._stability_results, (identities, step),
                        lambda: self._explicit_step_allowed(step, modes, bounds), 64)

    def _implicit_advance(self, f: RHS, t0: float, t1: float,
                          y0: NDArray[np.float64], step: float) -> SolverStep:
        """Use the shared implicit linear system for a mode outside the explicit stability region."""
        if self._implicit is None:
            self._implicit = ImplicitSolver(
                self.dt, "radau", self.rtol, self.atol, linear_system(self.model)
            )
        before = self._implicit.n_rhs
        result = self._implicit.advance(f, t0, t1, y0, max_step=step)
        self.n_rhs += self._implicit.n_rhs - before
        return SolverStep(result.t, result.y, self.n_rhs)

    def advance(self, f: RHS, t0: float, t1: float, y0: NDArray[np.float64], *,
                max_step: float = math.inf) -> SolverStep:
        """Integrate with an optional per-call maximum step without changing configuration."""
        n, h = _fixed_step_layout(t1 - t0, self.dt, max_step)
        if n == 0:
            return SolverStep(t1, y0, 0)
        if self._stiff(h):
            return self._implicit_advance(f, t0, t1, y0, h)
        c, a, _b = TABLEAUS[self.method]
        self.n_rhs += len(c) * n
        if self.method == "RK4" and _ACCEPTED_STEP.get() is None:
            lists = getattr(getattr(f, "__self__", None), "rhs_list", None)
            if lists is not None:
                v = _rk4_float_program(len(y0), "plain")(lists, t0, y0.tolist(), n, h)
                if v is not None:
                    return SolverStep(t1, np.array(v), self.n_rhs)
        y, t = y0, t0
        for _ in range(n):
            ks = []
            for j in range(len(c)):
                ks.append(f(t + c[j] * h, y if j == 0 else stage_state(y, h, a[j - 1], ks)))
            y = combine(self.method, y, h, ks)
            t += h
            _accepted(t, y)
        return SolverStep(t1, y, self.n_rhs)

    def advance_guarded(
        self,
        f: RHS,
        t0: float,
        t1: float,
        y0: NDArray[np.float64],
        guard: Callable[[float, NDArray[np.float64] | list[float]], float],
        *,
        max_step: float = math.inf,
        synchronized_guard: Callable[[float, NDArray[np.float64] | list[float]], float] | None = None,
    ) -> _GuardedStep:
        """Advance through internal steps and stop at the first negative ``guard(t, y)``.

        This is the fixed-step solver's generic boundary-observation interface. It retains the
        last valid state, so a caller can locate a boundary only inside the crossing step instead
        of repeatedly invoking the solver for every ordinary step. ``synchronized_guard`` may be
        supplied when an RHS evaluation also refreshes everything read by the guard; interior
        observations then reuse the first RHS stage of the following step.
        """
        n, h = _fixed_step_layout(t1 - t0, self.dt, max_step)
        if n == 0:
            return _GuardedStep.at(guard, t1, y0, self.n_rhs)
        if self._stiff(h):
            y, t = np.asarray(y0, dtype=float), t0
            watch = _GuardWatch(synchronized_guard if synchronized_guard is not None else guard,
                                t, y)
            for completed in range(n):
                result = self._implicit_advance(f, t, t + h, y, h)
                t, y = result.t, result.y
                if completed + 1 == n:
                    watch.guard = guard
                if watch.accept(t, y):
                    break
            return watch.result(t1, y, self.n_rhs)
        lists = getattr(getattr(f, "__self__", None), "rhs_list", None)
        if self.method == "RK4" and lists is not None and _ACCEPTED_STEP.get() is None:
            result = _rk4_float_program(len(y0), "guarded" if synchronized_guard is None else "synchronized")(
                lists, guard, synchronized_guard, t0, y0.tolist(), n, h
            )
            if result is not None:
                previous_t, previous_y, previous_margin, t, y, margin, calls = result
                self.n_rhs += calls
                crossed = margin < 0.0
                if not crossed:
                    previous_t, previous_y, previous_margin, t = t1, y, margin, t1
                return _GuardedStep(
                    t, np.asarray(y), margin, previous_t, np.asarray(previous_y),
                    previous_margin, crossed, self.n_rhs,
                )

        c, a, _b = TABLEAUS[self.method]
        y, t = np.asarray(y0, dtype=float), t0
        watch = _GuardWatch(guard if synchronized_guard is None else synchronized_guard, t, y)
        calls = 0
        for completed in range(n):
            ks = [f(t, y)]
            calls += 1
            # A synchronized guard observes each interior point after its first stage refreshed it.
            if synchronized_guard is not None and completed and watch.accept(t, y):
                break
            for j in range(1, len(c)):
                ks.append(f(t + c[j] * h, stage_state(y, h, a[j - 1], ks)))
                calls += 1
            y = combine(self.method, y, h, ks)
            t += h
            _accepted(t, y)
            if synchronized_guard is None and watch.accept(t, y):
                break
        else:
            if synchronized_guard is not None:
                watch.guard = guard  # no stage refreshes the interval end
                watch.accept(t, y)
        self.n_rhs += calls
        return watch.result(t1, y, self.n_rhs)


def _block_eigenvalues(block: NDArray[np.float64]) -> NDArray[np.complex128]:
    """Eigenvalues of one decoupled block, in closed form for a 2x2 block."""
    if block.shape != (2, 2):
        return np.linalg.eigvals(block)
    a, b, c, d = map(float, block.ravel())
    root = cmath.sqrt((a - d) ** 2 + 4.0 * b * c)
    return np.asarray(((a + d + root) / 2.0, (a + d - root) / 2.0))


@functools.lru_cache(maxsize=None)
def _rk4_float_program(size: int, observation: str):
    """Compile RK4 on ``size`` floats, returning ``None`` on a non-finite value: ``plain``, or
    ``guarded``/``synchronized`` with a scalar guard observed after every completed step."""
    guarded = observation != "plain"
    synchronized = observation == "synchronized"
    ys = [f"y{i}" for i in range(size)]
    ps = [f"p{i}" for i in range(size)]
    y = "[" + ", ".join(ys) + "]"
    p = "[" + ", ".join(ps) + "]"

    def stage(k: str) -> str:
        return "[" + ", ".join(f"{k}{i}" for i in range(size)) + "]"

    def args(k: str, h: str) -> str:
        return "[" + ", ".join(f"y{i} + {h} * {k}{i}" for i in range(size)) + "]"

    signature = ("g, guard, synchronized_guard, t, y, steps, h" if guarded
                 else "g, t, y, steps, h")
    lines = [f"def rk4({signature}):",
             "    h2 = 0.5 * h",
             "    h6 = h / 6.0",
             f"    {y} = y"]
    if guarded:
        lines.insert(3, "    previous_margin = None")
    if synchronized:
        lines += [f"    {p} = {y}", "    previous_t = t"]
    loop = "completed in range(1, steps + 1)" if guarded else "_ in range(steps)"
    lines += [f"    for {loop}:"]
    if guarded and not synchronized:
        lines += [f"        {p} = {y}", "        previous_t = t"]
    lines += [f"        {stage('a')} = g(t, {y})"]
    if synchronized:
        lines += ["        if completed > 1:",
                  f"            margin = float(synchronized_guard(t, {y}))",
                  "            if margin < 0.0:",
                  f"                return previous_t, {p}, previous_margin, t, {y}, margin, 4 * completed - 3",
                  "            previous_margin = margin",
                  f"            {p} = {y}",
                  "            previous_t = t"]
    for previous, k, step in (("a", "b", "h2"), ("b", "c", "h2"), ("c", "d", "h")):
        lines += [f"        x = {args(previous, step)}", "        if not isfinite(sum(x)):",
                  "            return None", f"        {stage(k)} = g(t + {step}, x)"]
    lines += [f"        y{i} = y{i} + h6 * ((a{i} + 2.0 * (b{i} + c{i})) + d{i})"
              for i in range(size)]
    lines += [f"        if not isfinite({' + '.join(['0.0'] + ys)}):",
              "            return None",
              "        t += h",
    ]
    if synchronized:
        lines += [f"    margin = float(guard(t, {y}))",
                  "    if margin < 0.0:",
                  f"        return previous_t, {p}, previous_margin, t, {y}, margin, 4 * steps",
                  f"    return t, {y}, margin, t, {y}, margin, 4 * steps"]
    elif guarded:
        lines += [f"        margin = float(guard(t, {y}))",
                  "        if margin < 0.0:",
                  f"            return previous_t, {p}, previous_margin, t, {y}, margin, 4 * completed",
                  "        previous_margin = margin",
                  f"    return t, {y}, previous_margin, t, {y}, previous_margin, 4 * steps"]
    else:
        lines += [f"    return {y}"]
    label = "RK4" if not guarded else f"{observation} RK4"
    source, filename = "\n".join(lines) + "\n", f"<peslite {label}, {size} floats>"
    env = {"isfinite": math.isfinite}
    exec(compile(source, filename, "exec"), env)
    linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)
    return env["rk4"]


class AdaptiveSolver(_Advancing):
    """A SciPy adaptive stepper behind the common interface, warm-started across intervals."""

    def __init__(
        self,
        method: str = "RK45",
        rtol: float = DEFAULT_SOLVER_RTOL,
        atol: float = DEFAULT_SOLVER_ATOL,
        max_step: float = DEFAULT_SOLVER_MAX_STEP,
        warm_start: bool = DEFAULT_SOLVER_WARM_START,
        jac: Callable | None = None,
        *, model=None,
    ) -> None:
        self.method = canonical_method(method, "adaptive")
        self.rtol, self.atol, self.max_step = rtol, atol, max_step
        self.warm_start = warm_start
        if self.method in IMPLICIT_ADAPTIVE_METHODS and jac is None:
            jac = ModeJacobian(getattr(model, "rhs", None), linear_system(model))
        self.jac = jac if self.method in IMPLICIT_ADAPTIVE_METHODS else None
        self.model = model
        self._modes_checked = self.method not in MULTISTEP_ADAPTIVE_METHODS
        self.notes: list[str] = []
        self._h_last: float | None = None
        self.n_rhs = 0

    def _check_modes(self) -> None:
        """Report lightly damped circuit modes once for multistep integration."""
        self._modes_checked = True
        check = getattr(self.model, "solver_check", None)
        if check is None:
            return
        damping: list[float] = []
        for mode in check.exact_modes():
            build = mode[1]
            values = np.linalg.eigvals(build())
            oscillatory = values[np.abs(values.imag) > 0.0]
            if oscillatory.size:
                damping.append(float(np.min(-oscillatory.real / np.abs(oscillatory))))
        if not damping or min(damping) >= 0.1:
            return
        note = (
            f"{self.method} is integrating lightly damped circuit modes "
            f"(minimum damping ratio {min(damping):.2g}); a one-step implicit method such as "
            "radau or auto is usually better suited to frequent sampled boundaries"
        )
        self.notes.append(note)
        warnings.warn(note, RuntimeWarning, stacklevel=4)

    def parameters_changed(self) -> None:
        """Discard a circuit model's Jacobians after an event changes parameters."""
        linear = getattr(self.jac, "linear", None)
        if linear is not None:
            linear.invalidate()

    def advance(self, f: RHS, t0: float, t1: float, y0: NDArray[np.float64], *,
                max_step: float = math.inf) -> SolverStep:
        """Integrate with an optional per-call maximum step without changing configuration."""
        return self._advance(f, t0, t1, y0, max_step=max_step)

    def advance_guarded(
        self,
        f: RHS,
        t0: float,
        t1: float,
        y0: NDArray[np.float64],
        guard: Callable[[float, NDArray[np.float64] | list[float]], float],
        *,
        max_step: float = math.inf,
        synchronized_guard: Callable | None = None,
    ) -> _GuardedStep:
        """Stop after the first accepted step whose generic boundary guard is negative."""
        return self._advance(f, t0, t1, y0, max_step=max_step, guard=guard)

    def _advance(
        self,
        f: RHS,
        t0: float,
        t1: float,
        y0: NDArray[np.float64],
        *,
        max_step: float,
        guard: Callable[[float, NDArray[np.float64] | list[float]], float] | None = None,
    ) -> SolverStep | _GuardedStep:
        """Run one SciPy stepper; an optional observer sees every accepted step."""
        span = t1 - t0
        if span <= 0.0:
            return (SolverStep(t1, y0, self.n_rhs) if guard is None
                    else _GuardedStep.at(guard, t1, y0, self.n_rhs))
        if not self._modes_checked:
            self._check_modes()
        import scipy.integrate

        scipy_method = "Radau" if self.method == "radau" else self.method
        step = min(self.max_step, max_step)
        if step <= 0.0:
            raise ValueError("max_step must be positive")
        kwargs = dict(rtol=self.rtol, atol=self.atol, max_step=step)
        if self.warm_start and self._h_last is not None:
            kwargs["first_step"] = min(self._h_last, span, step)
        jac_rhs = getattr(self.jac, "n_rhs", 0)
        if self.jac is not None:
            bind = getattr(self.jac, "bind", None)
            if bind is not None:
                bind(f)
            kwargs["jac"] = self.jac
        stepper = getattr(scipy.integrate, scipy_method)(f, t0, np.asarray(y0, dtype=float), t1,
                                                        **kwargs)
        t, y = t0, np.asarray(y0, dtype=float)
        watch = None if guard is None else _GuardWatch(guard, t, y)
        sizes: list[float] = []
        while stepper.status == "running":
            message = stepper.step()
            if stepper.status == "failed":
                raise RuntimeError(
                    f"{scipy_method} failed on [{t0}, {t1}] at t = {stepper.t}: {message}"
                )
            sizes.append(float(stepper.t) - t)
            t, y = float(stepper.t), np.array(stepper.y, dtype=float)
            _accepted(t, y)
            if watch is not None and watch.accept(t, y):
                break
        self._finish_stepper(stepper, jac_rhs, sizes)
        return SolverStep(t1, y, self.n_rhs) if watch is None else watch.result(t1, y, self.n_rhs)

    def _finish_stepper(self, stepper: Any, jac_rhs: int, sizes: list[float]) -> None:
        """Update warm-start and evaluation counters from the common stepping path."""
        if len(sizes) > 1:
            self._h_last = float(sizes[-2])
        elif sizes:
            self._h_last = max(self._h_last or 0.0, float(sizes[0]))
        self.n_rhs += int(stepper.nfev) + getattr(self.jac, "n_rhs", 0) - jac_rhs


class DormandPrince45(_Advancing):
    """Embedded Dormand-Prince RK5(4) with PI step control; the step size carries over between calls.

    A step is accepted when ``max_i |e_i| / (atol + rtol * max(|y0_i|, |y1_i|)) <= 1``.
    """

    _c = (0.0, 1 / 5, 3 / 10, 4 / 5, 8 / 9, 1.0, 1.0)
    _a = (
        (),
        (1 / 5,),
        (3 / 40, 9 / 40),
        (44 / 45, -56 / 15, 32 / 9),
        (19372 / 6561, -25360 / 2187, 64448 / 6561, -212 / 729),
        (9017 / 3168, -355 / 33, 46732 / 5247, 49 / 176, -5103 / 18656),
        (35 / 384, 0.0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84),
    )
    _b = (35 / 384, 0.0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84, 0.0)
    _e = (71 / 57600, 0.0, -71 / 16695, 71 / 1920, -17253 / 339200, 22 / 525, -1 / 40)

    def __init__(self, rtol: float = DEFAULT_SOLVER_RTOL,
                 atol: float = DEFAULT_SOLVER_ATOL,
                 max_step: float = DEFAULT_SOLVER_MAX_STEP,
                 h_init: float | None = None, safety: float = 0.9) -> None:
        self.rtol, self.atol, self.max_step, self.safety = rtol, atol, max_step, safety
        self._h = h_init
        self._err_prev = 1.0
        self.n_rhs = 0
        self.n_rejected = 0

    def advance(self, f: RHS, t0: float, t1: float, y0: NDArray[np.float64], *,
                max_step: float = math.inf, step_callback: Callable | None = None) -> SolverStep:
        """Integrate, optionally stopping when an accepted-step callback returns true.

        The callback receives ``(h, y6, y1, k6, k7)`` from the existing final two stages.
        """
        span = t1 - t0
        if span <= 0.0:
            return SolverStep(t1, y0, 0)
        step = min(self.max_step, max_step)
        if step <= 0.0:
            raise ValueError("max_step must be positive")
        lists = getattr(getattr(f, "__self__", None), "rhs_list", None)
        if lists is not None and _ACCEPTED_STEP.get() is None:
            return self._call_lists(lists, t0, t1, y0, step, step_callback)
        a, b, c, e = self._a, self._b, self._c, self._e
        t, y = t0, np.asarray(y0, dtype=float)
        h = self._h if self._h is not None else span
        h = min(h, span, step)
        k1 = f(t, y)
        self.n_rhs += 1
        while t < t1 - commutation_tolerance(t1):
            if t + h > t1:
                h = t1 - t
            k2 = f(t + c[1] * h, y + h * (a[1][0] * k1))
            k3 = f(t + c[2] * h, y + h * (a[2][0] * k1 + a[2][1] * k2))
            k4 = f(t + c[3] * h, y + h * (a[3][0] * k1 + a[3][1] * k2 + a[3][2] * k3))
            k5 = f(t + c[4] * h, y + h * (a[4][0] * k1 + a[4][1] * k2 + a[4][2] * k3 + a[4][3] * k4))
            y6 = y + h * (a[5][0] * k1 + a[5][1] * k2 + a[5][2] * k3 + a[5][3] * k4 + a[5][4] * k5)
            k6 = f(t + h, y6)
            y1 = y + h * (b[0] * k1 + b[2] * k3 + b[3] * k4 + b[4] * k5 + b[5] * k6)
            k7 = f(t + h, y1)
            self.n_rhs += 6
            err_vec = h * (e[0] * k1 + e[2] * k3 + e[3] * k4 + e[4] * k5 + e[5] * k6 + e[6] * k7)
            scale = self.atol + self.rtol * np.maximum(np.abs(y), np.abs(y1))
            err = float(np.max(np.abs(err_vec) / scale))
            accepted, h_next = self._control(h, err, step)
            if accepted:
                t, y, k1 = t + h, y1, k7
                _accepted(t, y)
                if step_callback is not None and step_callback(h, y6, y1, k6, k7):
                    self._h = h_next
                    return SolverStep(t, y, self.n_rhs)
            h = h_next
        self._h = h
        return SolverStep(t1, y, self.n_rhs)

    def advance_guarded(
        self,
        f: RHS,
        t0: float,
        t1: float,
        y0: NDArray[np.float64],
        guard: Callable[[float, NDArray[np.float64] | list[float]], float],
        *,
        max_step: float = math.inf,
        synchronized_guard: Callable | None = None,
        step_callback: Callable | None = None,
    ) -> _GuardedStep:
        """Observe a generic guard after each accepted Dormand--Prince step."""
        y0 = np.asarray(y0, dtype=float)
        if t1 <= t0:
            return _GuardedStep.at(guard, t1, y0, self.n_rhs)
        watch = _GuardWatch(guard, t0, y0)

        def observe(h, y6, y1, k6, k7) -> bool:
            if watch.accept(watch.last[0] + h, np.asarray(y1, dtype=float)):
                return True
            return step_callback is not None and bool(step_callback(h, y6, y1, k6, k7))

        result = self.advance(f, t0, t1, y0, max_step=max_step, step_callback=observe)
        return watch.result(result.t, result.y, self.n_rhs)

    def _control(self, h: float, err: float, max_step: float) -> tuple[bool, float]:
        """Whether a step ``h`` with scaled error ``err`` is accepted, and the next step (PI control)."""
        if err <= 1.0 or h <= 1e-15:
            if err == 0.0:
                factor = 5.0
            else:
                factor = self.safety * err ** -0.14 * self._err_prev ** 0.08
                factor = min(5.0, max(0.2, factor))
            self._err_prev = max(err, 1e-4)
            return True, min(h * factor, max_step)
        self.n_rejected += 1
        return False, h * max(0.1, self.safety * err ** -0.25)

    def _call_lists(self, f, t0: float, t1: float,
                    y0: NDArray[np.float64], max_step: float,
                    step_callback: Callable | None = None) -> SolverStep:
        """The same DP5(4) pair on Python floats when the model provides ``rhs_list``."""
        span = t1 - t0
        a, b, c, e = self._a, self._b, self._c, self._e
        c2, c3, c4, c5 = c[1], c[2], c[3], c[4]
        a21 = a[1][0]
        a31, a32 = a[2]
        a41, a42, a43 = a[3]
        a51, a52, a53, a54 = a[4]
        a61, a62, a63, a64, a65 = a[5]
        b1, b3, b4, b5, b6 = b[0], b[2], b[3], b[4], b[5]
        e1, e3, e4, e5, e6, e7 = e[0], e[2], e[3], e[4], e[5], e[6]
        atol, rtol = self.atol, self.rtol
        t, y = t0, y0.tolist()
        h = self._h if self._h is not None else span
        h = min(h, span, max_step)
        k1 = f(t, y)
        self.n_rhs += 1
        while t < t1 - commutation_tolerance(t1):
            if t + h > t1:
                h = t1 - t
            k2 = f(t + c2 * h,
                   [v + h * a21 * q1 for v, q1 in zip(y, k1)])
            k3 = f(t + c3 * h,
                   [v + h * (a31 * q1 + a32 * q2)
                    for v, q1, q2 in zip(y, k1, k2)])
            k4 = f(t + c4 * h,
                   [v + h * (a41 * q1 + a42 * q2 + a43 * q3)
                    for v, q1, q2, q3 in zip(y, k1, k2, k3)])
            k5 = f(t + c5 * h,
                   [v + h * (a51 * q1 + a52 * q2 + a53 * q3 + a54 * q4)
                    for v, q1, q2, q3, q4 in zip(y, k1, k2, k3, k4)])
            y6 = [v + h * (a61 * q1 + a62 * q2 + a63 * q3 + a64 * q4 + a65 * q5)
                  for v, q1, q2, q3, q4, q5 in zip(y, k1, k2, k3, k4, k5)]
            k6 = f(t + h, y6)
            y1 = [v + h * (b1 * q1 + b3 * q3 + b4 * q4 + b5 * q5 + b6 * q6)
                  for v, q1, q3, q4, q5, q6 in zip(y, k1, k3, k4, k5, k6)]
            k7 = f(t + h, y1)
            self.n_rhs += 6
            err = 0.0
            for v, v1, q1, q3, q4, q5, q6, q7 in zip(y, y1, k1, k3, k4, k5, k6, k7):
                estimate = abs(h * (e1 * q1 + e3 * q3 + e4 * q4
                                    + e5 * q5 + e6 * q6 + e7 * q7))
                ratio = estimate / (atol + rtol * max(abs(v), abs(v1)))
                if ratio > err:
                    err = ratio
            accepted, h_next = self._control(h, err, max_step)
            if accepted:
                t, y, k1 = t + h, y1, k7
                if step_callback is not None and step_callback(h, y6, y1, k6, k7):
                    self._h = h_next
                    return SolverStep(t, np.asarray(y), self.n_rhs)
            h = h_next
        self._h = h
        return SolverStep(t1, np.asarray(y), self.n_rhs)


# ---------------------------------------------------------------- exponential integration

# The largest ||A||_1 for which the degree-m Taylor polynomial of exp(A) has a backward error below
# unit roundoff (Al-Mohy and Higham, SIAM J. Sci. Comput. 33 (2011), Table 3.1; Higham, Functions of
# Matrices, Table A.3).
_TAYLOR_THETA = (
    (1, 2.29e-16), (2, 2.58e-8), (3, 1.39e-5), (4, 3.40e-4), (5, 2.40e-3), (6, 9.07e-3),
    (7, 2.38e-2), (8, 5.00e-2), (9, 8.96e-2), (10, 1.44e-1), (11, 2.14e-1), (12, 3.00e-1),
    (13, 4.00e-1), (14, 5.14e-1), (15, 6.41e-1), (16, 7.81e-1), (17, 9.31e-1), (18, 1.09),
    (19, 1.26), (20, 1.44), (21, 1.62), (22, 1.82), (23, 2.01), (24, 2.22), (25, 2.43),
    (26, 2.64), (27, 2.86), (28, 3.08), (29, 3.31), (30, 3.54), (35, 4.7), (40, 6.0), (45, 7.2),
    (50, 8.5), (55, 9.9),
)
_UNIT_ROUNDOFF = 2.0 ** -53
_PHI_TERMS = 16  # Taylor terms of phi_k at a scaled argument with ||A||_1 <= 1/2: remainder < 1e-18
_PHI_SCALED_NORM = 0.5
_EXPONENTIAL_ORDER = 3  # exprb32 uses phi_1, phi_2 and phi_3
_EXPONENTIAL_CACHE = 8
# A correction bounded below this fraction of the smallest tolerance is neither formed nor added.
_NEGLIGIBLE_CORRECTION = 1e-3
# An interior Gauss node avoids sampling the same phase at whole multiples of a period.
_DRIFT_NODE = 0.5 - math.sqrt(3.0) / 6.0
_AFFINE_COLUMN_RTOL = 1e-7
# Python pays about one microsecond-scale dispatch per NumPy product whatever its size; in
# multiply-adds that is this many, which the choice between the Taylor action (many small
# products) and dense phi matrices (few large ones) adds per product. Generated C++ has no such cost.
_PYTHON_PRODUCT_OVERHEAD = 3.0e4


def taylor_plan(norm: float) -> tuple[int, int]:
    """The Taylor degree and number of sub-steps for ``||A||_1``: as few sub-steps as the largest
    tabulated degree allows, then the smallest degree whose bound covers each sub-step."""
    if not math.isfinite(norm):
        raise FloatingPointError("the linearized step has a non-finite matrix norm")
    if norm <= 0.0:
        return 0, 1
    steps = max(1, math.ceil(norm / _TAYLOR_THETA[-1][1]))
    part = norm / steps
    low, high = 0, len(_TAYLOR_THETA) - 1
    while low < high:  # the first bound at least ``part``
        middle = (low + high) // 2
        if _TAYLOR_THETA[middle][1] >= part:
            high = middle
        else:
            low = middle + 1
    return _TAYLOR_THETA[low][0], steps


def _power_of_two_at_least(value: float) -> float:
    """``2**-k`` with ``2**k`` the smallest power of two not below ``value > 1``."""
    mantissa, exponent = math.frexp(value)
    return math.ldexp(1.0, -(exponent if mantissa > 0.5 else exponent - 1))


def phi_action(J: NDArray[np.float64], h: float,
               vectors: Sequence[Optional[NDArray[np.float64]]]) -> NDArray[np.float64]:
    """Return ``sum_k h**k phi_k(h J) vectors[k]`` with ``phi_0 = exp``; ``None`` is a zero vector.

    The terms are the first block of ``exp(A) [vectors[0]; e_p / eta]`` for one augmented matrix
    ``A = [[hJ, eta V], [0, S]]`` with ``V = [h^p v_p, ..., h v_1]`` and ``S`` the nilpotent shift.
    Its truncated Taylor series is applied ``s`` times at ``1/s`` of the step, with the degree and
    ``s`` taken from the 1-norm (Al-Mohy and Higham 2011); a sub-step ends early once two terms
    in a row are below unit roundoff of the sum. The result is accurate for any ``||hJ||``; the
    number of products grows with it.
    """
    J = np.asarray(J, dtype=float)
    n = J.shape[0]
    order = len(vectors) - 1
    total = np.zeros(n) if vectors[0] is None else np.array(vectors[0], dtype=float)
    columns = [None if vectors[k] is None else h ** k * np.asarray(vectors[k], dtype=float)
               for k in range(order, 0, -1)]
    scaled_norm = h * float(np.abs(J).sum(axis=0).max(initial=0.0))
    norms = [0.0 if column is None else float(np.abs(column).sum()) for column in columns]
    coupling = max(norms, default=0.0)
    reference = max(scaled_norm, 1.0)
    eta = _power_of_two_at_least(coupling / reference) if coupling > reference else 1.0
    norm = max([scaled_norm] + [eta * value + (c > 0) for c, value in enumerate(norms)])
    degree, steps = taylor_plan(norm)
    shift = [0.0] * order
    if order:
        shift[-1] = 1.0 / eta
    for _ in range(steps):
        term, coefficients = total.copy(), shift.copy()
        previous = float(np.abs(term).max(initial=0.0))
        for j in range(1, degree + 1):
            product = h * (J @ term)
            reciprocal = 1.0 / (steps * j)
            # Each multiplication by the nilpotent shift removes one coefficient.
            if coefficients:
                for coefficient, column in zip(coefficients, columns):
                    if coefficient and column is not None:
                        product += (eta * coefficient) * column
                coefficients = [value * reciprocal for value in coefficients[1:]]
                for c, value in enumerate(coefficients):
                    shift[c] += value
            term = product * reciprocal
            total += term
            current = float(np.abs(term).max(initial=0.0))
            if (not coefficients
                    and previous + current <= _UNIT_ROUNDOFF * float(np.abs(total).max(initial=0.0))):
                break
            previous = current
    return total


def phi_matrices(J: NDArray[np.float64], h: float, order: int) -> list[NDArray[np.float64]]:
    """Return ``[phi_0(hJ), ..., phi_order(hJ)]``.

    The Taylor series is summed at ``hJ / 2**q`` with a 1-norm of at most one half and carried back
    by the modified squaring ``phi_k(2A) = 2**-k [phi_0(A) phi_k(A) + sum_{j=1..k} phi_j(A)/(k-j)!]``
    (Skaflestad and Wright 2009). The cost grows with ``log ||hJ||`` only.
    """
    J = np.asarray(J, dtype=float)
    n = J.shape[0]
    scaled = h * J
    norm = float(np.abs(scaled).sum(axis=0).max(initial=0.0))
    if not math.isfinite(norm):
        raise FloatingPointError("the linearized step has a non-finite matrix norm")
    squarings = math.ceil(math.log2(norm / _PHI_SCALED_NORM)) if norm > _PHI_SCALED_NORM else 0
    scaled = scaled / 2.0 ** squarings
    powers = [np.eye(n)]
    for _ in range(_PHI_TERMS - 1):
        powers.append(powers[-1] @ scaled)
    phis = [sum(power / math.factorial(i + k) for i, power in enumerate(powers))
            for k in range(order + 1)]
    for _ in range(squarings):
        phis = [(phis[0] @ phis[k] + sum((phis[j] / math.factorial(k - j) for j in range(1, k + 1)),
                                         np.zeros((n, n)))) / 2.0 ** k
                for k in range(order + 1)]
    return phis


def phi_costs(J: NDArray[np.float64], h: float, order: int = _EXPONENTIAL_ORDER,
              overhead: float = 0.0) -> tuple[float, float]:
    """Estimated multiply-adds of one Taylor action and of the dense phi matrices for ``hJ``;
    ``overhead`` is added per matrix product."""
    n = J.shape[0]
    norm = h * float(np.abs(J).sum(axis=0).max(initial=0.0))
    degree, steps = taylor_plan(max(norm, 1.0) + 1.0)
    action = degree * steps * (np.count_nonzero(J) + n * (order + 1) + overhead)
    squarings = math.ceil(math.log2(norm / _PHI_SCALED_NORM)) if norm > _PHI_SCALED_NORM else 0
    products = _PHI_TERMS - 1 + squarings * (order + 1)
    dense = (products * (n ** 3 + overhead)
             + _PHI_TERMS * (order + 1) * n ** 2)
    return float(action), float(dense)


def phi3_bound(x: float) -> float:
    """A bound on ``||phi_3(A)||`` whenever ``||A|| <= x``: ``phi_3(x) <= e^x / 6`` for ``x >= 0``,
    every Taylor coefficient of ``phi_3`` being positive and at most that of ``e^x / 6``."""
    return math.exp(x) / 6.0 if x < 700.0 else math.inf


class ExponentialSolver(_Advancing):
    """Adaptive third-order exponential Rosenbrock method with an embedded second-order solution.

    With ``J`` the Jacobian, ``v`` the explicit time derivative of ``f`` and
    ``g(t, y) = f(t, y) - J y - v t`` (Hochbruck, Ostermann and Schweitzer 2009, exprb32)::

        U     = y + h phi_1(hJ) f(t, y) + h^2 phi_2(hJ) v
        D     = g(t + h, U) - g(t, y)
        y_new = U + 2 h phi_3(hJ) D            (error estimate: the correction itself)

    For a right-hand side affine in the state and time between boundaries, such as a switched
    linear circuit with held inputs, ``D`` vanishes: each step is that interval's exact solution
    whatever the stiffness, and the controller lengthens the step to the whole interval. Elsewhere
    ``D`` measures the nonlinearity and time variation the linear step left out, and the usual
    error control shortens it. Nothing tests the model for linearity or stiffness beforehand.

    The Jacobian comes from the shared linear system with every column a finite difference on the
    integrated RHS: a wide secant where it agrees with the tangent, exact for an affine state; the
    other columns are formed again at every step. ``D`` also serves as the remaining checks, so
    none costs an evaluation while it vanishes: a held coefficient may have changed a cached affine
    column only if ``D`` is not negligible on an interval's first step, and only then is one secant
    probe spent on them; the explicit time derivative is formed again only once ``D`` is not
    negligible after a step without one. The ``phi`` functions use the cheaper of two evaluations
    accurate to rounding: a Taylor action on the vectors, whose cost grows with ``||hJ||``, or dense
    matrices by modified squaring, whose cost grows with ``log ||hJ||`` and which are kept per
    Jacobian and step length for repeated intervals.
    """

    def __init__(self, rtol: float = DEFAULT_SOLVER_RTOL,
                 atol: float = DEFAULT_SOLVER_ATOL,
                 max_step: float = DEFAULT_SOLVER_MAX_STEP,
                 linear: Optional[LinearSystem] = None, safety: float = 0.9) -> None:
        self.rtol, self.atol, self.max_step, self.safety = rtol, atol, max_step, safety
        self.linear = linear if linear is not None else LinearSystem(cache=True)
        self.linear.affine_columns = True
        self._h: float | None = None
        self._dense: "OrderedDict[tuple[float, bytes], list[NDArray[np.float64]]]" = OrderedDict()
        self._steady = False  # the last interior time probe saw no change
        self.n_rhs = 0
        self.n_steps = 0
        self.n_rejected = 0
        # The last step: whether it was exact (no correction) and its ``h ||J||_1``.
        self.exact = True
        self.scaled_norm = 0.0

    def parameters_changed(self) -> None:
        """A parameter event can change both the Jacobian and the time dependence."""
        self.linear.invalidate()
        self._steady = False

    def _phi(self, J: NDArray[np.float64], h: float,
             vectors: Sequence[Optional[NDArray[np.float64]]]) -> NDArray[np.float64]:
        """``sum_k h^k phi_k(hJ) vectors[k]`` by the cheaper exact evaluation."""
        if self.scaled_norm <= 1.0:
            return phi_action(J, h, vectors)
        key = (h, J.tobytes())
        matrices = self._dense.get(key)
        if matrices is None:
            action, dense = phi_costs(J, h, overhead=_PYTHON_PRODUCT_OVERHEAD)
            if dense >= action:
                return phi_action(J, h, vectors)
            matrices = phi_matrices(J, h, _EXPONENTIAL_ORDER)
            self._dense[key] = matrices
            while len(self._dense) > _EXPONENTIAL_CACHE:
                self._dense.popitem(last=False)
        else:
            self._dense.move_to_end(key)
        total = np.zeros(J.shape[0])
        for k, vector in enumerate(vectors):
            if vector is not None:
                total = total + h ** k * (matrices[k] @ vector)
        return total

    def _drift(self, f: RHS, t: float, y: NDArray[np.float64], f0: NDArray[np.float64],
               h: float) -> Optional[NDArray[np.float64]]:
        """Differentiate the quadratic through the start, an interior point and the end at fixed y.

        A local slope and the endpoint alone can both miss a whole oscillation. The interior
        sample also detects held inputs without another evaluation at the end.
        """
        c = _DRIFT_NODE
        change = f(t + c * h, y) - f0
        self.n_rhs += 1
        self._steady = not np.any(change)
        if self._steady:
            return None
        self.n_rhs += 1
        return (change / c - c * (f(t + h, y) - f0)) / ((1 - c) * h)

    def _step(self, f: RHS, t: float, y: NDArray[np.float64], f0: NDArray[np.float64],
              h: float, first: bool = False) -> tuple[NDArray[np.float64], float]:
        """One exprb32 step: the new state and its scaled error estimate. ``first`` marks the first
        step at an interval's start, where a held coefficient may have changed a cached column."""
        before = self.linear.n_rhs
        # States entering nonlinearly get their Jacobian columns at this point; affine ones are exact.
        self.linear.refresh_nonaffine(f, t, y, f0)
        self.n_rhs += self.linear.n_rhs - before
        # Without a time derivative last time, try the step without one: D then includes the time
        # variation over the step, so a negligible D also shows that leaving it out was negligible.
        drift_known = not self._steady
        drift = self._drift(f, t, y, f0, h) if drift_known else None
        columns_known = not first
        while True:
            J = self.linear.J
            self.scaled_norm = h * float(np.abs(J).sum(axis=0).max(initial=0.0))
            first_terms = self._phi(J, h, [None, f0] if drift is None else [None, f0, drift])
            stage = y + first_terms
            nonlinear = f(t + h, stage) - f0 - J @ first_terms
            if drift is not None:
                nonlinear = nonlinear - h * drift
            self.n_rhs += 1
            # ||2h phi_3(hJ) D|| <= 2h phi_3(h||J||_1) ||D||_1: skip a correction that cannot matter.
            bound = 2.0 * h * float(np.abs(nonlinear).sum()) * phi3_bound(self.scaled_norm)
            floor = float(np.min(self.atol + self.rtol * np.abs(stage), initial=math.inf))
            if bound <= _NEGLIGIBLE_CORRECTION * floor:
                self.exact = True
                return stage, bound / floor
            # The bound grows like exp(h ||J||_1) and says nothing for a stiff step: form the
            # correction, which is also the error estimate, and take a negligible one as exact.
            correction = self._phi(J, h, [None, None, None, (2.0 / (h * h)) * nonlinear])
            y1 = stage + correction
            scale = self.atol + self.rtol * np.maximum(np.abs(y), np.abs(y1))
            err = float(np.max(np.abs(correction) / scale)) if correction.size else 0.0
            self.exact = err <= _NEGLIGIBLE_CORRECTION
            if self.exact:
                return y1, err
            # D matters: only now find out which part of the linear model it reflects.
            if not drift_known:
                drift_known = True
                drift = self._drift(f, t, y, f0, h)
                if drift is not None:
                    continue
            if not columns_known:
                columns_known = True
                before = self.linear.n_rhs
                changed = self.linear.verify_affine(f, t, y, f0)
                self.n_rhs += self.linear.n_rhs - before
                if changed:
                    continue
            return y1, err

    def advance(self, f: RHS, t0: float, t1: float, y0: NDArray[np.float64], *,
                max_step: float = math.inf,
                step_callback: Callable[[float, NDArray[np.float64]], bool] | None = None) -> SolverStep:
        """Integrate to ``t1``; an accepted-step callback returning true stops at that step."""
        span = t1 - t0
        y = np.asarray(y0, dtype=float)
        if span <= 0.0:
            return SolverStep(t1, y, 0)
        step = min(self.max_step, max_step)
        if step <= 0.0:
            raise ValueError("max_step must be positive")
        t = t0
        h = min(self._h if self._h is not None else span, step)
        f0 = f(t, y)
        before = self.linear.n_rhs
        self.linear.ensure(f, t, y, f0)
        self.n_rhs += 1 + self.linear.n_rhs - before
        refreshed_at = None
        first = True
        current = True  # f0 belongs to (t, y); the next interval forms its own after the boundary
        while t < t1 - commutation_tolerance(t1):
            if not current:
                f0 = f(t, y)
                self.n_rhs += 1
                current = True
            proposed = h
            if t + h > t1:
                h = t1 - t
            y1, err = self._step(f, t, y, f0, h, first)
            first = False
            smallest = h <= commutation_tolerance(t)
            if not math.isfinite(err):
                if smallest:
                    raise FloatingPointError("the exponential step is not finite")
                err = math.inf
            if err <= 1.0 or smallest:
                t, y = t + h, y1
                current = False
                self.n_steps += 1
                _accepted(t, y)
                factor = 5.0 if err == 0.0 else min(5.0, max(0.2, self.safety * err ** (-1.0 / 3.0)))
                # A step cut short at the interval's end does not shorten the ones after it.
                h = min(max(proposed, h * factor) if proposed > h else h * factor, step)
                if step_callback is not None and step_callback(t, y):
                    self._h = h
                    return SolverStep(t, y, self.n_rhs)
            else:
                self.n_rejected += 1
                if refreshed_at != t:
                    # The linearization may be stale for a nonlinear state: form it here once.
                    refreshed_at = t
                    before = self.linear.n_rhs
                    self.linear.update(f, t, y, f0)
                    self.n_rhs += self.linear.n_rhs - before
                h *= max(0.1, self.safety * err ** (-1.0 / 3.0)) if math.isfinite(err) else 0.1
        self._h = h
        return SolverStep(t1, y, self.n_rhs)

    def advance_guarded(
        self,
        f: RHS,
        t0: float,
        t1: float,
        y0: NDArray[np.float64],
        guard: Callable[[float, NDArray[np.float64] | list[float]], float],
        *,
        max_step: float = math.inf,
        synchronized_guard: Callable | None = None,
        step_callback: Callable[[float, NDArray[np.float64]], bool] | None = None,
    ) -> _GuardedStep:
        """Observe a generic guard after each accepted exponential step."""
        y0 = np.asarray(y0, dtype=float)
        if t1 <= t0:
            return _GuardedStep.at(guard, t1, y0, self.n_rhs)
        watch = _GuardWatch(guard, t0, y0)

        def observe(t: float, y: NDArray[np.float64]) -> bool:
            if watch.accept(t, y):
                return True
            return step_callback is not None and bool(step_callback(t, y))

        result = self.advance(f, t0, t1, y0, max_step=max_step, step_callback=observe)
        return watch.result(result.t, result.y, self.n_rhs)


# ---------------------------------------------------------------- automatic selection

# DP45's stability bound along the negative real axis, used for h rho(J) by both directions.
_AUTO_STIFFNESS = 3.25
_AUTO_STIFF_STEPS = 15
_AUTO_ACCURACY_STEPS = 6
_AUTO_BACKOFF_LIMIT = 64


class AutoSolver(_Advancing):
    """Start with DP45 and switch on sustained stiffness using the accepted stages.
    Non-exact exponential steps well inside DP45's stability bound switch back.
    """

    def __init__(self, rtol: float = DEFAULT_SOLVER_RTOL,
                 atol: float = DEFAULT_SOLVER_ATOL,
                 max_step: float = DEFAULT_SOLVER_MAX_STEP, *, model=None) -> None:
        self.rtol, self.atol, self.max_step = rtol, atol, max_step
        self._dp = DormandPrince45(rtol, atol, max_step)
        self._exponential = ExponentialSolver(rtol, atol, max_step, linear_system(model, exact=False))
        self.safety = self._dp.safety
        self.exponential = False
        self.switches = 0
        self._backoff = 1
        self._stiff_steps = self._nonstiff_steps = self._accuracy_steps = 0

    def _active(self) -> tuple[Any, Callable]:
        """The integrator in use and its accepted-step callback."""
        return ((self._exponential, self._exponential_step) if self.exponential
                else (self._dp, self._dp_step))

    @property
    def _h(self) -> float | None:
        return self._active()[0]._h

    @property
    def n_rhs(self) -> int:
        return self._dp.n_rhs + self._exponential.n_rhs

    def parameters_changed(self) -> None:
        self._exponential.parameters_changed()

    def _switch(self, exponential: bool) -> bool:
        self.switches += 1
        self.exponential = exponential
        self._dp._err_prev = 1.0
        self._stiff_steps = self._nonstiff_steps = self._accuracy_steps = 0
        return True

    def _hand_over(self, stopped: Any, result: Any) -> tuple[float, NDArray[np.float64]]:
        """After a callback stopped ``stopped`` inside an interval: the integrator now in use
        continues from that point with the step length the last accepted step proposed."""
        self._active()[0]._h = stopped._h
        return result.t, result.y

    def _exponential_step(self, t: float, y: NDArray[np.float64]) -> bool:
        """After an accepted exponential step: whether DP45 takes over here."""
        step = self._exponential
        if step.exact or step.scaled_norm > _AUTO_STIFFNESS:
            self._accuracy_steps = 0
            return False
        self._accuracy_steps += 1
        if self._accuracy_steps < _AUTO_ACCURACY_STEPS * self._backoff:
            return False
        self._backoff = min(2 * self._backoff, _AUTO_BACKOFF_LIMIT)
        return self._switch(False)

    def _dp_step(self, h, y6, y1, k6, k7) -> bool:
        """After an accepted DP45 step: whether the exponential solver takes over here."""
        denominator = sum((a - b)**2 for a, b in zip(y1, y6))
        stiff = False
        if denominator > 0.0:
            stiff = h * h * sum((a - b)**2 for a, b in zip(k7, k6)) / denominator > _AUTO_STIFFNESS**2
        if stiff:
            self._nonstiff_steps = 0
            self._stiff_steps += 1
            if self._stiff_steps >= _AUTO_STIFF_STEPS * self._backoff:
                return self._switch(True)
        else:
            self._nonstiff_steps += 1
            if self._nonstiff_steps >= _AUTO_ACCURACY_STEPS:
                self._stiff_steps = 0
        return False

    def advance_guarded(
        self,
        f: RHS,
        t0: float,
        t1: float,
        y0: NDArray[np.float64],
        guard: Callable[[float, NDArray[np.float64] | list[float]], float],
        *,
        max_step: float = math.inf,
        synchronized_guard: Callable | None = None,
    ) -> _GuardedStep:
        """Observe the same guard while the automatic solver changes integrators."""
        t, y = t0, np.asarray(y0, dtype=float)
        while True:
            solver, callback = self._active()
            result = solver.advance_guarded(
                f, t, t1, y, guard, max_step=max_step,
                synchronized_guard=synchronized_guard, step_callback=callback,
            )
            if result.crossed or result.t >= t1 - commutation_tolerance(t1):
                result.n_rhs = self.n_rhs
                return result
            t, y = self._hand_over(solver, result)

    def advance(self, f: RHS, t0: float, t1: float, y0: NDArray[np.float64], *,
                max_step: float = math.inf) -> SolverStep:
        if t1 <= t0:
            return SolverStep(t1, y0, self.n_rhs)
        t, y = t0, y0
        while True:
            solver, callback = self._active()
            result = solver.advance(f, t, t1, y, max_step=max_step, step_callback=callback)
            if result.t >= t1 - commutation_tolerance(t1):
                return SolverStep(t1, result.y, self.n_rhs)
            t, y = self._hand_over(solver, result)
