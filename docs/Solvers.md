# Solvers

PESLite provides several time-integration and circuit-solution methods, some of which draw on ideas
used by established commercial simulators such as PLECS, PSCAD and SIMBA while being implemented
independently. Regardless of the selected time integrator, PESLite advances only to the next exact
boundary, such as an event, output point, sampled hardware instant or requested end time. Solver
stages never cross a model-changing boundary.

## Circuit model

`circuit_model` selects the electrical circuit representation independently of the time integrator:

| Value | Implementation |
|---|---|
| `device` | netlist primitives compiled into direct scalar device equations |
| `statewise` | the same netlist compiled to a state equation for each circuit mode |
| `nodal` | the same netlist solved as a sparse, factorized modified nodal system |

```yaml
simulation:
  solver:
    type: fixed
    method: radau
    circuit_model: statewise
```

The default is `device`. Electrical components declare R, L, C, source, transformer and switching
primitives; controls remain in the sampled control graph. A component law without an instantaneous
primitive representation connects to the same network through a behavioral voltage or current port.
All three circuit models work with explicit and implicit time integrators.
For explicit integration of small circuits, `device` usually has the lowest per-stage overhead.
Larger numeric circuits retain sparse factors and derive stage dependencies from the network
structure instead of symbolically eliminating the whole network.
Assembly builds the dependency order, algebraic-loop SCCs, electrical state partition, exact
Jacobian columns and mode signature once; Python simulation and C++ export reuse that plan.

Export the automatic electrical partition with `peslite inspect case.pes --groups --json > groups.json`.

## Fixed-step solvers

```yaml
simulation:
  solver:
    type: fixed
    method: RK4
    dt: 25e-6
```

Available fixed methods are `euler`, `heun`, `RK4`, `trapezoidal` and `radau`. `trapezoidal` is the
second-order A-stable trapezoidal rule; `radau` is the fifth-order, L-stable three-stage Radau IIA
method. `dt` (default `1e-6` s) is the maximum step; PESLite divides intervals as needed to end
exactly at scheduled boundaries. Fixed implicit methods use `rtol` and `atol` for Newton convergence.

RK4 is the normal starting point for `switching` and `pwm_averaging`. Reduce `dt` until important
outputs and event responses are insensitive to further reduction.

Before a fixed explicit step, Python and generated C++ check each present circuit matrix against
that method's stability region. The check uses the exact switch, diode and transformer-ratio mode;
an unstable mode uses fixed Radau for that interval without changing the configured step grid.
RK4 first compares a conservative spectral-radius bound with a left half-disk of radius 2.6 inside
its stability region. The bound uses a diagonal similarity that balances coupled states, and Python
reuses one certificate over a declared transformer-ratio range. An unavailable or inconclusive
certificate falls back to the current matrix and then its exact spectrum. Repeated exact matrices
are decomposed into strongly connected state blocks, and unchanged block spectra are reused.

## Adaptive solvers

```yaml
simulation:
  solver:
    type: adaptive
    method: DP45
    rtol: 1e-3
    atol: 1e-9
    max_step: .inf
```

`DP45` is PESLite's built-in Dormand-Prince 4(5) implementation. SciPy methods `RK23`, `RK45`,
`DOP853`, `radau`, `BDF` and `LSODA` are also available in Python simulations. `auto` chooses
between `exponential` and DP45 as the run goes (see below). `LSODA` selects
between nonstiff and stiff integration internally. Python implicit methods take exact electrical
blocks from the present netlist mode, retain full finite differences where states enter behavioral
or cross-subsystem feedback, and reuse the assembled state partition and returning-mode cache across
all circuit representations. Generated C++ fixed implicit methods use the same partition, mode
identity and commutation boundaries.

`rtol` controls error relative to the current state scale, while `atol` supplies an absolute floor
near zero. Smaller tolerances generally increase accepted steps and RHS evaluations. `max_step`
limits how far the solver may advance even when the error estimate would permit more. Defaults are
`rtol: 1e-6`, `atol: 1e-9`, `max_step: .inf` and `warm_start: 1` (reuse the last step size).

`exponential` uses an adaptive third-order exponential Rosenbrock method (exprb32).
It can integrate a linear circuit with constant inputs in one step between switching
events. For nonlinear models and time-varying inputs it adjusts the step using an
embedded second-order estimate.

`auto` starts with DP45 and switches to `exponential` when successive accepted steps indicate
stiffness. It returns to DP45 when accuracy limits the exponential step and the Jacobian norm
indicates that DP45 can take it stably. Both decisions reuse data from the accepted steps.

Python adaptive solvers check commutation margins after every accepted internal step, so diode
circuits do not require a finite `max_step`. `BDF` and `LSODA` report a solver note when the current
circuit contains lightly damped modes; the note is also stored in `summary.json`.

Adaptive DP45 is the normal starting point for ideal `averaging`, where no PWM time grid forces
small intervals. Sampled modes are supported with adaptive integration, but the solver still stops
at every controller, register and switching boundary, which can remove much of the adaptive-speed
benefit.

## Command presets

The bridge/solver presets are listed in
[Bridge and PWM](Bridge-and-PWM.md#command-presets). Explicit `--set`
values for solver type or method take priority over them.

## Event-aware solver contract

A solver is called only for the interval presented by `Simulation`; shared `settle()` and
`parameters_changed()` hooks are described under [Custom solvers](Extending-PESLite.md#custom-solvers).
Built-in solvers also provide `advance(f, t0, t1, y0, max_step=...)` and an accepted-step
`advance_guarded(...)` interface used to locate state-dependent boundaries. A user solver without
accepted-step observation must use a finite local limit for commutation detection.

## Energy checks and diagnostics

Before a run, `simulation.energy_check` controls validation of component energy declarations:

- `warn`: report structural or balance problems and continue;
- `strict`: reject a problematic model;
- `off`: skip the check and its structure report (no `ph_*` entries in `summary.json`).

During a run, `simulation.solver.phs_check_step` sets the number of output snapshots between energy
audits. It defaults to 1000 and is intended as an internal performance/diagnostic control rather
than a primary model setting.

`peslite inspect case.pes --ph-report` prints the assembled port-Hamiltonian structure without
running, including when the configuration sets `energy_check: off`. `summary.json` records `n_rhs`
and any multirate interface indicators.

## Selection guidance

| Study | Starting choice |
|---|---|
| Switching edges and ripple | fixed RK4 with a converged `dt` |
| Sampled control without carrier ripple | fixed RK4, PWM-period averaging |
| Continuous averaged dynamics | adaptive DP45 |
| Switched linear circuits, stiff parasitics, or long intervals with constant inputs | adaptive `exponential` |
| Stiff continuous dynamics | a suitable SciPy implicit method, verified against a reference |
| Strongly separated subsystem time scales | [fixed multirate](Multirate-Simulation.md), after a single-rate baseline |

Always establish convergence for the quantities used in the conclusion. Output density is not an
integration-accuracy setting.
