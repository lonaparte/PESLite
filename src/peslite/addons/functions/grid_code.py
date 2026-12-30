"""Evaluate user-defined grid-code limits on recorded converter terminal signals."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Mapping

import numpy as np
from scipy.integrate import cumulative_trapezoid

from ...assembly.addons import Report, write_report
from ...assembly.syntax import Params
from ...control.blocks import complex_power
from ...solver.simulation import Simulation, SimulationResult, json_value
from ...solver.timing import TIME_EPS
from .offline_analysis import recorded_signal
from .online_analysis import detect_operating_point, dynamic_performance


@dataclass(frozen=True)
class Limit:
    """Inclusive bounds on a trailing one-cycle mean, in pu at the specified times."""

    signal: str
    start: float
    end: float
    minimum: float | None = None
    maximum: float | None = None
    target: float | None = None

    def __post_init__(self):
        if self.signal not in ("v", "i", "p", "q"):
            raise ValueError(f"unknown terminal signal {self.signal!r}")
        if not 0 <= self.start < self.end < math.inf:
            raise ValueError("expected finite times 0 <= start < end")
        if self.minimum is None and self.maximum is None:
            raise ValueError("provide a minimum or maximum")
        if not all(math.isfinite(x) for x in (self.minimum, self.maximum, self.target) if x is not None):
            raise ValueError("limits and target must be finite")
        if self.minimum is not None and self.maximum is not None and self.minimum > self.maximum:
            raise ValueError("minimum exceeds maximum")


def grid_strength(params: Params, unit: str, source: str, *, scr: float, xr: float) -> Params:
    """Set a Thevenin source impedance in SI using the tested unit's rating."""
    if not (0 < scr < math.inf and 0 < xr < math.inf):
        raise ValueError("SCR and X/R must be finite and positive")
    base = params.unit(unit).base
    resistance = base.z_base / (scr * math.hypot(1, xr))
    return params.replace(**{
        f"sources.{source}.r": resistance,
        f"sources.{source}.l": resistance * xr / params.base.w0,
    })


def settle(params: Params, until: float, *, out_dir: str | Path, **options) -> Params:
    """Return a restart configuration after confirming the pre-test operating point."""
    if not params.simulation.initial.t < until < params.simulation.t_end:
        raise ValueError("the operating point must precede the test within the simulation interval")
    sim = Simulation(params)
    result = sim.run(t_end=until, out_dir=out_dir)
    point = detect_operating_point(sim, **options)
    if not point.valid:
        raise ValueError("unconfirmed operating point: " + "; ".join(point.diagnostics))
    states = result.final_states()
    return params.replace(**{"simulation.initial": {"t": states.pop("t"), "states": states}})


def _terminal(result, unit, base):
    def vector(port):
        name = f"{unit}.{port}"
        t, a = recorded_signal(result, name, component="alpha")
        _, b = recorded_signal(result, name, component="beta")
        return t, a + 1j * b

    t, voltage = vector("u_g")
    ti, current = vector("i_c")
    if not np.array_equal(t, ti):
        raise ValueError("terminal signals have different sampling clocks")
    voltage /= base.v_phase_peak
    current /= base.i_phase_peak
    power = complex_power(voltage, current)
    return t, {"v": abs(voltage), "i": abs(current), "p": power.real, "q": power.imag}


def _cycle_mean(t, y, period, at):
    """Integrate the piecewise-linear recording, including fractional edge intervals."""
    area = cumulative_trapezoid(y, t, initial=0.0)

    def integral(x):
        k = np.searchsorted(t, x, side="right").clip(1, len(t)) - 1
        return area[k] + (x - t[k]) * (y[k] + np.interp(x, t, y)) * 0.5

    return (integral(at) - integral(at - period)) / period


def _check(t, y, period, limit):
    start, end = limit.start, limit.end
    if start - period < t[0] - TIME_EPS or end > t[-1] + TIME_EPS:
        return {"status": "inconclusive", "reason": "incomplete measurement window"}
    left = max(0, np.searchsorted(t, start - period, side="right") - 1)
    right = np.searchsorted(t, end) + 1
    t, y = t[left:right], y[left:right]
    if np.any(np.diff(t) >= period / 2 - TIME_EPS):
        return {"status": "inconclusive", "reason": "insufficient sampling rate"}
    at = np.r_[start, t[(t > start + TIME_EPS) & (t < end - TIME_EPS)], end]
    values = _cycle_mean(t, y, period, at)
    if not np.all(np.isfinite(values)):
        return {"status": "inconclusive", "reason": "non-finite cycle mean"}
    failed = np.zeros(len(at), dtype=bool)
    if limit.minimum is not None:
        failed |= values < limit.minimum
    if limit.maximum is not None:
        failed |= values > limit.maximum
    violation = float(at[failed.argmax()]) if failed.any() else None
    row = {"status": "fail" if violation is not None else "pass",
           "min": float(values.min()), "max": float(values.max()),
           "first_violation": violation}
    if limit.target is not None and len(at) >= 3:
        row["response"] = dynamic_performance(at, values, target=limit.target, unit="pu").to_dict()
    return row


def evaluate(result: SimulationResult, *, unit: str, checks: Mapping[str, Limit]) -> dict:
    """Check a completed run. A trip of the tested unit fails the ride-through requirement."""
    base = result.params.unit(unit).base
    if not checks:
        raise ValueError("provide at least one grid-code check")
    trip = {field: result.summary.get(f"{unit}.{field}") for field in
            ("tripped", "trip_time", "trip_cause")}
    try:
        t, signals = _terminal(result, unit, base)
    except ValueError as exc:
        rows = {name: {"status": "inconclusive", "reason": str(exc)} for name in checks}
    else:
        rows = {name: _check(t, signals[limit.signal], 1 / base.f0, limit)
                for name, limit in checks.items()}
    statuses = {row["status"] for row in rows.values()}
    if trip["tripped"] or "fail" in statuses:
        status = "fail"
    elif trip["tripped"] is None or result.summary.get("stop_reason") or "inconclusive" in statuses:
        status = "inconclusive"
    else:
        status = "pass"
    return json_value({"unit": unit, "status": status, **trip,
                       "stop_reason": result.summary.get("stop_reason"),
                       "checks": {name: {"limit": asdict(checks[name]), **row}
                                  for name, row in rows.items()}})


def grid_code(params: Params, *, unit: str | None = None,
              checks: Mapping[str, dict] | None = None) -> Report:
    """Prepare terminal checks for an ordinary simulation report."""
    if checks is None:
        checks = json.loads(Path(__file__).with_name("grid_code_defaults.json").read_text(encoding="utf-8"))["checks"]
    if unit is not None and (not isinstance(unit, str) or not unit):
        raise ValueError("provide a unit name")
    params.unit(unit).base.require("v_ll_rms", "f0", where=unit)
    if unit is None:
        unit = next(iter(params.units))
    if not isinstance(checks, Mapping) or not checks:
        raise ValueError("provide a nonempty checks object")
    limits = {name: Limit(**options) for name, options in checks.items()}
    return Report(lambda result: evaluate(result, unit=unit, checks=limits), signals=True)


def run(cases: Mapping[str, Params], *, unit: str, checks: Mapping[str, Limit],
        out_dir: str | Path) -> dict:
    """Run named cases sequentially and retain the normal simulation files for each."""
    root = Path(out_dir)
    if not cases or not checks:
        raise ValueError("provide grid-code cases and checks")
    reports = {}
    for name, params in cases.items():
        if not name or Path(name).name != name or name == "..":
            raise ValueError(f"invalid case name {name!r}")
        if not params.simulation.output.signals:
            params = params.replace(**{"simulation.output.signals": True})
        result = Simulation(params).run(out_dir=root / name)
        reports[name] = evaluate(result, unit=unit, checks=checks)
    write_report(root / "report.json", reports)
    return reports
