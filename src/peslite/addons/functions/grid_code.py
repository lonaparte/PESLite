"""Screen recorded converter terminal signals against grid-code and user limits."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Mapping

import numpy as np
from scipy.integrate import cumulative_trapezoid

from ...assembly.addons import Report, report_settings, write_report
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
    return t, {"phasor": voltage, "v": abs(voltage), "i": abs(current), "p": power.real, "q": power.imag}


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


def _status(rows):
    states = {row["status"] for row in rows}
    return "fail" if "fail" in states else "pass" if states == {"pass"} else "inconclusive"


def _stimuli(t, signals, f0, settings):
    """Match measured disturbances, independently of event names and source models."""
    dt = np.diff(t)
    if not len(dt) or np.any(dt <= 0) or np.any(dt >= 0.5 / f0 - TIME_EPS):
        raise ValueError("insufficient sampling rate")
    if not all(np.isfinite(y).all() for y in signals.values()):
        raise ValueError("non-finite terminal measurement")
    voltage = signals["phasor"]
    cycles = np.angle(voltage[1:] * voltage[:-1].conj()) / (2 * np.pi)
    valid = (signals["v"][1:] > 0) & (signals["v"][:-1] > 0)
    return {
        "voltage_pu": (signals["v"], settings["voltage_tolerance_pu"]),
        "frequency_hz": (np.where(valid, cycles / dt, np.nan), settings["frequency_tolerance_hz"]),
        "phase_change_deg": (np.where(valid, abs((cycles - f0 * dt + 0.5) % 1 - 0.5) * 360, np.nan),
                             settings["angle_tolerance_deg"]),
    }


def _screen(t, signals, stimuli, f0, settings, rule, trip, stopped):
    """Evaluate every matching interval and retain the worst observed outcome."""
    def unknown(reason):
        return {"status": "inconclusive", "reason": reason}

    if rule.get("nominal_hz", f0) != f0:
        return unknown("different nominal frequency")
    field, = stimuli.keys() & rule.keys()
    values, tolerance = stimuli[field]
    matches = abs(values - rule[field]) <= tolerance
    edges = np.flatnonzero(np.diff(matches, prepend=False, append=False))
    period = 1 / f0
    settling = settings["settling_cycles"] * period
    outcome = unknown("no complete matching disturbance with a loaded baseline")
    for first, last in edges.reshape(-1, 2):
        onset = t[first + 1] if field == "phase_change_deg" else t[first]
        until = onset + rule.get("within_s", rule.get("duration_s", settling))
        if (not first or t[first - 1] - period < t[0] - TIME_EPS or until > t[-1] + TIME_EPS
                or ("duration_s" in rule and t[min(last, len(t) - 1)] < until - TIME_EPS)):
            continue
        prior_time = t[first - 1]
        baseline = slice(max(0, np.searchsorted(t, prior_time - period, side="right") - 1), first)
        voltage = signals["v"][baseline]
        if np.any(abs(voltage - 1) > settings["voltage_tolerance_pu"]):
            continue
        current = (signals["p"][baseline] / voltage if "recover_current" in rule
                   else signals["i"][baseline])
        prior = _cycle_mean(t[baseline], current, period, prior_time)
        if prior < settings["minimum_current_pu"]:
            continue
        row = {"start_s": onset, "baseline_s": prior_time, "end_s": until, "measured": values[first],
               "disturbance_end_s": t[min(last, len(t) - 1)], "status": "pass"}
        if rule["no_trip"] and trip["tripped"]:
            when = trip["trip_time"]
            if when is None or when < onset - TIME_EPS:
                continue
            if when <= until + TIME_EPS:
                row.update(status="fail", trip_time=when)
        if "retain_current" in rule:
            left, right = np.searchsorted(t, [onset + settling, until - TIME_EPS])
            if left >= right:
                return unknown("insufficient current samples")
            ratio = signals["i"][left:right].min() / prior
            row["minimum_current_ratio"] = ratio
            if ratio < rule["retain_current"] - 1e-12:
                row["status"] = "fail"
        if "recover_current" in rule:
            ratio = np.interp(until, t, signals["i"]) / prior
            row["current_ratio_at_deadline"] = ratio
            if ratio < rule["recover_current"] - 1e-12:
                row["status"] = "fail"
        if row["status"] == "fail":
            return row
        if trip["tripped"] is None or stopped:
            return unknown("missing trip status or interrupted run")
        outcome = row
    return outcome


def _response(t, signals, period, events, settings):
    """Engineering checks after the last matched disturbance."""
    if not events:
        return {"status": "inconclusive", "reason": "no matched disturbance"}
    event = max(events, key=lambda row: row["disturbance_end_s"])
    start = event["baseline_s"]
    end = event["disturbance_end_s"] + settings["hold_s"]
    if end > t[-1] + TIME_EPS:
        return {"status": "inconclusive", "reason": "incomplete post-disturbance recording"}
    differences = {}
    for key in settings["operating_point"]:
        initial, final = _cycle_mean(t, signals[key], period, np.array([start, end]))
        differences[key] = abs(final - initial)
    amplitudes = {}
    for key, span in settings["window_s"].items():
        left, right = np.searchsorted(t, [end - span, end], side="right")
        times = t[left:right]
        if len(times) < 3 or times[0] - period < t[0]:
            return {"status": "inconclusive", "reason": "insufficient response samples"}
        values = signals[key][left:right]
        if key == "i":
            trend = _cycle_mean(t, signals[key], period, times)
        else:
            trend = np.polyval(np.polyfit(times - end, values, 1), times - end)
        amplitudes[key] = math.sqrt(2) * np.std(values - trend)
    results = {}
    for name, measured in (("operating_point", differences), ("oscillation", amplitudes)):
        limits = settings[name]
        passed = all(value <= limits[key] for key, value in measured.items())
        results[name] = {"status": "pass" if passed else "fail", "measured": measured, "limit": limits}
    return {"start_s": start, "end_s": end, "status": _status(results.values()), "checks": results}


def evaluate(result: SimulationResult, *, unit: str, checks: Mapping[str, Limit],
             standards=(), settings=None) -> dict:
    """Check a completed run using a single set of terminal measurements."""
    base = result.params.unit(unit).base
    if not checks and not standards:
        raise ValueError("provide at least one grid-code check")
    trip = {field: result.summary.get(f"{unit}.{field}") for field in
            ("tripped", "trip_time", "trip_cause")}
    stopped = result.summary.get("stop_reason")
    try:
        t, signals = _terminal(result, unit, base)
    except ValueError as exc:
        missing = str(exc)
        rows = {name: {"status": "inconclusive", "reason": missing} for name in checks}
    else:
        missing = None
        rows = {name: _check(t, signals[limit.signal], 1 / base.f0, limit)
                for name, limit in checks.items()}
        if standards:
            try:
                stimuli = _stimuli(t, signals, base.f0, settings["measurement"])
            except ValueError as exc:
                missing = str(exc)
    report = {"unit": unit, **trip, "stop_reason": stopped,
              "checks": {name: {"limit": asdict(checks[name]), **row}
                         for name, row in rows.items()}}
    outcomes = list(rows.values())
    if standards:
        report["measurement"] = settings["measurement"]
        events = []
        report["standards"] = {}
        for profile in standards:
            results = {}
            for name, rule in profile["checks"].items():
                row = ({"status": "inconclusive", "reason": missing} if missing else
                       _screen(t, signals, stimuli, base.f0, settings["measurement"], rule, trip, stopped))
                if "start_s" in row:
                    events.append(row)
                results[name] = {"limit": rule, **row}
            report["standards"][profile["standard"]] = {
                **profile, "checks": results, "status": _status(results.values())}
        outcomes.extend(report["standards"].values())
        if "response" in settings:
            report["response"] = ({"status": "inconclusive", "reason": missing} if missing else
                                  _response(t, signals, 1 / base.f0, events, settings["response"]))
            outcomes.append(report["response"])
    status = _status(outcomes)
    if trip["tripped"]:
        status = "fail"
    elif status == "pass" and (trip["tripped"] is None or stopped):
        status = "inconclusive"
    return json_value({**report, "status": status})


_DEFAULTS = Path(__file__).with_name("grid_code_defaults.json")
_PROFILES = _DEFAULTS.parent.parent / "grid_code"


def _profile_paths(selections):
    for name in selections:
        if name is None or name == "all":
            yield _DEFAULTS
            if name == "all":
                yield from sorted(_PROFILES.glob("*.json"))
            continue
        path = Path(name if name.endswith(".json") else name + ".json")
        if not path.exists() and name == Path(name).name:
            path = _DEFAULTS if path.name == _DEFAULTS.name else _PROFILES / path.name
        yield path


def grid_code(params: Params, *selections, unit: str | None = None,
              checks: Mapping[str, dict] | None = None) -> Report:
    """Combine requested profiles into one evaluation of one converter."""
    profiles = [report_settings(path) for path in dict.fromkeys(_profile_paths(selections))]
    if checks is not None:
        profiles.append({"checks": checks})
    custom, standards, settings = {}, {}, {}
    for profile in profiles:
        if "unit" in profile:
            if unit is not None and unit != profile["unit"]:
                raise ValueError("select one unit per grid-code report")
            unit = profile.pop("unit")
            if not profile:
                continue
        entries = profile.get("checks")
        if not isinstance(entries, dict) or not entries:
            raise ValueError("provide a nonempty checks object")
        if "standard" in profile:
            name = profile["standard"]
            if name in standards:
                raise ValueError(f"duplicate standard {name!r}")
            standards[name] = profile
        else:
            overlap = custom.keys() & entries.keys()
            if overlap:
                raise ValueError(f"duplicate checks: {sorted(overlap)}")
            custom.update(entries)
            settings.update({k: profile[k] for k in ("measurement", "response") if k in profile})
    if not custom and not standards:
        custom = report_settings(_DEFAULTS)["checks"]
    limits = {name: Limit(**options) for name, options in custom.items()}
    if standards and "measurement" not in settings:
        settings["measurement"] = report_settings(_DEFAULTS)["measurement"]
    if unit is not None and (not isinstance(unit, str) or not unit):
        raise ValueError("provide a unit name")
    params.unit(unit).base.require("v_ll_rms", "f0", where=unit)
    if unit is None:
        unit = next(iter(params.units))
    return Report(lambda result: evaluate(result, unit=unit, checks=limits,
                                          standards=standards.values(), settings=settings), signals=True)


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
