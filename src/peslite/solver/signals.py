"""Deterministic and accepted-history scalar signals on the simulation time axis."""

from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field
from typing import Any

from .model import ConfigError
from .timing import TIME_EPS


class DelayHistory:
    """Piecewise-linear history over one fixed delay.

    Values are committed only after a solver step is accepted. Checkpoints make the same history
    safe for rejected steps and event-location retries. Samples older than the interpolation
    bracket of the next delayed read are discarded.
    """

    def __init__(self, delay: float, initial: complex | float) -> None:
        if not math.isfinite(delay) or delay <= 0.0:
            raise ValueError(f"delay must be finite and > 0, got {delay}")
        self.delay = float(delay)
        self.initial = initial
        self.times: list[float] = []
        self.values: list[complex | float] = []

    def __call__(self, t: float) -> complex | float:
        """Return the linearly interpolated value at ``t``."""
        if not self.times or t < self.times[0]:
            return self.initial
        after = bisect_right(self.times, t)
        if after == len(self.times):
            return self.values[-1]
        before = after - 1
        t0, t1 = self.times[before], self.times[after]
        fraction = (t - t0) / (t1 - t0)
        return self.values[before] + fraction * (self.values[after] - self.values[before])

    def accept(self, t: float, value: complex | float) -> None:
        """Commit one chronological sample, replacing a sample at the same instant."""
        if self.times and t < self.times[-1] - TIME_EPS:
            raise RuntimeError("delay-history samples must be chronological")
        if self.times and abs(t - self.times[-1]) <= TIME_EPS:
            self.times[-1] = float(t)
            self.values[-1] = value
        else:
            self.times.append(float(t))
            self.values.append(value)
        cutoff = t - self.delay
        while len(self.times) > 2 and self.times[1] < cutoff - TIME_EPS:
            del self.times[0]
            del self.values[0]

    def derivative(self, t: float) -> complex | float:
        """Return the slope of the committed interpolation at ``t``.

        At a committed knot the left slope is used, so a method-of-steps evaluation never reads
        an uncommitted value beyond the current history boundary.
        """
        if len(self.times) < 2 or not self.times[0] < t <= self.times[-1]:
            return 0.0
        after = bisect_left(self.times, t)
        before = after - 1
        return ((self.values[after] - self.values[before])
                / (self.times[after] - self.times[before]))

    def checkpoint(self) -> tuple[tuple[float, ...], tuple[complex | float, ...]]:
        """Return a restorable immutable snapshot."""
        return tuple(self.times), tuple(self.values)

    def restore(self, checkpoint: tuple[tuple[float, ...], tuple[complex | float, ...]]) -> None:
        """Restore a snapshot made by :meth:`checkpoint`."""
        times, values = checkpoint
        self.times[:] = times
        self.values[:] = values

    def integral_squared(self, stop: float) -> float:
        """Integrate ``abs(value)**2`` over ``[stop - delay, stop]``.

        The history is linear between samples, so each segment is integrated analytically.
        """
        start = stop - self.delay
        knots = [start]
        knots.extend(t for t in self.times if start < t < stop)
        knots.append(stop)
        total = 0.0
        for t0, t1 in zip(knots, knots[1:]):
            a, b = self(t0), self(t1)
            cross = (a * complex(b).conjugate()).real
            total += (t1 - t0) * (abs(a) ** 2 + abs(b) ** 2 + cross) / 3.0
        return total


@dataclass(frozen=True)
class AcceptedSignal:
    """A record field committed to a history after each accepted physical state."""

    history: DelayHistory
    record: Any
    field: str

    def value(self) -> complex | float:
        return getattr(self.record, self.field)


@dataclass(frozen=True)
class DelayedSignal:
    """A scaled delayed-history source shared by Python and native equation lowering."""

    history: DelayHistory
    scale: complex | float = 1.0

    def __call__(self, t: float) -> complex | float:
        return self.scale * self.history(t - self.history.delay)

    def derivative(self, t: float) -> complex | float:
        """Return the derivative of the delayed committed interpolation."""
        return self.scale * self.history.derivative(t - self.history.delay)


def _finite_sequence(values: Any, name: str) -> tuple[float, ...]:
    if isinstance(values, (str, bytes)):
        raise ConfigError(f"{name} must be a sequence of finite numbers")
    try:
        items = tuple(values)
    except (TypeError, ValueError):
        raise ConfigError(f"{name} must be a sequence of finite numbers") from None
    if any(isinstance(value, bool) for value in items):
        raise ConfigError(f"{name} must be a sequence of finite numbers")
    try:
        result = tuple(float(value) for value in items)
    except (TypeError, ValueError):
        raise ConfigError(f"{name} must be a sequence of finite numbers") from None
    if not result or not all(math.isfinite(value) for value in result):
        raise ConfigError(f"{name} must be a nonempty sequence of finite numbers")
    return result


def _quadratic_roots(a: float, b: float, c: float) -> tuple[float, ...]:
    """Return the finite real roots of ``a*x**2 + b*x + c``."""
    scale = max(abs(a), abs(b), abs(c), 1.0)
    if abs(a) <= math.ulp(scale):
        return () if abs(b) <= math.ulp(scale) else (-c / b,)
    discriminant = b * b - 4.0 * a * c
    tolerance = 8.0 * math.ulp(max(b * b, abs(4.0 * a * c), 1.0))
    if discriminant < -tolerance:
        return ()
    root = math.sqrt(max(0.0, discriminant))
    q = -0.5 * (b + math.copysign(root, b))
    return (q / a, c / q) if q else (-b / (2.0 * a),)


@dataclass(frozen=True)
class TableSignal:
    """A scalar signal defined on absolute simulation time.

    Linear and zero-order interpolation need no numerical package. Cubic and PCHIP interpolation
    use SciPy once during construction and retain only their piecewise-polynomial coefficients.
    """

    time: tuple[float, ...]
    value: tuple[float, ...]
    repeat: bool = False
    interpolation: str = "linear"
    extrapolation: str = "hold"
    type: str = "table"
    _coefficients: tuple[tuple[float, ...], ...] = field(
        init=False, default=(), repr=False, compare=False,
    )
    _left_slope: float = field(init=False, default=0.0, repr=False, compare=False)
    _right_slope: float = field(init=False, default=0.0, repr=False, compare=False)

    def __post_init__(self) -> None:
        time = _finite_sequence(self.time, "time")
        value = _finite_sequence(self.value, "value")
        if len(time) != len(value):
            raise ConfigError("time and value must have the same length")
        if any(right <= left for left, right in zip(time, time[1:])):
            raise ConfigError("time must be strictly increasing")
        if self.type != "table":
            raise ConfigError("type must be 'table'")
        if not isinstance(self.repeat, bool):
            raise ConfigError("repeat must be true or false")
        if self.interpolation not in ("zero_order_hold", "linear", "cubic", "pchip"):
            raise ConfigError(
                "interpolation must be 'zero_order_hold', 'linear', 'cubic' or 'pchip'"
            )
        if self.extrapolation not in ("hold", "zero", "linear", "error"):
            raise ConfigError("extrapolation must be 'hold', 'zero', 'linear' or 'error'")
        if self.repeat and len(time) < 2:
            raise ConfigError("repeat requires at least two time points")
        if self.interpolation == "cubic" and len(time) < 3:
            raise ConfigError("cubic interpolation requires at least three time points")
        if self.interpolation == "pchip" and len(time) < 2:
            raise ConfigError("PCHIP interpolation requires at least two time points")

        object.__setattr__(self, "time", time)
        object.__setattr__(self, "value", value)
        if len(time) == 1:
            return

        if self.interpolation in ("cubic", "pchip"):
            try:
                from scipy.interpolate import CubicSpline, PchipInterpolator
            except ImportError as exc:  # pragma: no cover - SciPy is a core dependency
                raise ConfigError(
                    f"{self.interpolation} interpolation requires SciPy"
                ) from exc
            polynomial = (CubicSpline(time, value, extrapolate=False)
                          if self.interpolation == "cubic"
                          else PchipInterpolator(time, value, extrapolate=False))
            coefficients = tuple(
                tuple(float(item) for item in polynomial.c[:, index])
                for index in range(len(time) - 1)
            )
            left_slope = float(polynomial(time[0], 1))
            right_slope = float(polynomial(time[-1], 1))
        else:
            slopes = tuple(
                (right - left) / (t_right - t_left)
                for t_left, t_right, left, right in zip(time, time[1:], value, value[1:])
            )
            coefficients = tuple((slope, left) for slope, left in zip(slopes, value))
            left_slope, right_slope = slopes[0], slopes[-1]
        object.__setattr__(self, "_coefficients", coefficients)
        object.__setattr__(self, "_left_slope", left_slope)
        object.__setattr__(self, "_right_slope", right_slope)

    def _aligned_position(self, t: float) -> tuple[float, int]:
        """Return an interval position after applying the event-grid time tolerance."""
        position = bisect_right(self.time, t)
        if position < len(self.time) and self.time[position] - t < TIME_EPS:
            return self.time[position], position + 1
        if position and t - self.time[position - 1] < TIME_EPS:
            return self.time[position - 1], position
        return t, position

    def _outside(self, t: float, *, left: bool) -> float:
        if self.extrapolation == "hold":
            return self.value[0 if left else -1]
        if self.extrapolation == "zero":
            return 0.0
        if self.extrapolation == "linear":
            edge = 0 if left else -1
            slope = self._left_slope if left else self._right_slope
            return self.value[edge] + slope * (t - self.time[edge])
        side = "before" if left else "after"
        raise ValueError(f"time {t:.12g} is {side} the table interval")

    def _piece_values(self, start: float, stop: float) -> list[float]:
        """Extrema candidates from table pieces intersecting one in-table interval."""
        if start > stop:
            return []
        values = [self(start), self(stop)]
        for index, (left, right) in enumerate(zip(self.time, self.time[1:])):
            low, high = max(start, left), min(stop, right)
            if low > high:
                continue
            if self.interpolation == "zero_order_hold":
                if low < high:
                    values.append(self.value[index])
                if high == right:
                    values.append(self.value[index + 1])
                continue
            values.extend((self(low), self(high)))
            if high == right:
                values.append(self.value[index + 1])
            if self.interpolation in ("cubic", "pchip"):
                cubic, square, slope = self._coefficients[index][:3]
                for position in _quadratic_roots(3.0 * cubic, 2.0 * square, slope):
                    if low - left < position < high - left:
                        result = 0.0
                        for coefficient in self._coefficients[index]:
                            result = result * position + coefficient
                        values.append(result)
        return values

    def bounds(self, start: float, stop: float) -> tuple[float, float]:
        """Return tight lower and upper bounds on the closed interval ``[start, stop]``."""
        start, stop = float(start), float(stop)
        if not math.isfinite(start) or not math.isfinite(stop) or start > stop:
            raise ValueError("signal bounds require finite start <= stop")
        first, last = self.time[0], self.time[-1]
        if self.extrapolation == "error" and (start < first or (not self.repeat and stop > last)):
            self(start if start < first else stop)

        values: list[float] = []
        before_stop = min(stop, first)
        if start < first:
            values.extend((self._outside(start, left=True),
                           self._outside(before_stop, left=True)))
        inside_start = max(start, first)
        if inside_start <= stop:
            if not self.repeat:
                inside_stop = min(stop, last)
                if inside_start <= inside_stop:
                    values.extend(self._piece_values(inside_start, inside_stop))
                if stop > last:
                    values.extend((self._outside(max(start, last), left=False),
                                   self._outside(stop, left=False)))
            else:
                period = last - first
                duration = stop - inside_start
                if duration >= period:
                    values.extend(self._piece_values(first, last))
                else:
                    phase_start = first + math.fmod(inside_start - first, period)
                    phase_stop = phase_start + duration
                    if phase_stop <= last:
                        values.extend(self._piece_values(phase_start, phase_stop))
                    else:
                        values.extend(self._piece_values(phase_start, last))
                        values.extend(self._piece_values(first, first + phase_stop - last))
        if not values:  # a one-point interval at the first table time
            values.append(self(start))
        return min(values), max(values)

    def __call__(self, t: float) -> float:
        """Evaluate the table at absolute time ``t``."""
        t = float(t)
        if not math.isfinite(t):
            raise ValueError("signal time must be finite")
        t, position = self._aligned_position(t)
        first, last = self.time[0], self.time[-1]
        if t < first:
            return self._outside(t, left=True)
        if t > last or (self.repeat and t == last):
            if not self.repeat:
                return self._outside(t, left=False)
            t, position = self._aligned_position(
                first + math.fmod(t - first, last - first)
            )
        if len(self.time) == 1 or t == last:
            return self.value[-1]
        index = position - 1
        if self.interpolation == "zero_order_hold":
            return self.value[index]
        x = t - self.time[index]
        result = 0.0
        for coefficient in self._coefficients[index]:
            result = result * x + coefficient
        return result



__all__ = ["TableSignal", "DelayHistory", "AcceptedSignal", "DelayedSignal"]
