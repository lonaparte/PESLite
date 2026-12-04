"""Parameter-specialised standalone C++17 simulator backend.

The backend emits one translation unit.  The resolved configuration, state layout, connection
plan and schedules are embedded in that unit; the generated executable needs only the C++17
standard library and never calls Python.
"""

from __future__ import annotations

import copy
import hashlib
import inspect
import itertools
import json
import math
import numbers
import os
import platform
import re
import shlex
import shutil
import subprocess
import tempfile
import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, fields, is_dataclass, replace
from functools import cache, cached_property, partial
from importlib import import_module
from pathlib import Path
from string import Template
from types import SimpleNamespace
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

import numpy as np

from ..defaults import (DEFAULT_COMMUTATION_LOCATOR_ITERATIONS,
                        DEFAULT_COMMUTATION_MAX_TRANSITIONS)
from ..components.passive import SeriesRLC
from ..components.source import ACVoltageSource
from ..components.pwm import (_EPS, _SNAP, CarrierComparison, SynchronousCarrier, PhaseClock,
                               PhaseShiftModulator, ZOH)
from ..components.pwm import PHASE_SHIFT_MODES
from ..control.blocks import OutputLimit
from ..control.controller import GraphController, VSCController
from ..solver.energy import Port, re_product
from ..solver.signals import DelayedSignal
from ..solver.integrators import (DormandPrince45, FixedStepSolver, ImplicitSolver, TABLEAUS,
                                  _JACOBIAN_STEP, _MAX_SPLITS, _NEWTON_ITERATIONS,
                                  _NEWTON_SCALE, _STABILITY_HALF_DISK, _TABLEAUX, _THETA_MAX)
from ..solver.model import _dependency_plan, _record_fields, commutation_tolerance
from ..solver.netlist import (Element as NetlistElement, Mode, Netlist, Topology,
                              _Degenerate, _FLOAT_RTOL, _MARGIN_RTOL, _MAX_PATTERNS,
                              _Symbolic, _SymbolicFactors, _constant, _symbolic_solve,
                              _symbolic_source)
from ..solver.timing import TIME_EPS
from ..solver.commutation import Commutation
from .elements import (_BoundValue, _NETWORK_DECLARATION, _mode_decomposition,
                       compile_network, unit_type)
from ..control.protection import ProtectionStats
from .syntax import (ConfigError, PARAMETER_DOMAINS, UnitParams,
                     _PARAMETER_RECORDER, _event_assignments,
                     _native_text, _written_out, connection_defaults, dumps,
                     parameter_leaves)
from .exporter import ExportResult, _exporter, _signal_names
from .system import Plant, _source_scenario

__all__ = []


_ZERO_COEFFICIENTS: ContextVar[dict | None] = ContextVar("peslite_cpp_zero_coefficients", default=None)
_CONDITIONAL_DEPENDENCIES: ContextVar[tuple | None] = ContextVar(
    "peslite_cpp_conditional_dependencies", default=None)
_SCALAR_TERMS: ContextVar[tuple | None] = ContextVar("peslite_cpp_scalar_terms", default=None)
_UNSET = object()
# Keep generated expression nesting below the default depth accepted by common C++ compilers.
_TERM_BRACKETS = 128
_TRACE_WORK_BUDGET = (1 << 13) - 1  # bound work instead of the depth of a narrow equation

_CSV_STREAM = r'''class CsvStream {
public:
    CsvStream() = default;
    explicit CsvStream(const std::filesystem::path& path) { open(path); }
    CsvStream(const CsvStream&) = delete;
    CsvStream& operator=(const CsvStream&) = delete;
    ~CsvStream() { flush(); }

    void open(const std::filesystem::path& path) {
        file_.open(path, std::ios::out | std::ios::binary);
        buffer_.reserve(capacity);
    }
    explicit operator bool() const { return static_cast<bool>(file_); }
    bool operator!() const { return !file_; }
    void precision(int digits) { precision_ = digits; }
    void flush() {
        if (!buffer_.empty()) {
            file_.write(buffer_.data(), static_cast<std::streamsize>(buffer_.size()));
            buffer_.clear();
        }
        file_.flush();
    }
    CsvStream& operator<<(double value) {
        char text[64];
#if defined(__cpp_lib_to_chars) && __cpp_lib_to_chars >= 201611L
        const auto result = std::to_chars(
            text, text + sizeof text, value, std::chars_format::general, precision_);
        if (result.ec != std::errc{}) throw std::runtime_error("cannot format CSV value");
        append(text, static_cast<std::size_t>(result.ptr - text));
#else
        const int length = std::snprintf(text, sizeof text, "%.*g", precision_, value);
        if (length < 0 || static_cast<std::size_t>(length) >= sizeof text)
            throw std::runtime_error("cannot format CSV value");
        append(text, static_cast<std::size_t>(length));
#endif
        return *this;
    }
    CsvStream& operator<<(float value) { return *this << static_cast<double>(value); }
    CsvStream& operator<<(bool value) { return *this << (value ? '1' : '0'); }
    CsvStream& operator<<(char value) { buffer_.push_back(value); spill(); return *this; }
    CsvStream& operator<<(const char* text) {
        append(text, std::char_traits<char>::length(text));
        return *this;
    }
    CsvStream& operator<<(std::string_view text) { append(text.data(), text.size()); return *this; }
    CsvStream& operator<<(const std::string& text) { append(text.data(), text.size()); return *this; }
    template <class T, std::enable_if_t<std::is_integral_v<T>
                                        && !std::is_same_v<T, bool>
                                        && !std::is_same_v<T, char>, int> = 0>
    CsvStream& operator<<(T value) {
        char text[32];
        const auto result = std::to_chars(text, text + sizeof text, value);
        if (result.ec != std::errc{}) throw std::runtime_error("cannot format CSV value");
        append(text, static_cast<std::size_t>(result.ptr - text));
        return *this;
    }

private:
    static constexpr std::size_t capacity = std::size_t{1} << 16;
    void append(const char* text, std::size_t size) { buffer_.append(text, size); spill(); }
    void spill() {
        if (buffer_.size() >= capacity) {
            file_.write(buffer_.data(), static_cast<std::streamsize>(buffer_.size()));
            buffer_.clear();
        }
    }
    std::ofstream file_;
    std::string buffer_;
    int precision_ = 6;
};'''

_MOVING_WINDOW = r'''template <std::size_t N> struct MovingWindow {
    std::array<double, N> buf{};
    std::size_t index = 0, count = 0;
    double push(double value) {
        const double old = count == N ? buf[index] : 0.0;
        buf[index] = value;
        index = (index + 1) % N;
        count = std::min(N, count + 1);
        return old;
    }
};'''

_DENSE_SOLVER = r'''struct DenseFactor {
    std::size_t n = 0;
    std::vector<double> lu;
    std::vector<std::size_t> pivots;
};

inline DenseFactor dense_factor(std::vector<double> matrix, std::size_t n) {
    DenseFactor factor{n, std::move(matrix), std::vector<std::size_t>(n)};
    for (std::size_t column = 0; column < n; ++column) {
        std::size_t pivot = column;
        for (std::size_t row = column + 1; row < n; ++row)
            if (std::abs(factor.lu[row * n + column])
                    > std::abs(factor.lu[pivot * n + column])) pivot = row;
        factor.pivots[column] = pivot;
        if (!(std::abs(factor.lu[pivot * n + column])
                > std::numeric_limits<double>::epsilon()))
            throw std::runtime_error("singular dense linear system");
        if (pivot != column)
            for (std::size_t entry = 0; entry < n; ++entry)
                std::swap(factor.lu[column * n + entry], factor.lu[pivot * n + entry]);
        const double diagonal = factor.lu[column * n + column];
        for (std::size_t row = column + 1; row < n; ++row) {
            const double multiplier = factor.lu[row * n + column] /= diagonal;
            for (std::size_t entry = column + 1; entry < n; ++entry)
                factor.lu[row * n + entry] -= multiplier * factor.lu[column * n + entry];
        }
    }
    return factor;
}

template <class Values>
inline void dense_solve(const DenseFactor& factor, Values& value) {
    const std::size_t n = factor.n;
    for (std::size_t column = 0; column < n; ++column)
        if (factor.pivots[column] != column)
            std::swap(value[column], value[factor.pivots[column]]);
    for (std::size_t column = 0; column < n; ++column)
        for (std::size_t row = column + 1; row < n; ++row)
            value[row] -= factor.lu[row * n + column] * value[column];
    for (std::size_t row = n; row-- > 0;) {
        for (std::size_t column = row + 1; column < n; ++column)
            value[row] -= factor.lu[row * n + column] * value[column];
        value[row] /= factor.lu[row * n + row];
    }
}'''

_CONTROL_MATH = r'''inline double smoothstep(double x) noexcept {
    x = std::clamp(x, 0.0, 1.0);
    return x * x * (3.0 - 2.0 * x);
}

inline Complex abc_to_complex(double a, double b, double c) noexcept {
    constexpr double root3_2 = 0.866025403784438646763723170752936;
    return (2.0 / 3.0) * Complex{a - 0.5 * (b + c), root3_2 * (b - c)};
}

inline std::array<double, 3> phases(Complex value) noexcept {
    constexpr double root3_2 = 0.866025403784438646763723170752936;
    return {std::real(value), -0.5 * std::real(value) + root3_2 * std::imag(value),
            -0.5 * std::real(value) - root3_2 * std::imag(value)};
}'''


def _specialized_zero(value):
    coefficients = _ZERO_COEFFICIENTS.get()
    if (coefficients is not None and isinstance(value, _InitializationExpression)
            and value.default == 0.0):
        coefficients[value.code] = value
        return True
    return False


_INLINE_ATTRIBUTES = r'''
#if defined(_MSC_VER)
#define PESLITE_FORCEINLINE __forceinline
#define PESLITE_INLINE_LAMBDA
#elif defined(__GNUC__) || defined(__clang__)
#define PESLITE_FORCEINLINE inline __attribute__((always_inline))
#define PESLITE_INLINE_LAMBDA __attribute__((always_inline))
#else
#define PESLITE_FORCEINLINE inline
#define PESLITE_INLINE_LAMBDA
#endif
'''

_ALGEBRAIC_SOLVER = _INLINE_ATTRIBUTES + r'''
template <typename Value, typename Sweep>
PESLITE_FORCEINLINE void solve_algebraic(Sweep sweep, Value& current, Value& inverse, bool& has_inverse,
                            int iterations, double rtol, double atol, double step_limit,
                            const char* error) {
    auto finite = [](Value x) {
        return std::isfinite(std::real(x)) && std::isfinite(std::imag(x));
    };
    auto close = [&](Value a, Value b) {
        return std::abs(a - b) <= atol + rtol * std::max({1.0, std::abs(a), std::abs(b)});
    };
    Value x0 = current, y0 = sweep(x0), r0 = y0 - x0;
    if (close(y0, x0)) {
        if (has_inverse) {
            const Value corrected = x0 - inverse * r0;
            if (finite(corrected)
                    && std::abs(corrected - x0) <= step_limit * std::max({1.0, std::abs(x0), std::abs(y0)}))
                sweep(corrected);
        }
        return;
    }
    Value x1 = has_inverse ? x0 - inverse * r0 : y0;
    if (!finite(x1) || std::abs(x1 - x0) > step_limit * std::max({1.0, std::abs(x0), std::abs(y0)}))
        x1 = y0;
    for (int iteration = 0; iteration < iterations - 1; ++iteration) {
        const Value y1 = sweep(x1), r1 = y1 - x1, denominator = r1 - r0;
        if (denominator != Value{}) {
            const Value estimate = (x1 - x0) / denominator;
            if (finite(estimate)) { inverse = estimate; has_inverse = true; }
        }
        if (close(y1, x1)) {
            const Value corrected = has_inverse ? x1 - inverse * r1 : x1;
            if (finite(corrected)
                    && std::abs(corrected - x1) <= step_limit * std::max({1.0, std::abs(x1), std::abs(y1)}))
                sweep(corrected);
            return;
        }
        Value x2 = has_inverse ? x1 - inverse * r1 : y1;
        if (!finite(x2) || std::abs(x2 - x1) > step_limit * std::max({1.0, std::abs(x1), std::abs(y1)}))
            x2 = y1;
        x0 = x1; r0 = r1; x1 = x2;
    }
    throw std::runtime_error(error);
}
'''


_DELAY_HISTORY = r'''inline double history_norm(double value) { return value * value; }
inline double history_norm(Complex value) { return std::norm(value); }
inline double history_cross(double left, double right) { return left * right; }
inline double history_cross(Complex left, Complex right) {
    return std::real(left * std::conj(right));
}

template <class Value> class DelayHistory {
public:
    struct Snapshot {
        std::vector<double> times;
        std::vector<Value> values;
    };

    DelayHistory(double interval, Value initial_value)
        : delay(interval), initial(initial_value) {}

    Value value(double t) const {
        if (times.empty() || t < times.front()) return initial;
        const auto found = std::upper_bound(times.begin(), times.end(), t);
        if (found == times.end()) return values.back();
        const std::size_t after = static_cast<std::size_t>(found - times.begin());
        const std::size_t before = after - 1;
        const double fraction = (t - times[before]) / (times[after] - times[before]);
        return values[before] + fraction * (values[after] - values[before]);
    }

    Value derivative(double t) const {
        if (times.size() < 2 || !(times.front() < t && t <= times.back())) return Value{};
        const auto found = std::lower_bound(times.begin(), times.end(), t);
        const std::size_t after = static_cast<std::size_t>(found - times.begin());
        const std::size_t before = after - 1;
        return (values[after] - values[before]) / (times[after] - times[before]);
    }

    void accept(double t, Value value) {
        if (!times.empty() && t < times.back() - time_eps)
            throw std::runtime_error("delay-history samples must be chronological");
        if (!times.empty() && std::abs(t - times.back()) <= time_eps) {
            times.back() = t;
            values.back() = value;
        }
        else { times.push_back(t); values.push_back(value); }
        const double cutoff = t - delay;
        while (times.size() > 2 && times[1] < cutoff - time_eps) {
            times.erase(times.begin());
            values.erase(values.begin());
        }
    }

    double integral_squared(double stop) const {
        const double start = stop - delay;
        std::vector<double> knots{start};
        for (const double t : times) if (start < t && t < stop) knots.push_back(t);
        knots.push_back(stop);
        double total = 0.0;
        for (std::size_t index = 1; index < knots.size(); ++index) {
            const double t0 = knots[index - 1], t1 = knots[index];
            const Value a = value(t0), b = value(t1);
            total += (t1 - t0) * (
                history_norm(a) + history_norm(b) + history_cross(a, b)
            ) / 3.0;
        }
        return total;
    }

    Snapshot checkpoint() const { return {times, values}; }
    void restore(const Snapshot& snapshot) {
        times = snapshot.times;
        values = snapshot.values;
    }

private:
    double delay;
    Value initial;
    std::vector<double> times;
    std::vector<Value> values;
};
'''


_CONDUCTION_KERNEL = r'''
    class Commutation {
        Simulator& sim;
        static constexpr std::size_t commutation_count = @@COMMUTATIONS@@;
        using Guards = std::array<bool, @@CURRENTS@@>;

        static double tolerance(double t) { return @@TOLERANCE@@; }

        void raw_advance(double begin, double end, const State& initial,
                         const HistoryCheckpoint& history) {
            sim.y = initial;
            sim.history_restore(history);
            double at = begin;
            @@RAW_ADVANCE@@
        }

        double margin(double t, const State& state, const Guards& guarded) {
            sim.y = state;
            if constexpr (commutation_count != 0) sim.sync(t);
            double value = std::numeric_limits<double>::infinity();
            for (std::size_t k = 0; k < commutation_count; ++k)
                value = std::min(value, sim.commutation_margin(k, t));
            @@CURRENT_MARGINS@@
            return value;
        }

        double next_time() {
            double next = std::numeric_limits<double>::infinity();
            for (std::size_t k = 0; k < commutation_count; ++k)
                next = std::min(next, sim.commutation_next(k));
            return next;
        }

    public:
        explicit Commutation(Simulator& owner) : sim(owner) {}

        void synchronize(double t) {
            if constexpr (commutation_count == 0) return;
            for (int iteration = 0; iteration < @@MAX_COMMUTATIONS@@; ++iteration) {
                sim.sync(t);
                std::array<bool, commutation_count> pending{};
                bool any = false;
                for (std::size_t k = 0; k < commutation_count; ++k) {
                    pending[k] = sim.commutation_margin(k, t) < 0.0
                              || sim.commutation_next(k) <= t + tolerance(t);
                    any = any || pending[k];
                }
                if (!any) return;
                for (std::size_t k = 0; k < commutation_count; ++k) {
                    if (!pending[k]) continue;
                    sim.sync(t);
                    if (sim.commutation_next(k) <= t + tolerance(t)
                            || sim.commutation_margin(k, t) < 0.0)
                        sim.commutate(k, t);
                }
            }
            throw std::runtime_error("commutations cannot settle without time advancing");
        }

        void advance(double& t, double target) {
            synchronize(t);
            sim.accept_history(t);
            int stalled = 0;
            while (t < target - tolerance(target)) {
                const double begin = t;
                const double scheduled = next_time();
                double end = std::min({target, begin + (@@PROBE@@), scheduled});
                const State initial = sim.y;
                const auto initial_history = sim.history_checkpoint();
                const Guards guarded{{@@GUARDS@@}};
                raw_advance(begin, end, initial, initial_history);
                State trial = sim.y;
                auto trial_history = sim.history_checkpoint();
                double upper_margin = margin(end, trial, guarded);
                if (upper_margin < 0.0) {
                    double lower = begin, upper = end;
                    double lower_margin = margin(begin, initial, guarded);
                    bool bisect_next = false;
                    for (int iteration = 0; iteration < @@LOCATOR_ITERATIONS@@; ++iteration) {
                        const double resolution = tolerance(upper), width = upper - lower;
                        if (width <= resolution) break;
                        double middle = lower + 0.5 * width;
                        bool interpolated = false;
                        if (!bisect_next && lower_margin > 0.0 && upper_margin < 0.0) {
                            const double candidate = std::max(lower + resolution, std::min(
                                lower + width * lower_margin / (lower_margin - upper_margin),
                                upper - resolution));
                            if (lower < candidate && candidate < upper) {
                                middle = candidate; interpolated = true;
                            }
                        }
                        bisect_next = interpolated;
                        raw_advance(begin, middle, initial, initial_history);
                        double value = margin(middle, sim.y, guarded);
                        const bool invalid = value < 0.0;
                        if (invalid) {
                            upper = middle; upper_margin = value; trial = sim.y;
                            trial_history = sim.history_checkpoint();
                        }
                        else { lower = middle; lower_margin = value; }
                        if (interpolated) {
                            const double adjacent = middle + (invalid ? -resolution : resolution);
                            if (lower < adjacent && adjacent < upper) {
                                raw_advance(begin, adjacent, initial, initial_history);
                                value = margin(adjacent, sim.y, guarded);
                                if (value < 0.0) {
                                    upper = adjacent; upper_margin = value; trial = sim.y;
                                    trial_history = sim.history_checkpoint();
                                }
                                else { lower = adjacent; lower_margin = value; }
                            }
                        }
                    }
                    end = upper;
                    @@CLAMP_CURRENTS@@
                }
                sim.y = trial;
                sim.history_restore(trial_history);
                if (upper_margin < 0.0 || scheduled <= end) {
                    synchronize(end);
                    sim.accept_history(end);
                }
                if (end == target) { @@PROJECT@@ t = target; return; }
                stalled = end - begin <= tolerance(begin) ? stalled + 1 : 0;
                if (stalled >= @@MAX_COMMUTATIONS@@)
                    throw std::runtime_error("conduction events cannot advance time");
                t = end;
            }
            @@PROJECT@@
            t = target;
        }
    };
'''


def _number(value: float) -> str:
    """A finite C++ double literal preserving the Python value."""
    if _specialized_zero(value):
        return "0.0"
    if isinstance(value, _InitializationExpression):
        return value.runtime.cached(value).code
    if isinstance(value, _Expression):
        return value.code
    value = float(value)
    if not math.isfinite(value):
        if math.isnan(value):
            return "std::numeric_limits<double>::quiet_NaN()"
        return ("-" if value < 0.0 else "") + "std::numeric_limits<double>::infinity()"
    text = repr(value)
    return text if any(ch in text for ch in ".eE") else text + ".0"


def _cpp_string(value: str) -> str:
    return json.dumps(str(value), ensure_ascii=True)


def _identifier(value: str) -> str:
    value = re.sub(r"\W", "_", value)
    if not value or value[0].isdigit():
        value = "_" + value
    return value


def _uses_implementation(obj: Any, implementation: type, *operations: str) -> bool:
    """Check only replaced execution paths and the implementation methods they reference."""
    if not isinstance(obj, implementation):
        return False
    pending = list(operations or ("__call__",))
    checked = set()
    while pending:
        name = pending.pop()
        if name in checked:
            continue
        checked.add(name)
        expected = inspect.getattr_static(implementation, name, None)
        # Special methods use Python's type-level lookup, ordinary methods use the instance.
        actual = inspect.getattr_static(type(obj) if name.startswith("__") else obj, name, None)
        if getattr(actual, "__func__", actual) is not getattr(expected, "__func__", expected):
            return False
        function = expected.fget if isinstance(expected, property) else getattr(expected, "__func__", expected)
        codes = [function.__code__] if hasattr(function, "__code__") else []
        while codes:
            code = codes.pop()
            for field in code.co_names:
                member = inspect.getattr_static(implementation, field, None)
                if callable(member) or isinstance(member, (property, staticmethod, classmethod)):
                    pending.append(field)
            codes.extend(value for value in code.co_consts if inspect.iscode(value))
    return True


def _sequence_like(record: Any, values: Iterable[Any]) -> Any:
    """Rebuild a list, tuple or named tuple without losing its declared layout."""
    values = tuple(values)
    return type(record)(*values) if hasattr(type(record), "_fields") else type(record)(values)


@cache
def _constructor_parameters(cls: type) -> frozenset[str]:
    """Names accepted by a class or any inherited constructor implementation."""
    return frozenset(
        name
        for base in cls.__mro__
        if (constructor := vars(base).get("__init__")) is not None
        for name in inspect.signature(constructor).parameters
    )


def _complex(value: complex) -> str:
    if isinstance(value, _Expression):
        return value.code
    value = complex(value)
    return f"Complex{{{_number(value.real)}, {_number(value.imag)}}}"


def _literal(value: Any) -> str:
    if isinstance(value, complex):
        return _complex(value)
    if isinstance(value, bool):
        return "true" if value else "false"
    return _number(value)


_CPP_TYPES = {"bool": "bool", "complex": "Complex", "real": "double"}  # by ``_Expression`` kind


def _weighted_sum(weights, names) -> str:
    """Unroll a shared RK coefficient row; no coefficient lookup reaches the executable."""
    return " + ".join(name if weight == 1.0 else f"{_number(weight)} * {name}"
                      for weight, name in zip(weights, names) if weight) or "0.0"


def _assign_values(prefix, assignments):
    """Evaluate a simultaneous state update before writing any of its destinations."""
    assignments = tuple(assignments)
    temporary = tuple(f"{prefix}_{index}" for index in range(len(assignments)))
    return ([f"const auto {name} = {value.code};"
             for name, (_target, value) in zip(temporary, assignments)]
            + [f"{target} = {name};" for (target, _value), name in zip(assignments, temporary)])


def _fixed_step(method: str, accepted: str = "") -> str:
    c, a, b = TABLEAUS[method]
    names = tuple(f"k{index}" for index in range(len(c)))
    storage = (*names, "x") if len(c) > 1 else names
    lines = ["    inline void step(double& t, double h) {",
             "        State " + ", ".join(storage) + ";",
             f"        rhs(t, y, {names[0]});"]
    for index in range(1, len(c)):
        lines += ["        for (std::size_t i = 0; i < state_count; ++i) "
                  f"x[i] = y[i] + h * ({_weighted_sum(a[index - 1], (name + '[i]' for name in names))});",
                  f"        rhs(t + {_number(c[index])} * h, x, {names[index]});"]
    factor = min(abs(value) for value in b if value)
    weighted = _weighted_sum((value / factor for value in b),
                             (name + "[i]" for name in names))
    lines += ["        for (std::size_t i = 0; i < state_count; ++i) "
              f"y[i] += (h / {_number(1.0 / factor)}) * ({weighted});",
              "        t += h;"]
    if accepted:
        lines.append(f"        {accepted}")
    lines.append("    }")
    return "\n".join(lines)


def _rk_stability_polynomial(method: str) -> tuple[float, ...]:
    """Return the scalar RK stability polynomial in ascending powers of ``z``."""
    _nodes, rows, weights = TABLEAUS[method]

    def add(left, right, scale=1.0):
        result = list(left) + [0.0] * max(0, len(right) - len(left))
        for index, value in enumerate(right):
            result[index] += scale * value
        return result

    stages = [[1.0]]
    for row in rows:
        contribution = [0.0]
        for coefficient, stage in zip(row, stages):
            contribution = add(contribution, stage, coefficient)
        stages.append(add([1.0], [0.0, *contribution]))
    contribution = [0.0]
    for coefficient, stage in zip(weights, stages):
        contribution = add(contribution, stage, coefficient)
    return tuple(add([1.0], [0.0, *contribution]))


def _explicit_step_check(
    method: str,
    plans: Sequence[
        tuple[
            int,
            Sequence[str],
            Sequence[int],
            Sequence[tuple[float, Sequence[tuple[int, float, float]]]],
        ]
    ],
) -> str:
    """Emit the shared range-bound check with the exact-mode fallback."""
    coefficients = ", ".join(_number(value) for value in _rk_stability_polynomial(method))
    half_disk = _STABILITY_HALF_DISK.get(method, 0.0)
    members, checks = [], []
    for number, (size, lines, positions, regions) in enumerate(plans):
        key = ", ".join(f"selected[{int(index)}]" for index in positions)
        held = f"ExplicitStepMode<{len(positions)}>"
        members.append(f"""std::vector<{held}> explicit_step_modes_{number};

    void step_check_derivatives_{number}(double t, const double* x, double* out) {{
        (void)t;
        (void)x;
        std::fill(out, out + {int(size)}, 0.0);
        {chr(10).join(lines)}
    }}""")
        certified_modes = []
        if half_disk > 0.0:
            for bound, expected in regions:
                matches = " && ".join(
                    (f"selected[{int(position)}] == {_number(lower)}"
                     if lower == upper else
                     f"{_number(lower)} <= selected[{int(position)}]"
                     f" && selected[{int(position)}] <= {_number(upper)}")
                    for position, lower, upper in expected
                )
                certified_modes.append(
                    f"(h * {_number(bound)} <= {_number(half_disk)}"
                    + (f" && {matches}" if matches else "") + ")"
                )
        certified = "(" + " || ".join(certified_modes) + ")" if certified_modes else "false"
        checks.append(
            f"if (!{certified} && "
            f"!explicit_circuit_step_allowed(explicit_step_modes_{number}, "
            f"{held}::Key{{{{{key}}}}}, {int(size)}, h, "
            f"[&](const double* x, double* out) "
            f"{{ step_check_derivatives_{number}(t, x, out); }})) return false;"
        )
    joined_members = "\n\n    ".join(members)
    joined_checks = "\n        ".join(checks)
    return f"""
    template <std::size_t Positions> struct ExplicitStepMode {{
        using Key = std::array<double, Positions>;
        std::size_t epoch;
        Key key;
        std::size_t size;
        std::vector<Complex> matrix;
        double norm_bound;
        std::vector<Complex> eigenvalues;
        bool spectrum;
        bool converged;
    }};
    struct ExplicitStepBlock {{
        std::vector<Complex> matrix;
        std::vector<Complex> eigenvalues;
        bool converged;
    }};
    struct ExplicitStepPattern {{
        std::vector<unsigned char> nonzero;
        std::vector<std::vector<std::size_t>> components;
        bool decomposed;
    }};
    std::vector<ExplicitStepBlock> explicit_step_blocks;
    std::vector<ExplicitStepPattern> explicit_step_patterns;
    {joined_members}

    static std::vector<std::vector<std::size_t>> step_check_components(
            const std::vector<Complex>& matrix, std::size_t n) {{
        const std::size_t missing = std::numeric_limits<std::size_t>::max();
        std::vector<std::size_t> index(n, missing), low(n), stack;
        std::vector<bool> active(n, false);
        std::vector<std::vector<std::size_t>> components;
        std::size_t next = 0;
        std::function<void(std::size_t)> visit = [&](std::size_t node) {{
            index[node] = low[node] = next++;
            stack.push_back(node);
            active[node] = true;
            for (std::size_t dependency = 0; dependency < n; ++dependency) {{
                if (matrix[node * n + dependency] == Complex{{}}) continue;
                if (index[dependency] == missing) {{
                    visit(dependency);
                    low[node] = std::min(low[node], low[dependency]);
                }} else if (active[dependency]) {{
                    low[node] = std::min(low[node], index[dependency]);
                }}
            }}
            if (low[node] != index[node]) return;
            components.emplace_back();
            while (true) {{
                const std::size_t member = stack.back();
                stack.pop_back();
                active[member] = false;
                components.back().push_back(member);
                if (member == node) break;
            }}
        }};
        for (std::size_t node = 0; node < n; ++node)
            if (index[node] == missing) visit(node);
        return components;
    }}

    static bool explicit_eigenvalues(std::vector<Complex> matrix, std::size_t n,
                                     std::vector<Complex>& eigenvalues) {{
        eigenvalues.clear();
        eigenvalues.reserve(n);
        if (n == 0) return true;
        if (n == 1) {{ eigenvalues.push_back(matrix[0]); return true; }}
        if (n == 2) {{
            const Complex root = std::sqrt(
                (matrix[0] - matrix[3]) * (matrix[0] - matrix[3])
                + 4.0 * matrix[1] * matrix[2]
            );
            eigenvalues.push_back(0.5 * (matrix[0] + matrix[3] + root));
            eigenvalues.push_back(0.5 * (matrix[0] + matrix[3] - root));
            return true;
        }}
        double scale = 0.0;
        for (const auto& value : matrix) scale = std::max(scale, std::abs(value));
        std::vector<Complex> vector(n), cosine(n), sine(n);
        for (std::size_t k = 0; k + 2 < n; ++k) {{
            double norm = 0.0;
            for (std::size_t i = k + 1; i < n; ++i)
                norm += std::norm(matrix[i * n + k]);
            if (norm <= 0.0) continue;
            const Complex head = matrix[(k + 1) * n + k];
            const double size = std::abs(head);
            for (std::size_t i = k + 1; i < n; ++i)
                vector[i] = matrix[i * n + k];
            vector[k + 1] += (size > 0.0 ? head / size : Complex{{1.0}}) * std::sqrt(norm);
            double weight = 0.0;
            for (std::size_t i = k + 1; i < n; ++i) weight += std::norm(vector[i]);
            weight = 2.0 / weight;
            for (std::size_t j = k; j < n; ++j) {{
                Complex dot{{}};
                for (std::size_t i = k + 1; i < n; ++i)
                    dot += std::conj(vector[i]) * matrix[i * n + j];
                dot *= weight;
                for (std::size_t i = k + 1; i < n; ++i)
                    matrix[i * n + j] -= vector[i] * dot;
            }}
            for (std::size_t i = 0; i < n; ++i) {{
                Complex dot{{}};
                for (std::size_t j = k + 1; j < n; ++j)
                    dot += matrix[i * n + j] * vector[j];
                dot *= weight;
                for (std::size_t j = k + 1; j < n; ++j)
                    matrix[i * n + j] -= dot * std::conj(vector[j]);
            }}
            for (std::size_t i = k + 2; i < n; ++i) matrix[i * n + k] = Complex{{}};
        }}
        std::size_t active = n, stalled = 0;
        for (std::size_t iteration = 0; active > 0 && iteration < 64 * n; ++iteration) {{
            if (active == 1) {{
                eigenvalues.push_back(matrix[0]);
                active = 0;
                break;
            }}
            const Complex p = matrix[(active - 2) * n + active - 2];
            const Complex q = matrix[(active - 2) * n + active - 1];
            const Complex r = matrix[(active - 1) * n + active - 2];
            const Complex d = matrix[(active - 1) * n + active - 1];
            const double coupling = std::abs(r);
            if (coupling <= 1e-14 * (std::abs(p) + std::abs(d))
                    || coupling <= 1e-15 * scale) {{
                eigenvalues.push_back(d);
                --active;
                stalled = 0;
                continue;
            }}
            const Complex root = std::sqrt((p - d) * (p - d) + 4.0 * q * r);
            const Complex left = 0.5 * (p + d + root);
            const Complex right = 0.5 * (p + d - root);
            Complex shift = std::abs(left - d) < std::abs(right - d) ? left : right;
            if (++stalled % 10 == 0) shift = d + coupling * Complex{{0.4, 0.75}};
            for (std::size_t i = 0; i < active; ++i) matrix[i * n + i] -= shift;
            for (std::size_t k = 0; k + 1 < active; ++k) {{
                const Complex x = matrix[k * n + k];
                const Complex y = matrix[(k + 1) * n + k];
                const double length = std::hypot(std::abs(x), std::abs(y));
                cosine[k] = length > 0.0 ? x / length : Complex{{1.0}};
                sine[k] = length > 0.0 ? y / length : Complex{{}};
                for (std::size_t j = k; j < active; ++j) {{
                    const Complex upper = matrix[k * n + j];
                    const Complex lower = matrix[(k + 1) * n + j];
                    matrix[k * n + j] = std::conj(cosine[k]) * upper
                        + std::conj(sine[k]) * lower;
                    matrix[(k + 1) * n + j] = cosine[k] * lower - sine[k] * upper;
                }}
            }}
            for (std::size_t k = 0; k + 1 < active; ++k)
                for (std::size_t i = 0; i <= std::min(k + 1, active - 1); ++i) {{
                    const Complex left_value = matrix[i * n + k];
                    const Complex right_value = matrix[i * n + k + 1];
                    matrix[i * n + k] = left_value * cosine[k] + right_value * sine[k];
                    matrix[i * n + k + 1] = right_value * std::conj(cosine[k])
                        - left_value * std::conj(sine[k]);
                }}
            for (std::size_t i = 0; i < active; ++i) matrix[i * n + i] += shift;
        }}
        return active == 0;
    }}

    template <class Held> void explicit_spectrum(Held& held) {{
        held.spectrum = true;
        const std::size_t n = held.size;
        std::vector<Complex> matrix = std::move(held.matrix);
        held.matrix.clear();
        std::vector<unsigned char> pattern(matrix.size());
        std::transform(matrix.begin(), matrix.end(), pattern.begin(),
                       [](Complex value) {{ return value != Complex{{}}; }});
        auto structure = std::find_if(
            explicit_step_patterns.begin(), explicit_step_patterns.end(),
            [&](const auto& item) {{ return item.nonzero == pattern; }}
        );
        if (structure == explicit_step_patterns.end()) {{
            if (explicit_step_patterns.size() >= 64)
                explicit_step_patterns.erase(explicit_step_patterns.begin());
            explicit_step_patterns.push_back({{std::move(pattern), {{}}, false}});
            held.converged = explicit_eigenvalues(std::move(matrix), n, held.eigenvalues);
            return;
        }}
        if (!structure->decomposed) {{
            structure->components = step_check_components(matrix, n);
            structure->decomposed = true;
        }}
        if (structure->components.size() == 1
                && structure->components.front().size() == n) {{
            held.converged = explicit_eigenvalues(std::move(matrix), n, held.eigenvalues);
            return;
        }}
        held.converged = true;
        for (const auto& component : structure->components) {{
            std::vector<Complex> block(component.size() * component.size());
            for (std::size_t row = 0; row < component.size(); ++row)
                for (std::size_t column = 0; column < component.size(); ++column)
                    block[row * component.size() + column]
                        = matrix[component[row] * n + component[column]];
            auto cached = std::find_if(
                explicit_step_blocks.begin(), explicit_step_blocks.end(),
                [&](const auto& item) {{ return item.matrix == block; }}
            );
            if (cached == explicit_step_blocks.end()) {{
                if (explicit_step_blocks.size() >= 256)
                    explicit_step_blocks.erase(explicit_step_blocks.begin());
                explicit_step_blocks.push_back({{block, {{}}, false}});
                cached = explicit_step_blocks.end() - 1;
                cached->converged = explicit_eigenvalues(
                    std::move(block), component.size(), cached->eigenvalues
                );
            }}
            held.converged = held.converged && cached->converged;
            held.eigenvalues.insert(held.eigenvalues.end(),
                                    cached->eigenvalues.begin(), cached->eigenvalues.end());
        }}
    }}

    template <class Held> bool explicit_mode_step_allowed(Held& held, double h) {{
        if (!held.spectrum) {{
            if ({_number(half_disk)} > 0.0
                    && h * held.norm_bound <= {_number(half_disk)}) return true;
            explicit_spectrum(held);
        }}
        if (!held.converged) return false;
        static constexpr double coefficients[] = {{{coefficients}}};
        for (const Complex eigenvalue : held.eigenvalues) {{
            const double size = std::max(1.0, std::abs(eigenvalue));
            if (std::real(eigenvalue) > 1e-12 * size) continue;
            const Complex z = h * eigenvalue;
            Complex amplification = coefficients[std::size(coefficients) - 1];
            for (std::size_t degree = std::size(coefficients) - 1; degree-- > 0;)
                amplification = amplification * z + coefficients[degree];
            if (std::abs(amplification) > 1.0 + 1e-10) return false;
        }}
        return true;
    }}

    template <class Held, class Evaluate>
    bool explicit_circuit_step_allowed(std::vector<Held>& modes,
                                       const typename Held::Key& key,
                                       std::size_t n, double h, Evaluate&& evaluate) {{
        auto found = std::find_if(modes.begin(), modes.end(), [&](const auto& item) {{
            return item.epoch == implicit_epoch && item.key == key;
        }});
        if (found == modes.end()) {{
            std::vector<double> state(n), base(n), column(n);
            std::vector<Complex> matrix(n * n);
            evaluate(state.data(), base.data());
            for (std::size_t j = 0; j < n; ++j) {{
                state[j] = 1.0;
                evaluate(state.data(), column.data());
                state[j] = 0.0;
                for (std::size_t i = 0; i < n; ++i)
                    matrix[i * n + j] = column[i] - base[i];
            }}
            if (modes.size() >= 64) modes.erase(modes.begin());
            double norm_squared = 0.0;
            for (const auto& value : matrix) norm_squared += std::norm(value);
            modes.push_back({{
                implicit_epoch, key, n, std::move(matrix), std::sqrt(norm_squared), {{}},
                false, false
            }});
            found = modes.end() - 1;
        }}
        return explicit_mode_step_allowed(*found, h);
    }}

    bool explicit_step_allowed(double t, double h) {{
        const StructuralMode selected = structural_mode();
        {joined_checks}
        return true;
    }}"""


def _implicit_solver(method: str, name: str, arguments: str,
                     dt: str, atol: str, rtol: str, projection: str, *,
                     n_states: int,
                     mode_size: int = 0,
                     groups: Sequence[Sequence[int]] = (),
                     interface: Sequence[int] = (), accepted: str = "") -> str:
    """Lower the configured implicit tableau and Newton controls over the ordinary generated RHS."""
    tableau, c, e0 = _TABLEAUX[method]
    stages = c.size
    rows = ", ".join("{" + ", ".join(_number(v) for v in row) + "}" for row in tableau)
    nodes = ", ".join(_number(v) for v in c)
    initial = ", ".join(_number(v) for v in e0)
    state_groups = [tuple(map(int, group)) for group in groups if len(group)]
    interface = tuple(map(int, interface))
    if not state_groups or sum(map(len, state_groups)) + len(interface) != n_states:
        state_groups, interface = [tuple(range(n_states))], ()
    expanded_groups = [tuple(stage * n_states + index
                             for stage in range(stages) for index in group)
                       for group in state_groups]
    expanded_interface = tuple(stage * n_states + index
                               for stage in range(stages) for index in interface)
    group_values = ", ".join("{" + ", ".join(map(str, group)) + "}"
                             for group in expanded_groups)
    interface_values = ", ".join(map(str, expanded_interface))
    select_body = '''const StructuralMode selected = structural_mode();
        if (!implicit_jacobian.empty() && implicit_mode_valid && selected == implicit_mode) return;
        auto found = std::find_if(implicit_modes.begin(), implicit_modes.end(),
            [&](const auto& item) {{ return item.key == selected; }});
        implicit_factors.clear();
        if (found == implicit_modes.end()) {{
            implicit_linearize(t, state, f0);
        }} else {{
            implicit_mode = selected;
            implicit_mode_valid = true;
            implicit_jacobian = found->jacobian;
        }}'''
    return f'''
    static constexpr std::size_t implicit_stages = {stages};
    static constexpr std::size_t implicit_size = implicit_stages * state_count;
    static constexpr double implicit_a[implicit_stages][implicit_stages] = {{{rows}}};
    static constexpr double implicit_c[implicit_stages] = {{{nodes}}};
    static constexpr double implicit_e0[implicit_stages] = {{{initial}}};
    using ImplicitVector = std::array<double, implicit_size>;
    using StructuralMode = std::array<double, {mode_size}>;

    struct ImplicitGroupFactor {{
        std::vector<std::size_t> index;
        DenseFactor factor;
        std::vector<double> coupling;
        std::vector<double> response;
    }};
    struct ImplicitFactor {{
        double h;
        std::vector<ImplicitGroupFactor> groups;
        std::vector<std::size_t> interface;
        DenseFactor schur;
    }};
    std::vector<double> implicit_jacobian;
    std::vector<ImplicitFactor> implicit_factors;
    struct ImplicitMode {{ StructuralMode key; std::vector<double> jacobian; }};
    std::vector<ImplicitMode> implicit_modes;
    StructuralMode implicit_mode{{}};
    bool implicit_mode_valid = false;
    std::size_t implicit_epoch = 0;

    void implicit_invalidate() {{
        implicit_jacobian.clear();
        implicit_factors.clear();
        implicit_modes.clear();
        implicit_mode_valid = false;
        ++implicit_epoch;
    }}

    void implicit_linearize(double t, const State& state, const State& f0) {{
        implicit_jacobian.assign(state_count * state_count, 0.0);
        implicit_factors.clear();
        const StructuralMode selected_mode = structural_mode();
        State probe{{}}, value{{}};
        for (std::size_t j = 0; j < state_count; ++j) {{
            const double increment = {_number(_JACOBIAN_STEP)} * std::max(std::abs(state[j]), 1.0);
            probe = state;
            probe[j] = state[j] + increment;
            rhs(t, probe, value);
            for (std::size_t i = 0; i < state_count; ++i)
                implicit_jacobian[i * state_count + j] = (value[i] - f0[i]) / increment;
        }}
        implicit_mode = selected_mode;
        implicit_mode_valid = true;
        auto found = std::find_if(implicit_modes.begin(), implicit_modes.end(),
            [&](const auto& item) {{ return item.key == implicit_mode; }});
        if (found == implicit_modes.end()) {{
            if (implicit_modes.size() >= 64) implicit_modes.erase(implicit_modes.begin());
            implicit_modes.push_back({{implicit_mode, implicit_jacobian}});
        }} else {{
            found->jacobian = implicit_jacobian;
        }}
    }}

    void implicit_select(double t, const State& state, const State& f0) {{
        {select_body}
    }}

    const ImplicitFactor& implicit_factor(double h) {{
        for (const auto& factor : implicit_factors)
            if (factor.h == h) return factor;
        if (implicit_factors.size() > 16) implicit_factors.clear();
        const auto stage_entry = [&](std::size_t row, std::size_t column) {{
            constexpr std::size_t stride = state_count ? state_count : 1;
            return (row == column ? 1.0 : 0.0)
                - h * implicit_a[row / stride][column / stride]
                    * implicit_jacobian[(row % stride) * stride + column % stride];
        }};
        ImplicitFactor factor{{h, {{}}, {{{interface_values}}}, {{}}}};
        const std::vector<std::vector<std::size_t>> group_indices{{{group_values}}};
        const std::size_t ni = factor.interface.size();
        std::vector<double> schur(ni * ni);
        for (std::size_t row = 0; row < ni; ++row)
            for (std::size_t column = 0; column < ni; ++column)
                schur[row * ni + column] = stage_entry(factor.interface[row], factor.interface[column]);
        for (const auto& index : group_indices) {{
            const std::size_t ng = index.size();
            std::vector<double> diagonal(ng * ng), coupling(ni * ng), response(ng * ni);
            for (std::size_t row = 0; row < ng; ++row)
                for (std::size_t column = 0; column < ng; ++column)
                    diagonal[row * ng + column] = stage_entry(index[row], index[column]);
            for (std::size_t row = 0; row < ni; ++row)
                for (std::size_t column = 0; column < ng; ++column)
                    coupling[row * ng + column] = stage_entry(factor.interface[row], index[column]);
            auto local = dense_factor(std::move(diagonal), ng);
            for (std::size_t column = 0; column < ni; ++column) {{
                std::vector<double> rhs(ng);
                for (std::size_t row = 0; row < ng; ++row)
                    rhs[row] = stage_entry(index[row], factor.interface[column]);
                dense_solve(local, rhs);
                for (std::size_t row = 0; row < ng; ++row) response[row * ni + column] = rhs[row];
            }}
            for (std::size_t row = 0; row < ni; ++row)
                for (std::size_t column = 0; column < ni; ++column)
                    for (std::size_t inner = 0; inner < ng; ++inner)
                        schur[row * ni + column] -=
                            coupling[row * ng + inner] * response[inner * ni + column];
            factor.groups.push_back({{index, std::move(local), std::move(coupling), std::move(response)}});
        }}
        if (ni) factor.schur = dense_factor(std::move(schur), ni);
        implicit_factors.push_back(std::move(factor));
        return implicit_factors.back();
    }}

    static void implicit_solve(const ImplicitFactor& factor, ImplicitVector& value) {{
        const std::size_t ni = factor.interface.size();
        std::vector<std::vector<double>> local_values;
        std::vector<double> interface_value(ni);
        for (std::size_t row = 0; row < ni; ++row)
            interface_value[row] = value[factor.interface[row]];
        for (const auto& group : factor.groups) {{
            std::vector<double> local(group.index.size());
            for (std::size_t row = 0; row < group.index.size(); ++row)
                local[row] = value[group.index[row]];
            dense_solve(group.factor, local);
            for (std::size_t row = 0; row < ni; ++row)
                for (std::size_t column = 0; column < group.index.size(); ++column)
                    interface_value[row] -= group.coupling[row * group.index.size() + column]
                                            * local[column];
            local_values.push_back(std::move(local));
        }}
        if (ni) dense_solve(factor.schur, interface_value);
        for (std::size_t row = 0; row < ni; ++row)
            value[factor.interface[row]] = interface_value[row];
        for (std::size_t group_index = 0; group_index < factor.groups.size(); ++group_index) {{
            const auto& group = factor.groups[group_index];
            auto& local = local_values[group_index];
            for (std::size_t row = 0; row < group.index.size(); ++row)
                for (std::size_t column = 0; column < ni; ++column)
                    local[row] -= group.response[row * ni + column] * interface_value[column];
            for (std::size_t row = 0; row < group.index.size(); ++row)
                value[group.index[row]] = local[row];
        }}
    }}

    static double implicit_norm(const ImplicitVector& value, const State& scale) {{
        double norm = 0.0;
        for (std::size_t p = 0; p < implicit_stages; ++p)
            for (std::size_t i = 0; i < state_count; ++i)
                norm = std::max(norm, std::abs(value[p * state_count + i]) / scale[i]);
        return norm;
    }}

    bool implicit_newton(double t, const State& state, double h, const State& f0,
                         State& result, State& final_rhs) {{
        const auto& factor = implicit_factor(h);
        ImplicitVector z{{}}, delta{{}};
        std::array<State, implicit_stages> stages{{}};
        State scale{{}}, probe{{}};
        for (std::size_t p = 0; p < implicit_stages; ++p)
            for (std::size_t i = 0; i < state_count; ++i) z[p * state_count + i] = h * implicit_c[p] * f0[i];
        for (std::size_t i = 0; i < state_count; ++i)
            scale[i] = {_number(_NEWTON_SCALE)} * ({atol} + {rtol} *
                std::max(std::abs(state[i]), std::abs(state[i] + z[(implicit_stages - 1) * state_count + i])));
        double previous = 0.0;
        for (int iteration = 0; iteration < {_NEWTON_ITERATIONS}; ++iteration) {{
            for (std::size_t p = 0; p < implicit_stages; ++p) {{
                for (std::size_t i = 0; i < state_count; ++i) probe[i] = state[i] + z[p * state_count + i];
                rhs(t + implicit_c[p] * h, probe, stages[p]);
            }}
            for (std::size_t p = 0; p < implicit_stages; ++p)
                for (std::size_t i = 0; i < state_count; ++i) {{
                    double sum = 0.0;
                    for (std::size_t q = 0; q < implicit_stages; ++q) sum += implicit_a[p][q] * stages[q][i];
                    delta[p * state_count + i] = z[p * state_count + i] - h * sum - h * implicit_e0[p] * f0[i];
                }}
            const double residual = implicit_norm(delta, scale);
            implicit_solve(factor, delta);
            for (double& value : delta) {{
                value = -value;
                if (!std::isfinite(value)) return false;
            }}
            const double norm = implicit_norm(delta, scale);
            const double theta = previous > 0.0 ? norm / previous : 0.0;
            if (iteration > 0 && theta >= {_number(_THETA_MAX)}) return false;
            if ((iteration == 0 && norm <= 1e-2 && residual <= 1e-2)
                    || (iteration > 0 && norm / (1.0 - theta) <= 1.0)) {{
                for (std::size_t i = 0; i < state_count; ++i)
                    result[i] = state[i] + z[(implicit_stages - 1) * state_count + i];
                final_rhs = stages[implicit_stages - 1];
                return true;
            }}
            previous = norm;
            for (std::size_t k = 0; k < implicit_size; ++k) z[k] += delta[k];
        }}
        return false;
    }}

    void implicit_step(double t, State& state, double h, State& f0, int depth) {{
        State result{{}}, final_rhs{{}};
        for (int attempt = 0; attempt < 2; ++attempt) {{
            if (implicit_newton(t, state, h, f0, result, final_rhs)) {{ state = result; f0 = final_rhs; return; }}
            implicit_linearize(t, state, f0);
        }}
        if (depth >= {_MAX_SPLITS}) {{
            std::ostringstream message;
            message << std::setprecision(12) << "{method}: the Newton iteration does not converge at t = " << t << " s";
            throw std::runtime_error(message.str());
        }}
        implicit_step(t, state, 0.5 * h, f0, depth + 1);
        implicit_step(t + 0.5 * h, state, 0.5 * h, f0, depth + 1);
    }}

    void {name}(double& t, double target{arguments}) {{
        const double span = target - t;
        if (span <= 0.0) return;
        const std::size_t count = std::max<std::size_t>(1, static_cast<std::size_t>(std::ceil(span / {dt} - 1e-9)));
        const double h = span / static_cast<double>(count), begin = t;
        State f0{{}};
        rhs(begin, y, f0);
        implicit_select(begin, y, f0);
        for (std::size_t k = 0; k < count; ++k) {{
            implicit_step(begin + k * h, y, h, f0, 0);
            {accepted}
        }}
        {projection}
        t = target;
    }}'''


class _Expression:
    """One scalar expression traced from an ordinary custom subsystem equation.

    This exists only while generating C++; generated simulators contain the resulting static
    expression and no tracing or dispatch machinery.
    """

    __array_priority__ = 1000
    _total_functions = frozenset({
        "std::real", "std::imag", "std::conj", "std::abs", "std::min", "std::max",
        "std::exp", "std::sin", "std::cos",
    })
    _pure_functions = _total_functions | frozenset({
        "std::sqrt", "std::log", "std::pow", "std::norm", "std::tan", "std::sinh",
        "std::cosh", "std::tanh", "std::atan2", "std::copysign", "std::floor", "std::ceil",
        "std::trunc", "std::nearbyint", "std::isfinite", "std::isnan", "std::runtime_error",
    })

    def __init__(self, code: str, kind: str, *, pure: bool | None = None) -> None:
        if kind == "real" and re.fullmatch(r"-?\d+", code):
            code += ".0"
        pool = _SCALAR_TERMS.get()
        calls = set(re.findall(r"([A-Za-z_]\w*(?:::\w+)*)\s*\(", code))
        prefix = pool[0] if pool is not None else None
        self.pure = pure if pure is not None else all(
            name in self._pure_functions or prefix is not None
            and name.startswith(prefix) and name[len(prefix):].isdigit() for name in calls
        )
        if (pool is not None and self.pure and len(code) > 48
                and any(char in code for char in "(+-*?{")):
            prefix, terms, runtime, _results = pool
            total = self._total_functions
            conditional = _CONDITIONAL_DEPENDENCIES.get()
            pure_parameter = (conditional is not None
                              and runtime.parameter_dependencies((code,))[code] is not None)
            if not pure_parameter and (conditional is None
                    or not any(fragment in code for fragment in conditional[1])):
                if code not in terms:
                    name = f"{prefix}{len(terms)}"
                    # Partial expressions are evaluated once, on their first guarded use.
                    terms[code] = name, kind == "bool" or not calls <= total, kind
                    runtime._expression_dependencies[name] = code
                name, lazy, _kind = terms[code]
                code = name + "()" if lazy else name
        self.code, self.kind = code, kind

    def item(self):
        """NumPy scalar extraction preserves the already-scalar symbolic expression."""
        return self

    @staticmethod
    def of(value: Any) -> "_Expression":
        if _specialized_zero(value):
            return _Expression("0.0", value.kind)
        if isinstance(value, _Expression):
            return value
        if getattr(value, "shape", None) == ():
            return _Expression.of(value.item())
        if isinstance(value, bool):
            return _Expression("true" if value else "false", "bool", pure=True)
        if isinstance(value, numbers.Real):
            return _Expression(_number(float(value)), "real", pure=True)
        if isinstance(value, numbers.Complex):
            return _Expression(_complex(complex(value)), "complex", pure=True)
        raise TypeError(f"unsupported equation value {value!r} ({type(value).__name__})")

    @staticmethod
    def _result(left: "_Expression", right: "_Expression") -> str:
        return "complex" if "complex" in (left.kind, right.kind) else "real"

    def _binary(self, other: Any, op: str) -> "_Expression":
        if _specialized_zero(self):
            return self.of(self)._binary(other, op)
        right = self.of(other)
        if op in ("+", "-") and right.code == "0.0":
            return self
        if op == "+" and self.code == "0.0":
            return right
        if op == "*" and right.code == "1.0":
            return self
        if op == "*" and self.code == "1.0":
            return right
        if op == "*" and (self.code == "0.0" or right.code == "0.0"):
            return _Expression("0.0", self._result(self, right))
        code = f"(({self.code}) {op} ({right.code}))"
        trace = _CONDITIONAL_DEPENDENCIES.get() if op == "*" else None
        if trace is not None:
            candidates = ((self.code, right.code, "0.0"), (right.code, self.code, "0.0"))
            parameters = trace[0].parameter_dependencies((self.code, right.code))
            contributions = tuple(item for item in candidates if parameters[item[0]])
            if contributions:
                trace[1][code] = contributions
        return _Expression(code, self._result(self, right), pure=self.pure and right.pure)

    def _rbinary(self, other: Any, op: str) -> "_Expression":
        return self.of(other)._binary(self, op)

    def __add__(self, other: Any): return self._binary(other, "+")
    def __radd__(self, other: Any): return self._rbinary(other, "+")
    def __sub__(self, other: Any): return self._binary(other, "-")
    def __rsub__(self, other: Any): return self._rbinary(other, "-")
    def __mul__(self, other: Any): return self._binary(other, "*")
    def __rmul__(self, other: Any): return self._rbinary(other, "*")
    def __truediv__(self, other: Any): return self._binary(other, "/")
    def __rtruediv__(self, other: Any): return self._rbinary(other, "/")

    def __pow__(self, exponent: Any):
        power = self.of(exponent)
        if power.kind == "real" and power.code == "2.0":
            if self.code.startswith("std::abs(") and self.code.endswith(")"):
                return _Expression(f"std::norm({self.code[9:-1]})", "real", pure=self.pure)
            return _Expression(f"(({self.code}) * ({self.code}))", self.kind, pure=self.pure)
        return _Expression(f"std::pow(({self.code}), ({power.code}))", self.kind,
                           pure=self.pure and power.pure)

    def __rpow__(self, base: Any):
        left = self.of(base)
        return _Expression(f"std::pow(({left.code}), ({self.code}))", self._result(left, self),
                           pure=left.pure and self.pure)

    def __neg__(self): return _Expression(f"-({self.code})", self.kind, pure=self.pure)
    def __pos__(self): return self
    def __abs__(self): return _Expression(f"std::abs({self.code})", "real", pure=self.pure)

    @property
    def real(self): return _Expression(f"std::real({self.code})", "real", pure=self.pure)

    @property
    def imag(self): return _Expression(f"std::imag({self.code})", "real", pure=self.pure)

    def conjugate(self): return _Expression(f"std::conj({self.code})", self.kind, pure=self.pure)

    def _compare(self, other: Any, op: str) -> "_Expression":
        right = self.of(other)
        if self.kind == right.kind == "bool" and self.code == right.code:
            return _Expression("true" if op in ("==", "<=", ">=") else "false", "bool")
        if op not in ("==", "!=") and "complex" in (self.kind, right.kind):
            raise TypeError("complex equation values cannot be ordered")
        return _Expression(f"(({self.code}) {op} ({right.code}))", "bool",
                           pure=self.pure and right.pure)

    def __lt__(self, other: Any): return self._compare(other, "<")
    def __le__(self, other: Any): return self._compare(other, "<=")
    def __gt__(self, other: Any): return self._compare(other, ">")
    def __ge__(self, other: Any): return self._compare(other, ">=")
    def __eq__(self, other: Any): return self._compare(other, "==")
    def __ne__(self, other: Any): return self._compare(other, "!=")

    def __and__(self, other: Any):
        right = self.of(other)
        if self.kind != "bool" or right.kind != "bool":
            return NotImplemented
        if self.code == "false" or right.code == "false":
            return _Expression("false", "bool", pure=True)
        if self.code == "true" or self.code == right.code:
            return right
        if right.code == "true":
            return self
        return _Expression(f"(({self.code}) && ({right.code}))", "bool",
                           pure=self.pure and right.pure)

    def __rand__(self, other: Any): return self.of(other).__and__(self)

    def __or__(self, other: Any):
        right = self.of(other)
        if self.kind != "bool" or right.kind != "bool":
            return NotImplemented
        if self.code == "true" or right.code == "true":
            return _Expression("true", "bool", pure=True)
        if self.code == "false" or self.code == right.code:
            return right
        if right.code == "false":
            return self
        return _Expression(f"(({self.code}) || ({right.code}))", "bool",
                           pure=self.pure and right.pure)

    def __ror__(self, other: Any): return self.of(other).__or__(self)

    def __bool__(self) -> bool:
        if self.kind == "bool" and self.code in ("true", "false"):
            return self.code == "true"
        control = _TRACE_CONTROL.get()
        if control is None:
            raise TypeError("a run-time equation value cannot control a Python branch")
        condition = self if self.kind == "bool" else _Expression(
            f"(std::abs({self.code}) != 0.0)", "bool", pure=self.pure
        )
        if condition.code in control.known:
            return control.known[condition.code]
        if condition.code not in control.decisions:
            raise _TraceBranch(condition)
        value = control.decisions[condition.code]
        control.known[condition.code] = value
        return value

    def __float__(self) -> float:
        raise TypeError("a run-time equation value cannot be converted to a Python float")

    def __array_ufunc__(self, ufunc: Any, method: str, *inputs: Any, **kwargs: Any):
        if method != "__call__" or kwargs:
            return NotImplemented
        if any(isinstance(value, np.ndarray) for value in inputs):
            # NumPy's object loop applies the scalar operators below element by element.
            return ufunc(*(np.asarray(value, dtype=object) for value in inputs))
        name = getattr(ufunc, "__name__", "")
        if name in {"add", "subtract", "multiply", "divide", "true_divide", "power"}:
            left, right = inputs
            operations = {"add": "+", "subtract": "-", "multiply": "*",
                          "divide": "/", "true_divide": "/"}
            if name == "power":
                return self.of(left).__pow__(right)
            return self.of(left)._binary(right, operations[name])
        value = self.of(inputs[0])
        if name in {"absolute", "fabs"}:
            return abs(value)
        if name in {"conjugate", "conj"}:
            return value.conjugate()
        if name == "real":
            return value.real
        if name == "imag":
            return value.imag
        if name == "square":
            return value ** 2
        functions = {
            "sin": "std::sin", "cos": "std::cos", "tan": "std::tan",
            "exp": "std::exp", "log": "std::log", "sqrt": "std::sqrt",
            "sinh": "std::sinh", "cosh": "std::cosh", "tanh": "std::tanh",
            "isfinite": "std::isfinite", "isnan": "std::isnan",
            "rint": "std::nearbyint", "floor": "std::floor", "ceil": "std::ceil",
        }
        if name in functions:
            kind = ("bool" if name in {"isfinite", "isnan"} else
                    "complex" if value.kind == "complex" else "real")
            return _Expression(f"{functions[name]}({value.code})", kind, pure=value.pure)
        if name == "arctan2":
            left, right = (self.of(item) for item in inputs)
            return _Expression(f"std::atan2({left.code}, {right.code})", "real",
                               pure=left.pure and right.pure)
        if name == "copysign":
            left, right = (self.of(item) for item in inputs)
            return _Expression(f"std::copysign({left.code}, {right.code})", "real",
                               pure=left.pure and right.pure)
        if name in {"maximum", "minimum"}:
            left, right = (self.of(item) for item in inputs)
            function = "std::max" if name == "maximum" else "std::min"
            return _Expression(
                f"{function}({left.code}, {right.code})",
                self._result(left, right),
                pure=left.pure and right.pure,
            )
        comparisons = {"less": "<", "less_equal": "<=", "greater": ">",
                       "greater_equal": ">=", "equal": "==", "not_equal": "!="}
        if name in comparisons:
            return self.of(inputs[0])._compare(inputs[1], comparisons[name])
        return NotImplemented

    def __array_function__(self, function, types, args, kwargs):
        if function.__name__ in {"real", "imag"} and len(args) == 1 and not kwargs:
            return getattr(self.of(args[0]), function.__name__)
        if function.__name__ == "where" and len(args) == 3 and not kwargs:
            condition, left, right = (self.of(value) for value in args)
            if condition.code == "true":
                return left
            if condition.code == "false" or left.code == right.code:
                return right
            if condition.kind == left.kind == right.kind == "bool":
                if left.code == "true" and right.code == "false":
                    return condition
                if left.code == "false" and right.code == "true":
                    return _Expression(f"!({condition.code})", "bool", pure=condition.pure)
                if right.code == condition.code:
                    return condition if left.code == "true" else left
                if left.code == condition.code:
                    return condition if right.code == "false" else right
            kind = left.kind if left.kind == right.kind else self._result(left, right)
            return _Expression(f"(({condition.code}) ? ({left.code}) : ({right.code}))",
                               kind, pure=condition.pure and left.pure and right.pure)
        return NotImplemented


def _without_terms(code: str) -> str:
    """Expand trace-local shared terms before persisting or comparing an expression."""
    pool = _SCALAR_TERMS.get()
    if pool is None:
        return code
    prefix, terms, _runtime, _results = pool
    expressions = {name: expression for expression, (name, _lazy, _kind) in terms.items()}
    reference = re.compile(rf"\b{re.escape(prefix)}\d+\b(?:\(\))?")
    while True:
        expanded = reference.sub(
            lambda match: (
                f"({expressions[match[0].removesuffix('()')]})"
                if match[0].removesuffix("()") in expressions else match[0]
            ),
            code,
        )
        if expanded == code:
            return code
        code = expanded


def _symbolic_node(value: Any) -> Any:
    """One traced scalar as a symbolic-DAG leaf; constants stay plain Python numbers."""
    if isinstance(value, _Expression):
        return _Symbolic.value(_without_terms(value.code))
    return value.item() if isinstance(value, np.generic) else value


def _generated_symbolic(
        source: tuple[Sequence[str], Sequence[str]],
        leaves: Mapping[str, _Expression] | None = None,
) -> tuple[_Expression, ...]:
    """Materialize one explicit-leaf symbolic template in the current term pool."""
    values = {name: value.code for name, value in (leaves or {}).items()}
    for assignment in source[0]:
        name, code = assignment.split(" = ", 1)
        values[name.removeprefix("$")] = _Expression(
            Template(code).substitute(values), "real",
        ).code
    return tuple(
        _Expression(Template(code).substitute(values), "real") for code in source[1]
    )


def _normalized_symbolic_inputs(
        vectors: Sequence[tuple[Sequence[Any], Sequence[Any]]],
) -> tuple[tuple[tuple[Any, ...], ...], tuple[Any, ...], dict[str, _Expression]] | None:
    """Replace stage-local symbolic leaves with stable structural identities."""
    first: dict[_Symbolic, int] = {}
    shape: list[Any] = []
    leaves: dict[str, _Expression] = {}
    normalized: list[tuple[Any, ...]] = []
    for original, symbolic in vectors:
        placed = []
        for value, node in zip(original, symbolic):
            if isinstance(node, _Symbolic):
                if node.operation != "value":
                    return None
                index = first.setdefault(node, len(first))
                key = f"i{index:06d}"
                leaves.setdefault(key, _Expression.of(value))
                shape.append(("leaf", index))
                placed.append(_Symbolic.value(f"${key}"))
            else:
                shape.append(("constant", type(node), repr(node)))
                placed.append(node)
        normalized.append(tuple(placed))
    return tuple(normalized), tuple(shape), leaves


def _while_gated(gates: Mapping[int, Any], values: Sequence[Any], gated: Any) -> tuple:
    """Per diode position: the value it takes while its controlled device is gated on."""
    return tuple(np.where(gates[index], gated, value) if index in gates else value
                 for index, value in enumerate(values))


class _InitializationExpression(_Expression):
    """Numerical initialization with both its default and its generated expression.

    Construction follows the ordinary Python factories. A branch or an array-size conversion
    records a checked specialization condition; numerical coefficients remain expressions.
    """

    @property
    def _peslite_numeric_value(self):
        """The numerical value of a coefficient whose declaration retains this expression."""
        return self.default

    @staticmethod
    def make(expression, default, runtime):
        if expression.kind != "complex":
            value = float.__new__(_ParameterValue, default)
        else:
            value = complex.__new__(_ParameterComplex, default)
        value.code, value.kind = expression.code, expression.kind
        value.pure = expression.pure
        value.default, value.runtime = default, runtime
        return value

    @staticmethod
    def nominal(value):
        return value.default if isinstance(value, _InitializationExpression) else value

    def wrap(self, expression, default):
        return self.make(expression, default, self.runtime)

    def _binary(self, other, op):
        expression = super()._binary(other, op)
        if (_TRACE_CONTROL.get() is not None
                or isinstance(other, _Expression) and not isinstance(other, _InitializationExpression)):
            return expression
        left, right = self.default, self.nominal(other)
        operations = {"+": lambda: left + right, "-": lambda: left - right,
                      "*": lambda: left * right, "/": lambda: left / right}
        return self.wrap(expression, operations[op]())

    def _rbinary(self, other, op):
        if isinstance(other, _Expression) and not isinstance(other, _InitializationExpression):
            return super()._rbinary(other, op)
        return self.wrap(self.of(other), self.nominal(other))._binary(self, op)

    def __pow__(self, other):
        return self.wrap(super().__pow__(other), self.default ** self.nominal(other))

    def __rpow__(self, other):
        return self.wrap(super().__rpow__(other), self.nominal(other) ** self.default)

    def __neg__(self): return self.wrap(super().__neg__(), -self.default)
    def __abs__(self): return self.wrap(super().__abs__(), abs(self.default))

    @property
    def real(self): return self.wrap(super().real, self.default.real)

    @property
    def imag(self): return self.wrap(super().imag, self.default.imag)

    def conjugate(self): return self.wrap(super().conjugate(), self.default.conjugate())

    def _compare(self, other, op):
        if other is None and op in {"==", "!="}:
            return op == "!="
        expression = super()._compare(other, op)
        if isinstance(other, _Expression) and not isinstance(other, _InitializationExpression):
            return expression
        left, right = self.default, self.nominal(other)
        operations = {"<": lambda: left < right, "<=": lambda: left <= right,
                      ">": lambda: left > right, ">=": lambda: left >= right,
                      "==": lambda: left == right, "!=": lambda: left != right}
        return self.wrap(expression, operations[op]())

    def __bool__(self):
        expected = bool(self.default)
        code = _without_terms(self.code)
        condition = code if self.kind == "bool" else f"(({code}) != 0.0)"
        # A network declaration selects one physical layout. Record that choice and trace it
        # once; retained values are validated against the same choice in the executable.
        if _NETWORK_DECLARATION.get():
            self.runtime.guards.setdefault((condition, expected), None)
            self.runtime.structural_guards.setdefault((condition, expected), None)
            return expected
        control = _TRACE_CONTROL.get()
        if control is not None and (condition, expected) not in control.guards:
            return super().__bool__()
        self.runtime.guards.setdefault((condition, expected), None)
        return expected

    def __round__(self, digits=None):
        if digits is not None:
            factor = 10.0 ** digits
            return round(self * factor) / factor
        value = round(self.default)
        if not self.runtime.checking_layout:
            return self.wrap(_Expression(f"std::nearbyint({self.code})", "real"), value)
        self.runtime.guards.setdefault(
            (f"(std::nearbyint({_without_terms(self.code)}) == {value})", True), None
        )
        return value

    def __int__(self):
        value = int(self.default)
        if self.runtime.checking_layout:
            self.runtime.guards.setdefault(
                (f"(std::trunc({_without_terms(self.code)}) == {value})", True), None
            )
        return value

    def __float__(self):
        # Unlike a layout count, a converted number keeps no expression the replayed part can
        # pair with: specialize it during construction, so a changed value is rejected. Numeric
        # analysis of an already paired model may use the nominal value without fixing it again.
        value = float(self.default)
        if not self.runtime.checking_layout:
            self.runtime.guards.setdefault(
                (f"(({_without_terms(self.code)}) == {_number(value)})", True), None
            )
        return value

    def __complex__(self):
        value = complex(self.default)
        if not self.runtime.checking_layout:
            self.runtime.guards.setdefault(
                (f"(({_without_terms(self.code)}) == {_complex(value)})", True), None
            )
        return value

    def __trunc__(self):
        return self.wrap(_Expression(f"std::trunc({self.code})", "real"), int(self.default))

    def __floor__(self):
        return self.wrap(_Expression(f"std::floor({self.code})", "real"), math.floor(self.default))

    def __ceil__(self):
        return self.wrap(_Expression(f"std::ceil({self.code})", "real"), math.ceil(self.default))

    def __mod__(self, other):
        right = self.of(other)
        return self.wrap(_Expression(
            f"(({self.code}) - ({right.code}) * std::floor(({self.code}) / ({right.code})))",
            "real"), self.default % self.nominal(other))

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        expression = super().__array_ufunc__(ufunc, method, *inputs, **kwargs)
        if expression is NotImplemented:
            return expression
        if _TRACE_CONTROL.get() is not None or any(isinstance(value, _Expression) and not isinstance(value, _InitializationExpression)
               for value in inputs):
            return expression
        default = ufunc(*(self.nominal(value) for value in inputs), **kwargs)
        return self.wrap(expression, default.item() if hasattr(default, "item") else default)

    def __array_function__(self, function, types, args, kwargs):
        expression = super().__array_function__(function, types, args, kwargs)
        if expression is NotImplemented:
            return expression
        default = function(*(self.nominal(value) for value in args), **kwargs)
        return self.wrap(expression, default.item() if hasattr(default, "item") else default)

    def __str__(self): return self.code
    def __format__(self, spec): return format(self.default, spec) if spec else self.code


class _ParameterValue(_InitializationExpression, float):
    __hash__ = float.__hash__


class _ParameterComplex(_InitializationExpression, complex):
    __hash__ = complex.__hash__


@dataclass
class _TraceControl:
    decisions: Mapping[str, bool]
    guards: frozenset
    known: dict[str, bool] = field(default_factory=dict)


class _TraceBranch(Exception):
    def __init__(self, condition: _Expression) -> None:
        self.condition = condition


class _TraceBudgetExceeded(TypeError):
    """Tracing stopped before its branch tree could grow beyond the shared work limit."""


@dataclass
class _TraceFailure:
    error: ValueError


class _NativeDelayHistory:
    """Equation-time view of one generated accepted-signal history."""

    def __init__(self, member: str, kind: str) -> None:
        self.member, self.kind = member, kind

    def __call__(self, t: Any) -> _Expression:
        time = _Expression.of(t)
        return _Expression(f"{self.member}.value({time.code})", self.kind, pure=False)

    def integral_squared(self, stop: Any) -> _Expression:
        time = _Expression.of(stop)
        return _Expression(
            f"{self.member}.integral_squared({time.code})", "real", pure=False,
        )

    def derivative(self, t: Any) -> _Expression:
        time = _Expression.of(t)
        return _Expression(f"{self.member}.derivative({time.code})", self.kind, pure=False)


_TRACE_CONTROL: ContextVar[_TraceControl | None] = ContextVar(
    "peslite_cpp_trace_control", default=None
)


@dataclass(frozen=True)
class _RuntimeParameter:
    path: str
    member: str
    default: float | int | bool
    derived: bool = False


class _RuntimeParameters:
    """Scalar parameters and unit commands selected through the shared export interface."""

    def __init__(self, p: Any, requested: tuple[str, ...], *, internal=(), exclude=()) -> None:
        self.source = p
        internal = tuple(internal)
        self.internal = frozenset(internal)
        available = {path: _RuntimeParameter(path, "param_" + _identifier(path), value, derived)
                     for path, value, derived in parameter_leaves(p)}
        if requested:
            available.update((path, _RuntimeParameter(path, "param_" + _identifier(path), value))
                             for path, value in connection_defaults(p))

        selected = list(available) if "all" in requested else []
        selected += [path for prefix in requested if prefix != "all" for path in available
                     if path == prefix or path.startswith(prefix + ".")]
        selected += [prefix for prefix in requested if prefix != "all" and not any(
            path == prefix or path.startswith(prefix + ".") for path in available)]
        selected = list(dict.fromkeys(selected))
        unknown = [path for path in selected if path not in available]
        if unknown:
            known = ", ".join(available)
            raise ValueError(
                f"parameter {unknown[0]!r} is not variable"
                + (f"; available: {known}" if known else "")
            )
        self.selected = tuple(available[path] for path in selected if path not in exclude)
        for path in internal:
            value = self.at(p, path)
            if path not in available and isinstance(value, bool):
                available[path] = _RuntimeParameter(
                    path, "param_" + _identifier(path), value
                )
        self.available = available
        unknown_internal = [path for path in internal if path not in available]
        if unknown_internal:
            raise ValueError(f"event parameter {unknown_internal[0]!r} is not variable")
        self.tracked = tuple(dict.fromkeys((
            *self.selected,
            *(available[path] for path in internal),
        )))
        if len({item.member for item in self.tracked}) != len(self.tracked):
            raise ValueError("exported parameter names collide after C++ identifier normalization")
        self.by_path = {item.path: item for item in self.tracked}
        self.guards = {}
        self.structural_guards = {}
        self.initializers = {}
        self._expression_dependencies = {}
        self._equation_counter = 0
        self._parameter_dependencies = {}
        self.copies = {}
        self.object_updates = {}
        self.object_copies = {}
        self._contains_parameters = {}
        self.checking_layout = False
        self.base = getattr(p, "base", None)
        self.derived_defaults = getattr(p, "derived_defaults", ())
        self.p = self.copy(p)
        if self.tracked:
            assignments, changes, before = {}, [], self.p
            for change in p.changes:
                after = self.copy(change.params) if change.params is not None else before
                paths = list(change.paths)
                values = dict(_event_assignments(before, p.events[change.event]))
                for path, value in values.items():
                    if path not in change.connections:
                        assignments[path] = value
                    if (path in self.by_path or isinstance(value, _InitializationExpression)) and path not in paths:
                        paths.append(path)
                if change.params is not None:
                    for path, value in assignments.items():
                        self.put(after, path, value)
                changes.append(replace(change, params=after if change.params is not None else None,
                                       paths=tuple(paths), values=values))
                before = after
            self.p.__dict__["changes"] = tuple(changes)
        self.initial_p = self.p
        for change in self.p.changes:
            if (change.t <= p.simulation.initial.t + TIME_EPS
                    and any(path not in change.connections for path in change.paths)):
                self.initial_p = change.params
        self.initial_copies = {}
        if self.initial_p is not self.p:
            self._initial_copies(p, self.initial_p)
        self.checking_layout = True

    def _initial_copies(self, original, initialized):
        """Bind construction inputs to the ordinary parameter state at the initial instant."""
        if is_dataclass(original) and not isinstance(original, type):
            self.initial_copies[id(original)] = initialized
            for item in fields(original):
                if item.name not in {"events", "changes"}:
                    self._initial_copies(getattr(original, item.name), getattr(initialized, item.name))
        elif isinstance(original, dict):
            self.initial_copies[id(original)] = initialized
            for key in original.keys() & initialized.keys():
                self._initial_copies(original[key], initialized[key])

    def construction_parameters(self, value):
        if id(value) in self.initial_copies:
            return self.initial_copies[id(value)]
        if isinstance(value, (tuple, list)):
            return _sequence_like(value, (self.construction_parameters(item) for item in value))
        return self.copy(value)

    @staticmethod
    def at(value, path):
        for field in path.split("."):
            value = value[field] if isinstance(value, dict) else getattr(value, field)
        return value

    @staticmethod
    def put(value, path, replacement):
        *head, tail = path.split(".")
        for field in head:
            value = value[field] if isinstance(value, dict) else getattr(value, field)
        if isinstance(value, dict):
            value[tail] = replacement
        else:
            object.__setattr__(value, tail, replacement)

    def cached(self, value):
        if value.code.startswith("parameters.") or value.code.startswith("initial_"):
            return value
        key = value.code, value.kind
        member = self.initializers.setdefault(key, f"initial_{len(self.initializers)}")
        self._expression_dependencies.setdefault(member, value.code)
        return value.wrap(_Expression(member, value.kind), value.default)

    def initialization_members(self):
        return [f"{_CPP_TYPES[kind]} {member} = {code};"
                for (code, kind), member in self.initializers.items()]

    def refresh_assignments(self, paths) -> list[str]:
        """Refresh cached derived expressions affected by changed root parameters."""
        changed = set(paths)
        return [
            f"{member} = {code};"
            for (code, _kind), member in self.initializers.items()
            if changed.intersection(self.parameter_dependencies((code,))[code] or ())
        ]

    @cached_property
    def _parameter_members(self):
        members = {item.member: item.path for item in self.tracked}
        members.update({"given_" + item.member: item.path for item in self.tracked if item.derived})
        return members

    def expression_symbols(self, code):
        """Yield leaf symbols through shared scalar expressions without expanding strings."""
        seen, pending = set(), [code]
        while pending:
            text = pending.pop()
            for name in re.findall(r"\b[A-Za-z_]\w*(?:::\w+)*\b", text):
                if name in self._expression_dependencies:
                    if name not in seen:
                        seen.add(name)
                        pending.append(self._expression_dependencies[name])
                else:
                    yield name

    def parameter_dependencies(self, expressions):
        """Resolve pure parameter coefficients through the scalar dependency DAG.

        Unknown run-time symbols are rejected rather than treated as constants. No parameter
        values are tried, and cached initializers are visited at most once per expression.
        """
        expressions = tuple(expressions)
        members = self._parameter_members
        def resolve(code):
            paths = set()
            for name in self.expression_symbols(code):
                if name in members:
                    paths.add(members[name])
                elif name not in {"parameters", "true", "false", "Complex"} and not name.startswith("std::"):
                    return None
            return tuple(sorted(paths))

        for code in expressions:
            if code not in self._parameter_dependencies:
                self._parameter_dependencies[code] = resolve(code)
        return {code: self._parameter_dependencies[code] for code in expressions}

    def validation(self):
        return "\n        ".join(
            f"if ({condition}) throw std::runtime_error("
            f"{_cpp_string('invalid parameter combination or changed structural specialization: ' + code)});"
            for code, condition in self.validation_conditions())

    def _validation_expression(self, code: str) -> str:
        """Expand equation-local DAG names to expressions visible during initialization."""
        local = re.compile(r"\b(equation_\d+_\d+)\b(?:\(\))?")

        def expand(text: str, active: frozenset[str] = frozenset()) -> str:
            def replace(match: re.Match) -> str:
                name = match.group(1)
                dependency = self._expression_dependencies.get(name)
                if dependency is None or name in active:
                    return match.group(0)
                return f"({expand(dependency, active | {name})})"

            return local.sub(replace, text)

        return expand(code)

    def validation_conditions(self):
        return [(code, f"{'!' if expected else ''}({self._validation_expression(code)})")
                for code, expected in self.guards]

    def contains_parameters(self, value):
        if isinstance(value, _InitializationExpression):
            return True
        if id(value) in self._contains_parameters:
            return self._contains_parameters[id(value)]
        self._contains_parameters[id(value)] = False
        if isinstance(value, dict):
            values = value.values()
        elif isinstance(value, (tuple, list)):
            values = value
        elif inspect.isroutine(value) or isinstance(value, type):
            return False
        else:
            values = (getattr(value, field) for field in _record_fields(value))
        result = any(self.contains_parameters(item) for item in values)
        self._contains_parameters[id(value)] = result
        return result

    def pair(self, original, initialized, seen=None):
        """Find initialized parameter expressions without replacing live state or wiring."""
        if seen is None:
            self._contains_parameters.clear()
            seen = set()
        if isinstance(initialized, _InitializationExpression):
            return self.cached(initialized)
        if isinstance(original, (Netlist, NetlistElement, Port)):
            return original
        if not self.contains_parameters(initialized):
            return original
        if isinstance(original, (tuple, list)) and isinstance(initialized, type(original)):
            if len(original) != len(initialized):
                raise TypeError("parameter initialization changes a collection's layout")
            return _sequence_like(original, (self.pair(left, right, seen)
                                              for left, right in zip(original, initialized)))
        if isinstance(original, dict) and isinstance(initialized, dict):
            if original.keys() != initialized.keys():
                raise TypeError("parameter initialization changes an object's fields")
            return {key: self.pair(value, initialized[key], seen)
                    for key, value in original.items()}
        if type(original) is not type(initialized) or inspect.isroutine(original):
            return original
        if not hasattr(original, "__dict__") and not hasattr(type(original), "__slots__"):
            return original
        if id(original) in seen:
            return original
        seen.add(id(original))
        changes = self.object_updates.setdefault(id(original), {})
        for name in _record_fields(original):
            if not hasattr(initialized, name):
                continue
            left, right = getattr(original, name), getattr(initialized, name)
            if not self.contains_parameters(right):
                continue
            if (isinstance(right, _InitializationExpression)
                    and name in _constructor_parameters(type(original))
                    and isinstance(left, numbers.Number) and left != right.default):
                if is_dataclass(original) and not original.__dataclass_params__.frozen:
                    # Mutable value records may now hold an initial observation, not the
                    # constructor's placeholder. Preserve that live value.
                    continue
                raise TypeError(
                    f"{type(original).__name__}.{name}: a factory changed this initialized "
                    "parameter outside its recorded construction; it cannot be silently replaced"
                )
            if inspect.isroutine(left) or isinstance(left, type):
                continue
            try:
                changes[name] = self.pair(left, right, seen)
            except TypeError as exc:
                raise TypeError(f"{type(original).__name__}.{name}: {exc}") from exc
        return original

    def object(self, original):
        """A shallow parameterized view; state records and model identities stay unchanged."""
        if isinstance(original, _InitializationExpression):
            return self.cached(original)
        if id(original) in self.copies:
            return self.copies[id(original)]
        if isinstance(original, tuple):
            return _sequence_like(original, (self.object(value) for value in original))
        if isinstance(original, list):
            return [self.object(value) for value in original]
        if isinstance(original, dict):
            return {key: self.object(value) for key, value in original.items()}
        if id(original) not in self.object_updates:
            return original
        if id(original) in self.object_copies:
            return self.object_copies[id(original)]
        clone = _ControlGenerator._copy_block(original)
        self.object_copies[id(original)] = clone
        updates = self.object_updates[id(original)]
        for name in _record_fields(original):
            if name not in {"state", "input", "output"}:
                value = updates.get(name, getattr(original, name))
                object.__setattr__(clone, name, self.object(value))
        for name in _record_fields(original):
            value = getattr(original, name)
            if getattr(value, "__self__", None) is original:
                object.__setattr__(clone, name, value.__func__.__get__(clone, type(clone)))
        return clone

    def initial_value(self, record, field):
        return self.object_updates.get(id(record), {}).get(field, getattr(record, field))

    def copy(self, value, path=""):
        if path in self.by_path and not isinstance(self.by_path[path].default, bool):
            item = self.by_path[path]
            return _InitializationExpression.make(
                _Expression("parameters." + item.member, "real"), item.default, self)
        if id(value) in self.copies:
            return self.copies[id(value)]
        if is_dataclass(value):
            clone = copy.copy(value)
            self.copies[id(value)] = clone
            if hasattr(clone, "__dict__"):
                for parent in type(clone).__mro__:
                    for key, descriptor in vars(parent).items():
                        if isinstance(descriptor, cached_property):
                            vars(clone).pop(key, None)
            for item in fields(value):
                if item.init:
                    if item.metadata.get("internal"):
                        object.__setattr__(clone, item.name, getattr(value, item.name))
                        continue
                    child = path if item.name == "_unit_fields" else (
                        f"{path}.{item.name}" if path else item.name)
                    object.__setattr__(clone, item.name, self.copy(getattr(value, item.name), child))
            if isinstance(clone, (UnitParams, ACVoltageSource.Params)):
                prefix = path + "." if path else ""
                defaults = sorted(
                    (item[len(prefix):] for item in self.derived_defaults
                     if item.startswith(prefix)),
                    key=lambda key: (key.count("."), key),
                )
                if isinstance(clone, UnitParams):
                    children = tuple(name + "." for name in unit_type(clone.type).children)
                    defaults = [item for item in defaults if not item.startswith(children)]
                base = self.copy(self.base, "base")
                # Event schedules are structural metadata. Their parameter writes are traced
                # separately at root paths; copying snapshots here would bind them as unit fields.
                args = (base, value.events) if isinstance(value, UnitParams) else (base,)
                for derived in defaults:
                    self.put(clone, derived, None)
                clone = clone.resolved(*args)
                for index, derived in enumerate(defaults):
                    key = f"{path}.{derived}"
                    item = self.by_path.get(key)
                    if item is not None:
                        fallback = self.at(clone, derived)
                        code = (f"(parameters.given_{item.member} ? parameters.{item.member} : "
                                f"({_Expression.of(fallback).code}))")
                        self.put(clone, derived, _InitializationExpression.make(
                            _Expression(code, "real"), item.default, self))
                    for remaining in defaults[index + 1:]:
                        self.put(clone, remaining, None)
                    clone = clone.resolved(*args)
                self.copies[id(value)] = clone
            return clone
        if isinstance(value, dict):
            clone = {key: self.copy(item, f"{path}.{key}" if path else key)
                     for key, item in value.items()}
            self.copies[id(value)] = clone
            return clone
        if isinstance(value, tuple):
            return tuple(self.copy(item) for item in value)
        if isinstance(value, list):
            return [self.copy(item) for item in value]
        return value

    def value(self, path: str, value: Any) -> str:
        item = self.by_path.get(path)
        if item is None:
            return _literal(value) if isinstance(value, bool) else _number(value)
        if isinstance(item.default, bool):
            return "parameters." + item.member
        stored = self.at(self.initial_p, path)
        return stored.code if isinstance(stored, _Expression) else _number(stored)

    def declarations(self) -> str:
        members = "\n    ".join(
            f"{'long long' if isinstance(item.default, int) else 'double'} "
            f"{item.member} = "
            + _number(
                self.at(self.initial_p, item.path)
                if isinstance(item.default, bool) and item.path in self.internal
                else item.default
            )
            + ";"
            + (f"\n    bool given_{item.member} = false;"
               if item.derived or isinstance(item.default, bool) else "")
            for item in self.tracked
        )
        return f"struct RuntimeParameters {{\n    {members}\n}};" if members else "struct RuntimeParameters {};"

    def setters(self) -> str:
        cases: list[str] = []
        for item in self.selected:
            condition = self.invalid_value(item, "value")
            validation = (
                f" if ({condition}) throw std::runtime_error(\"invalid value for {item.path}\");"
                if condition else ""
            )
            cases.append(
                f"if (path == {_cpp_string(item.path)}) {{ const double value = parse_number(text);"
                f"{validation} parameters.{item.member} = value;"
                + (f" parameters.given_{item.member} = true;"
                   if item.derived or isinstance(item.default, bool) else "")
                + " return true; }"
            )
        return "\n    ".join(cases)

    @staticmethod
    def invalid_value(item, value):
        checks = [f"!std::isfinite({value})" if math.isfinite(item.default)
                  else f"std::isnan({value})"]
        if isinstance(item.default, int):
            checks.append(f"std::trunc({value}) != {value}")
        if isinstance(item.default, bool):
            checks.append(f"({value} != 0 && {value} != 1)")
        return " || ".join(checks)

    def listing(self) -> str:
        lines = []
        for item in self.selected:
            value = ("parameters." + item.member if isinstance(item.default, bool)
                     else _Expression.of(self.at(self.p, item.path)).code)
            lines.append(f"std::cout << {_cpp_string(item.path + '  value=')} << {value} << '\\n';")
        return "\n    ".join(lines)

    def resolved_template(self, interface_text: str = "") -> tuple[str, list[tuple[str, str]]]:
        if not self.selected:
            return dumps(self.source, interface_text), []
        replacements: list[tuple[str, str]] = []
        public = {item.path for item in self.selected}

        def written(value):
            if isinstance(value, _InitializationExpression):
                dependencies = self.parameter_dependencies((value.code,))[value.code] or ()
                if public.isdisjoint(dependencies):
                    return value.default
                marker = f"__PESLITE_RUNTIME_PARAMETER_{len(replacements)}__"
                replacements.append((marker, f"yaml_number({value.code})"))
                return marker
            if isinstance(value, dict):
                return {key: written(item) for key, item in value.items()}
            if isinstance(value, (list, tuple)):
                return [written(item) for item in value]
            return value

        tree = written(_written_out(self.p))
        for item in self.selected:
            if isinstance(item.default, bool):
                marker = f"__PESLITE_RUNTIME_PARAMETER_{len(replacements)}__"
                original = self.at(self.p, item.path)
                fallback = "null" if original is None else str(int(original))
                replacements.append((marker, f"parameters.given_{item.member} ? "
                                     f"yaml_number(parameters.{item.member}) : {_cpp_string(fallback)}"))
                self.put(tree, item.path, marker)
        try:
            import yaml  # type: ignore
            body = yaml.safe_dump(tree, sort_keys=False)
        except ImportError:  # pragma: no cover
            body = json.dumps(tree, indent=2) + "\n"
            for marker, _expression in replacements:
                body = body.replace(json.dumps(marker), marker)
        return _native_text(body, interface_text), replacements


class _ModelGenerator:
    """Turn Model's fixed state and connection plans into straight-line C++."""

    def __init__(self, simulation: Any, runtime: _RuntimeParameters, *,
                 zoh_initial: Mapping[str, Any] | None = None) -> None:
        runtime = runtime if runtime is not None else _RuntimeParameters(simulation.p, ())
        self.simulation = simulation
        self.p = runtime.p
        self.runtime = runtime
        self.system = simulation.system
        self.model = self.system.model
        self.subsystem_name = {id(sub): name for name, sub in zip(self.model.names, self.model.subsystems)}
        self.prefix = {id(sub): f"s{index}" for index, sub in enumerate(self.model.subsystems)}
        unsupported = [
            f"{name} ({type(sub).__name__})"
            for name, sub in zip(self.model.names, self.model.subsystems)
            if not getattr(sub, "cpp_export", True)
        ]
        if unsupported:
            raise TypeError(
                "C++ export: subsystem(s) have no native generator: " + ", ".join(unsupported)
            )
        self.component_subsystem = {}
        for sub in self.model.subsystems:
            component = getattr(sub, "equation_owner", sub)
            if component is not sub:
                self.component_subsystem[id(component)] = sub
                self.subsystem_name.setdefault(id(component), self.subsystem_name[id(sub)])
                self.prefix.setdefault(id(component), self.prefix[id(sub)])
        self.record_fields: dict[int, dict[str, str]] = {}
        self.record_types: dict[tuple[int, str], str] = {}
        self._unit_control_inputs: dict[int, dict[str, _Expression]] = {}
        self._unit_measurements: dict[int, dict[str, _Expression]] = {}
        self._solver_observations: dict[tuple[int, str], tuple[str, Any, str]] = {}
        self._observation_entries: dict[str, tuple[str, str]] = {}
        self._required_observations: set[str] = set()
        self._observed_values: dict[str, str] = {}
        self._algebraic_index = {id(loop): index
                                 for index, loop in enumerate(self.model.algebraic_loops)}
        self._algebraic_plans = {}
        self.diagnostics = []
        self.state_index: dict[tuple[int, str], tuple[int, bool]] = {
            (id(state), name): (index, is_complex)
            for state, name, index, is_complex in self.model._state_ops
        }
        self.zoh_fields: dict[tuple[int, str], str] = {}
        self.zoh_initial: dict[str, Any] = {}
        self._coefficient_plans = {}
        self._coefficient_topologies = {}
        self._dynamic_netlist_traces = {}
        # Symbolic right-hand sides by their input codes, shared by every term pool.
        self._dynamic_netlist_solutions = {}
        # Matrix eliminations and normalized solutions shared across output stages.
        self._dynamic_netlist_factors = {}
        self._dynamic_netlist_programs = {}
        self.event_parameter_bindings: dict[str, tuple[bool, str | None]] = {}
        self._runtime_networks = {}
        self.equation_bindings = {}
        self.equation_members = {}
        self.equation_references = {}
        self._equation_method_plans = {}
        self._equation_method_roots = {}
        for circuit in self.system.circuits:
            for component, callback in circuit._hooks:
                owner = self.component_subsystem.get(id(component), component)
                self._equation_method_roots.setdefault(id(owner), set()).add(callback.__name__)
        for sub in self.model.subsystems:
            read = getattr(sub, "equation_state_bindings", None)
            if read is None:
                continue
            bindings = read()
            if not bindings:
                continue
            self.equation_bindings[id(sub)] = bindings
            component = getattr(sub, "equation_owner", sub)
            if component is not sub:
                component_read = getattr(component, "equation_state_bindings", None)
                self.equation_bindings[id(component)] = (
                    {} if component_read is None else component_read()
                )
            for owner, attribute in bindings.values():
                key = id(owner), attribute
                value = getattr(owner, attribute)
                self.equation_members.setdefault(key, (
                    f"{self.prefix[id(sub)]}_memory_{len(self.equation_members)}",
                    "bool" if isinstance(value, bool) else
                    "complex" if isinstance(value, complex) else "real", owner, attribute,
                ))
        self.storage_coefficients = {
            (id(owner.state), storage.state): storage.scale * storage.value
            for owner in self.model.subsystems
            for storage in getattr(
                runtime.object(getattr(owner, "equation_owner", owner)), "storage", ()
            )
        }
        for label, targets in self.model._zoh_targets.items():
            member = f"hold_{_identifier(label)}"
            record, field = targets[0]
            self.zoh_initial[label] = (
                getattr(record, field) if zoh_initial is None else zoh_initial[label]
            )
            for record, field in targets:
                self.zoh_fields[id(record), field] = member
        self._discover_records()
        self.accepted_histories = tuple(
            signal
            for subsystem in self.model.subsystems
            for signal in getattr(subsystem, "accepted_histories", ())
        )
        histories = [signal.history for signal in self.accepted_histories]
        if len({id(history) for history in histories}) != len(histories):
            raise TypeError("an accepted history must be bound to exactly one signal")
        self.history_members = {
            id(history): f"accepted_history_{index}"
            for index, history in enumerate(histories)
        }
        self.history_proxies = {
            id(history): _NativeDelayHistory(
                self.history_members[id(history)],
                "complex" if isinstance(history.initial, complex) else "real",
            )
            for history in histories
        }
        self.equation_references.update(self.history_proxies)
        physical_ports = tuple(
            (subsystem, port, voltage, current)
            for subsystem in self.model.subsystems
            for port, _group, voltage, current in getattr(subsystem, "port_values", ())
        )
        self.physical_port_fields = {
            id(port): (subsystem.output, voltage, subsystem.output, current)
            for subsystem, port, voltage, current in physical_ports
        }
        self.physical_ports = {id(port): port for _subsystem, port, _voltage, _current in physical_ports}
        self.enabled_by = {
            id(subsystem): f"u_{_identifier(name)}_gates"
            for name, unit in self.system.units.items()
            for subsystem in unit.enabled_subsystems()
        }
        self.continuous_units = {
            id(unit.ctrl): _make_unit_generator(name, unit, self)
            for name, unit in self.system.units.items() if unit.continuous and unit.ctrl is not None
        }
        self._algebraic_fields = {}
        self._discrete_fields = {
            (id(sub.state), field): sub.state
            for _name, sub in self.system.event_subsystems
            for field in sub.get_state()
        }

        # Network declarations are already required for native equation lowering. Replay their
        # parameter bindings now so structural guards participate in the same diagnostics pass.
        for circuit in self.system.circuits:
            self._circuit_coefficients(circuit)
        self.resolve_equations()

    def resolve_equations(self) -> None:
        """Lower equations after native lifecycle writers have been bound."""
        self._algebraic_plans.clear()
        self._algebraic_fields.clear()
        self.diagnostics.clear()
        # Retain exactly the record fields read at the start of the next iterative solve.
        for loop in self.model.algebraic_loops:
            if self._algebraic_plan(loop) is not None:
                continue
            for record, name in self._algebraic_seeds(loop):
                self._algebraic_fields[id(record), name] = record
        for key in self.state_index.keys() | self.zoh_fields.keys():
            self._algebraic_fields.pop(key, None)
        structural = self.runtime.parameter_dependencies(
            condition for condition, _expected in self.runtime.structural_guards
        )
        parameters = tuple(sorted({
            path for paths in structural.values() if paths is not None for path in paths
        }))
        if parameters:
            self.diagnostics.append({
                "code": "conditional-network-structure",
                "parameters": parameters,
                "message": "Retained parameters " + ", ".join(parameters)
                + " control the declared circuit structure.",
            })

    def breaker_lines(self, branch: SeriesRLC, open_expression: str) -> list[str]:
        """Render the state transition implemented by ``SeriesRLC`` breaker methods."""
        flag = self._equation_attributes(branch)["breaker_open"].code

        def transition(owner):
            if _Expression(open_expression, "bool"):
                owner.open_breaker()
            else:
                owner.close_breaker()

        updates = self._trace_transition_call(
            branch, transition.__get__(branch, type(branch)), (),
            "breaker_" + self.prefix[id(branch)],
        )
        return [f"{flag} = {open_expression};", *(["{", *updates, "}"] if updates else [])]

    def ramp_member_names(self, owner: Any, source: Any) -> tuple[str, str, str] | None:
        """Return native member names for a source with a connection ramp."""
        if source is None or not callable(source) or not hasattr(source, "ramp"):
            return None
        owner = getattr(owner, "equation_owner", owner)
        tag = self.prefix[id(owner)]
        return "source_start_" + tag, "source_duration_" + tag, "source_ramp_" + tag

    def unit_control_inputs(self, unit: Any) -> dict[str, _Expression]:
        """Trace one unit's public control boundary once per export."""
        key = id(unit)
        if key not in self._unit_control_inputs:
            self._unit_control_inputs[key] = self.trace_element_values(unit, unit.control_inputs)
        return self._unit_control_inputs[key]

    def unit_measurements(self, unit: Any) -> dict[str, _Expression]:
        """Trace the physical channels read by one unit's ADC once per export."""
        key = id(unit)
        if key not in self._unit_measurements:
            self._unit_measurements[key] = self.trace_element_values(unit, unit.ports.read)
        return self._unit_measurements[key]

    def _discover_records(self) -> None:
        for sub in self.model.subsystems:
            tag = self.prefix[id(sub)]
            for role in ("state", "input", "output"):
                record = getattr(sub, role)
                mapped = self.record_fields.setdefault(id(record), {})
                for field in _record_fields(record):
                    mapped.setdefault(field, f"{tag}_{role}_{_identifier(field)}")
                    value = getattr(record, field)
                    self.record_types[id(record), field] = (
                        "bool" if isinstance(value, bool) else
                        "complex" if isinstance(value, complex) else "real"
                    )

    def value(self, record: Any, field: str) -> str:
        try:
            return self.record_fields[id(record)][field]
        except KeyError as exc:  # an exporter bug, not a configuration restriction
            raise RuntimeError(f"C++ export: unregistered record field {field!r}") from exc

    def state_value(self, key: tuple[int, str]) -> str:
        """Read one declared ODE state in solver scope, outside output evaluation."""
        index, is_complex = self.state_index[key]
        return f"Complex{{y[{index}], y[{index + 1}]}}" if is_complex else f"y[{index}]"

    @staticmethod
    def _normalise_trace(value: Any) -> Any:
        if value is None:
            return None
        if isinstance(value, dict):
            return {str(key): _ModelGenerator._normalise_trace(item)
                    for key, item in value.items()}
        if isinstance(value, (tuple, list)):
            return tuple(_ModelGenerator._normalise_trace(item) for item in value)
        if isinstance(value, _Symbolic):
            return value
        if isinstance(value, (_Expression, numbers.Number)):
            return _Expression.of(value)
        if hasattr(value, "shape") and hasattr(value, "flat"):
            return tuple(_ModelGenerator._normalise_trace(item) for item in value.flat)
        return _Expression.of(value)

    @staticmethod
    def _merge_trace(condition: _Expression, when_false: Any, when_true: Any) -> Any:
        if when_false is None or when_true is None:
            if when_false is when_true:
                return None
            raise TypeError("an equation branch cannot add or remove an optional result")
        if isinstance(when_false, _TraceFailure) and isinstance(when_true, _TraceFailure):
            return when_false
        def failure_like(value, failure):
            if isinstance(value, dict):
                return {key: failure_like(item, failure) for key, item in value.items()}
            if isinstance(value, tuple):
                return tuple(failure_like(item, failure) for item in value)
            kind = _Expression.of(value).kind
            return _Expression(f"([]() -> {_CPP_TYPES[kind]} {{ throw std::runtime_error("
                               f"{_cpp_string(str(failure.error))}); }}())", kind, pure=True)
        if isinstance(when_false, _TraceFailure):
            when_false = failure_like(when_true, when_false)
        if isinstance(when_true, _TraceFailure):
            when_true = failure_like(when_false, when_true)

        def structural_choice(message: str):
            if not isinstance(condition, _InitializationExpression):
                raise TypeError(message)
            expected = bool(condition.default)
            code = (condition.code if condition.kind == "bool"
                    else f"(({condition.code}) != 0.0)")
            condition.runtime.guards.setdefault((code, expected), None)
            return when_true if expected else when_false

        if isinstance(when_false, dict) and isinstance(when_true, dict):
            if when_false.keys() != when_true.keys():
                return structural_choice("a symbolic branch changes the equation output names")
            return {key: _ModelGenerator._merge_trace(condition, when_false[key], when_true[key])
                    for key in when_false}
        if isinstance(when_false, tuple) and isinstance(when_true, tuple):
            if len(when_false) != len(when_true):
                return structural_choice("a symbolic branch changes the number of state derivatives")
            return tuple(_ModelGenerator._merge_trace(condition, left, right)
                         for left, right in zip(when_false, when_true))
        if isinstance(when_false, _Symbolic) or isinstance(when_true, _Symbolic):
            return np.where(_symbolic_node(condition), _symbolic_node(when_true),
                            _symbolic_node(when_false))
        left, right = _Expression.of(when_false), _Expression.of(when_true)
        if (left.code, left.kind) == (right.code, right.kind):
            return left
        if left.kind == right.kind == "bool":
            if (left.code, right.code) == ("false", "true"):
                return condition
            if (left.code, right.code) == ("true", "false"):
                return _Expression(f"!({condition.code})", "bool", pure=condition.pure)
            if left.code == condition.code:
                return condition if right.code == "true" else right
            if right.code == condition.code:
                return condition if left.code == "false" else left
        kind = "complex" if "complex" in (left.kind, right.kind) else (
            "bool" if left.kind == right.kind == "bool" else "real"
        )
        if kind == "complex":
            if left.kind != "complex":
                left = _Expression(f"Complex{{{left.code}, 0.0}}", "complex", pure=left.pure)
            if right.kind != "complex":
                right = _Expression(f"Complex{{{right.code}, 0.0}}", "complex", pure=right.pure)
        code = f"(({condition.code}) ? ({right.code}) : ({left.code}))"
        trace = _CONDITIONAL_DEPENDENCIES.get()
        if trace is not None and trace[0].parameter_dependencies((condition.code,))[condition.code]:
            common = (set(trace[0].expression_symbols(left.code))
                      & set(trace[0].expression_symbols(right.code)))
            # The condition itself and reads shared by both branches remain unconditional.
            replacement = " ".join(sorted(common)) + " " + condition.code
            trace[1][code] = ((condition.code, right.code, replacement),
                             (f"!({condition.code})", left.code, replacement))
        return _Expression(code, kind, pure=condition.pure and left.pure and right.pure)

    def _trace(self, run: Any, decisions: Mapping[str, bool] | None = None, *,
               budget=None, guards=None) -> Any:
        """Trace pure scalar arithmetic, exploring state-dependent Python branches."""
        decisions = {} if decisions is None else decisions
        budget = [0] if budget is None else budget
        budget[0] += 1
        if budget[0] > _TRACE_WORK_BUDGET:
            raise _TraceBudgetExceeded("equation tracing exceeds its branch-work budget")
        if guards is None:
            parent = _TRACE_CONTROL.get()
            guards = parent.guards if parent is not None else frozenset(self.runtime.guards)
        token = _TRACE_CONTROL.set(_TraceControl(decisions, guards))
        branch: _TraceBranch | None = None
        try:
            return self._normalise_trace(run())
        except _TraceBranch as exc:
            branch = exc
        except ValueError as exc:
            if not decisions:
                raise
            return _TraceFailure(exc)
        finally:
            _TRACE_CONTROL.reset(token)
        assert branch is not None
        when_false = self._trace(
            run, {**decisions, branch.condition.code: False}, budget=budget, guards=guards
        )
        when_true = self._trace(
            run, {**decisions, branch.condition.code: True}, budget=budget, guards=guards
        )
        result = self._merge_trace(branch.condition, when_false, when_true)
        if not decisions and isinstance(result, _TraceFailure):
            raise result.error
        return result

    def _trace_alternatives(self, run: Any) -> list[tuple[_Expression, Any]]:
        """Retain correlated branch leaves for declarations whose cases must stay concrete."""
        alternatives: list[tuple[_Expression, Any]] = []
        budget = [0]

        def explore(decisions: Mapping[str, bool]) -> None:
            budget[0] += 1
            if budget[0] > _TRACE_WORK_BUDGET:
                raise _TraceBudgetExceeded("declaration tracing exceeds its branch-work budget")
            token = _TRACE_CONTROL.set(_TraceControl(decisions, frozenset(self.runtime.guards)))
            branch = None
            try:
                value = run()
            except _TraceBranch as exc:
                branch = exc
            finally:
                _TRACE_CONTROL.reset(token)
            if branch is not None:
                explore({**decisions, branch.condition.code: False})
                explore({**decisions, branch.condition.code: True})
                return
            terms = [code if selected else f"!({code})"
                     for code, selected in decisions.items()]
            alternatives.append((_Expression(" && ".join(terms) or "true", "bool"), value))

        explore({})
        return alternatives

    def _equation_method_plan(self, owner, bindings):
        """Use ordinary annotated method boundaries to keep independent branches separate."""
        if id(owner) not in self._equation_method_plans:
            objects = {id(owner): owner, **{id(part): part for part, _attribute in bindings.values()}}
            pending = [
                'rhs', 'set_outputs', 'set_ac_voltage', 'set_dc_current', 'get_state',
                'commutation_margin', 'commutate', 'next_commutation_time', 'project_state',
                'diagnostics', *self._equation_method_roots.get(id(owner), ()),
            ]
            visited, plan = set(), []
            while pending:
                name = pending.pop()
                if name in visited:
                    continue
                visited.add(name)
                for part in objects.values():
                    method = getattr(part, name, None)
                    if not inspect.ismethod(method):
                        continue
                    function = method.__func__
                    codes = [function.__code__]
                    while codes:
                        code = codes.pop()
                        pending.extend(code.co_names)
                        codes.extend(value for value in code.co_consts if inspect.iscode(value))
                    annotation = inspect.signature(function).return_annotation
                    returns_none = annotation in (None, type(None), 'None')
                    scalar = annotation in (float, int, bool, complex, tuple, 'float', 'int',
                                            'bool', 'complex', 'tuple')
                    if (returns_none or scalar) and hasattr(part, '__dict__'):
                        plan.append((id(part), name, function, returns_none))
            self._equation_method_plans[id(owner)] = tuple(plan)
        return self._equation_method_plans[id(owner)]

    def _equation_clone(self, owner: Any,
                        attributes: dict[str, _Expression] | None = None, *, bound=None,
                        bind_aliased_parts: bool = False) -> Any:
        clone = copy.copy(self.runtime.object(owner))
        records = {}
        for name, value in (vars(owner).items() if hasattr(owner, "__dict__") else ()):
            if getattr(value, "__self__", None) is owner:
                setattr(clone, name, self._rebind(value, clone))
        for role in ("state", "input", "output"):
            original = getattr(owner, role)
            record = copy.copy(original)
            for field in _record_fields(original):
                setattr(record, field, _Expression(self.value(original, field),
                                                   self.record_types[id(original), field]))
            setattr(clone, role, record)
            records[id(original)] = record
        ports = {}
        for name, value in (vars(owner).items() if hasattr(owner, "__dict__") else ()):
            if isinstance(value, Port) and value.component is owner:
                port = copy.copy(value)
                port.component = clone
                physical = getattr(self, "physical_port_fields", {}).get(id(value))
                if physical is not None:
                    effort_record, effort_field, flow_record, flow_field = physical
                    port.voltage = _Expression(
                        self.value(effort_record, effort_field),
                        self.record_types[id(effort_record), effort_field],
                    )
                    port.current = _Expression(
                        self.value(flow_record, flow_field),
                        self.record_types[id(flow_record), flow_field],
                    )
                setattr(clone, name, port)
                ports[id(value)] = port
        # Composite parts may alias a parent's state record (for example a DC capacitor).
        # Preserve that alias in the equation copy without cloning the connected model graph.
        aliased_parts = {}
        for name, value in (list(vars(clone).items()) if hasattr(clone, "__dict__") else ()):
            record = records.get(id(getattr(value, "state", None)))
            if record is not None:
                part = copy.copy(value)
                part.state = record
                for role in ("input", "output"):
                    inner = getattr(value, role, None)
                    if inner is not None:
                        setattr(part, role, records.get(id(inner), copy.copy(inner)))
                setattr(clone, name, part)
                aliased_parts[id(value)] = part
        bindings = self.equation_bindings.get(id(owner), {})
        copies = {id(owner): clone}
        if bind_aliased_parts:
            copies.update(aliased_parts)
        for part, _attribute in bindings.values():
            if id(part) not in copies:
                copies[id(part)] = copy.copy(self.runtime.object(part))
        references = {**self.equation_references, **copies, **records, **ports}
        circuit = getattr(owner, "_circuit", None)
        netlist = getattr(circuit, "netlist", None)
        if netlist is not None:
            netlist_copy = copy.copy(netlist)
            netlist_copy._diodes = [copies.get(id(diode), diode) for diode in netlist._diodes]
            references[id(netlist)] = netlist_copy

        def rebind(original, value):
            if id(original) in references:
                return references[id(original)]
            if (isinstance(original, (tuple, list)) and isinstance(value, type(original))
                    and len(original) == len(value)):
                return _sequence_like(value, (rebind(left, right)
                                              for left, right in zip(original, value)))
            if (isinstance(original, dict) and isinstance(value, dict)
                    and original.keys() == value.keys()):
                return {key: rebind(left, value[key]) for key, left in original.items()}
            method_owner = getattr(original, "__self__", None)
            if id(method_owner) in references:
                return self._rebind(original, references[id(method_owner)])
            return value

        for original in {id(owner): owner, **{id(part): part for part, _attribute in bindings.values()}}.values():
            target = copies[id(original)]
            for name in _record_fields(original):
                value = getattr(target, name)
                setattr(target, name, rebind(getattr(original, name), value))
        for (part_id, attribute), (member, kind, _part, _attribute) in self.equation_members.items():
            if part_id in copies:
                setattr(copies[part_id], attribute, _Expression(member, kind))
        if bindings:
            tracked = [(copies[part_id], attribute)
                       for part_id, attribute in self.equation_members if part_id in copies]
            tracked += [(record, field) for record in records.values() for field in _record_fields(record)]
            cache_objects = {id(value) for value in (*copies.values(), *records.values(), *references.values())}
            for part_id, name, method, returns_none in self._equation_method_plan(owner, bindings):
                target = copies[part_id]
                method_cache = {}
                def scoped(receiver, *args, _method=method, _void=returns_none,
                           _tracked=tuple(tracked), _cache=method_cache, **kwargs):
                    before = [(part, attribute, getattr(part, attribute)) for part, attribute in _tracked]
                    snapshot = copy.copy(receiver)
                    mutable = {attribute for part, attribute in _tracked if part is receiver}
                    def restore_transients():
                        for field in _record_fields(snapshot):
                            if field not in mutable:
                                setattr(receiver, field, getattr(snapshot, field))
                    def run():
                        restore_transients()
                        for part, attribute, value in before:
                            setattr(part, attribute, value)
                        result = _method(receiver, *args, **kwargs)
                        return ((0.0 if _void else result),
                                tuple(getattr(part, attribute) for part, attribute in _tracked))
                    def key(value):
                        if isinstance(value, (_Expression, numbers.Number)):
                            expression = _Expression.of(value)
                            return expression.kind, expression.code
                        if isinstance(value, (tuple, list)):
                            return tuple(key(item) for item in value)
                        if isinstance(value, dict):
                            return tuple((key(name), key(item)) for name, item in value.items())
                        if value is None or isinstance(value, (str, bytes)):
                            return type(value), value
                        if getattr(value, 'shape', None) == ():
                            return key(value.item())
                        if hasattr(value, 'shape') and hasattr(value, 'flat'):
                            return value.shape, tuple(key(item) for item in value.flat)
                        if id(value) in cache_objects:
                            return id(value)
                        raise TypeError('opaque equation argument')
                    try:
                        cache_key = (key(receiver), tuple(key(value) for _part, _attribute, value in before),
                                     tuple(map(key, args)), tuple((name, key(value)) for name, value in kwargs.items()))
                    except TypeError:
                        # Untracked mutable arguments cannot prove a reusable equation result.
                        cached = self._trace(run)
                    else:
                        cached = _cache.get(cache_key)
                        if cached is None:
                            cached = _cache[cache_key] = self._trace(run)
                    result, values = cached
                    restore_transients()
                    for (part, attribute), value in zip(_tracked, values):
                        setattr(part, attribute, value)
                    return None if _void else result
                setattr(target, name, scoped.__get__(target, type(target)))
        if bound is not None:
            bound.update(copies)
        for name, value in (attributes or {}).items():
            setattr(clone, name, value)
        return clone

    @staticmethod
    def _rebind(method: Any, owner: Any) -> Any:
        function = getattr(method, "__func__", None)
        if function is None:
            raise TypeError("equation callable is not a bound Python method")
        return function.__get__(owner, type(owner))

    @contextmanager
    def _shared_terms(self):
        prefix = f"equation_{self.runtime._equation_counter}_"
        self.runtime._equation_counter += 1
        terms = {}
        token = _SCALAR_TERMS.set((prefix, terms, self.runtime, {}))
        try:
            yield prefix, terms
        finally:
            _SCALAR_TERMS.reset(token)

    @staticmethod
    def _term_declarations(prefix, terms, lines, *, closures: bool = True):
        """Emit shared expressions with lazy values evaluated directly at their first use."""
        references = re.compile(rf"\b{prefix}\d+\b")
        guarded = re.compile(r"\?|&&|\|\||\b(?:if|for|while|switch)\s*\(")
        # name -> (scope evaluating the use, certain in that scope, held by another term)
        uses: dict[str, list[tuple[str | None, bool, bool]]] = {}
        leading = True
        for line in lines:
            # Statement scopes may guard later lines. Only the leading straight-line
            # region is guaranteed to execute when this declaration scope is entered.
            if re.search(r"[{}]|\b(?:if|for|while|switch|else|try|catch)\b", line):
                leading = False
            certain = leading and not guarded.search(line)
            for name in references.findall(line):
                uses.setdefault(name, []).append((None, certain, False))

        scope: dict[str, str | None] = {}
        depth: dict[str | None, int] = {None: 0}
        eager, inline, retained = set(), set(), {}
        deepest = max((
            max(itertools.accumulate((char in "([{") - (char in ")]}") for char in code))
            for code in terms
        ), default=0)
        limit = max(1, _TERM_BRACKETS // (deepest + 2))

        def enclosing(first, second):
            while first != second:
                if depth[first] < depth[second]:
                    second = scope[second]
                else:
                    first = scope[first]
            return first

        for code, (name, lazy, kind) in reversed(tuple(terms.items())):
            found = uses.get(name)
            if not found:
                continue
            owner = None
            if lazy:
                owner = found[0][0]
                for other, _certain, _term in found[1:]:
                    owner = enclosing(owner, other)
                while depth[owner] >= limit:
                    owner = scope[owner]
            scope[name] = owner
            if not lazy or any(where == owner and certain for where, certain, _term in found):
                eager.add(name)
                inside = owner
            else:
                depth[name] = depth[owner] + 1
                inside = name
                if len(found) == 1 and found[0][2] and found[0][0] == owner:
                    inline.add(name)
            certain = not guarded.search(code)
            for dependency in references.findall(code):
                uses.setdefault(dependency, []).append((inside, certain, True))
            retained[name] = code, kind

        calls = re.compile(rf"\b({prefix}\d+)\(\)")

        def result(kind):
            if kind.startswith("array:"):
                return f"std::array<double, {kind.partition(':')[2]}>"
            return _CPP_TYPES[kind]

        if not closures:
            ordered = tuple(reversed(retained))
            eager_root = {name for name in eager if scope[name] is None}
            cached = set(retained).difference(eager_root, inline)

            def written(match):
                name = match[1]
                if name in eager_root:
                    return name
                code, _kind = retained[name]
                code = bind(code)
                if name in inline:
                    return f"({code})"
                return (f"({name}_ready ? {name}_value : "
                        f"({name}_value = {code}, {name}_ready = true, {name}_value))")

            def bind(code):
                return calls.sub(written, code)

            declarations = [
                f"bool {name}_ready = false; {result(retained[name][1])} {name}_value{{}};"
                for name in ordered if name in cached
            ]
            declarations.extend(
                f"const auto {name} = {bind(retained[name][0])};"
                for name in ordered if name in eager_root
            )
            return [*declarations, *(bind(line) for line in lines)]

        members: dict[str | None, list[str]] = {}
        for name in reversed(retained):
            members.setdefault(scope[name], []).append(name)

        def written(match):
            name = match[1]
            if name in eager:
                return name
            if name not in inline:
                return match[0]
            code, kind = retained[name]
            inner = "".join(f"{line} " for line in declare(name))
            code = bind(code)
            return (f"([&]() -> {result(kind)} {{ {inner}return {code}; }}())"
                    if inner else f"({code})")

        def bind(code):
            return calls.sub(written, code)

        def declare(owner):
            declarations = []
            for name in members.get(owner, ()):
                if name in inline:
                    continue
                code, kind = retained[name]
                if name in eager:
                    declarations.append(f"const auto {name} = {bind(code)};")
                    continue
                scalar = result(kind)
                returned = f"const {scalar}&" if kind.startswith("array:") else scalar
                inner = "".join(f"{line} " for line in declare(name))
                declarations.append(
                    f"bool {name}_ready = false; {scalar} {name}_value{{}}; "
                    f"const auto {name} = [&]() -> {returned} {{ "
                    f"if (!{name}_ready) {{ {inner}{name}_value = {bind(code)}; "
                    f"{name}_ready = true; }} return {name}_value; }};"
                )
            return declarations

        return [*declare(None), *(bind(line) for line in lines)]

    def trace_outputs(self, method: Any,
                      attributes: dict[str, _Expression] | None = None) -> list[str]:
        owner = method.__self__
        fields = _record_fields(owner.output)

        def run():
            bound = {}
            clone = self._equation_clone(owner, attributes, bound=bound)
            self._rebind(method, clone)(_Expression("t", "real"))
            return (tuple(getattr(clone.output, field) for field in fields),
                    tuple(getattr(bound[id(part)], attribute)
                          for part, attribute in self.equation_bindings.get(id(owner), {}).values()))

        # Share scalar operations through the parameter dependency DAG; partial functions
        # remain lazy, and conditional parameter terms retain their original scope.
        with self._shared_terms() as (prefix, terms):
            values, memory = self._trace(run)
        lines: list[str] = []
        for field, value in zip(fields, values):
            original = self.value(owner.output, field)
            if value.code != original:
                lines.append(f"{original} = {value.code};")
        for (part, attribute), value in zip(self.equation_bindings.get(id(owner), {}).values(), memory):
            target = self.equation_members[id(part), attribute][0]
            if value.code != target:
                lines.append(f"{target} = {value.code};")
        subsystem = self.component_subsystem.get(id(owner), owner)
        produced = next((
            stage.outputs
            for stage in getattr(subsystem, "output_stages", None) or ()
            if getattr(subsystem, stage.method) == method
        ), fields)
        if not lines and produced:
            raise TypeError("output equation did not assign an output field")
        return self._term_declarations(prefix, terms, lines)

    def trace_rhs(self, sub: Any, method: Any = None,
                  attributes: dict[str, _Expression] | None = None) -> list[str]:
        method = sub.rhs if method is None else method

        def run():
            clone = self._equation_clone(sub, attributes)
            return tuple(self._rebind(method, clone)(_Expression("t", "real")))

        return [value.code for value in self._trace(run)]

    def trace_scalar_method(self, sub: Any, name: str,
                            attributes: dict[str, _Expression] | None = None) -> str:
        method = getattr(sub, name)

        def run():
            clone = self._equation_clone(sub, attributes)
            return self._rebind(method, clone)()

        with self._shared_terms() as (prefix, terms):
            value = self._trace(run)
        lines = self._term_declarations(prefix, terms, [f"return {value.code};"])
        return value.code if len(lines) == 1 else f"([&]() {{ {' '.join(lines)} }}())"

    def trace_scalar_call(self, sub: Any, name: str, *arguments: Any,
                          attributes: dict[str, _Expression] | None = None) -> str:
        """Trace a scalar method call whose arguments belong to the generated equation."""
        method = getattr(sub, name)

        def run():
            clone = self._equation_clone(sub, attributes)
            return self._rebind(method, clone)(*arguments)

        with self._shared_terms() as (prefix, terms):
            value = self._trace(run)
        lines = self._term_declarations(prefix, terms, [f"return {value.code};"])
        return value.code if len(lines) == 1 else f"([&]() {{ {' '.join(lines)} }}())"

    def trace_solver_method(self, sub: Any, name: str,
                            attributes: dict[str, _Expression] | None = None) -> str:
        """Trace a scalar capability for solver scope, where states are read from ``y``."""
        hook = getattr(sub, f"cpp_{name}", None)
        if hook is not None:
            return hook(self)
        return self.solver_expression(self.trace_scalar_method(sub, name, attributes))

    def solver_expression(self, code):
        """Translate whole local identifiers to persistent solver-scope values."""
        values: dict[str, Callable[[], str]] = {}
        for subsystem in self.model.subsystems:
            subsystem_name = self.subsystem_name[id(subsystem)]
            for role in ("input", "output"):
                record = getattr(subsystem, role)
                for field in _record_fields(record):
                    values[self.record_fields[id(record)][field]] = partial(
                        self.solver_observation, record, field, subsystem_name, role
                    )
        for (record_id, field), held in self.zoh_fields.items():
            values[self.record_fields[record_id][field]] = partial(str, held)
        for record_id, field in self.state_index:
            values[self.record_fields[record_id][field]] = partial(
                self.state_value, (record_id, field)
            )
        return re.sub(
            r"\b[A-Za-z_]\w*\b",
            lambda match: values[match.group(0)]() if match.group(0) in values else match.group(0),
            code,
        )

    def _trace_transition_call(self, sub, callback, arguments, label, *, bind_callback_owner=False):
        """Trace one state-changing callback with its explicit arguments."""
        bindings = self.equation_bindings.get(id(sub), {})

        def run():
            bound = {}
            clone = self._equation_clone(
                sub,
                bound=bound,
                bind_aliased_parts=bind_callback_owner,
            )
            target = (bound.get(id(getattr(callback, "__self__", None)), clone)
                      if bind_callback_owner else clone)
            traced = getattr(target, getattr(callback, "__name__", ""), None)
            (traced if callable(traced) else self._rebind(callback, target))(*arguments)
            return (*[getattr(bound[id(part)], attribute) for part, attribute in bindings.values()],
                    *[getattr(clone.state, field) for field in sub.state_names])

        with self._shared_terms() as (prefix, terms):
            values = self._trace(run)
        assignments = [(self.equation_members[id(part), attribute][0], value)
                       for (part, attribute), value in zip(bindings.values(), values)]
        offset = len(bindings)
        for field, value in zip(sub.state_names, values[offset:]):
            key = id(sub.state), field
            index, complex_value = self.state_index[key]
            if complex_value:
                assignments.extend(((f"y[{index}]", value.real), (f"y[{index + 1}]", value.imag)))
            else:
                assignments.append((f"y[{index}]", value))
        assignments = [(target, value) for target, value in assignments
                       if target != self.solver_expression(value.code)]
        lines = _assign_values(label, assignments)
        return [self.solver_expression(line) for line in
                self._term_declarations(prefix, terms, lines)]

    def trace_transition(self, sub, name, *, timed=True):
        """Trace the ordinary state-changing callback, including ODE-state resets."""
        hook = getattr(sub, f"cpp_{name}", None)
        if hook is not None:
            return hook(self)
        arguments = (_Expression("t", "real"),) if timed else ()
        callback = getattr(sub, name)
        return self._trace_transition_call(
            sub,
            callback,
            arguments,
            f"transition_{self.prefix[id(sub)]}",
            bind_callback_owner=(
                getattr(sub, "equation_owner", sub) is not sub
                and getattr(callback, "__self__", sub) is not sub
            ),
        )

    def trace_circuit_hooks(self, circuit: Any, tag: str) -> tuple[list[str], list[str]]:
        """Lower component state mirrors that run after a netlist commutation."""
        declarations, transitions = [], []
        for hook_index, (component, callback) in enumerate(circuit._hooks):
            subsystem = self.component_subsystem.get(id(component), component)
            before = {}
            for state_index, (owner, name, complex_value, index) in enumerate(circuit.layout):
                if owner is not component:
                    continue
                local = f"commutation_{tag}_before_{hook_index}_{state_index}"
                value = (f"Complex{{y[{self.state_index[id(owner.state), name][0]}], "
                         f"y[{self.state_index[id(owner.state), name][0] + 1}]}}"
                         if complex_value else
                         f"y[{self.state_index[id(owner.state), name][0]}]")
                declarations.append(f"const auto {local} = {value};")
                before[name] = _Expression(local, "complex" if complex_value else "real")
            with self._netlist_symbols(circuit):
                transitions.extend(self._trace_transition_call(
                    subsystem,
                    callback,
                    (_Expression("t", "real"), before),
                    f"commutation_{tag}_hook_{hook_index}",
                    bind_callback_owner=True,
                ))
        return declarations, transitions

    def discrete_update_assignments(self, sub) -> list[tuple[str, _Expression]]:
        """Trace one pure discrete-state sample without committing it."""
        def run():
            clone = self._equation_clone(sub)
            return tuple(clone.next_state(_Expression("t", "real")))

        label = self.subsystem_name.get(id(sub), type(sub).__name__)
        try:
            values = self._trace(run)
        except Exception as exc:
            raise TypeError(
                f"C++ export: cannot lower the discrete update of subsystem {label!r} "
                f"({type(sub).__name__}): {exc}"
            ) from exc
        targets = [self.value(sub.state, field) for field in sub.get_state()]
        if len(values) != len(targets):
            raise TypeError("a discrete update changed its registered state dimension")
        return list(zip(targets, values))

    def named_equation_state(self, part):
        def run():
            clone = self._equation_clone(part)
            return clone.get_state()
        return self._trace(run)

    def solver_observation(self, record: Any, field: str,
                           subsystem_name: str | None = None,
                           role: str | None = None) -> str:
        """Return a persistent observation usable by solver helpers outside ``evaluate``."""
        key = (id(record), field)
        if key not in self._solver_observations:
            if subsystem_name is None or role is None:
                owner = next(
                    (sub for sub in self.model.subsystems
                     if record is getattr(sub, "input") or record is getattr(sub, "output")),
                    None,
                )
                if owner is None:
                    raise RuntimeError("solver observation record has no subsystem owner")
                subsystem_name = self.subsystem_name[id(owner)]
                role = "input" if record is owner.input else "output"
            observation_name = f"solver.{subsystem_name}.{role}.{field}"
            self._solver_observations[key] = (observation_name, record, field)
        return self.observation(self._solver_observations[key][0])

    def trace_element_signals(self, element: Any) -> dict[str, _Expression]:
        return self.trace_element_values(element, element.signals)

    def trace_element_values(self, element: Any, read: Any) -> dict[str, _Expression]:
        """Trace values returned by an assembly object from its subsystem records."""
        # An assembly object's public boundary may read a connected subsystem record or physical
        # port which it does not own. Rebind both so the generic trace follows those references.
        subsystems = tuple(self.model.subsystems)

        def run():
            saved: list[tuple[Any, str, Any]] = []
            try:
                for sub in subsystems:
                    for role in ("state", "input", "output"):
                        record = getattr(sub, role)
                        for field in _record_fields(record):
                            value = getattr(record, field)
                            saved.append((record, field, value))
                            setattr(record, field, _Expression(
                                self.value(record, field), self.record_types[id(record), field]))
                for key, fields in self.physical_port_fields.items():
                    port = self.physical_ports[key]
                    for quantity, record, field in (
                        ("voltage", fields[0], fields[1]),
                        ("current", fields[2], fields[3]),
                    ):
                        saved.append((port, quantity, getattr(port, quantity)))
                        setattr(port, quantity, _Expression(
                            self.value(record, field), self.record_types[id(record), field]
                        ))
                return read()
            finally:
                for record, field, value in reversed(saved):
                    setattr(record, field, value)

        return self._trace(run)

    @staticmethod
    def _algebraic_seeds(loop):
        """The record values carried between successive iterative solves."""
        for dst, field, src, source_field, fanin in loop.tears:
            yield from (((dst, field),) if len(loop.tears) == 1 else
                        ((src, source_field),) if fanin is None else
                        tuple((record, name) for record, name, _gain in fanin))

    def declarations(self, persistent_fields=None) -> list[str]:
        persistent_fields = set(self._algebraic_fields if persistent_fields is None else persistent_fields)
        persistent_fields.update(self._discrete_fields)
        lines: list[str] = []
        declared: set[str] = set()
        for sub in self.model.subsystems:
            for record in (sub.state, sub.input, sub.output):
                for field in _record_fields(record):
                    name = self.value(record, field)
                    if name in declared:
                        continue
                    declared.add(name)
                    if (id(record), field) in persistent_fields:
                        continue
                    state = self.state_index.get((id(record), field))
                    kind = _CPP_TYPES[self.record_types[id(record), field]]
                    if state is not None:
                        initial = self.state_value((id(record), field))
                    elif (id(record), field) in self.zoh_fields:
                        initial = self.zoh_fields[id(record), field]
                    else:
                        initial = _literal(self.runtime.initial_value(record, field))
                    lines.append(f"{kind} {name} = {initial};")
        for generator in self.continuous_units.values():
            lines.extend(generator.declarations())
        return lines

    def _copy_expression(self, item: tuple) -> str:
        _dst, _field, source, source_field, fanin = item
        if fanin is None:
            return self.value(source, source_field)
        terms = [f"({_number(gain)} * {self.value(out, name)})" for out, name, gain in fanin]
        return " + ".join(terms) if terms else "0.0"

    def _source_values(self, source: ACVoltageSource) -> tuple[str, str]:
        entry = next(((name, item) for name, item in self.system.sources.items()
                      if item is source), None)
        wrapper = entry[1] if entry is not None else None
        if wrapper is None:
            return _number(source.voltage), "0.0"
        source_name = entry[0]
        self.event_parameter_bindings.update(
            (f"sources.{source_name}.{field}", (False, None))
            for field in ("v", "f", "angle")
        )
        scenario = _source_scenario(self.p, f"sources.{source_name}",
                                    lambda q: q.sources[source_name])

        def piecewise(starts, expressions):
            result = expressions[0]
            for start, expression in zip(starts[1:], expressions[1:]):
                result = f"(event_time >= {_number(start)} ? {expression} : {result})"
            return result

        magnitudes = [_number(value) for value in scenario._v]
        magnitude = piecewise(scenario._v_from, magnitudes)
        phases = []
        for start, (frequency, angle, phase) in zip(scenario._angle_from, scenario._angle):
            frequency, angle = _number(frequency), _number(angle)
            phases.append(f"({_number(phase)} + {angle} + 2.0 * pi * ({frequency} - "
                          f"{_number(scenario.f0)}) * (t - {_number(max(start, 0.0))}))")
        return magnitude, piecewise(scenario._angle_from, phases)

    def _source_equations(self, source, time="t"):
        """The native source adapter shared by execution and initial-state presets."""
        magnitude, phi = self._source_values(source)
        phi = re.sub(r"\bt\b", f"({time})", phi)
        magnitude = re.sub(r"\bt\b", f"({time})", magnitude)
        theta = f"({_number(self.runtime.object(source).w0)} * ({time}) + ({phi}))"
        voltage = (f"({magnitude}) * std::cos({theta})" if source.phases == 1 else
                   f"({magnitude}) * Complex{{std::cos({theta}), std::sin({theta})}}")
        return {"phi": _Expression(phi, "real"), "theta": _Expression(theta, "real"),
                "voltage": _Expression(
                    voltage, "real" if source.phases == 1 else "complex"
                )}

    def _output(self, method: Any) -> list[str]:
        owner = method.__self__
        function = getattr(method, "__func__", method)
        generated = getattr(function, "_peslite_netlist_outputs", None)
        if generated is not None:
            circuit, fields = generated
            return self.trace_netlist_outputs(owner, method, circuit, fields)
        stage_hook = getattr(owner, "cpp_output_stage", None)
        if stage_hook is not None:
            rendered = stage_hook(self, method)
            if rendered is not None:
                return list(rendered)
        generator = self.continuous_units.get(id(owner))
        if generator is not None:
            return generator.output_lines()
        label = self.subsystem_name.get(id(owner), type(owner).__name__)
        try:
            return self.trace_outputs(method, self._equation_attributes(owner))
        except Exception as exc:
            raise TypeError(
                f"C++ export: cannot lower the output equation of subsystem {label!r} "
                f"({type(owner).__name__}): {exc}"
            ) from exc

    def _equation_attributes(self, owner: Any) -> dict:
        """Bind dynamic lifecycle values without restating component equations."""
        attributes = {}
        enabled = self.enabled_by.get(id(owner))
        if enabled is not None:
            attributes["enabled"] = _Expression(enabled, "bool")
        for name, (record, field) in self.equation_bindings.get(id(owner), {}).items():
            if record is not owner or name != field or not name.isidentifier():
                continue
            member, kind, _record, _field = self.equation_members[id(record), field]
            attributes[name] = _Expression(member, kind)
        equation_objects = getattr(owner, "equation_objects", None)
        if equation_objects is not None:
            attributes.update(
                (name, self.ramped_equation_value(owner, value))
                for name, value in equation_objects().items()
            )
        return attributes

    def source_output_lines(self, source: ACVoltageSource) -> list[str]:
        """Render one source's configured native waveform."""
        return [
            f"{self.value(source.output, field)} = {value.code};"
            for field, value in self._source_equations(source).items()
        ]

    def ramped_equation_value(self, owner: Any, value: Any) -> Any:
        """Bind a source-like equation value to its optional native ramp function."""
        source = self.runtime.object(value)
        ramp = self.ramp_member_names(owner, value)
        if ramp is not None:
            source = copy.copy(source)
            source.ramp = lambda t: _Expression(f"{ramp[2]}({t.code})", "real", pure=True)
        return source

    def ramp_equation_members(self, owner: Any, source: Any,
                              control: Any | None = None) -> list[str]:
        """Render the optional native ramp state of one source-like equation value."""
        owner = getattr(owner, "equation_owner", owner)
        ramp = self.ramp_member_names(owner, source)
        if ramp is None:
            return []
        start, duration, law = ramp
        expression = "1.0"
        lines = []
        if control is not None:
            _, since, ramp_time = control.unit.scenario.at(self.p.simulation.initial.t)
            since = since if math.isfinite(since) else self.p.simulation.initial.t
            lines.append(
                f"double {start} = {_number(since)}, {duration} = {_number(ramp_time)};"
            )
            expression = (
                f"(!{control.m('breaker')} ? 0.0 : {duration} <= 0.0 ? 1.0 : "
                f"smoothstep((t - {start}) / {duration}))"
            )
        lines.append(f"double {law}(double t) const noexcept {{ return {expression}; }}")
        return lines

    @contextmanager
    def _netlist_symbols(self, circuit: Any):
        """Expose registered model values to one netlist trace without changing its equations."""
        coefficients = self._circuit_coefficients(circuit)
        ratio_samples = tuple(transformer.ratio().copy() for transformer in circuit.netlist._transformers)
        restored = []
        for element, attribute, value in coefficients:
            restored.append((element, attribute, getattr(element, attribute)))
            setattr(element, attribute, value)
        if coefficients:
            original = circuit.netlist
            net = copy.copy(original)
            restored.append((circuit, "netlist", original))
            circuit.netlist = net
            net._compiled = lambda mode: self._equation_topology(circuit, mode)
            net.scalar_output_values = lambda t, y, topology=None: self._trace_dynamic_netlist(
                circuit, t, y, topology=topology
            )[1]

            def remap_netlist(value):
                if value is original:
                    return net
                if isinstance(value, (tuple, list)):
                    items = tuple(remap_netlist(item) for item in value)
                    return (value if all(left is right for left, right in zip(value, items))
                            else _sequence_like(value, items))
                if isinstance(value, dict):
                    items = {key: remap_netlist(item) for key, item in value.items()}
                    return (value if all(items[key] is item for key, item in value.items())
                            else items)
                return value

            for component in circuit.components:
                for field in _record_fields(component):
                    before = getattr(component, field)
                    after = remap_netlist(before)
                    if after is not before:
                        restored.append((component, field, before))
                        setattr(component, field, after)
        circuit._cpp_coefficients = coefficients
        circuit._cpp_topologies = self._coefficient_topologies.setdefault(id(circuit), {})
        records = []
        for owner in (*circuit.components, circuit):
            for role in ("state", "input", "output"):
                record = getattr(owner, role, None)
                if record is not None and id(record) in self.record_fields:
                    records.append(record)
            for name, value in self._equation_attributes(owner).items():
                restored.append((owner, name, getattr(owner, name)))
                setattr(owner, name, value)
        seen_ports = set()
        for port, _group, _voltage, _current in circuit.port_values:
            if id(port) in seen_ports:
                continue
            seen_ports.add(id(port))
            restored.extend((
                (port, "voltage", port.voltage),
                (port, "current", port.current),
            ))
        if id(circuit.output) not in self.record_fields:
            restored.extend(
                (circuit.output, field, getattr(circuit.output, field))
                for field in _record_fields(circuit.output)
            )
        seen = set()
        for record in records:
            if id(record) in seen:
                continue
            seen.add(id(record))
            for field in _record_fields(record):
                key = id(record), field
                if key not in self.record_types:
                    continue
                restored.append((record, field, getattr(record, field)))
                setattr(record, field, _Expression(self.value(record, field), self.record_types[key]))
        bound = set()
        for component in (*circuit.components, circuit):
            for owner, attribute in self.equation_bindings.get(id(component), {}).values():
                key = id(owner), attribute
                if key in bound:
                    continue
                bound.add(key)
                member, kind, _owner, _attribute = self.equation_members[key]
                restored.append((owner, attribute, getattr(owner, attribute)))
                setattr(owner, attribute, _Expression(member, kind))
        net = circuit.netlist
        transient = (circuit.derivatives, circuit.t, circuit._stored,
                     net._last, net._mode, net._frozen_mode, net._frozen_topology, net._frozen_scalar,
                     net._scalar_functions, net._scalar_topology, net._ratio_override)
        circuit._stored = None
        net._scalar_functions = type(net._scalar_functions)()
        net._scalar_topology = None
        net._mode = net._frozen_mode = net._frozen_topology = net._frozen_scalar = None
        net._ratio_override = ratio_samples
        try:
            yield
        finally:
            (circuit.derivatives, circuit.t, circuit._stored,
             net._last, net._mode, net._frozen_mode, net._frozen_topology, net._frozen_scalar,
             net._scalar_functions, net._scalar_topology, net._ratio_override) = transient
            del circuit._cpp_coefficients
            del circuit._cpp_topologies
            for owner, name, value in reversed(restored):
                setattr(owner, name, value)

    def _circuit_coefficients(self, circuit):
        """Replay declared coefficients through the ordinary construction bindings once."""
        if id(circuit) not in self._coefficient_plans:
            control, terms = _TRACE_CONTROL.set(None), _SCALAR_TERMS.set(None)
            try:
                self._coefficient_plans[id(circuit)] = self._bind_circuit_coefficients(circuit)
            finally:
                _SCALAR_TERMS.reset(terms)
                _TRACE_CONTROL.reset(control)
        return self._coefficient_plans[id(circuit)]

    def _bind_circuit_coefficients(self, circuit):
        coefficients, offset, transform_offset = [], 0, 0
        transforms = list(circuit._transforms)
        changed_transforms = False
        overlaid: set[int] = set()

        def graph_objects(value):
            if isinstance(value, (Netlist, NetlistElement, Port)):
                return True
            if isinstance(value, (tuple, list)):
                return any(graph_objects(item) for item in value)
            if isinstance(value, dict):
                return any(graph_objects(item) for item in value.values())
            return (not is_dataclass(value)
                    and (hasattr(value, "state") or id(value) in self.runtime.object_updates))

        def nested(original, replacement):
            if isinstance(original, (Netlist, NetlistElement, Port)):
                return
            if isinstance(original, (tuple, list)) and isinstance(replacement, type(original)):
                for left, right in zip(original, replacement):
                    nested(left, right)
                return
            if isinstance(original, dict) and isinstance(replacement, dict):
                for key, left in original.items():
                    nested(left, replacement[key])
                return
            overlays(original)

        def overlays(owner):
            if id(owner) in overlaid:
                return
            overlaid.add(id(owner))
            for name, value in self.runtime.object_updates.get(id(owner), {}).items():
                original = getattr(owner, name)
                if graph_objects(original):
                    nested(original, value)
                else:
                    coefficients.append((owner, name, self.runtime.object(value)))

        for owner in circuit.components:
            restored = []
            clone = self.runtime.object(owner)
            attributes = {name: getattr(clone, name) for name in _record_fields(owner)
                          if name not in {"state", "input", "output", "ports", "port_by_field"}
                          and not isinstance(getattr(clone, name), Port)
                          and not inspect.isroutine(getattr(clone, name))
                          and getattr(clone, name) is not getattr(owner, name)}
            original_storage = getattr(owner, "storage", None)
            try:
                for name, value in attributes.items():
                    restored.append((name, getattr(owner, name)))
                    setattr(owner, name, value)
                declaration = compile_network(owner)
                declared_storage = getattr(owner, "storage", ())
            finally:
                for name, value in reversed(restored):
                    setattr(owner, name, value)
                if original_storage is not None:
                    owner.storage = original_storage
            # Source callbacks close over the same component attributes as its declaration.
            # Overlay their parameter leaves while preserving every live graph/state identity.
            overlays(owner)
            original = circuit.declarations[id(owner)]
            if declaration is None or len(declaration.elements) != len(original.elements):
                raise TypeError("parameter initialization changes a component's netlist layout")
            if len(declaration.builder.transforms) != len(original.builder.transforms):
                raise TypeError("parameter initialization changes the state-coordinate layout")
            subsystem = self.component_subsystem.get(id(owner), owner)
            self.storage_coefficients.update({
                (id(subsystem.state), storage.state): storage.scale * storage.value
                for storage in declared_storage
            })
            for index, (_local, raw) in enumerate(declaration.builder.transforms):
                values = np.asarray(raw, dtype=object)
                if not any(isinstance(value, _Expression) for value in values.flat):
                    continue
                positions, reference, _inverse = transforms[transform_offset + index]
                if values.shape != reference.shape:
                    raise TypeError("parameter initialization changes a state transform's shape")
                identity = np.eye(values.shape[0])
                inverse = np.asarray([
                    _symbolic_solve(values.tolist(), column.tolist(), reference)
                    for column in identity
                ], dtype=object).T
                transforms[transform_offset + index] = positions, values, inverse
                changed_transforms = True
            transform_offset += len(original.builder.transforms)
            for index, (prototype, _owner, _bindings) in enumerate(declaration.elements):
                element = circuit.netlist.elements[offset + index]
                if type(element) is not type(prototype):
                    raise TypeError("parameter initialization changes a netlist primitive")
                for name, value in getattr(prototype, "_coefficients", {}).items():
                    values = np.asarray(value, dtype=object)
                    if not any(isinstance(item, _Expression) for item in values.flat):
                        continue
                    shape = np.shape(getattr(element, name))
                    if values.ndim == 0 and shape:
                        scalar = values.item()
                        values = np.asarray([[scalar if row == column else 0.0
                                              for column in range(shape[1])]
                                             for row in range(shape[0])], dtype=object)
                    if values.shape != shape:
                        raise TypeError("parameter initialization changes a coefficient's shape")
                    coefficients.append((element, name, values if shape else values.item()))
            offset += len(original.elements)
        if changed_transforms:
            coefficients.append((circuit, "_transforms", tuple(transforms)))
        return tuple(coefficients)

    @staticmethod
    def _ratio_matrix(transformer: Any) -> np.ndarray:
        """Read a transformer ratio without coercing generated expressions to floats."""
        if transformer.constant is not None:
            return transformer.constant
        value = transformer.N()
        if isinstance(value, (numbers.Number, _Expression)):
            if transformer.shape == (1, 1):
                return np.asarray(((value,),), dtype=object)
            if transformer.shape == (2, 1) and (
                    isinstance(value, complex)
                    or isinstance(value, _Expression) and value.kind == "complex"):
                return np.asarray(((value.real,), (value.imag,)), dtype=object)
        array = np.asarray(value, dtype=object)
        if array.size != math.prod(transformer.shape):
            raise ValueError(
                f"{transformer.name}: the ratio must be "
                f"{transformer.shape[0]} x {transformer.shape[1]}"
            )
        return array.reshape(transformer.shape)

    def _resolved_equation_topology(self, circuit: Any, topology: Topology,
                                    ratios: Sequence[np.ndarray]):
        """Compile one exact structural mode with the run-time ratio sparsity retained."""
        net = circuit.netlist
        zero_ratios = tuple(
            transformer.constant if transformer.constant is not None
            else np.zeros(transformer.shape)
            for transformer in net._transformers
        )
        try:
            resolved_topology = self._equation_topology(circuit, Mode(
                topology.mode.closed, topology.mode.conducting, zero_ratios,
                topology.mode.gated,
            ))
            return resolved_topology, tuple(ratios)
        except (_Degenerate, ValueError, np.linalg.LinAlgError):
            samples = list(topology.mode.ratios)
            resolved = []
            for transformer_index, (transformer, ratio) in enumerate(
                    zip(net._transformers, ratios)):
                if transformer.constant is not None:
                    resolved.append(ratio)
                    continue
                ratio = np.array(ratio, dtype=object, copy=True)
                sample = np.array(samples[transformer_index], dtype=float, copy=True)
                for flat, value in enumerate(ratio.flat):
                    present = (value != 0.0 if not isinstance(value, _Expression) else
                               bool(_Expression(
                                   f"(std::abs({value.code}) != 0.0)", "bool", pure=value.pure,
                               )))
                    if not present:
                        ratio.flat[flat] = 0.0
                        sample.flat[flat] = 0.0
                    elif sample.flat[flat] == 0.0:
                        row, column = np.unravel_index(flat, ratio.shape)
                        sample.flat[flat] = (1.0 if row == column else
                                             1.0 / (8.0 + row + 2.0 * column))
                resolved.append(ratio)
                samples[transformer_index] = sample
            resolved_topology = self._equation_topology(circuit, Mode(
                topology.mode.closed, topology.mode.conducting, tuple(samples),
                topology.mode.gated,
            ))
            return resolved_topology, tuple(resolved)

    @classmethod
    def _symbolic_netlist_matrix(cls, circuit: Any, topology=None, ratios=None):
        """Build the selected netlist matrix once from its ordinary stamped equations."""
        net = circuit.netlist
        ratios = (tuple(cls._ratio_matrix(transformer) for transformer in net._transformers)
                  if ratios is None else ratios)
        topology = net.topology() if topology is None else topology
        topology = cls._equation_topology(circuit, topology.mode)
        matrices = topology._equation_stamps
        pattern = topology._pattern
        columns = np.repeat(np.arange(pattern.n), np.diff(pattern.indptr))
        flat_ratios = tuple(value for ratio in ratios for value in ratio.reshape(-1))
        matrix = [[0.0] * pattern.n for _ in range(pattern.n)]
        varying: set[tuple[int, int]] = set()
        for row, column, value in zip(matrices["M"].r, matrices["M"].c, matrices["M"].v):
            matrix[row][column] += _symbolic_node(value)
        for position, flat, coefficient in zip(
                pattern.slot_pos, pattern.slot_flat, pattern.slot_coef):
            row, column = int(pattern.indices[position]), int(columns[position])
            ratio = flat_ratios[int(flat)]
            matrix[row][column] += coefficient * _symbolic_node(ratio)
            if not _constant(ratio):
                varying.add((row, column))
        return topology, matrices, matrix, pattern.dense(topology.mode.ratios), varying

    def _runtime_network_case(self, circuit: Any, topology: Topology, *,
                              shared_scales: bool = False,
                              state_flags: bool = False) -> tuple[np.ndarray, tuple]:
        """Compile one mode into its affine physical map and shared post-processing program."""
        net = circuit.netlist
        state_space = topology.state_space
        affine = np.vstack((
            np.hstack((state_space.A, state_space.B, state_space.B1)),
            np.hstack((state_space.C, state_space.D, state_space.D1)),
        ))
        argument_count = net.n_x + 2 * net.n_u
        arguments = tuple(_Symbolic.value(str(index)) for index in range(argument_count))
        physical = tuple(
            _Symbolic.value(str(argument_count + index))
            for index in range(affine.shape[0])
        )
        output_values = physical[net.n_x:]
        scales = None
        potential_scale = None
        if shared_scales:
            voltage_scale, current_scale, potential_scale = (
                _Symbolic.value(str(argument_count + affine.shape[0] + index))
                for index in range(3)
            )
            scales = voltage_scale, current_scale
        state_extent = max(map(int, net.states), default=-1) + 1
        initial: list[Any] = [0.0] * state_extent
        for index, position in enumerate(net.states):
            initial[int(position)] = arguments[index]
        input_values = arguments[net.n_x:net.n_x + net.n_u]
        projected = list(initial)
        projection_values = {}
        for projector in topology.projectors():
            if projector is None:
                continue
            values, multipliers = projector.values(projected, input_values)
            projection_values[id(projector)] = values, multipliers
            for position, value in zip(projector.index, values):
                projected[int(position)] = value

        previous_conduction = tuple(diode.conducting for diode in net._diodes)
        previous_gated = net._gated_state
        try:
            for diode, conducting in zip(net._diodes, topology.mode.conducting):
                diode.conducting = conducting
            net._gated_state = (False,) * len(net._diodes)
            margins = net._diode_margins(topology, output_values, potential_scale)
            impulses = net._scalar_impulse_flags(
                topology, initial, input_values, output_values, projection_values,
                scales=scales,
            )
        finally:
            net._gated_state = previous_gated
            for diode, conducting in zip(net._diodes, previous_conduction):
                diode.conducting = conducting

        moved: dict[int, Any] = {}
        for projector in topology.projectors():
            if projector is None:
                continue
            values = projection_values[id(projector)][0]
            for position, changed in zip(
                    projector.index, projector.changed_states(initial, values)):
                moved[int(position)] = changed
        state_moved = tuple(moved.get(int(position), False) for position in net.states)
        inconsistent: Any = False
        for changed in state_moved:
            inconsistent |= changed
        post = (*margins, *(projected[int(position)] for position in net.states),
                *impulses, *(state_moved if state_flags else (inconsistent,)))
        return affine, tuple(post)

    @staticmethod
    def _runtime_program(
        values: Sequence[Any], inputs: Mapping[Any, int] | None = None,
    ) -> tuple[tuple, tuple[int, ...]]:
        """Lower expression roots to a compact, topologically ordered scalar program."""
        instructions: list[tuple] = []
        indices: dict[Any, int] = {}
        emitted: dict[tuple, int] = {}

        def emit(instruction: tuple) -> int:
            if instruction not in emitted:
                emitted[instruction] = len(instructions)
                instructions.append(instruction)
            return emitted[instruction]

        def lower(value: Any) -> int:
            value = value.item() if isinstance(value, np.generic) else value
            if not isinstance(value, (_Symbolic, bool, numbers.Real)):
                raise TypeError(f"unsupported run-time program value {value!r}")
            key = value if isinstance(value, _Symbolic) else ("constant", float(value))
            if key in indices:
                return indices[key]
            if isinstance(value, _Symbolic):
                if value.operation == "value":
                    source = value.arguments[0]
                    result = emit(("input", int(source) if inputs is None else inputs[source]))
                elif value.operation == "linear":
                    constant, terms = value.arguments
                    result = None if constant == 0.0 else lower(constant)
                    for coefficient, term in terms:
                        contribution = lower(term)
                        if coefficient != 1.0:
                            contribution = emit(("*", lower(coefficient), contribution))
                        result = (contribution if result is None
                                  else emit(("+", result, contribution)))
                    result = lower(0.0) if result is None else result
                else:
                    result = emit((value.operation, *(lower(item) for item in value.arguments)))
            else:
                result = emit(("constant", float(value)))
            indices[key] = result
            return result

        roots = tuple(lower(value) for value in values)
        return tuple(instructions), roots

    def _cheapest_trace(self, whole: Callable[[], Any], partitioned: Callable[[list[int]], Any]):
        """Choose the equivalent trace that explores fewer branch leaves."""
        candidates = []
        failures = []
        for run in (lambda budget: self._trace(whole, budget=budget), partitioned):
            budget = [0]
            try:
                candidates.append((budget[0], run(budget)))
            except _TraceBudgetExceeded as exc:
                failures.append(exc)
        if not candidates:
            raise failures[0]
        return min(candidates, key=lambda candidate: candidate[0])[1]

    def _traced_sources(self, net: Netlist, t: Any, needed: Optional[Sequence[bool]] = None,
                        ) -> tuple[tuple[Any, ...], tuple[Any, ...]]:
        """Trace source values together or independently, whichever has less branch work."""
        def source_value(value: Callable, at: Any) -> Any:
            if not isinstance(value, DelayedSignal):
                return value(at)
            try:
                history = self.history_proxies[id(value.history)]
            except KeyError as exc:
                raise TypeError("a delayed source has no accepted-signal binding") from exc
            return value.scale * history(_Expression.of(at) - value.history.delay)

        def source_rate(source: Any, at: Any) -> Any:
            if isinstance(source.value, DelayedSignal):
                delayed = source.value
                history = self.history_proxies[id(delayed.history)]
                return delayed.scale * history.derivative(
                    _Expression.of(at) - delayed.history.delay
                )
            if source.derivative is not None:
                return source_value(source.derivative, at)
            return net.source_rate(source, at)

        def entries(evaluate: Callable[[], Any], dimension: int, budget: list[int]) -> tuple[Any, ...]:
            def run():
                value = evaluate()
                if dimension == 1:
                    return (value,)
                if dimension == 2:
                    return (value.real, value.imag)
                return tuple(value)
            return tuple(self._trace(run, budget=budget))

        def whole():
            return net.source_values(t), net.source_rates(t, needed)

        def partitioned(budget: list[int]):
            inputs: list[Any] = [0.0] * net.n_u
            for value, offset, dimension, _name in net._source_slots:
                inputs[offset:offset + dimension] = entries(
                    lambda value=value: source_value(value, t), dimension, budget
                )
            rates: list[Any] = [0.0] * net.n_u
            for number, (source, offset) in enumerate(net._sources):
                if needed is not None and not needed[number]:
                    continue
                dimension = net._branch(source).dim
                rates[offset:offset + dimension] = entries(
                    lambda source=source: source_rate(source, t), dimension, budget
                )
            return tuple(inputs), tuple(rates)

        if any(isinstance(value, DelayedSignal)
               for value, _offset, _dimension, _name in net._source_slots):
            return partitioned([0])
        values, rates = self._cheapest_trace(whole, partitioned)
        return tuple(values), tuple(rates)

    def _traced_ratios(self, net: Netlist) -> tuple[np.ndarray, ...]:
        """Trace varying transformer ratios together or independently by branch work."""
        ratios = [transformer.constant for transformer in net._transformers]
        varying = [index for index, transformer in enumerate(net._transformers)
                   if transformer.constant is None]
        if not varying:
            return tuple(np.asarray(ratio) for ratio in ratios)
        shapes = [net._transformers[index].shape for index in varying]

        def flattened(index: int) -> tuple[Any, ...]:
            return tuple(np.asarray(self._ratio_matrix(net._transformers[index]),
                                    dtype=object).flat)

        def whole():
            return tuple(flattened(index) for index in varying)

        def partitioned(budget: list[int]):
            return tuple(self._trace(lambda index=index: flattened(index), budget=budget)
                         for index in varying)

        traced = self._cheapest_trace(whole, partitioned)
        for index, shape, values in zip(varying, shapes, traced):
            ratios[index] = np.asarray(values, dtype=object).reshape(shape)
        return tuple(np.asarray(ratio) for ratio in ratios)

    def _cluster_runtime_values(
        self, circuit: Any, decomposition: Any, flags: Sequence[_Expression],
        t: Any, states: Sequence[Any], *, postprocess: bool,
    ):
        """Compile independent mode families as additive native table entries."""
        clusters = decomposition.clusters
        if len(clusters) < 2:
            return None
        width = max(map(len, clusters))
        if width + len(clusters).bit_length() >= 8 * np.dtype(np.uintp).itemsize:
            return None

        net = circuit.netlist
        post_owners = decomposition.structure.post_owners(net, len(states))
        if any(len(owners) > 1 for owners in post_owners):
            return None
        physical_count = net.n_x + net.n_out
        count = physical_count + 2 * len(net._diodes) + net.n_x + 1
        descriptor = self._runtime_network(
            circuit, count=count, bits=len(flags), physical_count=physical_count,
            groups=(width, clusters), moved=net.n_x,
            scales=(net.n_x, net.n_e, net.n_bd, net.n_out,
                    tuple(net.n_x + int(net._e_off[vertex])
                          for vertex in range(1, net.n_vertices))),
            parameters=(*(f"x{index}" for index in range(net.n_x)),
                        *(f"u{index}" for index in range(net.n_u)),
                        *(f"du{index}" for index in range(net.n_u))),
        )

        if not descriptor["modes"]:
            rows = [set(owners) for owners in decomposition.owners]

            def compiled(changed: frozenset[int]):
                control, terms = _TRACE_CONTROL.set(None), _SCALAR_TERMS.set(None)
                try:
                    topology = net._compiled(decomposition.modes[changed])
                    return self._runtime_network_case(
                        circuit, topology, shared_scales=True, state_flags=True
                    )
                except (_Degenerate, ValueError, np.linalg.LinAlgError) as exc:
                    return str(exc)
                finally:
                    _SCALAR_TERMS.reset(terms)
                    _TRACE_CONTROL.reset(control)

            base = compiled(frozenset())
            if not isinstance(base, tuple):
                self._runtime_networks.pop(id(circuit), None)
                return None
            base_affine = np.asarray(base[0], dtype=float)

            def register(key: int, case: Any, owner: int | None, matrix: Any) -> None:
                if not isinstance(case, tuple):
                    descriptor["modes"][key] = case
                    return
                _affine, post = case
                selected = [
                    position for position, owners in enumerate(post_owners)
                    if (not owners if owner is None else owners == (owner,))
                ]
                program, roots = self._runtime_program([post[position] for position in selected])
                placed: list[Optional[int]] = [None] * len(post)
                for position, root in zip(selected, roots):
                    placed[position] = root
                descriptor["modes"][key] = matrix, program, tuple(placed)

            shared = np.asarray([len(owners) != 1 for owners in rows])
            register(0, base, None, np.where(shared[:, None], base_affine, 0.0))
            for number, cluster in enumerate(clusters):
                members = set(cluster)
                choices = [frozenset(), *(changed for changed in decomposition.modes
                                           if changed and changed <= members)]
                for changed in choices:
                    local = sum(1 << position for position, variable in enumerate(cluster)
                                if variable in changed)
                    key = (number + 1) << width | local
                    case = base if not changed else compiled(changed)
                    matrix = None
                    if isinstance(case, tuple):
                        affine = np.asarray(case[0], dtype=float)
                        matrix = np.zeros_like(affine)
                        for row, owners in enumerate(rows):
                            if owners == {number}:
                                matrix[row] = affine[row]
                            elif number in owners:
                                matrix[row] = affine[row] - base_affine[row]
                    register(key, case, number, matrix)

        codes = (
            " | ".join(
                f"(static_cast<std::size_t>(!({flags[variable].code})) << {position})"
                for position, variable in enumerate(cluster)
            ) or "0"
            for cluster in clusters
        )
        key = f"std::array<std::size_t, {len(clusters)}>{{{{{', '.join(codes)}}}}}"
        return self._runtime_network_result(
            net, descriptor, key, t, states, postprocess=postprocess
        )

    def _runtime_network_result(
        self, net: Netlist, descriptor: Mapping[str, Any], key: str, t: Any,
        states: Sequence[Any], *, postprocess: bool,
    ):
        """Return one generated network call in the common netlist result layout."""
        traced_inputs, traced_rates = self._traced_sources(net, t)
        inputs = tuple(_Expression.of(value) for value in traced_inputs)
        rates = tuple(_Expression.of(value) for value in traced_rates)
        state_values = tuple(_Expression.of(states[int(index)]) for index in net.states)
        arguments = ", ".join(value.code for value in (*state_values, *inputs, *rates))
        method = descriptor["name"] if postprocess else descriptor["name"] + "_physical"
        call = f"{method}({key}{', ' if arguments else ''}{arguments})"
        descriptor["physical_uses"] = descriptor.get("physical_uses", 0) + 1
        physical_count = descriptor["physical_count"]
        value_count = descriptor["count"] if postprocess else physical_count
        pool = _SCALAR_TERMS.get()
        if pool is not None:
            prefix, terms, _runtime, _results = pool
            if call not in terms:
                terms[call] = f"{prefix}{len(terms)}", True, f"array:{value_count}"
            call = terms[call][0] + "()"
        values = tuple(_Expression(f"{call}[{index}]", "real", pure=True)
                       for index in range(value_count))
        if not postprocess:
            return (net._place_scalar_derivatives(values[:net.n_x], len(states)),
                    values[net.n_x:physical_count])
        margins = values[physical_count:physical_count + len(net._diodes)]
        projected_start = physical_count + len(net._diodes)
        projected = values[projected_start:projected_start + net.n_x]
        impulses_start = projected_start + net.n_x
        impulses = values[impulses_start:impulses_start + len(net._diodes)]
        return (net._place_scalar_derivatives(values[:net.n_x], len(states)),
                values[net.n_x:physical_count], margins, projected, impulses, values[-1])

    @staticmethod
    def _symbolic_inputs(values: Sequence[Any]) -> tuple[Any, ...]:
        """Return scalar leaves in first-use order from an equation expression DAG."""
        inputs: dict[Any, None] = {}
        visited: set[int] = set()

        def visit(value: Any) -> None:
            if isinstance(value, (tuple, list)):
                for item in value:
                    visit(item)
                return
            if not isinstance(value, _Symbolic) or id(value) in visited:
                return
            visited.add(id(value))
            if value.operation == "value":
                inputs.setdefault(value.arguments[0], None)
                return
            for argument in value.arguments:
                visit(argument)

        for value in values:
            visit(value)
        return tuple(inputs)

    def _trace_runtime_values(
        self, circuit: Any, t: Any, states: Sequence[Any], *, postprocess: bool = True,
    ):
        """Select Python-compiled affine maps for the current exact network mode."""
        net = circuit.netlist
        if (not net._diodes or circuit._cpp_coefficients
                or any(transformer.constant is None for transformer in net._transformers)):
            return None
        selected = self._runtime_mode_decomposition(circuit)
        if selected is not None:
            decomposition, flags = selected
            grouped = self._cluster_runtime_values(
                circuit, decomposition, flags, t, states, postprocess=postprocess
            )
            if grouped is not None:
                return grouped
        closed: list[Any] = []
        for switch in net._switches:
            flag = self._switch_flag(switch)
            closed.append(self._trace(switch.closed) if flag is None else flag)
        gates, conducting = self._gated_conduction(net)
        gate_indices = tuple(gates)
        mode_values = tuple(
            _Expression.of(value)
            for value in (*closed, *conducting, *(gates[index] for index in gate_indices))
        )
        if all(value.code in ("true", "false") for value in mode_values):
            return None
        if len(mode_values) >= 8 * np.dtype(np.uintp).itemsize:
            raise TypeError("C++ export: a circuit has too many binary structural states")

        gate_callbacks = dict(net._gates)

        def current_mode():
            selected_closed = tuple(bool(switch.closed()) for switch in net._switches)
            selected_gated = tuple(
                bool(gate_callbacks[index]()) if index in gate_callbacks else False
                for index in range(len(net._diodes))
            )
            selected_conducting = tuple(
                True if selected_gated[index]
                else bool(diode.conducting)
                for index, diode in enumerate(net._diodes)
            )
            return selected_closed, selected_conducting, selected_gated

        reachable = tuple(dict.fromkeys(
            (tuple(mode_closed), tuple(mode_conducting), tuple(mode_gated))
            for _guard, (mode_closed, mode_conducting, mode_gated)
            in self._trace_alternatives(current_mode)
        ))

        samples = (net._ratio_override if net._ratio_override is not None else
                   tuple(transformer.ratio() for transformer in net._transformers))
        physical_count = net.n_x + net.n_out
        count = physical_count + 2 * len(net._diodes) + net.n_x + 1
        descriptor = self._runtime_network(
            circuit, count=count, bits=len(mode_values), physical_count=physical_count,
            parameters=(*(f"x{index}" for index in range(net.n_x)),
                        *(f"u{index}" for index in range(net.n_u)),
                        *(f"du{index}" for index in range(net.n_u))),
        )

        for mode_closed, mode_conducting, mode_gated in reachable:
            selected = (
                *mode_closed, *mode_conducting,
                *(mode_gated[index] for index in gate_indices),
            )
            encoded = sum(int(value) << index for index, value in enumerate(selected))
            if encoded in descriptor["modes"]:
                continue
            mode = Mode(mode_closed, mode_conducting, samples,
                        mode_gated if net._gate_resistance_sensitive else ())
            control, terms = _TRACE_CONTROL.set(None), _SCALAR_TERMS.set(None)
            try:
                topology = net.resolved_topology(mode, mode_gated)
                affine, post = self._runtime_network_case(circuit, topology)
                descriptor["modes"][encoded] = (
                    affine, *self._runtime_program(post)
                )
            except (_Degenerate, ValueError, np.linalg.LinAlgError) as exc:
                descriptor["modes"][encoded] = str(exc)
            finally:
                _SCALAR_TERMS.reset(terms)
                _TRACE_CONTROL.reset(control)

        key = " | ".join(
            f"(static_cast<std::size_t>({value.code}) << {index})"
            for index, value in enumerate(mode_values)
        ) or "0"
        return self._runtime_network_result(
            net, descriptor, key, t, states, postprocess=postprocess
        )

    def _runtime_network(self, circuit: Any, **layout: Any) -> dict:
        """The circuit's generated network function: its value count, mode bits, physical
        rows and parameters, with the mode programs registered so far."""
        descriptor = self._runtime_networks.setdefault(
            id(circuit), {"name": f"network_{self.prefix[id(circuit)]}", "modes": {}, **layout}
        )
        if any(descriptor[key] != value for key, value in layout.items()):
            raise RuntimeError("C++ export: a circuit changed its generated netlist layout")
        return descriptor

    def _trace_runtime_netlist(self, circuit: Any, t: Any, states: Sequence[Any]):
        """Evaluate derivatives and outputs for the current exact network mode."""
        return self._trace_runtime_values(circuit, t, states, postprocess=False)

    def _trace_dynamic_netlist(
        self, circuit: Any, t: Any, states: list[Any], *, topology=None, raw=False,
    ) -> tuple[tuple[Any, ...], tuple[Any, ...]]:
        """Eliminate the shared netlist equations through the netlist's expression DAG."""
        net = circuit.netlist
        ratios = self._traced_ratios(net)
        topology = net.topology() if topology is None else topology
        pool = _SCALAR_TERMS.get()
        control = _TRACE_CONTROL.get()
        cache_key = (
            None if pool is None else pool[0], id(circuit), topology.mode.key,
            _Expression.of(t).code,
            tuple(_Expression.of(value).code for value in states),
            None if control is None else tuple(sorted(control.decisions.items())),
            bool(raw),
        )
        cached = self._dynamic_netlist_traces.get(cache_key)
        if cached is not None:
            return cached
        topology, resolved = self._resolved_equation_topology(
            circuit, topology, ratios
        )
        ratio_codes = tuple(
            _Expression.of(entry).code
            for ratio in resolved for entry in np.asarray(ratio, dtype=object).flat
        )
        factor_key = id(circuit), topology.mode.key, ratio_codes
        factored = self._dynamic_netlist_factors.get(factor_key)
        if factored is None:
            topology, matrices, matrix, reference, varying = self._symbolic_netlist_matrix(
                circuit, topology, tuple(resolved)
            )
            factors = (_SymbolicFactors(
                matrix, reference, varying, gauge=topology.gauge_singular,
            ) if topology._pattern.n else None)
            output_rows = tuple(
                tuple((int(column), row[column]) for column in np.flatnonzero(row))
                for row in topology.S_out.toarray()
            )
            factored = self._dynamic_netlist_factors[factor_key] = (
                topology, matrices, factors, output_rows,
            )
        topology, matrices, factors, output_rows = factored
        pattern = topology._pattern

        def solve(vectors: Sequence[Sequence[Any]]) -> tuple[tuple[Any, ...], tuple[Any, ...]]:
            right = [0.0] * pattern.n
            for name, vector in zip(("y", "u", "du"), vectors):
                stamps = matrices[name]
                for row, column, coefficient in zip(stamps.r, stamps.c, stamps.v):
                    right[row] += _symbolic_node(coefficient) * vector[column]
            solution = factors.solve(right) if factors is not None else []
            return (
                tuple(solution[int(index)] for index in topology.xd_index),
                tuple(sum(coefficient * solution[column] for column, coefficient in row)
                      for row in output_rows),
            )

        inputs, rates = self._traced_sources(net, t, topology.needs_rate)
        state_values = tuple(states[int(index)] for index in net.states)

        def codes(values) -> tuple:
            return tuple(_Expression.of(value).code for value in values)

        # The elimination depends on the mode, the ratio and input expressions alone. A term
        # pool names its own temporaries, so equal codes are equal expressions in every pool.
        solve_key = (
            id(circuit), topology.mode.key, ratio_codes,
            codes(state_values), codes(inputs), codes(rates),
            None if control is None else tuple(sorted(control.decisions.items())),
        )
        originals = (state_values, inputs, rates)
        vectors = tuple(tuple(_symbolic_node(value) for value in vector)
                        for vector in originals)
        if raw:
            solved = self._dynamic_netlist_solutions.get(solve_key)
            if solved is None:
                solved = self._dynamic_netlist_solutions[solve_key] = solve(vectors)
            derivative, output = solved
            result = tuple(derivative), tuple(output)
        else:
            normalized = _normalized_symbolic_inputs(tuple(zip(originals, vectors)))
            if normalized is None:
                derivative, output = solve(vectors)
                leaves = None
                source = _symbolic_source(
                    (*derivative, *output), language="cpp",
                    shared_name=lambda index: f"$n{index:06d}",
                )
            else:
                generic, shape, leaves = normalized
                program_key = factor_key, shape
                source = self._dynamic_netlist_programs.get(program_key)
                if source is None:
                    derivative, output = solve(generic)
                    source = self._dynamic_netlist_programs[program_key] = _symbolic_source(
                        (*derivative, *output), language="cpp",
                        shared_name=lambda index: f"$n{index:06d}",
                    )
            values = _generated_symbolic(source, leaves)
            count = len(topology.xd_index)
            result = net._place_scalar_derivatives(values[:count], len(states)), values[count:]
        self._dynamic_netlist_traces[cache_key] = result
        return result

    @staticmethod
    def _equation_topology(circuit, mode):
        if mode.key not in circuit._cpp_topologies:
            matrices = {}
            control, terms = _TRACE_CONTROL.set(None), _SCALAR_TERMS.set(None)
            try:
                topology = Topology(circuit.netlist, mode, matrices=matrices)
                topology._equation_stamps = matrices
                topology.projectors()
            finally:
                _SCALAR_TERMS.reset(terms)
                _TRACE_CONTROL.reset(control)
            circuit._cpp_topologies[mode.key] = topology
        return circuit._cpp_topologies[mode.key]

    def _gated_conduction(self, net: Any) -> tuple[dict[int, Any], tuple[_Expression, ...]]:
        """Trace each controlled device's gate, and every diode's conduction under its gate."""
        gates = {index: self._trace(gate) for index, gate in net._gates}
        return gates, tuple(_Expression.of(diode.conducting) | gates.get(index, False)
                            for index, diode in enumerate(net._diodes))

    @staticmethod
    def _switch_flag(switch: Any) -> _Expression | None:
        """Return one run-time switch position without asking the tracer to branch."""
        closed = switch.closed
        if not isinstance(closed, _BoundValue):
            return None
        value = getattr(closed.record, closed.field)
        if not isinstance(value, _Expression) or (
                value.kind == "bool" and value.code in ("true", "false")):
            return None
        flag = (value if value.kind == "bool" else
                _Expression(f"(std::abs({value.code}) != 0.0)", "bool", pure=value.pure))
        return (_Expression(f"!({flag.code})", "bool", pure=flag.pure)
                if closed.invert else flag)

    def _runtime_mode_decomposition(self, circuit: Any):
        """Return exact local families for all run-time structural mode variables."""
        net = circuit.netlist
        if net._gate_resistance_sensitive:
            return None
        variables: list[tuple[str, int]] = []
        flags: list[_Expression] = []
        closed: list[bool] = []
        for index, switch in enumerate(net._switches):
            flag = self._switch_flag(switch)
            if flag is None:
                closed.append(bool(switch.closed()))
                continue
            variables.append(("closed", index))
            flags.append(flag)
            closed.append(True)

        conducting: list[bool] = []
        for index, effective in enumerate(self._gated_conduction(net)[1]):
            if effective.kind == "bool" and effective.code in ("true", "false"):
                conducting.append(effective.code == "true")
                continue
            variables.append(("conducting", index))
            # The reference mode is blocking; this flag is true while it remains selected.
            flags.append(_Expression(f"!({effective.code})", "bool", pure=effective.pure))
            conducting.append(False)

        decomposition = _mode_decomposition(
            circuit, variables, Mode(closed, conducting, ()),
        )
        return None if decomposition is None else (decomposition, tuple(flags))

    @classmethod
    def _select_switch_clusters(cls, decomposition: Any, flags: Sequence[Any],
                                owners: Sequence[Sequence[int]],
                                variants: Mapping[frozenset[int], tuple]) -> list[Any]:
        """Select verified local mode families without forming their global product."""
        base = variants[frozenset()]

        def select(cluster: Sequence[int], value: Callable[[frozenset[int]], Any]) -> Any:
            def build(position: int, opened: frozenset[int]) -> Any:
                if position == len(cluster):
                    return value(opened)
                switch = cluster[position]
                return cls._merge_trace(
                    flags[switch],
                    build(position + 1, opened | {switch}),
                    build(position + 1, opened),
                )
            return build(0, frozenset())

        groups: dict[tuple[int, ...], list[int]] = {}
        for entry, entry_owners in enumerate(owners):
            groups.setdefault(tuple(entry_owners), []).append(entry)
        combined = list(base)
        for entry_owners, entries in groups.items():
            if not entry_owners:
                continue
            if len(entry_owners) == 1:
                owner = entry_owners[0]
                values = select(
                    decomposition.clusters[owner],
                    lambda opened, entries=entries: tuple(
                        variants[opened][entry] for entry in entries
                    ),
                )
            else:
                values = tuple(base[entry] for entry in entries)
                for owner in entry_owners:
                    delta = select(
                        decomposition.clusters[owner],
                        lambda opened, entries=entries: tuple(
                            variants[opened][entry] - base[entry] if opened else 0.0
                            for entry in entries
                        ),
                    )
                    values = tuple(value + change for value, change in zip(values, delta))
            for entry, value in zip(entries, values):
                combined[entry] = value
        return combined

    def _trace_switched_netlist(self, circuit: Any, t: Any, states: list[Any],
                                dynamic: bool):
        """Trace verified local mode families instead of their global Cartesian product."""
        selected = self._runtime_mode_decomposition(circuit)
        if selected is None:
            return None
        decomposition, flags = selected
        net = circuit.netlist
        variants = {}
        for opened, mode in decomposition.modes.items():
            topology = net._compiled(mode)
            if dynamic:
                placed, outputs = self._trace_dynamic_netlist(
                    circuit, t, states, topology=topology
                )
                derivative = tuple(placed[int(index)] for index in net.states)
            else:
                derivative, outputs, _inputs, _rates = net._scalar_function(
                    topology, "all"
                )(t, states)
            variants[opened] = (*derivative, *outputs)
        rows = self._select_switch_clusters(
            decomposition, flags, decomposition.owners, variants
        )
        return (net._place_scalar_derivatives(rows[:net.n_x], len(states)),
                tuple(rows[net.n_x:]))

    def _trace_program_netlist(self, circuit: Any, t: Any, states: list[Any]):
        """Lower one connected run-time mode family to a shared scalar instruction table."""
        if not circuit._cpp_coefficients:
            return None
        selected = self._runtime_mode_decomposition(circuit)
        if selected is None:
            return None
        decomposition, flags = selected
        if len(decomposition.clusters) != 1:
            return None

        net = circuit.netlist
        roots_by_mode: dict[int, tuple[Any, ...] | str] = {}
        inputs: dict[Any, None] = {}

        control, terms = _TRACE_CONTROL.set(None), _SCALAR_TERMS.set(None)
        try:
            for changed, mode in decomposition.modes.items():
                encoded = sum(1 << variable for variable in changed)
                try:
                    derivatives, outputs = self._trace(
                        lambda mode=mode: self._trace_dynamic_netlist(
                            circuit, t, states, topology=net._compiled(mode), raw=True,
                        )
                    )
                    roots = tuple(_symbolic_node(value) for value in (*derivatives, *outputs))
                    roots_by_mode[encoded] = roots
                    inputs.update(dict.fromkeys(self._symbolic_inputs(roots)))
                except (_Degenerate, ValueError, np.linalg.LinAlgError) as exc:
                    roots_by_mode[encoded] = str(exc)
        finally:
            _SCALAR_TERMS.reset(terms)
            _TRACE_CONTROL.reset(control)

        arguments = tuple(inputs)
        input_index = {value: index for index, value in enumerate(arguments)}
        count = net.n_x + net.n_out
        descriptor = self._runtime_network(
            circuit, count=count, bits=len(flags), physical_count=0,
            parameters=tuple(f"value{index}" for index in range(len(arguments))),
        )

        for encoded, roots in roots_by_mode.items():
            compiled = (
                np.zeros((0, len(arguments))),
                *self._runtime_program(roots, input_index),
            ) if not isinstance(roots, str) else roots
            if encoded in descriptor["modes"]:
                previous = descriptor["modes"][encoded]
                comparable = (
                    isinstance(previous, str) and previous == compiled
                    or isinstance(previous, tuple) and isinstance(compiled, tuple)
                    and previous[1:] == compiled[1:]
                )
                if not comparable:
                    raise RuntimeError("C++ export: a circuit changed its generated netlist program")
                continue
            descriptor["modes"][encoded] = compiled

        key = " | ".join(
            f"(static_cast<std::size_t>(!({flag.code})) << {index})"
            for index, flag in enumerate(flags)
        ) or "0"
        call = f"{descriptor['name']}({key}{', ' if arguments else ''}{', '.join(arguments)})"
        pool = _SCALAR_TERMS.get()
        if pool is not None:
            prefix, shared, _runtime, _results = pool
            if call not in shared:
                shared[call] = f"{prefix}{len(shared)}", True, f"array:{count}"
            call = shared[call][0] + "()"
        values = tuple(
            _Expression(f"{call}[{index}]", "real", pure=True) for index in range(count)
        )
        return (
            net._place_scalar_derivatives(values[:net.n_x], len(states)),
            values[net.n_x:],
        )

    def _mixture_terms(self, circuit: Any):
        """Yield normalized declared mixture cases without a topology-specific case table."""
        sources = []
        for cases, select in circuit._mixtures:
            combined = {}
            for guard, declared in self._trace_alternatives(cases):
                for weight, case in declared:
                    positive = _Expression.of(np.maximum(weight, 0.0).item())
                    gated = _Expression(f"(({guard.code}) ? ({positive.code}) : (0.0))", "real")
                    key = tuple(
                        (value.kind, value.code) if isinstance(value, _Expression) else value
                        for value in np.asarray(case, dtype=object).flat
                    )
                    if key in combined:
                        original, previous = combined[key]
                        combined[key] = original, previous + gated
                    else:
                        combined[key] = case, gated
            values = tuple((weight, case) for case, weight in combined.values())
            total = sum((weight for weight, _case in values), _Expression("0.0", "real"))
            sources.append((tuple((weight / total, case) for weight, case in values), select))
        try:
            for selected in itertools.product(*(values for values, _select in sources)):
                weight = _Expression("1.0", "real")
                cases = []
                for (fraction, case), (_values, select) in zip(selected, sources):
                    weight = weight * fraction
                    cases.append(case)
                    select(case)
                yield weight, tuple(cases)
        finally:
            for _values, select in sources:
                select(None)

    def _trace_mixture_netlist(self, circuit: Any, t: Any, states: list[Any]):
        """Trace the same product of declared averaged circuit cases used by Python."""
        derivatives = [_Expression("0.0", "real") for _ in states]
        outputs = [_Expression("0.0", "real") for _ in range(circuit.netlist.n_out)]
        details = []
        for weight, cases in self._mixture_terms(circuit):
            values = self._trace_runtime_netlist(circuit, t, states)
            if values is None:
                values = self._trace_program_netlist(circuit, t, states)
            if values is None:
                values = self._trace_switched_netlist(circuit, t, states, True)
            if values is None:
                values = self._trace_dynamic_netlist(circuit, t, states)
            case_derivatives, case_outputs = values
            derivatives = [total + weight * value
                           for total, value in zip(derivatives, case_derivatives)]
            outputs = [total + weight * value
                       for total, value in zip(outputs, case_outputs)]
            details.append((weight, cases, tuple(case_outputs)))
        _SCALAR_TERMS.get()[3][("mixture", id(circuit))] = tuple(details)
        return tuple(derivatives), tuple(outputs)

    def _switched_jump(self, circuit: Any, states: list[Any]):
        """Select projections and impulsive energies from structural local mode families."""
        net = circuit.netlist
        if net._diodes:
            return None
        selected = self._runtime_mode_decomposition(circuit)
        if selected is None:
            return None
        decomposition, flags = selected
        modes = decomposition.modes
        owners = decomposition.structure.jump_owners(net, len(states))
        if any(len(entry) > 1 for entry in owners[:len(states)]):
            return None

        variants = {}
        frozen = net._frozen_mode, net._frozen_topology
        try:
            for opened, mode in modes.items():
                top = net._compiled(mode)
                net._frozen_mode, net._frozen_topology = top.mode, top
                projected, loss, supply = net.projected_jump(
                    _Expression("t", "real"), states
                )
                variants[opened] = (*projected, loss, supply)
        finally:
            net._frozen_mode, net._frozen_topology = frozen
        combined = self._select_switch_clusters(decomposition, flags, owners, variants)
        return tuple(combined[:-2]), combined[-2], combined[-1]

    def _trace_circuit_equations(
        self, circuit: Any, t: Any, states: Sequence[Any]
    ) -> tuple[Sequence[Any], Sequence[Any]]:
        """Trace the selected netlist equations before coordinate and publication mapping."""
        direct = (circuit._stage_signature is not None and not circuit._numeric_stages
                  and not circuit._direct_dynamic and circuit._direct_mode_key is None)
        if circuit._mixtures:
            switched = self._trace_mixture_netlist(circuit, t, states)
        else:
            switched = self._trace_runtime_netlist(circuit, t, states)
            if switched is None:
                switched = self._trace_program_netlist(circuit, t, states)
            if switched is None:
                switched = self._trace_switched_netlist(circuit, t, states, not direct)
        if switched is not None:
            derivatives, all_outputs = switched
        elif direct:
            # Reuse the direct scalar program selected by assembly.  It was compiled from this
            # same netlist and preserves the Python execution order in the native backend.
            derivatives = circuit.scalar_derivatives(t, states)
            all_outputs = circuit.scalar_outputs(t, states)
        else:
            derivatives, all_outputs = self._trace_dynamic_netlist(circuit, t, states)
        return derivatives, all_outputs

    def _trace_circuit_solve(self, circuit: Any, t: Any):
        """Evaluate the circuit's selected netlist execution form with symbolic values."""
        circuit.receive()
        states = circuit._states() if circuit._transforms else circuit.gather()
        derivatives, all_outputs = self._trace_circuit_equations(circuit, t, states)
        outputs = tuple(all_outputs[index] for index in circuit.output_indices)
        if circuit._transforms:
            derivatives = np.asarray(derivatives)
            for index, _transform, inverse in reversed(circuit._transforms):
                derivatives[index] = inverse @ derivatives[index]
            circuit.derivatives = derivatives.tolist()
        else:
            circuit.derivatives = list(derivatives)
        circuit.publish(outputs)
        circuit.t = t
        return tuple(circuit.derivatives), tuple(all_outputs)

    def trace_step_check_derivatives(self, circuit: Any) -> list[str]:
        """Lower exact present-mode circuit derivatives for the native solver check."""
        def run():
            with self._netlist_symbols(circuit):
                circuit.receive()
                states = [
                    _Expression(f"x[{index}]", "real")
                    for index in range(circuit.n_states)
                ]
                derivatives, _outputs = self._trace_circuit_equations(
                    circuit, _Expression("t", "real"), states
                )
                return tuple(_Expression.of(value) for value in derivatives)

        with self._shared_terms() as (prefix, terms):
            values = self._trace(run)
            lines = [
                f"out[{index}] = {value.code};"
                for index, value in enumerate(values)
                if value.code not in ("0.0", "0", "-0.0")
            ]
            body = self._term_declarations(prefix, terms, lines)
        return [self.solver_expression(line) for line in body]

    def _circuit_values(self, circuit):
        """Share one electrical evaluation across the roots of the current function scope."""
        def run():
            with self._netlist_symbols(circuit):
                return self._trace_circuit_solve(circuit, _Expression("t", "real"))

        results = _SCALAR_TERMS.get()[3]
        if id(circuit) not in results:
            results[id(circuit)] = self._trace(run)
        return results[id(circuit)]

    def trace_circuit_outputs(self, circuit: Any, fields=None) -> list[str]:
        """Lower selected public outputs from the circuit's netlist equations."""
        fields = _record_fields(circuit.output) if fields is None else fields

        def run():
            with self._netlist_symbols(circuit):
                self._trace_circuit_solve(circuit, _Expression("t", "real"))
                return tuple(getattr(circuit.output, field) for field in fields)

        with self._shared_terms() as (prefix, terms):
            values = self._trace(run)
        lines = [f"{self.value(circuit.output, field)} = {value.code};"
                 for field, value in zip(fields, values)
                 if value.code != self.value(circuit.output, field)]
        return self._term_declarations(prefix, terms, lines)

    def trace_circuit_component_power(
        self, circuit: Any, component: Any, *, supplied: bool
    ) -> str:
        """Lower one component's source or loss power from the circuit's netlist outputs."""
        _derivatives, outputs = self._circuit_values(circuit)

        def run():
            with self._netlist_symbols(circuit):
                circuit.receive()
                elements = (circuit._supply_elements if supplied else circuit._loss_elements).get(
                    id(component), ()
                )
                if supplied:
                    sources = {id(element) for element, _offset in circuit.netlist._sources}
                    elements = tuple(element for element in elements if id(element) in sources)
                details = _SCALAR_TERMS.get()[3].get(("mixture", id(circuit)))
                if details is None:
                    power = (circuit.netlist.scalar_power(outputs, elements) if supplied else
                             circuit.netlist.scalar_dissipated_power(
                                 outputs, elements, t=_Expression("t", "real")
                             ))
                else:
                    power = _Expression("0.0", "real")
                    selectors = tuple(select for _cases, select in circuit._mixtures)
                    try:
                        for weight, cases, case_outputs in details:
                            for case, select in zip(cases, selectors):
                                select(case)
                            value = (circuit.netlist.scalar_power(case_outputs, elements)
                                     if supplied else circuit.netlist.scalar_dissipated_power(
                                         case_outputs, elements, t=_Expression("t", "real")
                                     ))
                            power = power + weight * value
                    finally:
                        for select in selectors:
                            select(None)
                return -power if supplied else power

        return self._trace(run).code

    def trace_netlist_outputs(self, owner: Any, method: Any, circuit: Any,
                              fields: tuple[str, ...]) -> list[str]:
        """Trace one dependency stage generated from a component's local netlist."""
        def run():
            with self._netlist_symbols(circuit):
                self._trace_circuit_solve(circuit, _Expression("t", "real"))
                for field in fields:
                    setattr(
                        owner.output,
                        field,
                        getattr(circuit.output, circuit.published[id(owner.component), field]),
                    )
                return tuple(getattr(owner.output, field) for field in fields)

        with self._shared_terms() as (prefix, terms):
            values = self._trace(run)
        lines = [f"{self.value(owner.output, field)} = {value.code};"
                 for field, value in zip(fields, values)
                 if value.code != self.value(owner.output, field)]
        return self._term_declarations(prefix, terms, lines)

    def trace_netlist_rhs(self, circuit: Any, entries: tuple[tuple[int, bool], ...]) -> list[str]:
        """Trace state derivatives generated from the same component or circuit netlist."""
        values, _outputs = self._circuit_values(circuit)
        return [(values[index] + 1j * values[index + 1] if complex_state else values[index]).code
                for index, complex_state in entries]

    def structural_mode_values(
        self,
    ) -> tuple[
        tuple[
            Any,
            tuple[_Expression, ...],
            tuple[tuple[float, tuple[tuple[float, float] | None, ...]], ...],
        ],
        ...,
    ]:
        """Return structural values and the solver-check regions that cover them."""
        modes = []
        for circuit in self.system.circuits:
            with self._netlist_symbols(circuit):
                gates, conduction = self._gated_conduction(circuit.netlist)
                values: list[_Expression] = []
                coverage: list[tuple[str, int] | None] = []
                fixed: list[tuple[int, bool]] = []
                conduction_offset = len(circuit.netlist._switches)
                for index, switch in enumerate(circuit.netlist._switches):
                    flag = self._switch_flag(switch)
                    if flag is None:
                        flag = self._trace(switch.closed)
                    if flag.code in ("true", "false"):
                        fixed.append((index, flag.code == "true"))
                    else:
                        values.append(flag)
                        coverage.append(("selector", index))
                values.extend(conduction)
                values.extend(gates.values())
                coverage.extend(
                    ("selector", conduction_offset + index)
                    if value.code not in ("true", "false") else None
                    for index, value in enumerate(conduction)
                )
                coverage.extend([None] * len(gates))
                fixed.extend(
                    (conduction_offset + index, value.code == "true")
                    for index, value in enumerate(conduction)
                    if value.code in ("true", "false")
                )
                coefficient = 0
                for transformer in circuit.netlist._transformers:
                    if transformer.constant is None:
                        ratio = tuple(
                            _Expression.of(value)
                            for value in np.asarray(
                                self._ratio_matrix(transformer), dtype=object
                            ).flat
                        )
                        values.extend(ratio)
                        coverage.extend(
                            ("coefficient", index)
                            for index in range(coefficient, coefficient + len(ratio))
                        )
                        coefficient += len(ratio)
            check = self.model.solver_check
            regions = () if check is None else check.regions(circuit)

            def interval(region, selector):
                if selector is None:
                    return None
                kind, index = selector
                if kind == "coefficient":
                    return (None if region.coefficient_guarantees[index]
                            else region.coefficient_ranges[index])
                value = float(region.selectors[index])
                return value, value

            regions = tuple(
                (
                    region.spectral_bound,
                    tuple(interval(region, selector) for selector in coverage),
                )
                for region in regions
                if all(
                    region.selectors[index] == expected for index, expected in fixed
                )
            )
            modes.append((circuit, tuple(values), regions))
        return tuple(modes)

    def trace_circuit_commutation_margin(self, circuit: Any) -> str:
        """Trace the minimum diode guard from the circuit's own netlist primitives."""
        diodes = circuit.commutating_diodes

        def runtime_value():
            with self._netlist_symbols(circuit):
                net = circuit.netlist
                circuit.receive()
                states = circuit._states()
                values = self._trace_runtime_values(
                    circuit, _Expression("t", "real"), states
                )
                if values is None:
                    return None
                (_derivatives, _outputs, raw_margins, _projected,
                 _impulses, projection_changed) = values
                gates, effective = self._gated_conduction(net)
                margins = _while_gated(gates, raw_margins, math.inf)
                margin = math.inf
                for diode in diodes:
                    index = net._diodes.index(diode)
                    margin = np.minimum(margin, margins[index] - diode.residual)
                changed = _Expression("false", "bool", pure=True)
                if circuit._hooks:
                    valid = _Expression.of(circuit._mirrored_valid)
                    changed = _Expression(f"!({valid.code})", "bool", pure=valid.pure)
                    for index in circuit._watched:
                        changed |= effective[index] != net._diodes[index].mirrored
                elif net._switches or net._gates or any(
                        transformer.constant is None for transformer in net._transformers):
                    changed |= projection_changed != 0.0
                return np.where(changed, -math.inf, margin)

        with self._shared_terms() as (runtime_prefix, runtime_terms):
            runtime_margin = self._trace(runtime_value)
        if runtime_margin is not None:
            runtime_lines = self._term_declarations(
                runtime_prefix, runtime_terms, [f"return {runtime_margin.code};"]
            )
            runtime_code = (runtime_margin.code if len(runtime_lines) == 1 else
                            f"([&]() {{ {' '.join(runtime_lines)} }}())")
            return self.solver_expression(runtime_code)

        def run():
            with self._netlist_symbols(circuit):
                net = circuit.netlist
                circuit.receive()
                states = circuit._states()
                t = _Expression("t", "real")
                previous = tuple(diode.conducting for diode in net._diodes)
                topology = net.topology()
                mode_changed = _Expression("false", "bool", pure=True)
                for before, diode in zip(previous, net._diodes):
                    mode_changed |= _Expression.of(before != diode.conducting)
                outputs = net.scalar_output_values(t, states, topology=topology)
                margins = net._diode_margins(topology, outputs)
                margin = math.inf
                for index, diode in enumerate(diodes):
                    margin = np.minimum(margin, margins[index] - diode.residual)
                mirror_changed = _Expression("false", "bool", pure=True)
                if circuit._hooks:
                    valid = _Expression.of(circuit._mirrored_valid)
                    mirror_changed = _Expression(
                        f"!({valid.code})", "bool", pure=valid.pure
                    )
                    for index in circuit._watched:
                        mirror_changed |= _Expression.of(
                            topology.mode.conducting[index] != net._diodes[index].mirrored
                        )
                externally_switched = bool(
                    net._switches or net._gates
                    or any(transformer.constant is None for transformer in net._transformers)
                )
                inconsistent = (
                    net.projection_inconsistent(t, states)
                    if externally_switched and not circuit._hooks else False
                )
                changed = mode_changed | mirror_changed | _Expression.of(inconsistent)
                return np.where(changed, -math.inf, margin)

        with self._shared_terms() as (prefix, terms):
            value = self._trace(run)
        lines = self._term_declarations(prefix, terms, [f"return {value.code};"])
        code = value.code if len(lines) == 1 else f"([&]() {{ {' '.join(lines)} }}())"
        return self.solver_expression(code)

    def trace_circuit_commutation(self, circuit: Any, *, audit: str = "true") -> list[str]:
        """Emit one topology-independent diode-pattern transition from netlist equations."""
        net = circuit.netlist
        diodes = circuit.commutating_diodes
        indices = tuple(net._diodes.index(diode) for diode in diodes)
        tag = self.prefix[id(circuit)]
        previous = [f"commutation_{tag}_conducting_{index}" for index in range(len(net._diodes))]

        def run():
            with self._netlist_symbols(circuit):
                circuit.receive()
                states = circuit._states()
                net = circuit.netlist
                for diode, name in zip(net._diodes, previous):
                    diode.conducting = _Expression(name, "bool")
                runtime = self._trace_runtime_values(
                    circuit, _Expression("t", "real"), states
                )
                if runtime is not None:
                    (_derivatives, outputs, raw_margins, local_projected,
                     raw_impulses, _projection_changed) = runtime
                    projected = list(states)
                    for local, position in enumerate(net.states):
                        projected[int(position)] = local_projected[local]
                    gates, effective = self._gated_conduction(net)
                    margins = _while_gated(gates, raw_margins, math.inf)
                    voltage_scale, current_scale = net._output_scales(outputs)
                    scales = _while_gated(gates, tuple(
                        np.where(value, current_scale, voltage_scale) for value in effective
                    ), 0.0)
                    impulses = _while_gated(
                        gates, tuple(value != 0.0 for value in raw_impulses), False
                    )
                    tolerances = tuple(_MARGIN_RTOL * value for value in scales)
                    delta = tuple(value - previous
                                  for value, previous in zip(projected, states))
                    jump_loss = net._scalar_energy(delta)
                    jump_supply = (
                        net._scalar_energy(projected) - net._scalar_energy(states)
                        + jump_loss
                    )
                else:
                    switched = self._switched_jump(circuit, states)
                    if switched is None:
                        impulses = net.impulse_flags(_Expression("t", "real"), states)
                        projected, jump_loss, jump_supply = net.projected_jump(
                            _Expression("t", "real"), states
                        )
                    else:
                        impulses = ()
                        projected, jump_loss, jump_supply = switched
                    projected = list(projected)
                    margins, tolerances, scales = net.scalar_margins(
                        _Expression("t", "real"), projected
                    )
                    _gates, effective = self._gated_conduction(net)
                conducting = tuple(diode.conducting for diode in net._diodes)
                if circuit._transforms:
                    component = np.asarray(projected, dtype=object)
                    for index, _transform, inverse in reversed(circuit._transforms):
                        component[index] = inverse @ component[index]
                    projected = component.tolist()
                return (tuple(projected), margins, tolerances, scales, impulses,
                        effective, conducting, jump_loss, jump_supply)

        with self._shared_terms() as (prefix, terms):
            (projected, margins, tolerances, scales, impulses,
             effective, conducting, jump_loss, jump_supply) = self._trace(run)
        snapshots = [f"const bool {name} = {self.equation_members[id(diode), 'conducting'][0]};"
                     for diode, name in zip(net._diodes, previous)]
        settlements = [f"{self.equation_members[id(diode), 'conducting'][0]} = {value.code};"
                       for diode, value in zip(net._diodes, conducting)]
        state_assignments = []
        for component, name, complex_value, index in circuit.layout:
            target, _declared_complex = self.state_index[id(component.state), name]
            if complex_value:
                state_assignments.extend(((f"y[{target}]", projected[index]),
                                          (f"y[{target + 1}]", projected[index + 1])))
            else:
                state_assignments.append((f"y[{target}]", projected[index]))
        state_assignments = [(target, value) for target, value in state_assignments
                             if target != value.code]
        projected_lines = _assign_values(f"commutation_{tag}_state", state_assignments)
        before_lines, hook_lines = self.trace_circuit_hooks(circuit, tag)
        jump_lines = [
            f"{self.equation_members[id(circuit), 'impulsive_dissipated_energy'][0]} += "
            f"{jump_loss.code};",
            f"{self.equation_members[id(circuit), 'impulsive_supplied_energy'][0]} += "
            f"{jump_supply.code};",
        ]
        bad = [f"commutation_{tag}_bad_{index}" for index in range(len(diodes))]
        any_impulse = " || ".join(impulses[index].code for index in indices) or "false"
        declarations = [
            f"const bool {name} = (commutation_attempt == 0) ? "
            f"(({impulse.code}) || (!({any_impulse}) && "
            f"({margin.code}) - ({self.equation_members[id(diode), 'residual'][0]}) < 0.0)) : "
            f"(({impulse.code}) || (!({any_impulse}) && "
            f"({margin.code}) < -({tolerance.code})));"
            for name, diode, index in zip(bad, diodes, indices)
            for margin, tolerance, impulse in (
                (margins[index], tolerances[index], impulses[index]),
            )
        ]
        invalid = " || ".join(bad) or "false"
        residuals = [
            f"{self.equation_members[id(diode), 'residual'][0]} = "
            f"std::min({margin.code}, 0.0) - {_number(_FLOAT_RTOL)} * ({scale.code});"
            for diode, index in zip(diodes, indices)
            for margin, scale in ((margins[index], scales[index]),)
        ]
        flips = [
            f"if ({name}) {self.equation_members[id(diode), 'conducting'][0]} = "
            f"!{self.equation_members[id(diode), 'conducting'][0]};"
            for name, diode in zip(bad, diodes)
        ]
        mirrors = [
            f"{self.equation_members[id(net._diodes[index]), 'mirrored'][0]} = "
            f"{effective[index].code};"
            for index in circuit._watched
        ]
        if circuit._hooks:
            mirrors.append(
                f"{self.equation_members[id(circuit), '_mirrored_valid'][0]} = true;"
            )
        inner = self._term_declarations(prefix, terms, [
            *declarations,
            *settlements,
            f"if (!({invalid})) {{",
            *before_lines,
            f"if constexpr ({audit}) {{",
            *jump_lines,
            "}",
            *projected_lines,
            "if (commutation_attempt != 0) {",
            *residuals,
            "}",
            *hook_lines,
            *mirrors,
            "return;",
            "}",
            *flips,
        ])
        return [self.solver_expression(line) for line in [
            "[&]() {",
            f"for (int commutation_attempt = 0; commutation_attempt < {_MAX_PATTERNS}; "
            "++commutation_attempt) {",
            *snapshots,
            *inner,
            "}",
            f"throw std::runtime_error({_cpp_string('netlist diode conduction did not settle')});",
            "}()",
        ]]

    def _operation(self, operation: tuple, indent: str = "",
                   direct_guards: dict[int, str] | None = None) -> list[str]:
        kind, item = operation
        if kind == "output":
            return [indent + line for line in self._output(item)]
        if kind == "copy":
            return [indent + f"{self.value(item[0], item[1])} = {self._copy_expression(item)};"]
        if kind == "algebraic":
            return self._algebraic(item, indent, direct_guards)
        raise RuntimeError(f"C++ export: unknown model operation {kind!r}")

    def _algebraic(self, loop: Any, indent: str,
                   direct_guards: dict[int, str] | None = None) -> list[str]:
        straight = self._algebraic_plan(loop)
        if straight is not None:
            return [indent + line for line in straight]
        if self.runtime.tracked:
            coefficients = {}
            token = _ZERO_COEFFICIENTS.set(coefficients)
            try:
                straight = self._algebraic_plan(loop)
            finally:
                _ZERO_COEFFICIENTS.reset(token)
            if straight is not None and coefficients:
                condition = " && ".join(f"(({code}) == 0.0)" for code in coefficients)
                guard = self.runtime.cached(_InitializationExpression.make(
                    _Expression(condition, "bool"), True, self.runtime)).code
                if direct_guards is not None:
                    direct_guards[id(loop)] = guard
                    return [indent + line for line in straight]
                return [indent + f"if ({guard}) {{",
                        *[indent + "    " + line for line in straight],
                        indent + "} else {", *self._algebraic_solve(loop, indent + "    "),
                        indent + "}"]
        return self._algebraic_solve(loop, indent)

    def _algebraic_solve(self, loop: Any, indent: str) -> list[str]:
        """The ordinary iterative path for genuine feedback or unrecognized equation code."""
        label = _cpp_string("algebraic loop did not converge: " + ", ".join(loop.labels))
        if len(loop.tears) == 1:
            tear, = loop.tears
            index = self._algebraic_index[id(loop)]
            current = self.value(tear[0], tear[1])
            lines = [indent + f"solve_algebraic([&](auto x) PESLITE_INLINE_LAMBDA {{",
                     indent + f"    {current} = x;"]
            for operation in loop.operations:
                lines.extend(self._operation(operation, indent + "    "))
            lines += [indent + f"    return {self._copy_expression(tear)};",
                      indent + f"}}, {current}, algebraic_inverse_{index}, "
                      f"algebraic_has_inverse_{index}, {loop.max_sweeps}, "
                      f"{_number(loop.rtol)}, {_number(loop.atol)}, "
                      f"{_number(loop.step_limit)}, {label});"]
            return lines
        lines = [indent + "{", indent + "bool algebraic_converged = false;",
                 indent + f"for (int algebraic_sweep = 0; algebraic_sweep < {loop.max_sweeps}; ++algebraic_sweep) {{"]
        for tear in loop.tears:
            lines.append(indent + "    " + f"{self.value(tear[0], tear[1])} = {self._copy_expression(tear)};")
        for operation in loop.operations:
            lines.extend(self._operation(operation, indent + "    "))
        checks = []
        for index, tear in enumerate(loop.tears):
            current = self.value(tear[0], tear[1])
            target = self._copy_expression(tear)
            delta = f"std::abs({current} - ({target}))"
            scale = f"std::max({{1.0, std::abs({current}), std::abs({target})}})"
            checks.append(f"({delta} <= {_number(loop.atol)} + {_number(loop.rtol)} * {scale})")
        lines += [indent + "    if (" + " && ".join(checks or ["true"])
                  + ") { algebraic_converged = true; break; }",
                  indent + "}",
                  indent + f"if (!algebraic_converged) throw std::runtime_error({label});",
                  indent + "}"]
        return lines

    def _algebraic_plan(self, loop: Any) -> tuple[str, ...] | None:
        """Remove only feedback dependencies eliminated by parameter specialization.

        The runtime model conservatively retains input dependencies even when a coefficient is
        zero. Traced scalar assignments can then form a DAG instead of a genuine algebraic loop.
        A standard topological sort emits that DAG once; other code keeps the shared solver.
        """
        coefficients = _ZERO_COEFFICIENTS.get()
        key = id(loop), coefficients is not None
        if key in self._algebraic_plans:
            plan, required_zeroes = self._algebraic_plans[key]
            if coefficients is not None:
                coefficients.update(required_zeroes)
            return plan
        self._algebraic_plans[key] = None, {}
        diagnose = bool(self.runtime.tracked) and coefficients is None
        plan = self._assignment_plan(loop, diagnose)
        self._algebraic_plans[key] = plan, dict(coefficients or {})
        return plan

    def _assignment_plan(self, loop: Any, diagnose: bool) -> tuple[str, ...] | None:
        """Order the same scalar assignments for diagnosis and compact code emission."""
        lines = []
        for kind, item in loop.operations:
            if kind == "algebraic":
                return None
            function = getattr(item, "__func__", item) if kind == "output" else None
            if getattr(function, "_peslite_atomic_equation", False):
                return None
            # Observe the existing trace once, only for retained-parameter candidate groups.
            conditional = {} if diagnose else None
            token = _CONDITIONAL_DEPENDENCIES.set(
                (self.runtime, conditional) if conditional is not None else None)
            try:
                emitted = self._operation((kind, item))
            finally:
                _CONDITIONAL_DEPENDENCIES.reset(token)
            lines.extend((line, conditional) for line in emitted)
        lines.extend((f"{self.value(tear[0], tear[1])} = {self._copy_expression(tear)};", None)
                     for tear in loop.tears)
        assignments = {}
        conditional_by_target = {}
        for line, conditional in lines:
            match = re.fullmatch(r"(?:const (?:auto|double|Complex) )?(\w+) = (.+);", line)
            if match is None or match[1] in assignments:
                return None
            assignments[match[1]] = (line, set(re.findall(r"\b\w+\b", match[2])))
            if conditional:
                conditional_by_target[match[1]] = match[2], conditional
        names = tuple(assignments)
        index = {name: position for position, name in enumerate(names)}
        graph = _dependency_plan(
            tuple(index[dependency] for dependency in dependencies if dependency in index)
            for _line, dependencies in assignments.values()
        )
        if graph.residual:
            if conditional_by_target:
                self._parameter_dependencies(
                    loop, assignments, conditional_by_target, names, graph
                )
            return None
        return tuple(assignments[names[position]][0] for position in graph.order)

    def _parameter_dependencies(
        self, loop, assignments, conditional_by_target, names, graph
    ):
        """Associate conditional edges with parameters, only inside actual scalar SCCs."""
        expressions = {coefficient for _rhs, conditional in conditional_by_target.values()
                       for contributions in conditional.values()
                       for coefficient, _signal, _replacement in contributions}
        parameters = self.runtime.parameter_dependencies(expressions)
        if not any(parameters.values()):
            return
        residual = {names[position] for position in graph.residual}
        component_of = {
            names[node]: ci
            for ci, component in enumerate(graph.components)
            if len(component) > 1 or component[0] in graph.successors[component[0]]
            for node in component
        }
        public = {self.value(getattr(owner, role), field):
                  f"{self.subsystem_name[id(owner)]}.{role}.{field}"
                  for owner in loop.owners for role in ("state", "input", "output")
                  for field in _record_fields(getattr(owner, role))}
        affected = {}
        for target, (rhs, fragments) in conditional_by_target.items():
            if target not in component_of:
                continue
            conditional = []
            for fragment, contributions in fragments.items():
                if fragment not in rhs:
                    continue
                for coefficient, signal, replacement in contributions:
                    paths = parameters[coefficient]
                    dependencies = ((set(self.runtime.expression_symbols(signal)) & residual)
                                    - set(self.runtime.expression_symbols(replacement)))
                    if paths and dependencies:
                        conditional.append((fragment, coefficient, paths, dependencies, replacement))
            unguarded = rhs
            replacements = {item[0]: item[4] for item in conditional}
            for fragment in sorted(replacements, key=len, reverse=True):
                unguarded = unguarded.replace(fragment, replacements[fragment])
            unconditional = set(re.findall(r"\b\w+\b", unguarded))
            for _fragment, coefficient, paths, dependencies, _replacement in conditional:
                for dependency in dependencies - unconditional:
                    if component_of.get(dependency) == component_of[target]:
                        affected.setdefault((coefficient, paths), set()).add(
                            (public.get(dependency, dependency), public.get(target, target)))
        for (coefficient, paths), dependencies in sorted(affected.items()):
            self.diagnostics.append({
                "code": "conditional-algebraic-dependency",
                "parameters": paths,
                "condition": f"(({coefficient}) == 0.0)",
                "dependencies": tuple(sorted(dependencies)),
                "loop": loop.labels,
                "message": "Retained parameters " + ", ".join(paths)
                + " control conditional dependencies in an algebraic loop; changing them "
                "may affect simulation cost (static structure only, not a timing prediction).",
            })

    def _rhs(self, sub: Any) -> list[str]:
        method = sub.rhs
        hook = getattr(sub, "cpp_rhs", None)
        if hook is not None:
            return list(hook(self))
        generated = getattr(getattr(method, "__func__", method), "_peslite_netlist_rhs", None)
        if generated is not None:
            circuit, entries = generated
            return self.trace_netlist_rhs(circuit, entries)
        generator = self.continuous_units.get(id(sub))
        if generator is not None:
            return generator.derivatives()
        if (getattr(sub, "continuous", False) and hasattr(sub, "graph")
                and hasattr(sub, "state_names")):
            label = self.subsystem_name.get(id(sub), "controller")
            raise TypeError(f"C++ export: continuous controller {label!r} is not yet lowered")
        label = self.subsystem_name.get(id(sub), type(sub).__name__)
        try:
            return self.trace_rhs(sub, method, self._equation_attributes(sub))
        except Exception as exc:
            raise TypeError(
                f"C++ export: cannot lower the state equation of subsystem {label!r} "
                f"({type(sub).__name__}): {exc}"
            ) from exc

    def body(self, derivatives: bool = True, *,
             direct_guards: dict[int, str] | None = None, all_outputs: bool = False,
             after_rhs: Callable[[], list[str]] | None = None) -> list[str]:
        """Emit shared equations, optionally collecting prerequisites for direct-only paths."""
        lines = []
        for operation, rhs_required in zip(self.model._plan, self.model._plan_rhs):
            if derivatives and not rhs_required and not all_outputs:
                continue
            lines.extend(self._operation(operation, direct_guards=direct_guards))
        assignments = []
        with self._shared_terms() as (prefix, terms):
            for sub, entries in (self.model._rhs_layout if derivatives else ()):
                expressions = self._rhs(sub)
                if len(expressions) != len(entries):
                    raise RuntimeError(
                        f"C++ export: {self.subsystem_name[id(sub)]} emitted "
                        f"{len(expressions)} derivatives for {len(entries)} states"
                    )
                for expression, (index, is_complex) in zip(expressions, entries):
                    if is_complex:
                        temp = f"d_{self.prefix[id(sub)]}_{index}"
                        assignments += [f"const Complex {temp} = {expression};",
                                        f"dy[{index}] = std::real({temp});",
                                        f"dy[{index + 1}] = std::imag({temp});"]
                    else:
                        assignments.append(f"dy[{index}] = {expression};")
            if after_rhs is not None:
                assignments.extend(after_rhs())
        lines.extend(self._term_declarations(prefix, terms, assignments, closures=False))
        persistent_fields = None
        if direct_guards is not None:
            # A proven DAG needs no warm-start memory. Keep seeds only for actual feedback.
            persistent_fields = {(id(record), name) for loop in self.model.algebraic_loops
                                 if id(loop) not in direct_guards
                                 for record, name in self._algebraic_seeds(loop)}
            persistent_fields.intersection_update(self._algebraic_fields)
        return self.declarations(persistent_fields) + lines

    def runtime_network_methods(self) -> list[str]:
        """Render one data-driven evaluator shared by every compiled structural mode."""
        def initializer(values: Sequence[Any], render=str, width: int = 16) -> str:
            rendered = [render(value) for value in values]
            return ",\n        ".join(
                ", ".join(rendered[start:start + width])
                for start in range(0, len(rendered), width)
            )

        operations = {
            "constant": 0, "input": 1, "neg": 2, "abs": 3,
            "+": 4, "-": 5, "*": 6, "/": 7, "max": 8, "min": 9,
            "<": 10, "<=": 11, ">": 12, ">=": 13, "==": 14, "!=": 15,
            "and": 16, "or": 17, "select": 18,
        }
        methods = []
        for descriptor in self._runtime_networks.values():
            argument_names = list(descriptor["parameters"])
            arguments = [f"double {name}" for name in argument_names]
            mode_keys = tuple(sorted(descriptor["modes"]))
            mode_count = len(mode_keys)
            groups = descriptor.get("groups")
            grouped = groups is not None
            selector = (f"const std::array<std::size_t, {len(groups[1])}>& mode"
                        if grouped else "std::size_t mode")
            if grouped:
                width, clusters = groups
                slot_expressions = [f"{descriptor['name']}_slot(0)"] + [
                    f"{descriptor['name']}_slot(({number + 1}ull << {width}) | mode[{number}])"
                    for number in range(len(clusters))
                ]
            else:
                slot_expressions = [f"{descriptor['name']}_slot(mode)"]
            slots = (f"    const std::array<std::size_t, {len(slot_expressions)}> slots{{{{"
                     f"{', '.join(slot_expressions)}}}}};")
            physical_offsets, positions, physical_values = [0], [], []
            program_offsets, opcodes, first, second, third = [0], [], [], [], []
            roots, errors = [], []
            coefficient_values: list[float] = []
            coefficient_indices: dict[float, int] = {}

            def coefficient(value: Any) -> int:
                numeric = float(value)
                if numeric not in coefficient_indices:
                    coefficient_indices[numeric] = len(coefficient_values)
                    coefficient_values.append(numeric)
                return coefficient_indices[numeric]

            post_count = descriptor["count"] - descriptor["physical_count"]
            moved = descriptor.get("moved")
            internal_count = post_count if moved is None else post_count - 1 + moved
            maximum_program = 0
            for mode in mode_keys:
                compiled = descriptor["modes"][mode]
                usable = isinstance(compiled, tuple)
                errors.append(
                    "" if usable else str(compiled or "unregistered netlist structural mode")
                )
                if usable:
                    matrix, program, mode_roots = compiled
                    row, column = np.nonzero(matrix)
                    positions.extend(
                        int(r) * len(argument_names) + int(c)
                        for r, c in zip(row, column)
                    )
                    physical_values.extend(
                        coefficient(matrix[r, c]) for r, c in zip(row, column)
                    )
                    for instruction in program:
                        operation, *operands = instruction
                        opcodes.append(operations[operation])
                        if operation == "constant":
                            operands = [coefficient(operands[0])]
                        first.append(int(operands[0]) if operands else 0)
                        second.append(int(operands[1]) if len(operands) > 1 else 0)
                        third.append(int(operands[2]) if len(operands) > 2 else 0)
                    roots.extend(None if root is None else int(root) for root in mode_roots)
                    maximum_program = max(maximum_program, len(program))
                else:
                    roots.extend([None] * internal_count)
                physical_offsets.append(len(positions))
                program_offsets.append(len(opcodes))
            entry_count, instruction_count = len(positions), len(opcodes)
            unused = max(1, maximum_program)
            roots = [unused if root is None else root for root in roots]
            error_values = ",\n        ".join(_cpp_string(value) for value in errors)
            coefficients_method = "\n".join([
                f"double {descriptor['name']}_coefficient(std::size_t index) {{",
                f"    static constexpr std::array<double, {len(coefficient_values)}> values{{{{",
                f"        {initializer(coefficient_values, _number, 8)}",
                "    }};",
                "    return values[index];",
                "}",
            ])
            methods.append(coefficients_method)
            methods.append("\n".join([
                f"std::size_t {descriptor['name']}_slot(std::size_t mode) {{",
                f"    static constexpr std::array<std::size_t, {mode_count}> modes{{{{",
                f"        {initializer(mode_keys)}",
                "    }};",
                "    const auto found = std::lower_bound(modes.begin(), modes.end(), mode);",
                "    if (found == modes.end() || *found != mode)",
                "        throw std::runtime_error(\"unregistered netlist structural mode\");",
                "    return static_cast<std::size_t>(found - modes.begin());",
                "}",
            ]))
            column_count = max(1, len(argument_names))
            accumulate = [
                "for (std::size_t index = physical_offsets[slot]; "
                "index < physical_offsets[slot + 1]; ++index) {",
                f"    const std::size_t row = positions[index] / {column_count};",
                f"    const std::size_t column = positions[index] % {column_count};",
                f"    result[row] += {descriptor['name']}_coefficient(coefficients[index])",
                "        * inputs[column];",
                "}",
            ]
            physical_accumulation = (
                [f"    {line}" for line in accumulate]
                if not grouped else
                ["    for (const std::size_t slot : slots) {",
                 *(f"        {line}" for line in accumulate),
                 "    }"]
            )
            cached = descriptor.get("physical_uses", 0) > 1
            cache_type = (f"std::array<std::size_t, {len(groups[1])}>"
                          if grouped else "std::size_t")
            cache_lines = ([
                "    static thread_local bool cache_valid = false;",
                f"    static thread_local {cache_type} cached_mode{{}};",
                f"    static thread_local std::array<double, {len(argument_names)}> cached_inputs{{}};",
                f"    static thread_local std::array<double, {descriptor['physical_count']}> cached_result{{}};",
                "    bool same_inputs = true;",
                "    for (std::size_t index = 0; index < inputs.size(); ++index)",
                "        same_inputs = same_inputs && std::memcmp(&inputs[index], &cached_inputs[index],",
                "                                                   sizeof(double)) == 0;",
                "    if (cache_valid && mode == cached_mode && same_inputs) return cached_result;",
            ] if cached else [])
            cache_store = ([
                "    cache_valid = true;",
                "    cached_mode = mode;",
                "    cached_inputs = inputs;",
                "    cached_result = result;",
            ] if cached else [])
            methods.append("\n".join([
                f"std::array<double, {descriptor['physical_count']}> "
                f"{descriptor['name']}_physical({selector}"
                f"{', ' if arguments else ''}{', '.join(arguments)}) {{",
                f"    static constexpr std::array<std::size_t, {len(physical_offsets)}> physical_offsets{{{{",
                f"        {initializer(physical_offsets)}",
                "    }};",
                f"    static constexpr std::array<std::size_t, {entry_count}> positions{{{{",
                f"        {initializer(positions)}",
                "    }};",
                f"    static constexpr std::array<std::size_t, {entry_count}> coefficients{{{{",
                f"        {initializer(physical_values)}",
                "    }};",
                f"    const std::array<double, {len(argument_names)}> inputs{{{{"
                f"{', '.join(argument_names)}}}}};",
                *cache_lines,
                slots if grouped else f"    const std::size_t slot = {slot_expressions[0]};",
                f"    std::array<double, {descriptor['physical_count']}> result{{}};",
                *physical_accumulation,
                *cache_store,
                "    return result;",
                "}",
            ]))

            argument_end = len(argument_names) + descriptor["physical_count"]
            if descriptor.get("scales") is None:
                read_input = [
                    f"        case 1: values[index] = a < {len(argument_names)} ? inputs[a]",
                    f"            : physical[a - {len(argument_names)}]; break;",
                ]
                scale_lines = []
            else:
                read_input = [
                    f"        case 1: values[index] = a < {len(argument_names)} ? inputs[a]",
                    f"            : a < {argument_end} ? physical[a - {len(argument_names)}]",
                    f"            : scales[a - {argument_end}]; break;",
                ]
                first_state, nodes, branches, outputs, potentials = descriptor["scales"]
                scale_lines = [
                    "    double voltage_scale = 0.0, current_scale = 0.0, potential_scale = 0.0;",
                    f"    for (std::size_t row = {first_state}; row < {first_state + nodes}; ++row)",
                    "        voltage_scale = std::max(voltage_scale, std::abs(physical[row]));",
                    f"    for (std::size_t row = {first_state + nodes + branches}; "
                    f"row < {first_state + outputs}; ++row)",
                    "        current_scale = std::max(current_scale, std::abs(physical[row]));",
                    f"    static constexpr std::array<std::size_t, {len(potentials)}> potentials{{{{"
                    f"{', '.join(map(str, potentials))}}}}};",
                    "    for (const std::size_t row : potentials)",
                    "        potential_scale = std::max(potential_scale, std::abs(physical[row]));",
                    "    const std::array<double, 3> scales{{voltage_scale, current_scale, potential_scale}};",
                ]

            interpret = [
                "const std::size_t begin = program_offsets[slot];",
                "for (std::size_t absolute = begin; absolute < program_offsets[slot + 1]; ++absolute) {",
                "    const std::size_t index = absolute - begin;",
                "    const auto a = first[absolute], b = second[absolute], c = third[absolute];",
                "    switch (operations[absolute]) {",
                f"    case 0: values[index] = {descriptor['name']}_coefficient(a); break;",
                *(line[4:] for line in read_input),
                "    case 2: values[index] = -values[a]; break;",
                "    case 3: values[index] = std::abs(values[a]); break;",
                "    case 4: values[index] = values[a] + values[b]; break;",
                "    case 5: values[index] = values[a] - values[b]; break;",
                "    case 6: values[index] = values[a] * values[b]; break;",
                "    case 7: values[index] = values[a] / values[b]; break;",
                "    case 8: values[index] = std::max(values[a], values[b]); break;",
                "    case 9: values[index] = std::min(values[a], values[b]); break;",
                "    case 10: values[index] = values[a] < values[b]; break;",
                "    case 11: values[index] = values[a] <= values[b]; break;",
                "    case 12: values[index] = values[a] > values[b]; break;",
                "    case 13: values[index] = values[a] >= values[b]; break;",
                "    case 14: values[index] = values[a] == values[b]; break;",
                "    case 15: values[index] = values[a] != values[b]; break;",
                "    case 16: values[index] = values[a] != 0.0 && values[b] != 0.0; break;",
                "    case 17: values[index] = values[a] != 0.0 || values[b] != 0.0; break;",
                "    case 18: values[index] = values[a] != 0.0 ? values[b] : values[c]; break;",
                "    default: throw std::runtime_error(\"invalid netlist instruction\");",
                "    }",
                "}",
            ]
            kept = post_count if moved is None else post_count - 1
            common = [
                slots if grouped else f"    const std::size_t slot = {slot_expressions[0]};",
                *(["    for (const std::size_t slot : slots)",
                   "        if (*errors[slot]) throw std::runtime_error(errors[slot]);"]
                  if grouped else
                  ["    if (*errors[slot]) throw std::runtime_error(errors[slot]);"]),
                f"    const std::array<double, {len(argument_names)}> inputs{{{{"
                f"{', '.join(argument_names)}}}}};",
                f"    const auto physical = {descriptor['name']}_physical(mode"
                f"{', ' if argument_names else ''}{', '.join(argument_names)});",
                *scale_lines,
                f"    std::array<double, {unused}> values{{}};",
            ]
            if grouped:
                evaluation = [
                    *common,
                    f"    std::array<double, {max(1, internal_count)}> post{{}};",
                    "    for (const std::size_t slot : slots) {",
                    *(f"        {line}" for line in interpret),
                    f"        for (std::size_t index = 0; index < {internal_count}; ++index) {{",
                    f"            const std::size_t root = roots[slot * {internal_count} + index];",
                    f"            if (root < {unused}) post[index] = values[root];",
                    "        }",
                    "    }",
                    f"    std::array<double, {descriptor['count']}> result{{}};",
                    "    std::copy(physical.begin(), physical.end(), result.begin());",
                    f"    for (std::size_t index = 0; index < {kept}; ++index)",
                    f"        result[{descriptor['physical_count']} + index] = post[index];",
                ]
            else:
                evaluation = [
                    *common,
                    *(f"    {line}" for line in interpret),
                    f"    std::array<double, {descriptor['count']}> result{{}};",
                    "    std::copy(physical.begin(), physical.end(), result.begin());",
                    f"    for (std::size_t index = 0; index < {kept}; ++index)",
                    f"        result[{descriptor['physical_count']} + index] = "
                    f"values[roots[slot * {internal_count} + index]];",
                ]
            if moved is not None:
                source = "post[index]" if grouped else (
                    f"values[roots[slot * {internal_count} + index]]"
                )
                evaluation.extend([
                    "    bool changed = false;",
                    f"    for (std::size_t index = {kept}; index < {internal_count}; ++index)",
                    f"        changed = changed || {source} != 0.0;",
                    f"    result[{descriptor['count'] - 1}] = changed ? 1.0 : 0.0;",
                ])
            methods.append("\n".join([
                f"std::array<double, {descriptor['count']}> {descriptor['name']}("
                f"{selector}{', ' if arguments else ''}{', '.join(arguments)}) {{",
                f"    static constexpr std::array<std::size_t, {len(program_offsets)}> program_offsets{{{{",
                f"        {initializer(program_offsets)}",
                "    }};",
                f"    static constexpr std::array<unsigned char, {instruction_count}> operations{{{{",
                f"        {initializer(opcodes)}",
                "    }};",
                f"    static constexpr std::array<std::size_t, {instruction_count}> first{{{{",
                f"        {initializer(first)}",
                "    }};",
                f"    static constexpr std::array<std::size_t, {instruction_count}> second{{{{",
                f"        {initializer(second)}",
                "    }};",
                f"    static constexpr std::array<std::size_t, {instruction_count}> third{{{{",
                f"        {initializer(third)}",
                "    }};",
                f"    static constexpr std::array<std::size_t, {len(roots)}> roots{{{{",
                f"        {initializer(roots)}",
                "    }};",
                f"    static constexpr std::array<const char*, {mode_count}> errors{{{{",
                f"        {error_values}",
                "    }};",
                *evaluation,
                "    return result;",
                "}",
            ]))
        return methods

    def members(self, controllers=()) -> list[str]:
        connection_controls = {
            id(getattr(control.unit.dclink, "equation_owner", control.unit.dclink)): control
            for control in controllers
        }
        persistent = {
            **self._algebraic_fields,
            **self._discrete_fields,
        }
        lines = [f"{_CPP_TYPES[self.record_types[key]]} {self.value(record, key[1])} = "
                 f"{_literal(getattr(record, key[1]))};"
                 for key, record in persistent.items()]
        lines += [f"{_CPP_TYPES[kind]} {name} = {_literal(getattr(self.runtime.object(owner), attribute))};"
                  for name, kind, owner, attribute in self.equation_members.values()]
        for loop in self.model.algebraic_loops:
            if len(loop.tears) == 1 and self._algebraic_plan(loop) is None:
                tear, = loop.tears
                index = self._algebraic_index[id(loop)]
                kind = _CPP_TYPES[self.record_types[id(tear[0]), tear[1]]]
                inverse = loop._inverse
                lines += [f"{kind} algebraic_inverse_{index} = "
                          f"{_literal(0.0 if inverse is None else inverse)};",
                          f"bool algebraic_has_inverse_{index} = "
                          f"{'false' if inverse is None else 'true'};"]
        for label, targets in self.model._zoh_targets.items():
            record, field = targets[0]
            value = self.zoh_initial[label]
            lines.append(
                f"{_CPP_TYPES[self.record_types[id(record), field]]} hold_{_identifier(label)} = {_literal(value)};"
            )
        for sub in self.model.subsystems:
            equation_objects = getattr(sub, "equation_objects", None)
            if equation_objects is not None:
                for source in equation_objects().values():
                    owner = getattr(sub, "equation_owner", sub)
                    lines.extend(self.ramp_equation_members(
                        sub, source, connection_controls.get(id(owner)),
                    ))
        for generator in self.continuous_units.values():
            lines.extend(generator.members())
        return lines

    def observations(self, generators: dict) -> None:
        """Register values that generated scheduling and public output may consume."""
        self._observation_entries.clear()
        self._observed_values = {}

        def add(name: str, expression: str, kind: str) -> None:
            member = self.observation_member(name)
            entry = (
                f"{_CPP_TYPES[kind]} {member}{{}};",
                f"{member} = {expression};",
            )
            previous = self._observation_entries.get(member)
            if previous is not None and previous != entry:
                raise ValueError(
                    f"C++ export: observation name {name!r} collides with another signal"
                )
            self._observation_entries[member] = entry
            self._observed_values.setdefault(expression, member)

        self._add_observation = add

        for name, node in self.system.buses.items():
            if getattr(node, "port", None) is None:
                continue
            if node.voltage_field == "voltage":
                record, field = self.physical_port_fields[id(node.port)][:2]
            else:
                record, field = node.output, node.voltage_field
            add(f"{name}.u", self.value(record, field),
                self.record_types[id(record), field])
        for name, branch in self.system.branches.items():
            add(f"{name}.i", self.value(branch.output, "i"),
                self.record_types[id(branch.output), "i"])
        for source in self.system.sources.values():
            for signal, value in self.trace_element_signals(source).items():
                add(signal, value.code, value.kind)
        for name, unit in self.system.units.items():
            for signal, value in self.trace_element_signals(unit).items():
                add(signal, value.code, value.kind)
            if hasattr(unit.ctrl, "log_sources"):
                for port, value in self.unit_control_inputs(unit).items():
                    add(f"{name}.ctrl.{port}", value.code, value.kind)
            if not unit.continuous or unit.adc is not None or unit.cfg.meas.sources:
                for channel, value in self.unit_measurements(unit).items():
                    add(f"{name}.adc.{channel}", value.code, value.kind)
            if unit.adc is not None and unit.adc.rms:
                generator = generators[name]
                for channel in unit.adc.rms:
                    add(f"{name}.meas.{channel}_rms", generator._rms_value(channel), "real")
            if unit.adc is not None and unit.adc.independent:
                generator = generators[name]
                for channel, value in unit.adc.values.items():
                    public = channel + "_mean" if channel in unit.adc.means else channel
                    add(f"{name}.meas.{public}", generator.m("adc_held_" + channel),
                        _Expression.of(value).kind)
        for name, element in self.system.named_elements.items():
            if hasattr(element, "signals"):
                try:
                    traced = self.trace_element_signals(element)
                except Exception as exc:
                    if self.p.simulation.output.signals:
                        raise TypeError(
                            f"C++ export: cannot lower signals of element {name!r} "
                            f"({type(element).__name__}): {exc}"
                        ) from exc
                    continue
                for signal, value in traced.items():
                    add(signal, value.code, value.kind)
        for source in self.system.composite_signal_sources:
            for signal, value in self.trace_element_signals(source).items():
                add(signal, value.code, value.kind)
        for name, record, field in self._solver_observations.values():
            add(name, self.value(record, field), self.record_types[id(record), field])

    @staticmethod
    def observation_member(name: str) -> str:
        """Return the generated member that stores one named observation."""
        return f"obs_{_identifier(name)}"

    def observation(self, name: str) -> str:
        """Return and retain one named generated observation."""
        member = self.observation_member(name)
        self._required_observations.add(member)
        return member

    def observation_code(self) -> tuple[list[str], list[str]]:
        """Emit the observations retained by generated consumers."""
        missing = self._required_observations.difference(self._observation_entries)
        if missing:
            raise RuntimeError(
                "generated observation has no registered source: " + ", ".join(sorted(missing))
            )
        entries = [entry for member, entry in self._observation_entries.items()
                   if member in self._required_observations]
        return ([declaration for declaration, _assignment in entries],
                [assignment for _declaration, assignment in entries])

    def observed(self, value):
        """Reuse an existing observation store for a traced lifecycle input."""
        if value.code not in self._observed_values:
            name = f"initial_{len(self._observed_values)}"
            self._add_observation(name, value.code, value.kind)
        member = self._observed_values[value.code]
        self._required_observations.add(member)
        return _Expression(member, value.kind)


_SHORT_INTERVALS = r'''template <typename Value>
std::vector<std::pair<double, Value>> merge_short_intervals(double span, double minimum_interval,
        Value value, const std::vector<std::pair<double, Value>>& changes) {
    std::vector<std::pair<double, Value>> result;
    double previous = 0.0;
    for (const auto& change : changes) {
        if (change.first - previous > minimum_interval) {
            result.emplace_back(change.first - previous, value);
            previous = change.first;
        }
        value = change.second;
    }
    if (span - previous > minimum_interval || result.empty())
        result.emplace_back(span - previous, value);
    else result.back().first += span - previous;
    return result;
}
'''


_PHASE_SHIFT_KERNEL = r'''struct PhaseShiftPattern {
    double width, phase;
    int mode;
};
struct PhaseShiftModulator {
    using Edges = std::vector<std::pair<double, int>>;
    double minimum_interval;

    static const Edges& pulses(int mode) {
        switch (mode) {
@@PULSE_CASES@@
        default: throw std::runtime_error("invalid phase-shift mode");
        }
    }
    static int level(const PhaseShiftPattern& pattern, double y) {
        if (pattern.width <= 0.0) return 0;
        const double half = 0.5 * pi * pattern.width;
        for (const auto& pulse : pulses(pattern.mode)) {
            double offset = std::remainder(y - pulse.first, 2.0 * pi);
            if (offset == pi) offset = -pi;
            if (-half <= offset && offset < half) return pulse.second;
        }
        return 0;
    }
    static std::pair<int, Edges> edges(const PhaseShiftPattern& pattern, double theta,
            double omega, double first, double last, double snap) {
        const double start = theta + omega * first - pattern.phase;
        int initial = level(pattern, start + omega * snap);
        if (pattern.width <= 0.0 || last - snap <= first + snap) return {initial, {}};
        const double period = 2.0 * pi / omega;
        const double half = 0.5 * pi * pattern.width;
        std::vector<double> times;
        for (const auto& pulse : pulses(pattern.mode)) {
            for (double bound : {pulse.first - half, pulse.first + half}) {
                double x = std::fmod(bound - start, 2.0 * pi);
                if (x < 0.0) x += 2.0 * pi;
                x /= omega;
                if (x <= snap) x += period;
                while (first + x <= last - snap) {
                    times.push_back(first + x);
                    x += period;
                }
            }
        }
        std::sort(times.begin(), times.end());
        Edges result;
        int previous = initial;
        for (double at : times) {
            const int after = level(pattern, theta + omega * at - pattern.phase + omega * snap);
            if (after != previous) {
                result.emplace_back(at, after);
                previous = after;
            }
        }
        return {initial, result};
    }
    Edges load(double t, double span, double width, double phase, double frequency, double mode) const {
        if (!(std::isfinite(width) && std::isfinite(phase) && std::isfinite(frequency)
                && frequency > 0.0 && std::isfinite(mode) && mode == std::trunc(mode)))
            throw std::runtime_error("invalid phase-shift registers");
        pulses(static_cast<int>(mode));
        double angle = std::fmod(2.0 * pi * frequency * t, 2.0 * pi);
        if (angle < 0.0) angle += 2.0 * pi;
        const double omega = 2.0 * pi * frequency;
        const double period = 1.0 / frequency;
        const double snap = @@SNAP@@ * period;
        PhaseShiftPattern next{std::clamp(width, 0.0, 1.0), phase, static_cast<int>(mode)};
        auto all = edges(next, angle, omega, 0.0, span, snap);
        return merge_short_intervals(span, minimum_interval, all.first, all.second);
    }
};
'''.replace("@@SNAP@@", _number(_SNAP))


_PULSE_SEQUENCE_KERNEL = r'''template <std::size_t N, std::size_t G> struct PulseSequenceState {
    using Word = std::array<double, N>;
    using Sequence = std::vector<std::pair<double, Word>>;
    std::array<int, N> groups;
    Word entry{}, next{};
    std::array<double, G> remaining{}, next_remaining{};
    double time;
    bool restored;

    bool different(const Word& a, const Word& b, int group) const {
        for (std::size_t k = 0; k < N; ++k)
            if (groups[k] == group && a[k] != b[k]) return true;
        return false;
    }
    bool active(const Word& word, int group) const {
        for (std::size_t k = 0; k < N; ++k)
            if (groups[k] == group && word[k] != 0.0) return true;
        return false;
    }
    void assign(Word& target, const Word& source, int group) const {
        for (std::size_t k = 0; k < N; ++k) if (groups[k] == group) target[k] = source[k];
    }
    static Word at(const Sequence& parts, double time) {
        Word value = parts.front().second;
        for (std::size_t k = 1; k < parts.size() && parts[k].first <= time; ++k)
            value = parts[k].second;
        return value;
    }
    Sequence load(double t, double span, double period, const Sequence& raw,
                  bool enabled, double minimum_interval) {
        if (time != t) {
            if (!restored) { entry = next; remaining = next_remaining; }
            time = t;
            restored = false;
        }
        if (!enabled) {
            next.fill(0.0); next_remaining.fill(0.0);
            return {{span, Word{}}};
        }
        struct Change { double time; int group; Word value; };
        std::vector<Change> changes;
        Word initial{}, next_word{};
        const Word zero{};
        const double snap = @@SNAP@@ * period;
        for (std::size_t group = 0; group < G; ++group) {
            const double free = active(entry, group) ? std::max(0.0, remaining[group]) * period : 0.0;
            assign(initial, free > snap ? entry : zero, group);
            Word after{};
            double left = 0.0;
            if (free >= span - snap) {
                after = free > span + snap ? entry : zero;
                left = std::max(0.0, (free - span) / period);
            } else {
                if (free > snap) changes.push_back({free, static_cast<int>(group), zero});
                Sequence parts;
                double cursor = 0.0;
                for (const auto& segment : raw) {
                    if (parts.empty() || different(parts.back().second, segment.second, group))
                        parts.emplace_back(cursor, segment.second);
                    cursor += segment.first;
                }
                double begin = std::numeric_limits<double>::infinity();
                Word value{};
                if (parts.size() == 1) { begin = free; value = parts.front().second; }
                else {
                    for (std::size_t k = 1; k < parts.size(); ++k)
                        if (active(parts[k].second, group) && parts[k].first >= free - snap) {
                            begin = parts[k].first; value = parts[k].second; break;
                        }
                    if (free <= snap && active(parts.front().second, group)
                            && different(parts.front().second, at(parts, period - snap), group)) {
                        begin = 0.0; value = parts.front().second;
                    }
                    begin = std::max(free, begin);
                }
                if (begin < span - snap) {
                    if (begin <= snap) assign(initial, value, group);
                    else changes.push_back({begin, static_cast<int>(group), value});
                    for (std::size_t k = 1; k < parts.size(); ++k)
                        if (parts[k].first > begin + snap && parts[k].first < span - snap)
                            changes.push_back({parts[k].first, static_cast<int>(group), parts[k].second});
                    after = at(parts, span + snap);
                    if (active(after, group))
                        for (std::size_t k = 1; k < parts.size(); ++k)
                            if (parts[k].first > span + snap) {
                                left = (parts[k].first - span) / period; break;
                            }
                }
            }
            assign(next_word, after, group);
            next_remaining[group] = left;
        }
        next = next_word;
        std::sort(changes.begin(), changes.end(), [](const Change& a, const Change& b) {
            return a.time < b.time || (a.time == b.time && a.group < b.group);
        });
        Sequence words;
        Word word = initial;
        for (const auto& change : changes) {
            assign(word, change.value, change.group);
            words.emplace_back(change.time, word);
        }
        return merge_short_intervals(span, minimum_interval, initial, words);
    }
};
'''.replace("@@SNAP@@", _number(_SNAP))


_DEAD_TIME_KERNEL = r'''template <std::size_t N> struct DeadTimeSequenceState {
    using Word = std::array<double, N>;
    using Sequence = std::vector<std::pair<double, Word>>;
    Word entry{}, next{}, command{}, next_command{}, remaining{}, next_remaining{}, direction{};
    double time;
    bool restored;

    static int sign(double value) { return (value > 0.0) - (value < 0.0); }

    Sequence load(double t, double span, const Sequence& raw, const Word& currents,
                  bool enabled, double delay, double minimum_interval) {
        const bool restoring = restored;
        if (time != t) {
            if (!restoring) { entry = next; command = next_command; remaining = next_remaining; }
            time = t;
            restored = false;
        }
        if (!enabled) {
            // -1 distinguishes both gates blocked from the lower-device command 0.
            next.fill(0.0); next_command.fill(-1.0); next_remaining.fill(0.0);
            return {{span, Word{}}};
        }
        struct Change { double time; std::size_t leg; double value; };
        std::vector<Change> changes;
        Word final_output{}, final_command{}, final_remaining{};
        if (!restoring)
            for (std::size_t leg = 0; leg < N; ++leg) direction[leg] = sign(currents[leg]);
        for (std::size_t leg = 0; leg < N; ++leg) {
            double actual = entry[leg], desired = command[leg];
            double due = remaining[leg] > time_eps ? remaining[leg]
                                                    : std::numeric_limits<double>::infinity();
            const int current_direction = static_cast<int>(direction[leg]);
            double clamp = current_direction > 0 ? 0.0 : current_direction < 0 ? 1.0 : desired;
            if (std::isfinite(due) && desired == clamp) {
                if (actual != desired) changes.push_back({0.0, leg, desired});
                actual = desired;
                due = std::numeric_limits<double>::infinity();
            }
            std::vector<std::pair<double, double>> commands;
            double at = 0.0, previous = desired;
            for (const auto& segment : raw) {
                const double target = segment.second[leg];
                if (target != previous) { commands.emplace_back(at, target); previous = target; }
                at += segment.first;
            }
            std::size_t index = 0;
            while (index < commands.size() || due <= span + time_eps) {
                const double command_at = index < commands.size() ? commands[index].first
                                        : std::numeric_limits<double>::infinity();
                if (command_at <= due + time_eps) {
                    at = commands[index].first;
                    desired = commands[index].second;
                    ++index;
                    due = std::numeric_limits<double>::infinity();
                    clamp = current_direction > 0 ? 0.0 : current_direction < 0 ? 1.0 : desired;
                    const double next_value = clamp;
                    if (desired != clamp) due = at + delay;
                    if (next_value != actual) { changes.push_back({at, leg, next_value}); actual = next_value; }
                } else {
                    at = due;
                    due = std::numeric_limits<double>::infinity();
                    if (actual != desired) { changes.push_back({at, leg, desired}); actual = desired; }
                }
            }
            final_output[leg] = actual;
            final_command[leg] = desired;
            final_remaining[leg] = std::isfinite(due) ? std::max(0.0, due - span) : 0.0;
        }
        next = final_output; next_command = final_command; next_remaining = final_remaining;
        std::sort(changes.begin(), changes.end(), [](const Change& a, const Change& b) {
            return a.time < b.time || (a.time == b.time && a.leg < b.leg);
        });
        std::vector<std::pair<double, Word>> words;
        Word word = entry;
        for (const auto& change : changes) {
            word[change.leg] = change.value;
            words.emplace_back(change.time, word);
        }
        return merge_short_intervals(span, minimum_interval, entry, words);
    }
};
'''


def _phase_shift_kernel():
    cases = []
    for mode, pulses in PHASE_SHIFT_MODES.items():
        values = ", ".join("{" + _number(centre) + ", " + str(level) + "}"
                           for centre, level in pulses)
        cases.append(f"        case {mode}: {{ static const Edges values{{{values}}}; return values; }}")
    return _SHORT_INTERVALS, _PHASE_SHIFT_KERNEL.replace("@@PULSE_CASES@@", "\n".join(cases))


class _CarrierModulatorGenerator:
    def phase_clock(self, generator):
        modulator = generator.bridge.modulator
        if isinstance(modulator, SynchronousCarrier):
            return PhaseClock(
                _Expression(f"({generator.m('t_load')} - {_number(generator.bridge.load_period)})", "real"),
                _Expression(generator.m('carrier_angle'), "real"),
                _Expression(f"(2.0 * pi * {generator.m('carrier_frequency')})", "real"))
        period = generator.bridge.carrier_period
        return PhaseClock(0.0, 2.0 * math.pi * getattr(modulator, "phase", 0.0),
                          2.0 * math.pi / period)

    @staticmethod
    def shared_code():
        return ()

    def members(self, generator):
        modulator = generator.bridge.modulator
        if isinstance(modulator, ZOH):
            return []
        members = [
            f"std::vector<std::tuple<double, int, double>> {generator.m('carrier_edges')};"
        ]
        if not isinstance(modulator, SynchronousCarrier):
            return members
        bridge = generator.bridge
        # PWM.start left the state that produced the baked first switching interval. Like that
        # interval's clocks, the carrier phase it was computed from stays specialized.
        float(bridge.modulator.phase)
        state = bridge.modulator.get_state()
        return [*members,
                f"double {generator.m('sync_theta')} = {generator.m('theta')};",
                f"double {generator.m('sync_omega')} = {generator.m('omega')};",
                f"double {generator.m('sync_time')} = {_number(bridge.t_sync)};",
                f"double {generator.m('carrier_angle')} = {_number(state['angle'])};",
                f"double {generator.m('carrier_frequency')} = {_number(state['frequency'])};"]

    def write_sync(self, generator):
        if not isinstance(generator.bridge.modulator, SynchronousCarrier):
            return []
        return [f"        {generator.m('sync_theta')} = {generator.m('theta')};",
                f"        {generator.m('sync_omega')} = {generator.m('omega')};",
                f"        {generator.m('sync_time')} = t;"]

    def state_expression(self, generator, local):
        if isinstance(generator.bridge.modulator, SynchronousCarrier):
            if local in ("angle", "frequency"):
                return generator.m("carrier_" + local)
        return None

    def load(self, generator, hold: str, switching: bool) -> list[str]:
        """Map active compares to the topology's one held bridge input."""
        bridge = generator.bridge
        clock_lines = []
        if switching:
            modulator = bridge.modulator
            if isinstance(modulator, SynchronousCarrier):
                rate = f"{_number(modulator.pulse_ratio)} * {generator.m('sync_omega')}"
                angle = (f"{_number(modulator.pulse_ratio)} * "
                         f"({generator.m('sync_theta')} + {generator.m('sync_omega')} * "
                         f"(t - {generator.m('sync_time')})) + 2.0 * pi * {_number(modulator.phase)}")
                clock_lines = [f"        {generator.m('carrier_angle')} = std::fmod({angle}, 2.0 * pi);",
                               f"        if ({generator.m('carrier_angle')} < 0.0) "
                               f"{generator.m('carrier_angle')} += 2.0 * pi;",
                               f"        {generator.m('carrier_frequency')} = ({rate}) / (2.0 * pi);"]
                frequency = generator.m('carrier_frequency')
                phase = f"({generator.m('carrier_angle')} / (2.0 * pi) - t * {frequency})"
            elif isinstance(modulator, CarrierComparison):
                frequency = _number(modulator.f_sw)
                phase = _number(modulator.phase)
            else:
                raise TypeError(
                    f"C++ export: unsupported PWM modulator {type(modulator).__name__}"
                )
            mapped = (
                f"make_switches_{generator.tag}(t, {_number(bridge.load_period)}, "
                f"{frequency}, {phase}, {hold});"
            )
        else:
            values = tuple(f"{generator.m('active')}[{index}]" for index in range(generator.bridge.modulation_width))
            if bridge.dead_time > 0.0:
                averaged = bridge._dead_time_average(
                    tuple(_Expression(value, "real") for value in values),
                    tuple(_Expression(current, "real")
                          for current in generator._dead_time_currents()),
                )
                values = tuple(_Expression.of(value).code for value in averaged)
            mapped = f"{hold} = {generator._topology_expression(bridge._held_state, values)};"
        return [*clock_lines, f"        {mapped}",
                f"        {generator.m('load_end')} = t + {_number(bridge.load_period)};"]

    def method(self, generator) -> str:
        """Generate one topology-driven carrier-comparison implementation."""
        if isinstance(generator.bridge.modulator, ZOH):
            return ""
        generator._hold()  # validates the single held bridge command
        values = tuple(f"q[{index}]" for index in range(generator.bridge.modulation_width))
        encoded = generator._topology_expression(generator.topology.switching_state, values)
        q_kind = _CPP_TYPES[_Expression.of(generator.topology.zero).kind]
        minimum_interval = _number(generator.bridge.modulator.min_interval)
        pulse = generator.bridge.pulse_update
        raw_required = pulse is not None or generator.bridge._dead_time_sequence is not None
        switches = "edges_out" if raw_required else generator.m("switches")
        method = "raw_switches" if raw_required else "make_switches"
        extra = ""
        index_reset = f"{generator.m('switch_index')} = 0;"
        finish = (f"{generator.m('next_switch')} = {switches}.empty() ? "
                  f"std::numeric_limits<double>::infinity() : {switches}[0].first;")
        if raw_required:
            q_kind = f"std::array<double, {generator.bridge.modulation_width}>"
            encoded = "q"
            extra = f", std::vector<std::pair<double, {q_kind}>>& edges_out"
            index_reset, finish = "", ""
        alignment = generator.bridge.modulator.alignment
        if alignment == "center":
            geometry = f'''    for (int k = 0; k < {generator.bridge.modulation_width}; ++k)
        modulation[k] = std::clamp(2.0 * {generator.m('active')}[k] - 1.0, -1.0, 1.0);
    double position = carrier_position(t, frequency, phase);
    const double carrier0 = carrier_value(position);
    for (int k = 0; k < {generator.bridge.modulation_width}; ++k)
        q[k] = position < 0.5 ? (modulation[k] > carrier0) : (modulation[k] >= carrier0);
    held = {encoded};
    auto& edges = {generator.m('carrier_edges')};
    edges.clear();
    double covered = 0.0;
    for (int piece = 0; piece < 64 && covered < span - {_number(_EPS)}; ++piece) {{
        position = carrier_position(t + covered, frequency, phase);
        const bool rising = position < 0.5;
        const double length = std::min(((rising ? 0.5 : 1.0) - position) / frequency,
                                       span - covered);
        const double c0 = carrier_value(position);
        const double slope = rising ? 4.0 * frequency : -4.0 * frequency;
        for (int k = 0; k < {generator.bridge.modulation_width}; ++k) {{
            const double x = (modulation[k] - c0) / slope;
            if (x > 0.0 && x < length)
                edges.emplace_back(covered + x, k, rising ? 0.0 : 1.0);
        }}
        covered += length;
    }}
'''
        else:
            trailing = alignment == "trailing"
            gate = ("position < duty" if trailing else "position >= 1.0 - duty")
            transitions = (
                "{{cycle, 1.0}, {cycle + duty, 0.0}}" if trailing else
                "{{cycle + 1.0 - duty, 1.0}, {cycle + 1.0, 0.0}}"
            )
            geometry = f'''    for (int k = 0; k < {generator.bridge.modulation_width}; ++k)
        modulation[k] = std::clamp({generator.m('active')}[k], 0.0, 1.0);
    const double position = carrier_position(t, frequency, phase);
    for (int k = 0; k < {generator.bridge.modulation_width}; ++k) {{
        const double duty = modulation[k];
        q[k] = duty > 0.0 && {gate};
    }}
    held = {encoded};
    auto& edges = {generator.m('carrier_edges')};
    edges.clear();
    const auto first = static_cast<long long>(std::floor(t * frequency + phase));
    const auto last = static_cast<long long>(std::ceil((t + span) * frequency + phase));
    for (auto cycle = first; cycle <= last; ++cycle) {{
        for (int k = 0; k < {generator.bridge.modulation_width}; ++k) {{
            const double duty = modulation[k];
            if (duty <= 0.0 || duty >= 1.0) continue;
            const double changes[2][2] = {transitions};
            for (const auto& change : changes) {{
                const double at = (change[0] - phase) / frequency - t;
                if (at > 0.0 && at < span)
                    edges.emplace_back(at, k, change[1]);
            }}
        }}
    }}
'''
        result = f'''void {method}_{generator.tag}(double t, double span, double frequency,
        double phase, {q_kind}& held{extra}) {{
    if (!(frequency > 0.0)) throw std::runtime_error("PWM frequency is not positive");
    {switches}.clear();
    {index_reset}
    std::array<double, {generator.bridge.modulation_width}> modulation{{}};
    std::array<double, {generator.bridge.modulation_width}> q{{}};
{geometry}    std::sort(edges.begin(), edges.end());
    double previous = 0.0;
    for (const auto& edge : edges) {{
        const double at = std::get<0>(edge);
        q[std::get<1>(edge)] = std::get<2>(edge);
        if (at - previous > {minimum_interval}) {{
            {switches}.emplace_back(t + at, {encoded});
            previous = at;
        }} else if (!{switches}.empty()) {{
            {switches}.back().second = {encoded};
        }} else {{
            held = {encoded};
        }}
    }}
    if (!{switches}.empty() && span - previous <= {minimum_interval})
        {switches}.pop_back();
    {finish}
}}
'''
        if pulse is not None:
            width = len(pulse.entry)
            kind = _CPP_TYPES[_Expression.of(generator.topology.zero).kind]
            result += f'''void make_switches_{generator.tag}(double t, double span, double frequency,
        double phase, {kind}& held) {{
    using Word = std::array<double, {width}>;
    Word initial{{}};
    std::vector<std::pair<double, Word>> edges;
    const double period = 1.0 / frequency;
    const double horizon = span + period;
    raw_switches_{generator.tag}(t, horizon, frequency, phase, initial, edges);
    std::vector<std::pair<double, Word>> raw;
    double previous = t;
    for (const auto& edge : edges) {{
        raw.emplace_back(edge.first - previous, initial);
        previous = edge.first; initial = edge.second;
    }}
    raw.emplace_back(t + horizon - previous, initial);
{_pulse_application(generator, "raw", "period")}
}}
'''
        elif generator.bridge._dead_time_sequence is not None:
            width = generator.bridge.modulation_width
            kind = _CPP_TYPES[_Expression.of(generator.topology.zero).kind]
            values = tuple(f"word[{index}]" for index in range(width))
            encoded = generator._topology_expression(generator.topology.switching_state, values)
            result += f'''void make_switches_{generator.tag}(double t, double span, double frequency,
        double phase, {kind}& held) {{
    using Word = std::array<double, {width}>;
    Word initial{{}};
    std::vector<std::pair<double, Word>> edges;
    raw_switches_{generator.tag}(t, span, frequency, phase, initial, edges);
    std::vector<std::pair<double, Word>> segments;
    double previous = t;
    for (const auto& edge : edges) {{
        segments.emplace_back(edge.first - previous, initial);
        previous = edge.first; initial = edge.second;
    }}
    segments.emplace_back(t + span - previous, initial);
{_dead_time_application(generator)}
{_sequence_schedule(generator, encoded, 'word')}
}}
'''
        return result



class _PhaseShiftModulatorGenerator:
    shared_code = staticmethod(_phase_shift_kernel)

    def write_sync(self, generator):
        return []

    @staticmethod
    def _member(generator):
        return generator.m("phase_modulator")

    def members(self, generator):
        mod = generator.bridge.modulator
        return [f"PhaseShiftModulator {self._member(generator)}{{"
                f"{_number(mod.min_interval)}" + "};"]

    def state_expression(self, generator, local):
        return None

    def phase_clock(self, generator):
        index = generator.bridge.register_names.index("frequency")
        frequency = f"{generator.m('active')}[{index}]"
        return PhaseClock(0.0, 0.0, _Expression(f"(2.0 * pi * {frequency})", "real"))

    def load(self, generator, hold, switching):
        return [f"        make_switches_{generator.tag}(t, {_number(generator.bridge.load_period)}, {hold});",
                f"        {generator.m('load_end')} = t + {_number(generator.bridge.load_period)};"]

    def method(self, generator):
        kind = _CPP_TYPES[_Expression.of(generator.topology.zero).kind]
        indices = [generator.bridge.register_names.index(name)
                   for name in generator.bridge.modulator.pattern_registers]
        values = ", ".join(f"{generator.m('active')}[{index}]" for index in indices)
        encoded = generator._topology_expression(generator.topology.switching_state,
                                                 ("(level == 1 ? 1.0 : 0.0)",
                                                  "(level == -1 ? 1.0 : 0.0)"))
        if generator.bridge.pulse_update is not None:
            frequency = f"{generator.m('active')}[{indices[2]}]"
            return f'''void make_switches_{generator.tag}(double t, double span, {kind}& held) {{
    const double period = 1.0 / ({frequency});
    auto candidate = {self._member(generator)}.load(t, span + period, {values});
    std::vector<std::pair<double, std::array<double, 2>>> raw;
    for (const auto& item : candidate) {{
        const int level = item.second;
        raw.push_back({{item.first, {{(level == 1 ? 1.0 : 0.0), (level == -1 ? 1.0 : 0.0)}}}});
    }}
{_pulse_application(generator, "raw", "period")}
}}
'''
        if generator.bridge._dead_time_sequence is not None:
            width = len(generator.bridge._dead_time_sequence.entry)
            encoded_word = generator._topology_expression(
                generator.topology.switching_state,
                tuple(f"word[{index}]" for index in range(width)),
            )
            return f'''void make_switches_{generator.tag}(double t, double span, {kind}& held) {{
    auto levels = {self._member(generator)}.load(t, span, {values});
    std::vector<std::pair<double, std::array<double, {width}>>> segments;
    for (const auto& item : levels) {{
        const int level = item.second;
        segments.push_back({{item.first,
            {{(level == 1 ? 1.0 : 0.0), (level == -1 ? 1.0 : 0.0)}}}});
    }}
{_dead_time_application(generator)}
{_sequence_schedule(generator, encoded_word, 'word')}
}}
'''
        return f'''void make_switches_{generator.tag}(double t, double span, {kind}& held) {{
    auto segments = {self._member(generator)}.load(t, span, {values});
{_sequence_schedule(generator, encoded, 'level')}
}}
'''


def _pulse_application(generator, raw, period):
    pulse = generator.bridge.pulse_update
    values = tuple(f"word[{index}]" for index in range(len(pulse.entry)))
    encoded = generator._topology_expression(generator.topology.switching_state, values)
    return f'''    auto segments = {generator.m('pulse_sequence')}.load(t, span, {period}, {raw},
        {generator.m('active')}[{generator.width}] != 0.0,
        {_number(generator.bridge.modulator.min_interval)});
{_dead_time_application(generator)}
{_sequence_schedule(generator, encoded, 'word')}'''


def _dead_time_application(generator):
    """Apply the shared leg-level dead-time state to a generated raw sequence."""
    dead_time = generator.bridge._dead_time_sequence
    if dead_time is None:
        return ""
    currents = ", ".join(generator._dead_time_currents())
    enabled = f"{generator.m('active')}[{generator.width}] != 0.0"
    return (f"    segments = {generator.m('dead_time')}.load(t, span, segments, "
            f"std::array<double, {len(dead_time.entry)}>{{{{{currents}}}}}, {enabled}, "
            f"{_number(dead_time.delay)}, {_number(dead_time.min_interval)});")


def _sequence_schedule(generator, encoded, value):
    """Encode waveform segments and install their edges through one scheduling path."""
    return f'''    {generator.m('switches')}.clear();
    {generator.m('switch_index')} = 0;
    auto encode = [](const auto& {value}) {{ return {encoded}; }};
    held = encode(segments.front().second);
    double at = t;
    for (std::size_t k = 0; k + 1 < segments.size(); ++k) {{
        at += segments[k].first;
        auto value = encode(segments[k + 1].second);
        if (at <= t + time_eps) held = value;
        else {generator.m('switches')}.emplace_back(at, value);
    }}
    {generator.m('next_switch')} = {generator.m('switches')}.empty()
        ? std::numeric_limits<double>::infinity() : {generator.m('switches')}[0].first;'''


_NATIVE_MODULATORS = {
    CarrierComparison: _CarrierModulatorGenerator,
    SynchronousCarrier: _CarrierModulatorGenerator,
    ZOH: _CarrierModulatorGenerator,
    PhaseShiftModulator: _PhaseShiftModulatorGenerator,
}


@cache
def _native_loop_adapter(specification: str) -> Any:
    """Load one optional native-loop adapter only when its backend is exported."""
    module_name, separator, class_name = specification.partition(":")
    if not separator or not module_name or not class_name:
        raise TypeError(
            f"native loop generator must use 'module:class', got {specification!r}"
        )
    return getattr(import_module(module_name), class_name)()


def _native_loop_generator(node: Any) -> Any | None:
    # A subclass must opt in itself: inherited native code may not implement its overridden law.
    specification = vars(type(node)).get("native_generator")
    if specification is None:
        return None
    return (_native_loop_adapter(specification)
            if isinstance(specification, str) else specification)



def _validate_native_control_graph(ctrl: Any, target: str = "C++ export") -> None:
    """Reject graph loops which deliberately have no native equation generator."""
    graph = getattr(ctrl, "graph", None)
    if graph is not None and graph.reference_bindings:
        raise TypeError(
            f"{target}: time-varying controller reference signals have no native generator"
        )
    unsupported = (() if graph is None else tuple(
        name for name, node in graph.nodes.items()
        if not node.cpp_export and _native_loop_generator(node) is None
    ))
    if unsupported:
        raise TypeError(
            f"{target}: control loop(s) have no native generator: " + ", ".join(unsupported)
        )


class _ControlGenerator:
    """Shared names and configuration expressions for generated unit controllers."""

    export_target = "C++ export"

    def __init__(self, name: str, unit: Any, model: _ModelGenerator, prefix: str) -> None:
        self.name, self.unit, self.model = name, unit, model
        self.tag = _identifier(name)
        self.cfg, self.ctrl = model.runtime.copy(unit.cfg), model.runtime.object(unit.ctrl)
        self.graph = getattr(self.ctrl, "graph", None)
        _validate_native_control_graph(self.ctrl, self.export_target)
        modulator = getattr(unit.bridge, "modulator", None)
        self.modulation = next((adapter() for cls, adapter in _NATIVE_MODULATORS.items()
                                if modulator is not None and _uses_implementation(modulator, cls)), None)
        if modulator is not None and self.modulation is None:
            raise TypeError(
                f"C++ export: modulator {type(modulator).__name__!r} has no native adapter"
            )
        self.prefix = f"{prefix}_{self.tag}_"
        if self.modulation is not None:
            bridge = copy.copy(unit.bridge)
            bridge.phase_clock = lambda: self.modulation.phase_clock(self)
            bridge.register = lambda name: _Expression(
                f"{self.m('active')}[{unit.bridge.register_names.index(name)}]", "real")
            model.equation_references[id(unit.bridge)] = bridge
        reference_prefix = f"units.{name}.ctrl.references."
        self._changing_references = {
            path[len(reference_prefix):]
            for change in self.p.changes for path in change.paths
            if path.startswith(reference_prefix)
        }

    @property
    def p(self):
        return self.model.p

    @property
    def adc(self):
        return self.model.runtime.object(self.unit.adc)

    def _adc_state_expression(self, local: str) -> str | None:
        """Map the common ADC state contract to this unit's generated members."""
        if local == "integration_time":
            return self.m("adc_integration_time")
        if local.startswith("x_"):
            return self.m("adc_acc_" + local[2:])
        if local.startswith("last_"):
            return self.m("adc_last_" + local[5:])
        if local.startswith("held_"):
            return self.m("adc_held_" + local[5:])
        return None

    @property
    def protection(self):
        return self.model.runtime.object(self.unit.protection)

    def m(self, name: str) -> str:
        return self.prefix + _identifier(name)

    def g(self, key: str) -> str:
        return self.m("g_" + key)

    @staticmethod
    def number(value: Any) -> str:
        return _number(value)

    @staticmethod
    def literal(value: Any) -> str:
        return _literal(value)

    @staticmethod
    def cpp_type(value: Any) -> str:
        return _CPP_TYPES[_Expression.of(value).kind]

    def node(self, name: str, field: str) -> str:
        return self.m(f"n_{name}_{field}")

    def d(self, name: str, field: str) -> str:
        return self.m(f"d_{name}_{field}")

    def _loop_members(self) -> list[str]:
        """Declare loop-owned values; continuous ODE states already live in ``y``."""
        lines: list[str] = []
        for loop_name, node in self.graph.nodes.items():
            native = _native_loop_generator(node)
            if native is not None:
                lines += native.members(self, loop_name, node)
                continue
            states = {} if self.continuous else node.get_state()
            for local, value in states.items():
                lines.append(f"{_CPP_TYPES[_Expression.of(value).kind]} "
                             f"{self.node(loop_name, local)} = {_literal(value)};")
            for carried in node.carried:
                value = _Expression.of(getattr(node, carried))
                lines.append(f"{_CPP_TYPES[value.kind]} {self.node(loop_name, carried)} = {value.code};")
        return lines

    def _effective_command(self, on: bool) -> str:
        """C++ expression for a host command after the unit trip latch is applied."""
        return f"!{self.m('tripped')}" if on else "false"

    def _controller_command_lines(self, on: bool, ramp: float, t: str = "t") -> list[str]:
        """Lower the controller's shared run/stop and start-up state transition."""
        effective = self._effective_command(on)
        lines: list[str] = []
        if on:
            lines += [f"if ({effective} && !{self.m('startup_run')}) {{",
                      *["    " + line for line in self._reset_integrators()], "}"]
        lines.append(f"{self.m('startup_run')} = {effective};")
        if self.continuous:
            lines += [f"{self.m('startup_ramp')} = {_number(ramp)};",
                      f"{self.m('startup_start')} = {t};"]
        else:
            if on:
                lines.append(
                    f"if ({effective}) {self.m('startup_ramp')} = {_number(ramp)};"
                )
            lines += [f"{self.m('startup_steps')} = 0;",
                      f"{self.m('startup_value')} = 0.0;",
                      f"{self.m('startup_complete')} = false;"]
        return lines

    def _startup_value_line(self) -> str:
        """The continuous ``ContinuousStartup.at`` value, refreshed at every output evaluation."""
        return (f"{self.m('startup_value')} = !{self.m('startup_run')} ? 0.0 : ({self.m('startup_ramp')} <= 0.0 ? 1.0 : "
                f"smoothstep((t - {self.m('startup_start')}) / {self.m('startup_ramp')}));")

    def _startup_complete(self) -> str:
        """Continuous start-up completion as passed to sampled protection."""
        return (f"{self.m('startup_run')} && ({self.m('startup_ramp')} <= 0.0 || "
                f"t - {self.m('startup_start')} >= {self.m('startup_ramp')} - time_eps)")

    def _reference(self, name: str, default: Any = _UNSET) -> str:
        if name in self._changing_references:
            return self.m("reference_" + name)
        if not hasattr(self.cfg.ctrl.references, name):
            if default is _UNSET:
                raise AttributeError(name)
            return _number(default)
        path = f"units.{self.name}.ctrl.references.{name}"
        return self.model.runtime.value(path, getattr(self.cfg.ctrl.references, name))

    def event_parameter_bindings(self) -> dict[str, tuple[bool, str | None]]:
        """Bind event parameters to their ordinary store and persistent controller state."""
        prefix = f"units.{self.name}.ctrl.references."
        return {
            prefix + name: (True, self._reference(name))
            for name in self._changing_references
        }

    def reference_members(self) -> list[str]:
        """Only event-modified references need storage, updated at the actual event boundary.

        Time expressions would change an RK endpoint before the event is applied and can miss a
        coincident sampled interrupt through rounding. Unchanged references remain constants.
        """
        if self.graph is None:
            return []
        return [
            f"double {self.m('reference_' + name)} = "
            f"{self.model.runtime.value(f'units.{self.name}.ctrl.references.{name}', value)};"
            for name, value in self.graph.references.items()
            if name in self._changing_references
        ]

    def log_observation_lines(self) -> list[str]:
        """Optional log refresh after every model output has been synchronized."""
        return []

    def input(self, loop: str, port: str) -> str:
        return self.source(self.graph.connections[f"{loop}.{port}"])

    @staticmethod
    def _measurement_name(path: str) -> str:
        return "meas_" + _identifier(path.partition(".")[2])

    def source(self, path: str) -> str:
        """The generated value read through one control-graph source path."""
        if path.startswith("meas."):
            name = self._measurement_name(path)
            return self.m(name) if self.continuous else name
        if path.startswith("references."):
            return self._reference(path[11:])
        if path in self.graph.interface.outputs:
            return self.source(self.graph.outputs[path])
        if path == "startup.active":
            return self.m("startup_run")
        return self.g(path)

    def _sampled_loop_lines(self) -> list[str]:
        """The sampled startup and graph update, independent of the execution target."""
        lines = [
            f"if ({self.m('startup_run')} && !{self.m('startup_complete')}) {{",
            f"    const double progress = {self.m('startup_ramp')} <= 0.0 ? 1.0 : "
            f"std::min(1.0, {self.m('startup_steps')} * {_number(self.cfg.ctrl.period)} / "
            f"{self.m('startup_ramp')});",
            f"    {self.m('startup_value')} = smoothstep(progress);",
            f"    {self.m('startup_complete')} = progress >= 1.0;",
            f"    if (!{self.m('startup_complete')}) ++{self.m('startup_steps')};",
            "}",
        ]
        for name in self.graph.order:
            lines += self._loop_lines(name, self.graph.nodes[name])
        return lines

    def _sampled_control_inputs(self) -> dict[str, _Expression]:
        channels = {name: _Expression(self._adc_value(name), value.kind)
                    for name, value in self.model.unit_measurements(self.unit).items()}
        unit = copy.copy(self.unit)
        unit.cfg, unit.ctrl = self.cfg, self.ctrl
        return self.model._trace(lambda: unit.control_inputs_from(channels))

    def _sampled_measurement_lines(self) -> list[str]:
        return [f"const {_CPP_TYPES[value.kind]} "
                f"meas_{_identifier(path[5:])} = {value.code};"
                for path, value in self._sampled_control_inputs().items()]

    def _sampled_due(self, name: str) -> str:
        every = self.graph.period_stride(self.graph.periods[name], self.cfg.ctrl.period)
        if isinstance(every, _InitializationExpression):
            return f"{self.m('pwm_k')} % static_cast<long long>({_number(every)}) == 0"
        return "true" if int(every) == 1 else f"{self.m('pwm_k')} % {int(every)} == 0"

    def _sampled_vsc_command_lines(self) -> list[str]:
        """Match the synchronization outputs accepted after each sampled graph pass."""
        return [f"{self.m('theta')} = {self.source(self.graph.outputs['theta'])};",
                f"{self.m('omega')} = {self.source(self.graph.outputs['omega'])};"]

    def derivatives(self) -> list[str]:
        return [self.d(*name.split(".", 1)) for name in self.ctrl.state_names]

    def _state(self, loop: str, local: str) -> str:
        if self.continuous:
            return self.model.value(self.ctrl.state, f"{loop}.{local}")
        return self.state_expression(self.ctrl, f"{loop}.{local}")

    def state_expression(self, part: Any, local: str) -> str:
        """Map one named state of the unit, its bridge, ADC or controller to generated storage."""
        if self.continuous or part is self.unit:
            protected = self.protection_state(local)
            if protected is not None:
                return protected
        if part is self.unit.adc:
            expression = self._adc_state_expression(local)
            if expression is not None:
                return expression
        startup = local.startswith("startup.") and local[8:] in self.ctrl.startup.get_state()
        if self.continuous:
            if startup:
                return self.m(local)
            raise KeyError(local)
        if part is self.bridge or part is self.unit.bridge:
            expression = self._timing_state_expression(local)
            if expression is not None:
                return expression
            bank, _, field = local.rpartition(".")
            word = self.m("shadow" if bank == "shadow" else "active")
            index = (*self.bridge.register_names, "on").index(field)
            return f"{word}[{index}]"
        if part is self.ctrl or part is self.unit.ctrl:
            if local.startswith("held."):
                public = local[5:]
                for key in self.graph.values:
                    if self.graph._state_port(key) == public:
                        return self.g(key)
            if startup:
                return self.m(local)
            loop_name, _, public = local.partition(".")
            node = self.graph.nodes.get(loop_name)
            if node is not None and public in node.get_state():
                return self.node(loop_name, public)
        raise KeyError(local)

    @staticmethod
    def _copy_block(block: Any) -> Any:
        """Copy a dynamic block without invoking factories implemented through ``__new__``."""
        cloned = object.__new__(type(block))
        if hasattr(block, "__dict__"):
            vars(cloned).update(vars(block))
        for name in _record_fields(block):
            if hasattr(block, name) and not hasattr(cloned, name):
                setattr(cloned, name, getattr(block, name))
        return cloned

    def _clone_loop(self, loop_name: str, node: Any, *, state_values: dict | None = None) -> Any:
        clone = copy.copy(node)
        if node.startup is not None:
            startup = copy.copy(node.startup)
            startup.run = _Expression(self.m("startup_run"), "bool")
            startup.value = _Expression(self.m("startup_value"), "real")
            clone.startup = startup

        bindings = node.flow_state_bindings()
        if bindings is None:
            raise TypeError(
                f"C++ export: {self.name}.{loop_name} does not expose direct state bindings"
            )
        owners = {id(owner): owner for owner, _attribute in bindings.values()
                  if owner is not node}
        cloned_owners = {key: self._copy_block(owner) for key, owner in owners.items()}
        for public, (owner, attribute) in bindings.items():
            target = clone if owner is node else cloned_owners[id(owner)]
            value = node.get_state()[public]
            kind = "complex" if isinstance(value, complex) else "real"
            code = self._state(loop_name, public) if state_values is None else state_values[public]
            setattr(target, attribute, _Expression(code, kind))

        clone._state_blocks = {
            name: (cloned_owners[id(block)] if id(block) in cloned_owners
                   else self._copy_block(block))
            for name, block in node._state_blocks.items()
        }
        for attribute, value in vars(node).items():
            replacement = cloned_owners.get(id(value))
            if getattr(value, "__self__", None) is node:
                setattr(clone, attribute, self.model._rebind(value, clone))
            elif replacement is not None:
                setattr(clone, attribute, replacement)
            elif isinstance(value, OutputLimit):
                limit = copy.copy(value)
                if limit.pi is not None and id(limit.pi) in cloned_owners:
                    limit.pi = cloned_owners[id(limit.pi)]
                setattr(clone, attribute, limit)

        for name in node.carried:
            value = getattr(node, name)
            member = self.node(loop_name, name)
            setattr(clone, name, _Expression(member, _Expression.of(value).kind))
        return clone

    def _trace_loop(self, loop_name: str, node: Any) -> tuple[tuple[_Expression, ...],
                                                               tuple[str, ...], bool, bool]:
        inputs = tuple(_Expression(self.input(loop_name, port),
                                   "complex" if spec.complex_value else "real")
                       for port, spec in node.inputs.items())
        input_map = dict(zip(node.inputs, inputs))
        state_names = tuple(node.flow_state() if self.continuous else node.get_state())
        carried = () if self.continuous else node.carried
        internal_limit = self.continuous and loop_name in getattr(self.ctrl, "_flow_limits", {})
        external_limit = not self.continuous and loop_name in self.graph._limits

        def run():
            clone = self._clone_loop(loop_name, node)
            external_saturated: Any = False
            if self.continuous:
                if node.flow_inputs is None:
                    outputs, derivatives = clone.flow(_Expression("t", "real"), input_map)
                    values = tuple(outputs[name] for name in node.outputs) + tuple(
                        derivatives[name] for name in node.flow_state()
                    )
                else:
                    values = tuple(clone.flow_path(*inputs))
            else:
                outputs = clone.sample(_Expression("t", "real"), input_map)
                if external_limit:
                    port, original = self.graph._limits[loop_name]
                    limit = copy.copy(original)
                    if limit.pi is not None:
                        original_bindings = node.flow_state_bindings()
                        cloned_bindings = clone.flow_state_bindings()
                        owner_map = {
                            id(owner): cloned_bindings[name][0]
                            for name, (owner, _attribute) in original_bindings.items()
                        }
                        limit.pi = owner_map[id(limit.pi)]
                    if original is self.ctrl._terminal_limit:
                        limit.limit = self.ctrl.stage.command_limit(
                            _Expression(self.source("meas.u_dc"), "real")
                        )
                    limit.active = lambda: clone.startup.active
                    outputs[port] = limit.sample(_Expression("t", "real"), outputs[port])
                    external_saturated = limit.saturated
                state = clone.get_state()
                values = tuple(outputs[name] for name in node.outputs) + tuple(
                    state[name] for name in state_names
                )
            values += tuple(getattr(clone, name) for name in carried)
            if internal_limit:
                values += (clone.limit.saturated,)
            if external_limit:
                values += (external_saturated,)
            return values

        return tuple(self.model._trace(run)), carried, internal_limit, external_limit

    def _loop_lines(self, loop_name: str, node: Any) -> list[str]:
        native = _native_loop_generator(node)
        if native is not None:
            lines = native.lines(self, loop_name, node)
            guard = self._sampled_due(loop_name)
            return lines if guard == "true" else [
                f"if ({guard}) {{", *["    " + line for line in lines], "}"
            ]
        with self.model._shared_terms() as (prefix, terms):
            values, carried, internal_limit, external_limit = self._trace_loop(loop_name, node)
        targets = [self.g(loop_name + '.' + port) for port in node.outputs]
        state_names = tuple(node.flow_state() if self.continuous else node.get_state())
        targets += [self.d(loop_name, local) if self.continuous else self._state(loop_name, local)
                    for local in state_names]
        targets += [self.node(loop_name, name) for name in carried]
        if internal_limit:
            targets.append(self.node(loop_name, "limit_exceeded"))
        if external_limit:
            targets.append(self.m('command_saturated'))
        lines = self.model._term_declarations(prefix, terms, self._assign_values(
            f"value_{loop_name}", zip(targets, values, strict=True)))
        if self.continuous:
            return lines
        guard = self._sampled_due(loop_name)
        if guard == "true":
            return lines
        return [f"if ({guard}) {{", *["    " + line for line in lines], "}"]

    def _assign_values(self, prefix: str, assignments) -> list[str]:
        """Evaluate every new value before writing any destination, including aliased states."""
        return _assign_values(self.m(prefix), assignments)

    def _flow_values(self, *, members: bool, values=None) -> list[str]:
        """Only actual control-feedback outputs need warm-start storage across RHS calls."""
        cyclic = {key for keys in self.graph._flow_cycle_keys.values() for key in keys}
        values = self.graph.values if values is None else values
        return [f"{_CPP_TYPES[_Expression.of(value).kind]} "
                f"{self.g(key)} = {_literal(value)};"
                for key, value in values.items() if (key in cyclic) == members]

    def declarations(self) -> list[str]:
        """RHS locals of a continuous controller: acyclic outputs and loop-state derivatives."""
        lines = self._flow_values(members=False)
        for loop_name, node in self.graph.nodes.items():
            lines += [f"{_CPP_TYPES[_Expression.of(value).kind]} {self.d(loop_name, local)}{{}};"
                      for local, value in node.flow_state().items()]
        return lines

    def _flow_lines(self) -> list[str]:
        """Lower the same controller SCC plan for every continuous control boundary."""
        lines = []
        graph = self.graph
        for group in graph._continuous_plan:
            emitted = [line for name in group
                       for line in self._loop_lines(name, graph.nodes[name])]
            if group not in graph._continuous_cycles:
                lines.extend(emitted)
                continue
            keys = graph._flow_cycle_keys[group]
            lines += ["{", "bool control_converged = false;",
                      f"for (int control_sweep = 0; control_sweep < {graph._cycle_iterations}; ++control_sweep) {{"]
            lines += [f"    const auto previous_{i} = {self.g(key)};"
                      for i, key in enumerate(keys)]
            lines += ["    " + line for line in emitted]
            checks = [f"std::abs({self.g(key)} - previous_{i}) <= {_number(graph._cycle_atol)} + "
                      f"{_number(graph._cycle_rtol)} * std::max({{1.0, std::abs({self.g(key)}), "
                      f"std::abs(previous_{i})}})" for i, key in enumerate(keys)]
            lines += ["    if (" + " && ".join(checks or ["true"])
                      + ") { control_converged = true; break; }", "}",
                      "if (!control_converged) throw std::runtime_error("
                      + _cpp_string("continuous control algebraic loop did not converge: "
                                    + ", ".join(group)) + ");", "}"]
        return lines

    def _reset_integrators(self) -> list[str]:
        """Trace the loop's reset and commit declared state and carried values together."""
        lines: list[str] = []
        for loop_name, node in self.graph.nodes.items():
            native = _native_loop_generator(node)
            if native is not None:
                lines += native.reset(self, loop_name, node)
                continue
            state_names = tuple(node.get_state())
            state_values = {
                local: (self.model.state_value((id(self.ctrl.state), f"{loop_name}.{local}"))
                        if self.continuous else self._state(loop_name, local))
                for local in state_names
            }

            def run():
                clone = self._clone_loop(loop_name, node, state_values=state_values)
                clone.reset_integrator()
                state = clone.get_state()
                return (tuple(state[name] for name in state_names)
                        + tuple(getattr(clone, name) for name in node.carried))

            values = tuple(self.model._trace(run))
            assignments = self._state_assignments(loop_name, state_values, values)
            for name, value in zip(node.carried, values[len(state_names):]):
                current = self.node(loop_name, name)
                if value.code != current:
                    assignments.append((current, value))
            lines += self._assign_values(f"reset_{loop_name}", assignments)
        return lines

    def _state_assignments(self, loop_name, state_values, values):
        """Commit traced loop state through the existing sampled or ODE storage layout."""
        assignments = []
        for (local, current), value in zip(state_values.items(), values):
            if value.code == current:
                continue
            if self.continuous:
                index, is_complex = self.model.state_index[id(self.ctrl.state), f"{loop_name}.{local}"]
                assignments += ([(f"y[{index}]", value.real), (f"y[{index + 1}]", value.imag)]
                                if is_complex else [(f"y[{index}]", value)])
            else:
                assignments.append((current, value))
        return assignments

    def tracking_method(self):
        """One lowering of the existing tracking operation for cold starts and reconnects."""
        if not hasattr(self.ctrl, "track"):
            return ""
        unit = copy.copy(self.unit)
        unit.cfg, unit.ctrl = self.cfg, self.ctrl
        channels = self.model.unit_measurements(self.unit)
        measurements = self.model._trace(lambda: unit.control_inputs_from(channels))
        outputs = self._tracked_outputs()
        values = dict(self.graph.values)
        held_outputs = {}
        for target, source in outputs:
            if source in values:
                held_outputs.setdefault(source, _Expression(target, _Expression.of(values[source]).kind))
        values.update(held_outputs)
        cyclic = ({key for keys in self.graph._flow_cycle_keys.values() for key in keys}
                  if self.continuous else set())
        lines, tracked = [], []
        for name in self.graph.order:
            node = self.graph.nodes[name]
            if not hasattr(node, "track"):
                continue
            inputs = {}
            for port, spec in node.inputs.items():
                source = self.graph.connections[f"{name}.{port}"]
                if (self.continuous and source in self.graph.values
                        and source not in cyclic and source not in held_outputs):
                    values[source] = self.model.observed(_Expression(
                        self.source(source), "complex" if spec.complex_value else "real"))
                code = (self.model.observed(measurements[source]).code
                        if source.startswith("meas.")
                        else self.source(source))
                inputs[port] = _Expression(code, "complex" if spec.complex_value else "real")
            state_values = {
                local: (self.model.state_value((id(self.ctrl.state), f"{name}.{local}"))
                        if self.continuous else self._state(name, local))
                for local in node.get_state()
            }

            def run():
                clone = self._clone_loop(name, node, state_values=state_values)
                out = clone.track(inputs)
                return (*[out[port] if out is not None else _Expression(self.g(f"{name}.{port}"),
                             "complex" if spec.complex_value else "real")
                          for port, spec in node.outputs.items()],
                        *clone.get_state().values(),
                        *[getattr(clone, field) for field in node.carried], out is not None)

            traced = tuple(self.model._trace(run))
            n, m = len(node.outputs), len(state_values)
            assignments = [(self.g(f"{name}.{port}"), value)
                           for port, value in zip(node.outputs, traced[:n])]
            assignments += self._state_assignments(name, state_values, traced[n:n + m])
            assignments += [(self.node(name, field), value)
                            for field, value in zip(node.carried, traced[n + m:-1])]
            flag = self.m("tracked_" + name)
            lines.append(f"bool {flag} = false;")
            lines += self._assign_values("track_" + name, (*assignments, (flag, traced[-1])))
            tracked.append(flag)
        if tracked:
            lines += [f"if ({' || '.join(tracked)}) {{",
                      *[f"{target} = {self.source(source)};" for target, source in outputs], "}"]
        lines += [f"if ({self.m('startup_run')}) {{", *self._reset_integrators(), "}"]
        locals_ = self._flow_values(members=False, values=values) if self.continuous else []
        return (f"void track_{self.tag}() {{\n"
                + "\n".join("    " + line for line in (*locals_, *lines)) + "\n}")

    def _tracked_outputs(self):
        return []

    def limit_observation(self) -> list[str]:
        return []

    def _adc_source(self, channel: str) -> str:
        return self.model.observation(self.name + ".adc." + channel)

    def _adc_reading(self, channel: str) -> str:
        adc = self.adc
        return (self.m("adc_held_" + channel)
                if adc is not None and adc.independent else self._adc_source(channel))

    def _adc_mean(self, channel: str) -> str | None:
        adc = self.adc
        assert adc is not None
        if channel in adc.channels:
            return f"({self.m('adc_acc_' + channel)} / {_number(adc.length)})"
        return None

    def _adc_value(self, channel: str) -> str:
        """Value presented to a controller at its interrupt."""
        return self._adc_mean(channel) or self._adc_reading(channel)

    def _adc_conversion(self, channel: str) -> str:
        """Value held by a conversion; one on the ADC's own trigger clock closes the window."""
        return (self._adc_mean(channel) if self.adc.clocked else None) or self._adc_source(channel)

    def _adc_members(self) -> list[str]:
        adc = self.adc
        lines = []
        if adc is not None and adc.independent:
            held = self.name not in self.model.simulation._windows_given
            index = adc.sampling_clock.start_index(self.p.simulation.initial.t, not held)
            lines.append(f"long long {self.m('adc_clock_index')} = static_cast<long long>({_number(index)});")
            for channel, value in adc.values.items():
                lines.append(f"{_CPP_TYPES[_Expression.of(value).kind]} "
                             f"{self.m('adc_held_' + channel)} = {_literal(value)};")
        if adc is not None:
            # Oversample scheduling and history layout are specialized; numerical periods may
            # change together, but not the number of samples represented by this executable.
            round(adc.period / adc.sample_period)
        if adc is None or (not adc.accumulating and (adc.independent or adc.samples == 1)):
            return lines
        if adc.accumulating:
            lines.append(
                f"double {self.m('adc_integration_time')} = "
                f"{_number(adc.integration_time)};"
            )
        if not adc.independent:
            lines.append(f"long long {self.m('adc_n_samp')} = {int(adc.n_samp)};")
        lines += [f"bool {self.m('adc_window_open')} = "
                 f"{'true' if adc.window_open else 'false'};"]
        for channel in adc.channels:
            value = adc.accumulated[channel]
            kind = _CPP_TYPES[_Expression.of(value).kind]
            lines += [
                f"{kind} {self.m('adc_acc_' + channel)} = {_literal(value)};",
                f"{kind} {self.m('adc_last_' + channel)} = "
                f"{_literal(adc._last[channel])};",
            ]
        for channel, window in adc.rms.items():
            round(self.cfg.meas.rms[channel] / adc.period)
            member = self.m("adc_rms_" + channel)
            buf = ", ".join(_number(value) for value in window.window.buf)
            lines.append(f"RMSWindow<{window.window.n}> {member}{{"
                         f"{{{{{buf}}}, {window.window.idx}, {window.count}}}, "
                         f"{_number(window.area)}, {_number(window.duration)}, "
                         f"{_number(window.last)}, {_number(window.total)}}};")
        return lines

    def _rms_state(self, local: str) -> str:
        channel, _, field = local.removeprefix("rms_").partition(".")
        member = self.m("adc_rms_" + channel)
        if field.startswith("sample_"):
            return f"{member}.window.buf[{int(field[7:])}]"
        if field in ("index", "count"):
            return f"{member}.window.{field}"
        return f"{member}.{field}"

    def adc_initialization_lines(self) -> list[str]:
        """Reuse ADC startup with the retained timer and freshly seeded physical readings."""
        adc = self.adc
        if adc is None:
            return []
        restored = self.name in self.model.simulation._windows_given
        # As Unit.begin_timing, a restored quadrature anchor keeps its saved open interval.
        anchor = ([*(f"{self.m('adc_last_' + channel)} = {_literal(value)};"
                     for channel, value in adc._last.items()),
                   *(f"{self.m('adc_rms_' + channel)}.last = {_number(window.last)};"
                     for channel, window in adc.rms.items())]
                  if adc.accumulating and restored else [])
        if ((not self.model.runtime.tracked and not adc.independent)
                or self.continuous and not adc.clocked
                or not (adc.accumulating or adc.independent or adc.samples > 1)):
            return anchor
        clone = copy.copy(adc)
        clone.accumulated, clone._last = {}, {}
        # Startup conversions read the synchronized observations of the executable's t0.
        clone.ports = replace(adc.ports, readers={
            channel: (lambda value=_Expression(self._adc_source(channel), reading.kind): value)
            for channel, reading in self.model.unit_measurements(self.unit).items()})
        for channel in adc.channels:
            kind = "complex" if isinstance(adc._zero[channel], complex) else "real"
            clone.accumulated[channel] = (_Expression(self.m('adc_acc_' + channel), kind)
                                          if restored else adc._zero[channel])
            clone._last[channel] = _Expression(self.m('adc_last_' + channel), kind)
        bridge = self.bridge
        t0 = self.p.simulation.initial.t
        if adc.clocked:
            clone.start(t0, held=not restored)
        else:
            index = bridge.control_clock.index_after(t0)
            clone.start(t0, bridge.interrupt(index - 1), bridge.interrupt(index), held=not restored)
        lines = ([f"{self.m('adc_held_' + channel)} = {_literal(value)};"
                  for channel, value in clone.values.items()] if adc.independent else [])
        if adc.accumulating or not adc.independent:
            lines += [*([f"{self.m('adc_n_samp')} = {clone.n_samp};"] if not adc.independent else []),
                      f"{self.m('adc_window_open')} = {_literal(clone.window_open)};",
                      *(f"{self.m('adc_acc_' + channel)} = {_literal(value)};"
                        for channel, value in clone.accumulated.items())]
        return lines + anchor

    def _rms_value(self, channel: str) -> str:
        return f"{self.m('adc_rms_' + channel)}.value()"

    def _rms_square(self, channel: str, *, direct: bool = False) -> str:
        reading = self.model.unit_measurements(self.unit)[channel]
        value = reading if direct else _Expression(self._adc_source(channel), reading.kind)
        return self.model._trace(lambda: re_product(value, value)).code

    def adc_seed_lines(self) -> list[str]:
        adc = self.adc
        if adc is None or not adc.accumulating:
            return []
        readings = self.model.unit_measurements(self.unit)
        return [
            *(f"{self.m('adc_last_' + channel)} = {readings[channel].code};"
              for channel in adc.channels),
            *(f"{self.m('adc_rms_' + channel)}.last = "
              f"{self._rms_square(channel, direct=True)};" for channel in adc.rms),
        ]

    def _rms_sample_lines(self) -> list[str]:
        adc = self.adc
        if adc is None or not adc.rms:
            return []
        return [f"{self.m('adc_rms_' + channel)}.sample({_number(adc.period)});"
                for channel in adc.rms]


    def adc_methods(self) -> str:
        adc = self.adc
        if adc is None or not adc.accumulating:
            return ""
        lines = [f"void adc_accumulate_{self.tag}(double t) {{",
                 f"    const double dt = t - {self.m('adc_integration_time')};",
                 "    if (dt <= 0.0) return;"]
        for channel in adc.channels:
            reading = self._adc_source(channel)
            lines += [
                f"    const auto now_{channel} = {reading};",
                f"    if ({self.m('adc_window_open')}) "
                f"{self.m('adc_acc_' + channel)} += 0.5 * dt * "
                f"({self.m('adc_last_' + channel)} + now_{channel});",
                f"    {self.m('adc_last_' + channel)} = now_{channel};",
            ]
        for channel in adc.rms:
            member = self.m("adc_rms_" + channel)
            lines.append(f"    {member}.accumulate(dt, {self._rms_square(channel)});")
        lines.append(f"    {self.m('adc_integration_time')} = t;")
        return "\n".join([*lines, "}"])

    def adc_accumulate_call(self, t: str) -> str:
        adc = self.adc
        return (f"adc_accumulate_{self.tag}({t});"
                if adc is not None and adc.accumulating else "")

    def _adc_next_values(self) -> list[str]:
        adc = self.adc
        if adc is None:
            return []
        values: list[str] = []
        end = self.m("t_interrupt")
        if adc.independent:
            values.append(_number(adc.sampling_clock.at(_Expression(self.m("adc_clock_index"), "real"))))
            if adc.clocked:  # its own conversions end its windows
                end = values[-1]
        if adc.averaging and not adc._full:
            values.append(
                f"({self.m('adc_window_open')} ? std::numeric_limits<double>::infinity() : "
                f"{end} - {_number(adc.length)})"
            )
        if adc.samples > 1 and not adc.independent:
            values.append(
                f"({self.m('adc_n_samp')} < {adc.samples} ? "
                f"{self.m('t_interrupt')} - {_number(self.bridge.period)} + "
                f"{self.m('adc_n_samp')} * {_number(adc.sample_period)} : "
                "std::numeric_limits<double>::infinity())"
            )
        return values

    def _adc_sense_lines(self) -> list[str]:
        adc = self.adc
        if adc is None or (adc.samples == 1 and not adc.independent):
            return []
        if adc.independent:
            conversion = adc.sampling_clock.at(_Expression(self.m("adc_clock_index"), "real"))
            return [
                f"if (std::abs(t - {_number(conversion)}) < time_eps) {{",
                *[f"    {self.m('adc_held_' + channel)} = {self._adc_conversion(channel)};"
                  for channel in adc.values],
                *["    " + line for line in (self._rms_sample_lines() if adc.clocked else [])],
                f"    ++{self.m('adc_clock_index')};",
                "}",
            ]
        return [
            f"if (!control_due && {self.m('adc_n_samp')} < {adc.samples}) {{",
            f"    const double sample_at = {self.m('t_interrupt')} "
            f"- {_number(self.bridge.period)} + {self.m('adc_n_samp')} "
            f"* {_number(adc.sample_period)};",
            f"    if (std::abs(t - sample_at) < time_eps) ++{self.m('adc_n_samp')};",
            "}",
        ]

    def _adc_actuate_lines(self, due="control_due", interrupt=None) -> list[str]:
        adc = self.adc
        if adc is None:
            return []
        interrupt = self.m('t_interrupt') if interrupt is None else interrupt
        lines: list[str] = []
        if adc.averaging:
            lines += [
                f"if ({due}) {{",
                *[f"    {self.m('adc_acc_' + channel)} = {_literal(adc._zero[channel])};"
                  for channel in adc.channels],
                f"    {self.m('adc_window_open')} = {'true' if adc._full else 'false'};",
                *([f"    {self.m('adc_n_samp')} = 1;"] if not adc.independent else []),
                "}",
            ]
            if not adc._full:
                lines += [
                    f"const double window_at = {interrupt} - {_number(adc.length)};",
                    f"if (!{self.m('adc_window_open')} && "
                    "std::abs(t - window_at) < time_eps) {",
                    *[f"    {self.m('adc_acc_' + channel)} = "
                      f"{_literal(adc._zero[channel])};"
                      for channel in adc.channels],
                    f"    {self.m('adc_window_open')} = true;",
                    "}",
                ]
        elif adc.samples > 1 and not adc.independent:
            lines.append(f"if ({due}) {self.m('adc_n_samp')} = 1;")
        return lines

    def controller_summary(self, stream: str = "summary") -> list[str]:
        return []

    def summary_lines(self, stream: str = "summary") -> list[str]:
        return [*self.protection_summary(stream), *self.controller_summary(stream)]

    def _topology_expression(self, method: Any, values: tuple[str, ...]) -> str:
        result = self.model._trace(
            lambda: method(tuple(_Expression(value, "real") for value in values))
        )
        return result.code

    def loop_shared_code(self):
        return tuple(dict.fromkeys(
            native.shared_code
            for node in self.graph.nodes.values()
            if (native := _native_loop_generator(node)) is not None
        ))

    def shared_code(self):
        return (*self.loop_shared_code(),
                *(self.modulation.shared_code() if self.modulation is not None else ()),
                *((_SHORT_INTERVALS, _PULSE_SEQUENCE_KERNEL)
                  if self.bridge.pulse_update is not None else ()),
                *((_SHORT_INTERVALS, _DEAD_TIME_KERNEL)
                  if self.bridge._dead_time_sequence is not None else ()))

    def _pulse_members(self):
        pulse = self.bridge.pulse_update
        if pulse is None:
            return []
        literal = lambda values: "{" + ", ".join(_number(x) for x in values) + "}"
        groups = [next(k for k, group in enumerate(pulse.groups) if index in group)
                  for index in range(len(pulse.entry))]
        return [f"PulseSequenceState<{len(pulse.entry)}, {len(pulse.groups)}> "
                f"{self.m('pulse_sequence')}{{{{{', '.join(map(str, groups))}}}, {literal(pulse.entry)}, "
                f"{literal(pulse.next)}, {literal(pulse.remaining)}, {literal(pulse.next_remaining)}, "
                f"{_number(pulse.time) if pulse.time is not None else '-std::numeric_limits<double>::infinity()'}, "
                f"{str(pulse.restored).lower()}" + "};"]

    def _dead_time_currents(self):
        if self.bridge.dead_time <= 0.0:
            return ()
        bridge = self.bridge
        current = self.model.solver_observation(bridge.input, "i_c")
        kind = self.model.record_types[id(bridge.input), "i_c"]
        values = self.model._trace(
            lambda: bridge.topology.pole_currents(_Expression(current, kind))
        )
        return tuple(value.code for value in values)

    def _dead_time_members(self):
        dead_time = self.bridge._dead_time_sequence
        if dead_time is None:
            return []
        literal = lambda values: "{" + ", ".join(_number(x) for x in values) + "}"
        return [f"DeadTimeSequenceState<{len(dead_time.entry)}> {self.m('dead_time')}{{"
                f"{literal(dead_time.entry)}, {literal(dead_time.next)}, "
                f"{literal(dead_time.command)}, {literal(dead_time.next_command)}, "
                f"{literal(dead_time.remaining)}, {literal(dead_time.next_remaining)}, "
                f"{literal(dead_time.direction)}, "
                f"{_number(dead_time.time) if dead_time.time is not None else '-std::numeric_limits<double>::infinity()'}, "
                f"{str(dead_time.restored).lower()}" + "};"]

    def _timing_state_expression(self, local):
        if local.startswith("pulse.") and self.bridge.pulse_update is not None:
            field, _, index = local.removeprefix("pulse.").rpartition("_")
            member = "entry" if field == "q" else "remaining"
            return f"{self.m('pulse_sequence')}.{member}[{int(index)}]"
        if local.startswith("dead_time.") and self.bridge._dead_time_sequence is not None:
            field, _, index = local.removeprefix("dead_time.").rpartition("_")
            member = {"output": "entry", "command": "command", "remaining": "remaining",
                      "direction": "direction"}[field]
            return f"{self.m('dead_time')}.{member}[{int(index)}]"
        return self.modulation.state_expression(self, local)

    def _load_modulation(self, hold, switching):
        return self.modulation.load(self, hold, switching)

    def switching_method(self):
        return self.modulation.method(self)

    @property
    def width(self) -> int:
        return len(self.bridge.register_names)

    def _pwm_members(self) -> list[str]:
        """Declare the shared sampled bridge timer, register and edge state."""
        bridge = self.bridge
        self._dead_time_currents()  # register the physical-current observation before declarations
        if any(value != self.topology.zero for _, value in bridge.schedule):
            # Restored register values may already have produced a fixed initial edge sequence.
            # Its constructor inputs must remain in that specialization until it is re-exported.
            for name in inspect.signature(type(bridge).__init__).parameters:
                value = getattr(bridge, name, None)
                if isinstance(value, _InitializationExpression):
                    bool(value == value.default)
        control_index, load_index = self._pwm_start_indices()
        q_kind = _CPP_TYPES[_Expression.of(self.topology.zero).kind]
        schedule = ", ".join(
            "{" + _number(at) + ", " + _literal(q) + "}" for at, q in bridge.schedule
        )
        return [
            *self.modulation.members(self),
            *self._pulse_members(),
            *self._dead_time_members(),
            f"long long {self.m('pwm_k')} = static_cast<long long>({_number(control_index)});",
            f"long long {self.m('pwm_j')} = static_cast<long long>({_number(load_index)});",
            f"double {self.m('t_interrupt')} = {_number(bridge.interrupt(control_index))};",
            f"double {self.m('t_load')} = {_number(bridge.load_time(load_index))};",
            f"std::array<double, {self.width + 1}> {self.m('active')}"
            f"{{{', '.join(_number(x) for x in bridge.active)}}};",
            f"std::array<double, {self.width + 1}> {self.m('shadow')}"
            f"{{{', '.join(_number(x) for x in bridge.shadow)}}};",
            f"std::array<double, {self.width + 1}> {self.m('completed')}"
            f"{{{', '.join(_number(x) for x in bridge.completed)}}};",
            f"std::vector<std::pair<double, {q_kind}>> {self.m('switches')}"
            f"{{{schedule}}};",
            f"std::size_t {self.m('switch_index')} = 0;",
            f"double {self.m('next_switch')} = {_number(bridge.next_switch)};",
            f"double {self.m('load_end')} = {_number(bridge.load_end)};",
        ]

    def _pwm_start_indices(self):
        """Return the shared fresh-or-continued control and load clock positions."""
        t0 = self.p.simulation.initial.t
        continued = self.name in self.model.simulation._continued
        return (
            self.bridge.control_clock.start_index(t0, continued),
            self.bridge.load_clock.start_index(t0, continued),
        )

    def _pwm_write_lines(self, on: str) -> list[str]:
        bridge = self.bridge
        return [
            f"        {self.m('completed')} = {self.m('shadow')};",
            f"        for (int k = 0; k < {self.width}; ++k) "
            f"{self.m('shadow')}[k] = {self.m('pending_d')}[k];",
            f"        {self.m('shadow')}[{self.width}] = {on};",
            *self.modulation.write_sync(self),
            f"        ++{self.m('pwm_k')}; {self.m('t_interrupt')} = "
            f"{_number(bridge.interrupt(_Expression(self.m('pwm_k'), 'real')))};",
        ]

    def _dead_time_compensation_lines(self, duties: str, indent: str) -> list[str]:
        """Condition duty commands from the same ADC current sample used by control."""
        bridge = self.model.runtime.object(self.unit.bridge)
        if not bridge.dead_time_compensation:
            return []
        channel = unit_type(self.cfg.type).current_channel
        current = _Expression(
            self._adc_value(channel), self.model.unit_measurements(self.unit)[channel].kind,
        )
        commands = tuple(_Expression(f"{duties}[{index}]", "real")
                         for index in range(bridge.modulation_width))
        corrected = self.model._trace(lambda: bridge.compensated(commands, current))
        return [
            f"{indent}{duties}[{index}] = {_Expression.of(value).code};"
            for index, value in enumerate(corrected)
        ]

    def _pwm_load_lines(self, hold: str, switching: bool, gates: str,
                        tail: tuple[str, ...] = ()) -> list[str]:
        bridge = self.bridge
        return [
            "    if (load_due) {",
            f"        const double completed = "
            f"{_number(bridge.interrupt(_Expression(self.m('pwm_k'), 'real') - 1) + bridge.computation)};",
            f"        if (completed <= t + time_eps) {self.m('active')} = {self.m('shadow')};",
            f"        else {self.m('active')} = {self.m('completed')};",
            *self._load_modulation(hold, switching),
            f"        ++{self.m('pwm_j')}; {self.m('t_load')} = "
            f"{_number(bridge.load_time(_Expression(self.m('pwm_j'), 'real')))};",
            f"        {self.m('gates')} = {gates};",
            *tail,
            "    }",
        ]

    def _pwm_switch_lines(self, hold: str) -> list[str]:
        return [
            f"    while ({self.m('switch_index')} < {self.m('switches')}.size() && "
            f"std::abs({self.m('switches')}[{self.m('switch_index')}].first - t) < time_eps) {{",
            f"        {hold} = {self.m('switches')}[{self.m('switch_index')}++].second;",
            "    }",
            f"    {self.m('next_switch')} = {self.m('switch_index')} < "
            f"{self.m('switches')}.size() ? "
            f"{self.m('switches')}[{self.m('switch_index')}].first : "
            "std::numeric_limits<double>::infinity();",
        ]

    def _stage_condition(self, active: str) -> str:
        """Add the only extra enable required by a direct, breaker-less power port."""
        terms = [active]
        if self.unit.branch_f is None:
            terms.append(self.m("breaker"))
        terms.append(f"!{self.m('tripped')}")
        return " && ".join(terms)

    def members(self) -> list[str]:
        startup = self.ctrl.startup
        lines = [
            *self.unit_members(),
            *self._loop_members(),
            f"bool {self.m('startup_run')} = {self.initial_run()};",
            f"double {self.m('startup_ramp')} = {_number(startup.ramp)};",
            *[f"double {self.m('log_' + key)} = std::numeric_limits<double>::quiet_NaN();"
              for key in self.ctrl.log_names()],
        ]
        if self.continuous:
            lines += [
                *self._flow_values(members=True),
                f"double {self.m('startup_start')} = {_number(startup.start)};",
                f"double {self.m('startup_value')} = {_number(startup.value)};",
            ]
            lines += self._adc_members()
            return lines
        t0 = self.p.simulation.initial.t
        connected, since, _ = self.unit.scenario.at(t0)
        steps = startup
        if (connected and math.isfinite(since)
                and f"{self.name}.ctrl.startup.steps" not in self.p.simulation.initial.states):
            # Unit.start's count of interrupts since the connection, replayed on the runtime
            # bridge clock: a parameter which changes the count fails the specialization guards.
            steps = copy.copy(startup)
            steps.set_state({"steps": self.bridge.control_count(since, t0)})
        lines += [
            f"long long {self.m('startup_steps')} = {int(steps.steps)};",
            f"double {self.m('startup_value')} = {_number(startup.value)};",
            f"bool {self.m('startup_complete')} = {'true' if startup.complete else 'false'};",
            f"std::array<double, {self.width}> {self.m('pending_d')}{{}};",
            f"bool {self.m('pending_on')} = false;",
            f"bool {self.m('pending_valid')} = false;",
        ]
        for key, value in self.graph.values.items():
            lines.append(f"{_CPP_TYPES[_Expression.of(value).kind]} {self.g(key)} = {_literal(value)};")
        lines += [*self._pwm_members(), *self._adc_members()]
        return lines

    def _hold(self) -> str:
        connections = self.unit.zoh_connections()
        labels = set(connections.values())
        target = next(
            ((subsystem, field) for subsystem, field in connections
             if subsystem is self.unit.bridge and field == "q"),
            None,
        )
        if target is None or len(labels) != 1:
            raise TypeError(
                f"C++ export: sampled unit {self.name!r} needs one shared held bridge command"
            )
        subsystem, field = target
        record = subsystem.input
        return self.model.zoh_fields[id(record), field]

    def event_methods(self) -> str:
        hold = self._hold()
        bridge = self.bridge
        switching = not isinstance(bridge.modulator, ZOH)
        next_values = [
            self.m("t_interrupt"), self.m("t_load"), self.m("next_switch"),
            *self._adc_next_values(),
        ]
        lines = [
            f"double next_{self.tag}() const noexcept {{ return "
            f"std::min({{{', '.join(next_values)}}}); }}",
            f"bool sense_{self.tag}(double t) {{",
            f"    const bool control_due = "
            f"std::abs(t - {self.m('t_interrupt')}) < time_eps;",
            *["    " + line for line in self._adc_sense_lines()],
            f"    if (control_due) controller_{self.tag}(t);",
            "    return false;",
            "}",
            f"bool actuate_{self.tag}(double t) {{",
            *["    " + line for line in self._pending_trip_lines()],
            f"    const bool control_due = std::abs(t - {self.m('t_interrupt')}) < time_eps;",
            f"    const bool load_due = std::abs(t - {self.m('t_load')}) < time_eps;",
        ]
        write = self._pwm_write_lines(self._stage_condition(self.m("pending_on")))
        if bridge.computation == 0.0:
            lines += [f"    if (control_due && {self.m('pending_valid')}) {{",
                      *write, "    }"]
        if self.unit.branch_f is None:
            tail = (f"        if (!{self.m('gates')}) "
                    f"{hold} = {_literal(self.topology.zero)};",)
        else:
            tail = tuple("        " + line for line in self._terminal_lines)
        lines += self._pwm_load_lines(
            hold,
            switching,
            self._stage_condition(f"{self.m('active')}[{self.width}] != 0.0"),
            tail,
        )
        if bridge.computation > 0.0:
            lines += [f"    if (control_due && {self.m('pending_valid')}) {{",
                      *write, "    }"]
        if switching:
            lines += self._pwm_switch_lines(hold)
            if self.unit.branch_f is None:
                lines.append(
                    f"    if (!{self.m('gates')}) "
                    f"{hold} = {_literal(self.topology.zero)};"
                )
        lines += ["    " + line for line in self._adc_actuate_lines()]
        lines += [f"    if (control_due) {self.m('pending_valid')} = false;",
                  "    return tripped_now;", "}"]
        return "\n".join(lines)


class _ProtectionGenerator:
    """Shared allocation-light lowering of one unit's protection subsystem."""

    _FIRST_TIMES = tuple(item.name for item in fields(ProtectionStats) if item.name.endswith("_first_t"))

    def _observes_rocof(self) -> bool:
        return self.protection.needs_frequency

    def unit_members(self) -> list[str]:
        """Runtime state owned by the common non-composite Unit contract."""
        unit = self.unit
        trip = unit.protection.trip
        variable = f"units.{self.name}.connected" in self.model.runtime.by_path
        connected = self.initial_connection() if variable else _literal(unit.breaker)
        gates = _literal(unit.gates)
        if variable:
            gates = self.initial_run() if self.continuous else _literal(unit.bridge.on)
            if self.continuous or unit.branch_f is None:
                gates = f"({gates}) && {self.m('breaker')}"
            gates = f"({gates}) && !{self.m('tripped')}"
        clock_index = None
        if self.continuous:
            clock = self.model.runtime.object(unit.clock)
            continued = self.name in self.model.simulation._continued
            clock_index = clock.start_index(self.p.simulation.initial.t, continued)
        return [
            f"bool {self.m('tripped')} = {'true' if unit.tripped else 'false'};",
            f"bool {self.m('fault')} = {'true' if unit.protection.fault else 'false'};",
            f"double {self.m('trip_time')} = "
            f"{_number(trip.t if trip is not None else math.nan)};",
            f"std::string {self.m('trip_cause')} = "
            f"{_cpp_string(trip.cause if trip is not None else '')};",
            f"double {self.m('max_current')} = "
            f"{_number(unit.protection.stats.max_current_pu)};",
            *[f"double {self.m('prot_' + key)} = {_number(value)};"
              for key, value in unit.protection.get_state().items()],
            *([f"long long {self.m('clock_index')} = "
               f"static_cast<long long>({_number(clock_index)});"]
              if self.continuous else []),
            *self.protection_members(),
            f"bool {self.m('breaker')} = ({connected}) && !{self.m('tripped')};",
            f"bool {self.m('gates')} = {gates};",
        ]

    def _clock_time(self) -> str:
        """A continuous unit's next own protection/measurement instant."""
        clock = self.model.runtime.object(self.unit.clock)
        return _number(clock.at(_Expression(self.m("clock_index"), "real")))

    def _clock_lines(self, *lines: str) -> list[str]:
        """Run a continuous unit's sampled work only when its own clock is due."""
        return [f"if (std::abs(t - {self._clock_time()}) < time_eps) {{",
                f"    ++{self.m('clock_index')};", *("    " + line for line in lines), "}"]

    def initial_connection(self) -> str:
        """The initial command, with past event writes taking their normal precedence."""
        path = f"units.{self.name}.connected"
        if any(path in change.connections and change.t <= self.p.simulation.initial.t + TIME_EPS
               for change in self.p.changes):
            return _literal(self.unit._initially_connected)
        return self.model.runtime.value(path, self.unit._initially_connected)

    def initial_run(self) -> str:
        if self.ctrl is None:
            return f"({self.initial_connection()}) && !{self.m('tripped')}"
        if (f"units.{self.name}.connected" not in self.model.runtime.by_path
                or f"{self.name}.ctrl.startup.run" in self.p.simulation.initial.states):
            return _literal(self.ctrl.startup.run)
        return f"({self.initial_connection()}) && !{self.m('tripped')}"

    def protection_state(self, local: str) -> str | None:
        if local == "tripped":
            return self.m("tripped")
        if local == "fault":
            return self.m("fault")
        if local.startswith("prot."):
            return self.m("prot_" + local[5:])
        return None

    def _pending_trip_lines(self) -> list[str]:
        return [
            f"const bool tripped_now = {self.m('sampled_trip_due')};",
            f"if (tripped_now) {{ {self.m('sampled_trip_due')} = false; "
            f"apply_trip_{self.tag}(t); }}",
        ]

    @cached_property
    def _terminal_lines(self) -> list[str]:
        """Apply the generated equivalent of ``Unit._update_terminal`` to the filter branch."""
        branch = self.unit.branch_f
        if branch is None:
            return []
        return self.model.breaker_lines(
            branch, f"!({self.m('breaker')} && {self.m('gates')} && !{self.m('tripped')})")

    def actuate_method(self) -> str:
        """Apply a sampled trip for a continuous converter."""
        return f'''bool actuate_{self.tag}(double t) {{
    if (!{self.m('sampled_trip_due')}) return false;
    {self.m('sampled_trip_due')} = false;
    apply_trip_{self.tag}(t);
    return true;
}}'''

    def protection_members(self) -> list[str]:
        protection = self.protection
        stats = protection.stats

        def observed(value: Any) -> str:
            return _number(math.nan if value is None else value)

        return [
            f"bool {self.m('sampled_trip_due')} = false;",
            *(f"double {self.m(name)} = {observed(getattr(stats, name))};" for name in self._FIRST_TIMES),
            f"double {self.m('rocof_max')} = {_number(stats.rocof_max)};",
            f"double {self.m('terminal_voltage_min')} = "
            f"{observed(stats.terminal_voltage_min_pu)};",
            f"double {self.m('terminal_voltage_max')} = "
            f"{observed(stats.terminal_voltage_max_pu)};",
            *([f"MovingWindow<{protection._rocof_count}> {self.m('rocof_window')};"]
              if self._observes_rocof() else []),
            *self.alarm_members(),
        ]

    def alarm_members(self) -> list[str]:
        return [f"std::vector<std::string> {self.m('alarms')}"
                "{" + ", ".join(_cpp_string(value) for value in self.protection.stats.alarms) + "};"]

    def _trip_body(self) -> list[str]:
        link = self.model._equation_attributes(self.unit.dclink)["tripped"].code
        # Unit._shutdown: the controller takes the ordinary stop command, then the power stage opens.
        lines = (self._controller_command_lines(False, 0.0) if self.ctrl is not None else []) + [
                 f"{self.m('gates')} = false;",
                 f"{self.m('breaker')} = false;"]
        if self.unit.branch_f is not None:
            lines += self._terminal_lines
        elif not self.unit.continuous:
            lines.append(f"{self._hold()} = {_literal(self.unit.bridge.topology.zero)};")
        lines.append(f"{link} = true;")
        return lines

    def protection_method(self, *, sampled_only: bool = False) -> str:
        """Fast and sampled protection, plus the one physical trip action."""
        cfg = self.cfg.protection
        period = self.protection.T
        has_frequency = self._observes_rocof()

        def enabled(name: str, item: Any) -> str:
            return self.model.runtime.value(
                f"units.{self.name}.protection.{name}.enable", item.enable
            )

        def limit(item: Any, field: str) -> str:
            value = getattr(item, field)
            return _number(0.0 if value is None else value)

        def first(name: str) -> str:
            return self.m(name + "_first_t")

        def timed(item: Any, condition: str, name: str, alarm: str, timer: str,
                  cause: str) -> list[str]:
            active = enabled(name, item)
            if active == "false":
                return []
            condition = f"({active}) && ({condition})"
            return [
                f"if ({condition}) {{",
                f"    if (!std::isfinite({first(name)})) {first(name)} = t;",
                f"    alarm_{self.tag}({_cpp_string(alarm)});",
                f"    {self.m('prot_' + timer)} += {_number(period)};",
                "} else {",
                f"    {self.m('prot_' + timer)} = 0.0;",
                "}",
                f"if ({condition} && {self.m('prot_' + timer)} >= {_number(cfg.hold)}) {{",
                f"    latch_{self.tag}(t, {_cpp_string(cause)});",
                f"    {self.m('sampled_trip_due')} = true;",
                "    return true;",
                "}",
            ]

        sampled: list[str] = [
            f"bool sampled_protect_{self.tag}(double t, double terminal_voltage, "
            "double freq_dev, double vdc_error, bool startup_complete) {",
        ]
        if has_frequency:
            sampled += [
                f"    if (!{self.m('tripped')}) {{",
                f"        const bool had_old = {self.m('rocof_window')}.count == {self.protection._rocof_count};",
                f"        const double old = {self.m('rocof_window')}.push(freq_dev);",
                "        if (had_old) {",
                f"            const double rocof = (freq_dev - old) / {_number(self.protection._rocof_window)};",
                f"            {self.m('rocof_max')} = std::max({self.m('rocof_max')}, std::abs(rocof));",
                f"            if ({enabled('rocof', cfg.rocof)} && std::abs(rocof) >= {limit(cfg.rocof, 'limit')} && startup_complete) {{",
                f"                if (!std::isfinite({first('rocof')})) {first('rocof')} = t;",
                f"                alarm_{self.tag}(\"ROCOF\");",
                "            }",
                "        }",
                "    }",
            ]
        sampled.append(f"    if ({self.m('tripped')} || !startup_complete) return false;")
        if enabled("rms_current", cfg.rms_current) != "false":
            channel = unit_type(self.cfg.type).current_channel
            rms = f"({self._rms_value(channel)} / {_number(self.protection.i_base)})"
            sampled += ["    " + line for line in timed(
                cfg.rms_current,
                f"std::isfinite({rms}) && {rms} > {limit(cfg.rms_current, 'limit_pu')}",
                "rms_current", "RMS_OVERCURRENT", "hold_rms", "rms_current")]
        sampled += ["    " + line for line in timed(
            cfg.dc_voltage,
            f"std::abs(vdc_error) >= {limit(cfg.dc_voltage, 'limit_pu')}",
            "dc_voltage", "VDC_BAND", "hold_vdc", "vdc")]
        sampled += ["    " + line for line in timed(
            cfg.frequency,
            f"std::abs(freq_dev) >= {limit(cfg.frequency, 'limit')}",
            "frequency", "FREQ_BAND", "hold_freq", "freq")]
        sampled += [
            f"    {self.m('terminal_voltage_min')} = "
            f"std::isfinite({self.m('terminal_voltage_min')}) ? "
            f"std::min({self.m('terminal_voltage_min')}, terminal_voltage) : terminal_voltage;",
            f"    {self.m('terminal_voltage_max')} = "
            f"std::isfinite({self.m('terminal_voltage_max')}) ? "
            f"std::max({self.m('terminal_voltage_max')}, terminal_voltage) : terminal_voltage;",
        ]
        sampled += ["    " + line for line in timed(
            cfg.undervoltage,
            f"terminal_voltage <= {limit(cfg.undervoltage, 'limit_pu')}",
            "undervoltage", "VOLTAGE_UNDER", "hold_uv", "voltage_uv")]
        sampled += ["    " + line for line in timed(
            cfg.overvoltage,
            f"terminal_voltage >= {limit(cfg.overvoltage, 'limit_pu')}",
            "overvoltage", "VOLTAGE_OVER", "hold_ov", "voltage_ov")]
        sampled += ["    return false;", "}"]

        apply = [f"void apply_trip_{self.tag}(double t) {{",
                 *["    " + line for line in self._trip_body()], "}"]
        sections = [self._protection_helpers(), apply, sampled]
        if not sampled_only:
            current = self.model.observation(self.name + ".i_c")
            current_width = len(self.unit._protection_currents())
            fast = [f"bool protect_{self.tag}(double t) {{"]
            if self.unit.continuous:
                fast.append(f"    if (std::abs(t - {self._clock_time()}) >= time_eps) return false;")
            else:
                fast += [
                    f"    const bool edge = std::abs({self.m('next_switch')} - t) < time_eps || std::abs({self.m('load_end')} - t) < time_eps;",
                    "    if (!edge) return false;",
                ]
            if current_width == 3:
                fast += [
                    f"    const auto current = phases({current});",
                    "    const double peak_current = std::max({std::abs(current[0]), "
                    "std::abs(current[1]), std::abs(current[2])});",
                ]
            else:
                fast.append(f"    const double peak_current = std::abs({current});")
            fast += [
                f"    const double peak = peak_current / {_number(self.protection.i_base)};",
                f"    if (std::isfinite(peak)) {self.m('max_current')} = std::max({self.m('max_current')}, peak);",
                f"    if ({self.m('tripped')} || !{enabled('overcurrent', cfg.overcurrent)} || !(peak > {limit(cfg.overcurrent, 'limit_pu')})) return false;",
                f"    if (!std::isfinite({first('overcurrent')})) {first('overcurrent')} = t;",
                f"    alarm_{self.tag}(\"OVERCURRENT\");",
                f"    latch_{self.tag}(t, \"overcurrent\", true);",
                f"    apply_trip_{self.tag}(t);",
                "    return true;",
                "}",
            ]
            sections.append(fast)
        return "\n\n".join("\n".join(section) for section in sections)

    def _protection_helpers(self) -> list[str]:
        return [
            f"void alarm_{self.tag}(std::string_view value) {{",
            f"    if (std::find({self.m('alarms')}.begin(), {self.m('alarms')}.end(), value) == {self.m('alarms')}.end())",
            f"        {self.m('alarms')}.emplace_back(value);",
            "}",
            f"bool latch_{self.tag}(double t, std::string_view cause, bool fault = false) {{",
            f"    if (fault) {self.m('fault')} = true;",
            f"    if ({self.m('tripped')}) return false;",
            f"    {self.m('tripped')} = true;",
            f"    {self.m('trip_time')} = t;",
            f"    {self.m('trip_cause')} = cause;",
            "    std::string alarm = \"TRIP_\";",
            "    for (const char c : cause) alarm += static_cast<char>(std::toupper(static_cast<unsigned char>(c)));",
            f"    alarm_{self.tag}(alarm);",
            "    return true;",
            "}",
        ]

    def protection_summary(self, stream: str = "summary") -> list[str]:
        """C++ statements which append this unit's protection result to a JSON object."""
        lines = [
            f'{stream} << ",\\n  \\"{self.name}.tripped\\": " << ({self.m("tripped")} ? 1 : 0);',
            f'{stream} << ",\\n  \\"{self.name}.trip_time\\": "; if (std::isfinite({self.m("trip_time")})) {stream} << {self.m("trip_time")}; else {stream} << "null";',
            f'{stream} << ",\\n  \\"{self.name}.trip_cause\\": "; if ({self.m("trip_cause")}.empty()) {stream} << "null"; else {stream} << \'"\' << {self.m("trip_cause")} << \'"\';',
            f'{stream} << ",\\n  \\"{self.name}.max_current_pu\\": " << {self.m("max_current")};',
            f'{stream} << ",\\n  \\"{self.name}.rocof_max\\": " << {self.m("rocof_max")};',
        ]
        for name in self._FIRST_TIMES:
            value = self.m(name)
            lines.append(
                f'{stream} << ",\\n  \\"{self.name}.{name}\\": "; '
                f'if (std::isfinite({value})) {stream} << {value}; else {stream} << "null";'
            )
        for key, value in (
            ("terminal_voltage_min_pu", self.m("terminal_voltage_min")),
            ("terminal_voltage_max_pu", self.m("terminal_voltage_max")),
        ):
            lines.append(
                f'{stream} << ",\\n  \\"{self.name}.{key}\\": "; '
                f'if (std::isfinite({value})) {stream} << {value}; else {stream} << "null";'
            )
        lines += [
            f'{stream} << ",\\n  \\"{self.name}.alarms\\": [";',
            f'for (std::size_t i = 0; i < {self.m("alarms")}.size(); ++i) {{ if (i) {stream} << ", "; {stream} << \'"\' << {self.m("alarms")}[i] << \'"\'; }}',
            f'{stream} << "]";',
        ]
        return lines


class _ACControlGenerator(_ProtectionGenerator, _ControlGenerator):
    """Shared AC initialization and summaries for sampled and continuous control."""

    def _tracked_outputs(self):
        return [(self.m('theta'), self.graph.outputs['theta']),
                (self.m('omega'), self.graph.outputs['omega'])]

    def _frequency_deviation(self) -> str:
        return f"({self.m('omega')} - {_number(self.cfg.base.w0)}) / (2.0 * pi)"

    def _frame_log_lines(self, indent: str = "") -> list[str]:
        """Generate the optional frequency and relative-angle log fields in the declared schema."""
        names = self.ctrl.log_names()
        lines = []
        if "freq_dev" in names:
            lines.append(f"{indent}{self.m('log_freq_dev')} = {self._frequency_deviation()};")
        if "angle_rel" in names:
            lines.append(
                f"{indent}{self.m('log_angle_rel')} = std::remainder({self.m('theta')} - "
                f"{_number(self.cfg.base.w0)} * t, 2.0 * pi);"
            )
        return lines

    def _mode_log_lines(self, indent: str) -> list[str]:
        """Generate the control-family-specific suffix of the AC controller log."""
        sources = self.ctrl.mode_log_sources()
        lines = []
        for name in self.ctrl.log_names():
            if name not in sources and name not in {"id_ref_pu", "p_pu", "q_pu"}:
                continue
            value = self.source(sources[name]) if name in sources else "0.0"
            if name == "p_ref_pu":
                value = f"{self.m('startup_value')} * {value}"
            lines.append(f"{indent}{self.m('log_' + name)} = {value};")
        return lines

    def controller_summary(self, stream: str = "summary") -> list[str]:
        name = self.name
        if self.unit.continuous:
            lines = [
                f'{stream} << ",\\n  \\"{name}.modulation_saturation_fraction\\": null,'
                f'\\n  \\"{name}.modulation_saturation_first_t\\": null";'
            ]
        else:
            lines = [
                f'{stream} << ",\\n  \\"{name}.modulation_saturation_fraction\\": " << '
                f'(static_cast<double>({self.m("mod_saturated")}) / '
                f'std::max<std::size_t>(1, {self.m("mod_updates")}));',
                f'{stream} << ",\\n  \\"{name}.modulation_saturation_first_t\\": "; '
                f'if (std::isfinite({self.m("mod_first_t")})) '
                f'{stream} << {self.m("mod_first_t")}; else {stream} << "null";',
            ]
        loop_name = self.ctrl._dc
        if loop_name is not None:
            checks = self.node(loop_name, "n_updates")
            exceeded = self.node(loop_name, "n_limit_exceeded")
            first = self.node(loop_name, "first_limit_t")
            lines += [
                f'{stream} << ",\\n  \\"{name}.id_ref_limit_fraction\\": " << '
                f'(static_cast<double>({exceeded}) / std::max<std::size_t>(1, {checks}));',
                f'{stream} << ",\\n  \\"{name}.id_ref_limit_first_t\\": "; '
                f'if (std::isfinite({first})) {stream} << {first}; else {stream} << "null";',
            ]
        sync_node = self.graph.nodes.get(self.ctrl._sync)
        if sync_node is not None:
            lines.append(
                f'{stream} << ",\\n  \\"{name}.law\\": \\"{sync_node.type}\\"";'
            )
        return lines


class _ContinuousUnitGenerator(_ACControlGenerator):
    """Lower an ideal averaged controller into the plant RHS without a sampled/PWM path."""

    def __init__(self, name: str, unit: Any, model: _ModelGenerator) -> None:
        super().__init__(name, unit, model, "c")
        self.continuous = True

    def declarations(self) -> list[str]:
        return [f"Complex {self.m('meas_u_g')}{{}};", f"Complex {self.m('meas_i_c')}{{}};",
                f"double {self.m('meas_u_dc')}{{}};", f"double {self.m('startup_value')}{{}};",
                *super().declarations()]

    def members(self) -> list[str]:
        startup = self.ctrl.startup
        lines = [
            *self.unit_members(),
            *self._flow_values(members=True),
            *self._loop_members(),
            f"bool {self.m('startup_run')} = {self.initial_run()};",
            f"double {self.m('startup_ramp')} = {_number(startup.ramp)};",
            f"double {self.m('startup_start')} = {_number(startup.start)};",
            f"bool {self.m('track_due')} = false;",
            f"double {self.m('theta')} = {_number(self.ctrl.theta)};",
            f"double {self.m('omega')} = {_number(self.ctrl.omega)};",
            f"Complex {self.m('u_cmd')} = {_complex(self.ctrl.u_cmd)};",
            *[f"double {self.m('log_' + key)} = std::numeric_limits<double>::quiet_NaN();"
              for key in self.ctrl.log_names()],
        ]
        lines += self._adc_members()
        return lines

    def limit_observation(self) -> list[str]:
        """Observe ideal-controller limits once per output snapshot, outside the RHS."""
        lines: list[str] = []
        for loop_name, (_path, alarm, _node) in self.ctrl._flow_limits.items():
            checks = self.node(loop_name, "n_updates")
            exceeded = self.node(loop_name, "n_limit_exceeded")
            first = self.node(loop_name, "first_limit_t")
            active = self.node(loop_name, "limit_exceeded")
            lines += [
                f"++{checks};",
                f"if ({active}) {{",
                f"    ++{exceeded};",
                f"    if (!std::isfinite({first})) {first} = t;",
                f"    alarm_{self.tag}({_cpp_string(alarm)});",
                "}",
            ]
        return lines

    def output_lines(self) -> list[str]:
        lines: list[str] = [
            f"{self.m('meas_u_g')} = {self.model.value(self.ctrl.input, 'u_g')} / {_number(self.cfg.base.v_phase_peak)};",
            f"{self.m('meas_i_c')} = {self.model.value(self.ctrl.input, 'i_c')} / {_number(self.cfg.base.i_phase_peak)};",
            f"{self.m('meas_u_dc')} = {self.model.value(self.ctrl.input, 'u_dc')} / {_number(self.cfg.dc_base.v)};",
            self._startup_value_line(),
        ]
        lines += self._flow_lines()
        theta = self.source(self.graph.outputs["theta"])
        omega = self.source(self.graph.outputs["omega"])
        command = self.source(self.graph.outputs["u_dq"])
        q = self.model.value(self.ctrl.output, "q")
        lines += [
            f"{self.m('theta')} = {theta};",
            f"{self.m('omega')} = {omega};",
            f"{self.m('u_cmd')} = {command};",
            f"if ({self.m('startup_run')} && {self.model.value(self.ctrl.input, 'u_dc')} != 0.0) {{",
            f"    {q} = {command} * Complex{{std::cos({theta}), std::sin({theta})}} * "
            f"{_number(self.cfg.base.v_phase_peak)} / {self.model.value(self.ctrl.input, 'u_dc')};",
            "} else {",
            f"    {q} = Complex{{0.0, 0.0}};",
            "}",
        ]
        lines += self._log_lines()
        return lines

    def _log_lines(self) -> list[str]:
        frame = self.source(self.ctrl._frame_path)
        current = f"({self.m('meas_i_c')} * Complex{{std::cos({frame}), -std::sin({frame})}})"
        voltage = f"({self.m('meas_u_g')} * Complex{{std::cos({frame}), -std::sin({frame})}})"
        log_i, log_v = self.m("log_i_value"), self.m("log_v_value")
        lines = [f"const Complex {log_i} = {current};", f"const Complex {log_v} = {voltage};",
                 f"{self.m('log_id_pu')} = std::real({log_i});", f"{self.m('log_iq_pu')} = std::imag({log_i});",
                 f"{self.m('log_vd_pu')} = std::real({log_v});", f"{self.m('log_vq_pu')} = std::imag({log_v});",
                 f"{self.m('log_vac_pu')} = std::abs({log_v});", f"{self.m('log_vdc_pu')} = {self.m('meas_u_dc')};",
                 f"{self.m('log_in_service')} = {self.m('startup_run')} ? 1.0 : 0.0;"]
        lines += self._frame_log_lines()
        lines += self._mode_log_lines("")
        return lines

    def command_lines(self, on: bool, ramp: float) -> list[str]:
        effective = self._effective_command(on)
        lines = [
            (f"{self.m('track_due')} = {effective} && "
             f"!({self.m('breaker')} && {self.m('gates')} && !{self.m('tripped')});")
            if on else f"{self.m('track_due')} = false;"
        ]
        lines += self._controller_command_lines(on, ramp)
        lines += [
            f"{self.m('breaker')} = {effective};",
            f"{self.m('gates')} = {effective};",
        ]
        lines += self._terminal_lines
        return lines

    def sense_method(self) -> str:
        if self.cfg.meas.sources:
            observed, dc = self._adc_reading("u_g"), self._adc_reading("u_dc")
        else:
            observed = self.model.observation(self.name + ".u_g")
            dc = self.model.observation(self.name + ".u_dc")
        lines = [f"bool sense_{self.tag}(double t) {{",
                 "    bool changed = false;",
                 f"    if ({self.m('track_due')}) {{"]
        lines += [f"        track_{self.tag}();", "        changed = true;"]
        lines += [f"        {self.m('track_due')} = false;", "    }"]
        lines += ["    " + line for line in self._clock_lines(
            *self._rms_sample_lines(),
            f"sampled_protect_{self.tag}(t, std::abs({observed}) / {_number(self.cfg.base.v_phase_peak)},",
            f"    {self._frequency_deviation()},",
            f"    {dc} / {_number(self.cfg.dc_base.v)} - {self._reference('vdc_ref_pu', 1.0)},",
            f"    {self._startup_complete()});")]
        lines += ["    return changed;", "}"]
        return "\n".join(lines)

class _UnitGenerator(_ACControlGenerator):
    """Lower one sampled controller/PWM unit to allocation-free specialised methods."""

    def __init__(self, name: str, unit: Any, model: _ModelGenerator) -> None:
        super().__init__(name, unit, model, "u")
        self.continuous = False
        self.bridge = model.runtime.object(unit.bridge)
        self.topology = self.bridge.topology

    def members(self) -> list[str]:
        ctrl, stage = self.ctrl, self.ctrl.stage
        first = math.nan if stage is None or stage.first_saturation_t is None else stage.first_saturation_t
        return [
            f"double {self.m('theta')} = {_number(ctrl.theta)};",
            f"double {self.m('omega')} = {_number(ctrl.omega)};",
            f"double {self.m('last_m_max')} = 0.0;",
            f"bool {self.m('command_saturated')} = false;",
            f"std::size_t {self.m('mod_updates')} = {0 if stage is None else stage.n_updates};",
            f"std::size_t {self.m('mod_saturated')} = {0 if stage is None else stage.n_saturated};",
            f"double {self.m('mod_first_t')} = {_number(first)};",
            *super().members(),
        ]

    def state_expression(self, part: Any, local: str) -> str:
        return super().state_expression(part, local)

    def controller_method(self) -> str:
        lines = [f"void controller_{self.tag}(double t) {{"]
        lines += ["    " + line for line in self._sampled_measurement_lines()]
        lines += ["    " + line for line in self._sampled_loop_lines()]
        lines += ["    " + line for line in self._sampled_vsc_command_lines()]
        lines += self._modulation_lines(indent="    ")
        lines += self._dead_time_compensation_lines(self.m("pending_d"), "    ")
        lines += self._log_lines("    ")
        lines += ["    " + line for line in self._rms_sample_lines()]
        lines += [f"    sampled_protect_{self.tag}(t, std::abs(meas_u_g),",
                  f"        {self._frequency_deviation()},",
                  f"        meas_u_dc - {self._reference('vdc_ref_pu', 1.0)}, {self.m('startup_complete')});",
                  f"    {self.m('pending_on')} = {self.m('startup_run')};",
                  f"    {self.m('pending_valid')} = true;",
                  "}"]
        return "\n".join(lines)

    def _log_lines(self, indent: str) -> list[str]:
        frame = self.source(self.ctrl._frame_path)
        current = f"(meas_i_c * Complex{{std::cos({frame}), -std::sin({frame})}})"
        voltage = f"(meas_u_g * Complex{{std::cos({frame}), -std::sin({frame})}})"
        lines = [f"{indent}const Complex log_i = {current};",
                 f"{indent}const Complex log_v = {voltage};",
                 f"{indent}{self.m('log_id_pu')} = std::real(log_i);",
                 f"{indent}{self.m('log_iq_pu')} = std::imag(log_i);",
                 f"{indent}{self.m('log_vd_pu')} = std::real(log_v);",
                 f"{indent}{self.m('log_vq_pu')} = std::imag(log_v);",
                 f"{indent}{self.m('log_vac_pu')} = std::abs(log_v);",
                 f"{indent}{self.m('log_vdc_pu')} = meas_u_dc;",
                 f"{indent}{self.m('log_m_max')} = {self.m('last_m_max')};",
                 f"{indent}{self.m('log_in_service')} = {self.m('startup_run')} ? 1.0 : 0.0;"]
        # VSCController._raw_log: the latest ADC reading wherever it differs from the control value.
        names, nan = self.ctrl.log_names(), "std::numeric_limits<double>::quiet_NaN()"
        lines += self._frame_log_lines(indent)
        bases = {"u_g": self.cfg.base.v_phase_peak, "i_c": self.cfg.base.i_phase_peak}
        if "vd_raw_pu" in names:
            differs = " || ".join(f"{self._adc_reading(c)} != {self._adc_value(c)}" for c in bases)
            lines.append(f"{indent}const bool raw_differs = {differs};")
            for key, channel, part in (("vd", "u_g", "real"), ("vq", "u_g", "imag"),
                                       ("id", "i_c", "real"), ("iq", "i_c", "imag")):
                lines.append(f"{indent}{self.m(f'log_{key}_raw_pu')} = raw_differs ? std::{part}("
                             f"{self._adc_reading(channel)} * Complex{{std::cos({frame}), "
                             f"-std::sin({frame})}}) / {_number(bases[channel])} : {nan};")
        if "vdc_raw_pu" in names:
            reading = self._adc_reading("u_dc")
            lines.append(f"{indent}{self.m('log_vdc_raw_pu')} = {reading} != {self._adc_value('u_dc')} ? "
                         f"{reading} / {_number(self.cfg.dc_base.v)} : {nan};")
        lines += self._mode_log_lines(indent)
        lines += [
            f"{indent}{self.m('log_' + name)} = {self.source(name)};"
            for name in self.graph.observation_names
        ]
        return lines

    def _modulation_lines(self, indent: str) -> list[str]:
        terminal = self.ctrl._terminal
        node = self.graph.nodes[terminal]
        duties = [self.source(self.graph.outputs[name]) for name in ("d_a", "d_b", "d_c")]
        modulation = [f"(2.0 * {duty} - 1.0)" for duty in duties]
        diagnostics = node.terminal_diagnostic_fields
        peak = (self.node(terminal, diagnostics[0]) if diagnostics is not None else
                f"std::max({{{', '.join(f'std::abs({value})' for value in modulation)}}})")
        saturated = self.node(terminal, diagnostics[1]) if diagnostics is not None else "false"
        due = self._sampled_due(terminal)
        lines = [
                  f"{indent}{self.m('last_m_max')} = {peak};",
                  f"{indent}if ({self.m('startup_run')} && ({due})) {{",
                  f"{indent}    ++{self.m('mod_updates')};",
                  f"{indent}    if ({self.m('command_saturated')} || ({saturated})) {{ ++{self.m('mod_saturated')}; if (!std::isfinite({self.m('mod_first_t')})) {self.m('mod_first_t')} = t; }}",
                  f"{indent}}}",
                  *[f"{indent}{self.m('pending_d')}[{index}] = {duty};"
                    for index, duty in enumerate(duties)]]
        lines += [f"{indent}{self.m('pending_d')}[{index}] = {self.source(self.graph.outputs[name])};"
                  for index, name in enumerate(self.bridge.register_names[3:], 3)]
        return lines

    def command_lines(self, on: bool, ramp: float) -> list[str]:
        effective = self._effective_command(on)
        lines = [f"{self.m('breaker')} = {effective};"]
        lines += self._controller_command_lines(on, ramp)
        lines += self._terminal_lines
        return lines

class _ElectricalUnitGenerator(_ProtectionGenerator, _ControlGenerator):
    """Unit lifecycle and owned ADC timing, independent of a control graph."""

    continuous = True

    def __init__(self, name, unit, model):
        super().__init__(name, unit, model, "u")
        self.bridge = model.runtime.object(unit.bridge)
        self.topology = self.bridge.topology

    def members(self):
        return [*self.unit_members(), *self._adc_members()]

    def state_expression(self, _part: Any, local: str) -> str:
        protected = self.protection_state(local)
        if protected is not None:
            return protected
        expression = self._adc_state_expression(local)
        if expression is not None:
            return expression
        raise KeyError(local)

    def sense_method(self):
        lines = [f"bool sense_{self.tag}(double t) {{",
                 *("    " + line for line in self._adc_sense_lines())]
        voltage = self.model.observation(self.name + ".u_g")
        dc = self.model.observation(self.name + ".u_dc")
        lines += ["    " + line for line in self._clock_lines(
            f"sampled_protect_{self.tag}(t, std::abs({voltage}) / {_number(self.cfg.dc_base.v)}, "
            f"0.0, {dc} / {_number(self.cfg.dc_base.v)} - 1.0, true);")]
        lines += ["    return false;", "}"]
        return "\n".join(lines)

    def actuate_method(self):
        lines = [f"bool actuate_{self.tag}(double t) {{", *self._pending_trip_lines()]
        adc = self.adc
        if adc is not None and adc.clocked:
            index = _Expression(self.m("adc_clock_index"), "real")
            conversion = adc.sampling_clock.at(index - 1)  # the conversion taken by sense
            lines += [f"const bool adc_due = std::abs(t - {_number(conversion)}) < time_eps;",
                      *self._adc_actuate_lines("adc_due", _number(adc.sampling_clock.at(index)))]
        return "\n".join([*lines, "return tripped_now;", "}"])

    def command_lines(self, on, ramp, t="t"):
        effective = self._effective_command(on)
        return [f"{self.m('breaker')} = {effective};", f"{self.m('gates')} = {effective};",
                *self._terminal_lines]


class _GraphUnitGenerator(_ElectricalUnitGenerator):
    """Lower a graph-controlled unit through its public control and bridge ports.

    The unit adapter supplies measured ports, registered control loops supply their equations and
    state, and the bridge topology supplies its duty-register width and switching-state encoding.
    """

    def __init__(self, name: str, unit: Any, model: _ModelGenerator) -> None:
        super().__init__(name, unit, model)
        self.continuous = unit.continuous
        self._control_inputs = model.unit_control_inputs(unit)
        graph_inputs = {path for path in self.graph.interface.inputs if path.startswith("meas.")}
        if set(self._control_inputs) != graph_inputs:
            raise TypeError(
                f"C++ export: {name}.control_inputs() exposes "
                f"{sorted(self._control_inputs)}, expected {sorted(graph_inputs)}"
            )
        if self.continuous:
            # Equations must read the controller's wired inputs at its scheduled ODE stage.
            # Physical-port observations are read only after the complete model is synchronized.
            controller = model._equation_clone(self.ctrl)
            controller._last_measurement = copy.copy(self.ctrl._last_measurement)

            def read():
                measurement = controller._flow_measurement()
                return {path: getattr(measurement, path.partition(".")[2])
                        for path in self._control_inputs}

            self._flow_inputs = model._trace(read)

    def declarations(self) -> list[str]:
        return [*(f"{_CPP_TYPES[value.kind]} {self.m(self._measurement_name(path))}{{}};"
                  for path, value in self._control_inputs.items()), *super().declarations()]

    def _log_lines(self) -> list[str]:
        sources = self.ctrl.log_sources()
        return [f"{self.m('log_' + key)} = {self.source(sources[key])};"
                for key in self.ctrl.log_names()
                if not (self.continuous and sources[key].startswith("meas."))]

    def log_observation_lines(self) -> list[str]:
        # An open-loop controller may run before its unused measurement inputs are wired.
        # Read those logs from final model observations, not from its early output evaluation.
        return [
            f"{self.m('log_' + key)} = {self.model.observation(self.name + '.ctrl.' + source)};"
            for key, source in self.ctrl.log_sources().items()
            if source.startswith("meas.")
        ]

    def output_lines(self) -> list[str]:
        lines = [f"{self.m(self._measurement_name(path))} = {value.code};"
                 for path, value in self._flow_inputs.items()]
        lines.append(self._startup_value_line())
        lines += self._flow_lines()
        outputs = tuple(self.graph.interface.outputs)
        if len(outputs) != 1:
            raise TypeError(
                f"C++ export: a port-driven bridge controller needs one output, got {outputs}"
            )
        command = _Expression(self.source(outputs[0]), "real")
        state = self.model._trace(lambda: self.topology.state_from_duty(command))
        q = self.model.value(self.ctrl.output, "q")
        lines.append(
            f"{q} = {self.m('startup_run')} ? {state.code} : {_literal(self.topology.zero)};"
        )
        lines += self._log_lines()
        return lines

    def _command_registers(self) -> tuple[_Expression, ...]:
        output = SimpleNamespace(commands={
            port: _Expression(
                self.source(port),
                "complex" if self.graph.interface.outputs[port].complex_value else "real",
            )
            for port in self.graph.outputs
        })
        return tuple(_Expression.of(value) for value in self.bridge.command_registers(output))

    def _frequency_deviation(self) -> str:
        omega = self.graph.outputs.get("omega")
        return ("0.0" if omega is None else
                f"({self.source(omega)} - {_number(self.cfg.base.w0)}) / (2.0 * pi)")

    def controller_method(self) -> str:
        dc = self.model.observation(self.name + ".u_dc")
        lines = [f"void controller_{self.tag}(double t) {{"]
        lines += ["    " + line for line in self._rms_sample_lines()]
        lines += ["    " + line for line in self._sampled_measurement_lines()]
        lines += ["    " + line for line in self._sampled_loop_lines()]
        for index, duty in enumerate(self._command_registers()):
            lines.append(f"    {self.m('pending_d')}[{index}] = {duty.code};")
        lines += self._dead_time_compensation_lines(self.m("pending_d"), "    ")
        lines += ["    " + line for line in self._log_lines()]
        lines += [
            f"    sampled_protect_{self.tag}(t, "
            f"std::abs({self._measurement_name('meas.voltage')}) / "
            f"{_number(self.cfg.dc_base.v)}, {self._frequency_deviation()}, "
            f"{dc} / "
            f"{_number(self.cfg.dc_base.v)} - 1.0, {self.m('startup_complete')});",
            f"    {self.m('pending_on')} = {self.m('startup_run')};",
            f"    {self.m('pending_valid')} = true;",
            "}",
        ]
        return "\n".join(lines)

    members = _ControlGenerator.members  # not the controller-less members
    state_expression = _ControlGenerator.state_expression  # not the controller-less mapping

    def command_lines(self, on: bool, ramp: float, t: str = "t") -> list[str]:
        effective = self._effective_command(on)
        lines = [f"{self.m('breaker')} = {effective};"]
        lines += self._controller_command_lines(on, ramp, t)
        if self.continuous:
            lines.append(f"{self.m('gates')} = {effective};")
        else:
            active = f"{self.m('active')}[{self.width}] != 0.0"
            lines.append(
                f"{self.m('gates')} = {self._stage_condition(active)};"
            )
            if self.unit.branch_f is None:
                lines.append(
                    f"if (!{self.m('gates')}) "
                    f"{self._hold()} = {_literal(self.topology.zero)};"
                )
        return lines + self._terminal_lines

    def sense_method(self) -> str:
        voltage = self.model.observation(self.name + ".ctrl.meas.voltage")
        dc = self.model.observation(self.name + ".u_dc")
        lines = self._clock_lines(
            *self._rms_sample_lines(),
            f"sampled_protect_{self.tag}(t, std::abs({voltage}) / {_number(self.cfg.dc_base.v)},",
            f"    0.0, {dc} / {_number(self.cfg.dc_base.v)} - 1.0,",
            f"    {self._startup_complete()});")
        return "\n".join([f"bool sense_{self.tag}(double t) {{",
                          *("    " + line for line in lines), "    return false;", "}"])

def _controller_implementation(controller: Any, *operations: str) -> type:
    """Check the execution callbacks replaced by a native target and their dependencies."""
    # These are the existing host execution callbacks replaced by native code. Follow their
    # implementation dependencies; metadata readers invoked during export remain ordinary Python.
    operations = operations or ("__call__", "command", "track", "retune", "set_logging",
                                "set_outputs", "rhs", "continuous_log", "observe_limits", "summary")
    for implementation in (GraphController, VSCController):
        if _uses_implementation(controller, implementation, *operations):
            return implementation
    raise TypeError(
        f"C++ export: controller {type(controller).__name__!r} has no generator"
    )


def _make_unit_generator(name: str, unit: Any, model: _ModelGenerator) -> Any:
    """Select an optimized controller lowering or the public-port graph lowering."""
    if unit.ctrl is None:
        return _ElectricalUnitGenerator(name, unit, model)
    if _controller_implementation(unit.ctrl) is GraphController:
        return _GraphUnitGenerator(name, unit, model)
    return (_ContinuousUnitGenerator(name, unit, model) if unit.continuous
            else _UnitGenerator(name, unit, model))


class _CppGenerator:
    """Generate a straight-line C++ model for one assembled simulation."""

    def __init__(self, simulation: Any, name: str, variables: tuple[str, ...],
                 initializations=(), *, exclude=()) -> None:
        self.simulation = simulation
        self.p = simulation.p
        self.system = simulation.system
        if self.system.transition_bindings:
            raise ConfigError(
                "C++ export does not yet lower online switching-energy impulses"
            )
        self.model = self.system.model
        self.zoh_initial = {
            label: getattr(targets[0][0], targets[0][1])
            for label, targets in self.model._zoh_targets.items()
        }
        self.name = name
        internal = tuple(dict.fromkeys(
            path
            for change in self.p.changes
            for path in change.values
            if path not in change.connections
        ))
        self.runtime = _RuntimeParameters(
            self.p, variables, internal=internal, exclude=exclude
        )
        if self.runtime.tracked:
            from .syntax import validate

            restored = simulation._initial_values(simulation.p.simulation.initial.t)
            restored_parts = {
                id(group.part): {state.local_name: restored[state.name]
                                 for state in group.states if state.name in restored}
                for group in simulation._states._groups
            }
            self.runtime.checking_layout = False
            try:
                validate(self.runtime.p)
                for change in self.runtime.p.changes:
                    if change.params is not None:
                        validate(change.params)
                for original, factory, parameters in initializations:
                    token = _NETWORK_DECLARATION.set(
                        hasattr(original, "cfg")
                        and callable(getattr(type(original), "network", None))
                    )
                    try:
                        initialized = factory(self.runtime.construction_parameters(parameters))
                    finally:
                        _NETWORK_DECLARATION.reset(token)
                    # Parameterized factories obey the same named-state restoration contract
                    # as the live owners, including outputs derived from restored loop state.
                    if values := restored_parts.get(id(original)):
                        initialized.set_state(values)
                    self.runtime.pair(original, initialized)
            finally:
                self.runtime.checking_layout = True
        self.p = self.runtime.p

    def _initial_values(self, model):
        """Resolve the ordinary initial-state contract against parameterized source values."""
        if not self.runtime.tracked:
            return self.simulation._initial_values(self.p.simulation.initial.t)
        system = copy.copy(self.system)
        system.units = {}
        for name, unit in self.system.units.items():
            view = copy.copy(unit)
            view.cfg = self.runtime.copy(unit.cfg)
            system.units[name] = view
        system.sources = {}
        t0 = self.p.simulation.initial.t
        for name, source in self.system.sources.items():
            view = copy.copy(source)
            if ACVoltageSource.uses_standard_outputs(source.set_outputs):
                expression = model._source_equations(source, _number(t0))["voltage"]
            else:
                def read():
                    clone = model._equation_clone(source)
                    clone.set_outputs(_Expression(_number(t0), "real"))
                    return clone.output.voltage
                expression = model._trace(read)
            value = _InitializationExpression.make(
                expression, source.output.voltage, self.runtime
            )
            # The normal preset resolver asks the source for its value once. Its AOT source
            # adapter has already evaluated that same expression at the initial instant.
            view.set_outputs = lambda _t: None
            view.output = copy.copy(source.output)
            view.output.voltage = value
            system.sources[name] = view
        simulation = copy.copy(self.simulation)
        simulation.system, simulation.p = system, self.p
        return simulation._initial_values(t0)

    def _state_layout(self, model: _ModelGenerator,
                      generators: dict[str, _ControlGenerator]) -> tuple[list[str], list[str]]:
        """Public state-table columns and their fixed C++ value expressions."""
        columns: list[str] = []
        expressions: list[str] = []
        ode = {name: f"y[{index}]" for index, name in enumerate(self.model.state_labels())}
        equation_states = {}
        for subsystem in self.model.subsystems:
            if (id(subsystem) not in model.equation_bindings
                    or not callable(getattr(subsystem, "get_state", None))):
                continue
            states = model.named_equation_state(subsystem)
            equation_states[id(subsystem)] = states
            component = getattr(subsystem, "equation_owner", subsystem)
            if component is not subsystem:
                equation_states[id(component)] = states
        for group in self.simulation._states._groups:
            part = group.part
            for state in group.states:
                if part is self.model:
                    values = [ode[column] for column in state.columns]
                else:
                    statistics = next((item for item in generators.values()
                                       if part is item.unit.adc), None)
                    generator = next((item for item in generators.values()
                                      if part in (item.unit, item.unit.ctrl, item.unit.bridge,
                                                  item.unit.adc)), None)
                    state_record = getattr(part, "state", None)
                    if id(part) in equation_states:
                        value = model.solver_expression(equation_states[id(part)][state.local_name].code)
                    elif ((id(state_record), state.local_name) in model._discrete_fields):
                        value = model.value(state_record, state.local_name)
                    elif statistics is not None and state.local_name.startswith("rms_"):
                        value = statistics._rms_state(state.local_name)
                    elif generator is not None:
                        value = generator.state_expression(part, state.local_name)
                    elif not group.states:
                        continue
                    else:
                        owner = group.prefix or type(part).__name__
                        raise TypeError(
                            f"C++ export: state owner {owner!r} ({type(part).__name__}) "
                            "does not expose a generated state mapping"
                        )
                    if state.kind == "complex":
                        values = [f"std::real({value})", f"std::imag({value})"]
                    elif state.kind == "bool":
                        values = [f"({value} ? 1.0 : 0.0)"]
                    else:
                        values = [value]
                columns.extend(state.columns)
                expressions.extend(values)
        return columns, expressions

    def _actions(self, model: _ModelGenerator,
                 generators: dict[str, _ControlGenerator]) -> tuple[list[float], str]:
        """Lower checked file events through the shared runtime-parameter bindings."""
        t0 = self.p.simulation.initial.t
        actions = [action for action in self.simulation._actions() if action[0] > t0 + TIME_EPS]
        changes = {change.event: change for change in self.p.changes}
        consumers = dict(model.event_parameter_bindings)
        consumers.update({
            path: binding
            for generator in generators.values()
            for path, binding in generator.event_parameter_bindings().items()
        })
        cases: list[str] = []
        for index, (_at, _order, action) in enumerate(actions):
            action = changes[action.event]
            lines: list[str] = []
            for path in action.connections:
                section, _, target = path.removesuffix(".connected").partition(".")
                on = action.values[path]
                if section == "units":
                    generator = generators.get(target)
                    if generator is None:
                        raise TypeError(f"C++ export: connection variable {path!r} has no controller")
                    source_ramp = model.ramp_member_names(
                        generator.unit.dclink, generator.unit.dclink.current_profile
                    )
                    if source_ramp is not None:
                        start, duration, _law = source_ramp
                        lines += [f"{start} = t;", f"{duration} = {_number(action.ramp)};"]
                    lines += generator.command_lines(on, action.ramp)
                elif section == "sources":
                    branch = self.system.sources[target].branch
                    lines += model.breaker_lines(branch, "false" if on else "true")
                elif section == "branches":
                    branch = self.system.branches[target]
                    lines += model.breaker_lines(branch, "false" if on else "true")
                else:
                    element = self.system.named_elements[target]
                    breakers = getattr(element, "breakers", ())
                    if not breakers:
                        raise TypeError(f"C++ export: connection variable {path!r} has no static breaker")
                    lines += [
                        line
                        for branch in breakers
                        for line in model.breaker_lines(branch, "false" if on else "true")
                    ]
            changed: list[str] = []
            for path, value in action.values.items():
                if path in action.connections:
                    continue
                item = self.runtime.by_path.get(path)
                if item is None:
                    raise TypeError(
                        f"C++ export: event {action.event!r} writes unsupported variable {path!r}"
                    )
                write_parameter, member = consumers.get(path, (True, None))
                if write_parameter:
                    lines.append(f"parameters.{item.member} = {_literal(value)};")
                    if item.derived or isinstance(item.default, bool):
                        lines.append(f"parameters.given_{item.member} = true;")
                    changed.append(path)
                if member is not None:
                    lines.append(f"{member} = {_literal(value)};")
            lines.extend(self.runtime.refresh_assignments(changed))
            if changed and self.runtime.guards:
                lines.append("validate_parameters();")
            cases += [f"        case {index}:", *["            " + line for line in lines],
                      "            break;"]
        times = [item[0] for item in actions]
        return times, "\n".join(cases)

    def _signal_layout(self, model: _ModelGenerator,
                       generators: dict[str, _ControlGenerator]) -> tuple[list[str], list[str]]:
        """The exact public plant.csv schema and expressions used by Python's recorder."""
        from ..solver.simulation import _plant_output_row

        t = self.p.simulation.initial.t
        self.model.sync(t, self.model.get_initial_values())
        signal_values = self.system.signals(t)
        expressions = {}
        for key, value in signal_values.items():
            observed = model.observation(key)
            if isinstance(value, numbers.Complex) and not isinstance(value, numbers.Real):
                expressions.update((name, f"phases({observed})[{index}]")
                                   for index, name in enumerate(_signal_names(key, 3)))
            else:
                expressions[key] = observed
        control_names = {}
        for name, generator in generators.items():
            if generator.ctrl is None:
                continue
            control_names[name] = tuple(generator.ctrl.log_names())
            expressions.update((f"{name}.{key}", generator.m("log_" + key))
                               for key in control_names[name])
        schema = _plant_output_row(self.p, t, signal_values, {}, control_names)
        columns = [name for name in schema if name != "t"]
        return columns, [expressions[name] for name in columns]

    @staticmethod
    def _csv_header(names: list[str]) -> str:
        return _cpp_string("t" + "".join("," + name for name in names) + "\n")

    @staticmethod
    def _csv_values(stream: str, expressions: list[str], indent: str = "") -> str:
        lines = [f"{indent}{stream} << t;"]
        lines += [f"{indent}{stream} << ',' << ({expression});" for expression in expressions]
        lines.append(f"{indent}{stream} << '\\n';")
        return "\n".join(lines)

    def _energy_method(self, model: _ModelGenerator) -> tuple[str, list[str]]:
        """Lower the model's compiled energy audit to one fixed-size C++ sample."""
        if self.p.simulation.energy_check == "off":
            return "", []
        columns = []

        def audit():
            lines, names = self._energy_lines(model)
            columns.extend(names)
            return lines

        body = model.body(all_outputs=True, after_rhs=audit)
        return "\n".join(["auto energy_sample(double t) {", "    State dy{};",
                          *("    " + line for line in body), "}"]), columns

    def _circuit_boundaries(self, model):
        """Lower the same command-boundary reconciliation as System.reconcile_circuits."""
        members, body = [], []
        for circuit in self.system.circuits:
            if circuit.commutation_active or circuit._mixtures:
                # Continuous commutation and declared averaged mode families each own their
                # topology transitions; neither has one outer command mode to project here.
                continue

            with model._netlist_symbols(circuit):
                flags = tuple(model._switch_flag(switch)
                              for switch in circuit.netlist._switches)
            if all(flag is not None or isinstance(switch.closed(), bool)
                   for flag, switch in zip(flags, circuit.netlist._switches)):
                values = [flag for flag in flags if flag is not None]
            else:
                def commands():
                    with model._netlist_symbols(circuit):
                        return tuple(value for group in circuit._boundary_mode()
                                     for value in group if value is not None)

                values = [value for value in model._trace(commands)
                          if value.code not in {"true", "false"}]
            if not values:
                continue
            tag = "boundary_" + model.prefix[id(circuit)]
            members.append(f"bool {tag}_ready = false;")
            previous = [f"{tag}_{index}" for index in range(len(values))]
            members.extend(f"bool {name} = false;" for name in previous)
            current = [f"{name}_next" for name in previous]
            body.extend(f"const bool {name} = {model.solver_expression(value.code)};"
                        for name, value in zip(current, values))
            changed = " || ".join(f"{old} != {new}" for old, new in zip(previous, current))
            body += [f"if (!{tag}_ready || {changed}) {{",
                     "if (!projected) sync(t);",
                     *model.trace_circuit_commutation(circuit, audit="audit"),
                     ";",
                     *(f"{old} = {new};" for old, new in zip(previous, current)),
                     f"{tag}_ready = true;", "projected = true;", "}"]
        if not body:
            return [], ""
        return members, "\n".join([
            "template<bool audit = true> void reconcile_circuits(double t) {",
            "bool projected = false;", *body,
            "if (projected) sync(t);", "}",
        ])

    def _energy_lines(self, model: _ModelGenerator) -> tuple[list[str], list[str]]:
        from ..solver.energy import compile_balance

        plan = compile_balance(self.model)
        lines = ["    double total_energy = 0.0, total_supplied = 0.0, total_dissipated = 0.0;",
                 "    double tellegen = 0.0, max_residual = 0.0, scale = 1e-300;"]
        columns = ["energy_J", "power_supplied_W", "power_dissipated_W",
                   "tellegen_W", "balance_residual_W"]
        values: list[str] = []

        def product(record_a: Any, field_a: str, record_b: Any, field_b: str) -> str:
            a, b = model.value(record_a, field_a), model.value(record_b, field_b)
            kinds = (model.record_types[id(record_a), field_a],
                     model.record_types[id(record_b), field_b])
            return f"std::real(({a}) * std::conj({b}))" if "complex" in kinds else f"(({a}) * ({b}))"

        default_terms: list[list[str]] = [[] for _ in range(plan.n_defaults)]
        for transfer in plan.transfers:
            term = product(transfer.other_record, transfer.other_field,
                           transfer.source_record, transfer.source_field)
            default_terms[transfer.default_index].append(
                f"-({_number(transfer.coefficient)}) * ({term})"
            )
        into_default = [" + ".join(terms) if terms else "0.0" for terms in default_terms]

        def powers(check: Any) -> tuple[str, str]:
            sub = check.subsystem
            try:
                owner = model.component_subsystem.get(id(sub), sub)
                circuit = getattr(owner, "_circuit", None)
                component = getattr(owner, "equation_owner", owner)
                if circuit is not None and component is not owner:
                    supplied = (
                        model.trace_circuit_component_power(
                            circuit, component, supplied=True,
                        )
                        if getattr(owner, "_supply", None) is not None
                        else model.trace_scalar_method(component, "supplied_power")
                    )
                    dissipated = (
                        model.trace_circuit_component_power(
                            circuit, component, supplied=False,
                        )
                        if getattr(owner, "_loss", None) is not None
                        else model.trace_scalar_method(component, "dissipated_power")
                    )
                    return supplied, dissipated
                attributes = model._equation_attributes(sub)
                return (model.trace_scalar_method(sub, "supplied_power", attributes),
                        model.trace_scalar_method(sub, "dissipated_power", attributes))
            except Exception as exc:
                raise TypeError(
                    f"C++ export: cannot lower the energy equation of {check.name!r} "
                    f"({type(sub).__name__}): {exc}"
                ) from exc

        def add_impulsive_columns(check: Any) -> None:
            if not hasattr(check.subsystem, "impulsive_dissipated_energy"):
                return
            for attribute, suffix in (
                ("impulsive_dissipated_energy", "dissipated_impulsive_J"),
                ("impulsive_supplied_energy", "supplied_impulsive_J"),
            ):
                columns.append(f"{check.name}.{suffix}")
                values.append(model.equation_members[id(check.subsystem), attribute][0])

        declared_index = 0
        for check in plan.subsystems:
            kind = check.spec.kind
            if kind == "observer":
                add_impulsive_columns(check)
                continue
            if kind == "dirac":
                continue
            tag = f"energy_{declared_index}"
            declared_index += 1
            if kind == "default":
                p_in = into_default[check.default_index]
                lines += [f"    const double {tag}_in = {p_in};",
                          f"    const double {tag}_supplied = -{tag}_in;",
                          f"    tellegen += {tag}_in; total_supplied += {tag}_supplied;",
                          f"    scale = std::max(scale, std::max(std::abs({tag}_in), std::abs({tag}_supplied)));" ]
                columns.append(f"{check.name}.power_supplied_W")
                values.append(f"{tag}_supplied")
                continue
            energy_terms, rate_terms = [], []
            for storage in check.storage:
                state = model.value(storage.record, storage.field)
                if storage.complex_value:
                    derivative = f"Complex{{dy[{storage.index}], dy[{storage.index + 1}]}}"
                    norm = f"std::norm({state})"
                    rate = f"std::real(({state}) * std::conj({derivative}))"
                else:
                    derivative = f"dy[{storage.index}]"
                    norm = f"({state}) * ({state})"
                    rate = f"({state}) * ({derivative})"
                coefficient = model.storage_coefficients.get(
                    (id(storage.record), storage.field), storage.coefficient)
                energy_terms.append(f"0.5 * {_number(coefficient)} * ({norm})")
                rate_terms.append(f"{_number(coefficient)} * ({rate})")
            if check.spec.stored_energy is not None:
                derivatives = {
                    name: _Expression(
                        f"Complex{{dy[{index}], dy[{index + 1}]}}" if complex_value
                        else f"dy[{index}]",
                        "complex" if complex_value else "real",
                    )
                    for name, index, complex_value in check.energy_states
                }
                component = getattr(check.subsystem, "equation_owner", check.subsystem)
                attributes = model._equation_attributes(component)
                energy_terms.append(model.trace_scalar_call(
                    component, "stored_energy", _Expression("t", "real"),
                    attributes=attributes,
                ))
                rate_terms.append(model.trace_scalar_call(
                    component, "stored_energy_rate",
                    _Expression("t", "real"), derivatives,
                    attributes=attributes,
                ))
            port_terms = []
            for port in check.ports:
                fields = (model.physical_port_fields[id(port.port)] if port.port is not None else
                          (port.effort_record, port.effort_field,
                           port.flow_record, port.flow_field))
                port_terms.append(
                    f"{_number(port.coefficient)} * ({product(*fields)})")
            supplied, dissipated = powers(check)
            lines += [
                f"    const double {tag}_energy = {' + '.join(energy_terms) if energy_terms else '0.0'};",
                f"    const double {tag}_in = {' + '.join(port_terms) if port_terms else '0.0'};",
                f"    const double {tag}_supplied = {supplied};",
                f"    const double {tag}_dissipated = {dissipated};",
                f"    const double {tag}_rate = {' + '.join(rate_terms) if rate_terms else '0.0'};",
                f"    const double {tag}_residual = {tag}_in + {tag}_supplied - {tag}_dissipated - {tag}_rate;",
                f"    total_energy += {tag}_energy; total_supplied += {tag}_supplied; total_dissipated += {tag}_dissipated;",
                f"    tellegen += {tag}_in; max_residual = std::max(max_residual, std::abs({tag}_residual));",
                f"    scale = std::max({{scale, std::abs({tag}_in), std::abs({tag}_supplied), std::abs({tag}_dissipated)}});",
            ]
            columns.append(f"{check.name}.energy_J")
            values.append(f"{tag}_energy")
            add_impulsive_columns(check)
        all_values = ["total_energy", "total_supplied", "total_dissipated", "tellegen",
                      "max_residual", *values, "std::abs(tellegen) / scale", "max_residual / scale"]
        lines.append(f"    return std::array<double, {len(all_values)}>{{{{{', '.join(all_values)}}}}};")
        return lines, columns

    def source(
        self,
        model: _ModelGenerator,
        *,
        max_commutation_transitions: int = DEFAULT_COMMUTATION_MAX_TRANSITIONS,
        commutation_locator_iterations: int = DEFAULT_COMMUTATION_LOCATOR_ITERATIONS,
    ) -> str:
        """Return the complete generated translation unit."""
        self.diagnostics = model.diagnostics
        sampled = {name: _make_unit_generator(name, unit, model)
                   for name, unit in self.system.units.items() if not unit.continuous}
        continuous = {name: (model.continuous_units[id(unit.ctrl)] if unit.ctrl is not None
                             else _make_unit_generator(name, unit, model))
                      for name, unit in self.system.units.items() if unit.continuous}
        generators = {**sampled, **continuous}
        for sub in self.model.subsystems:
            if id(sub) in model.equation_bindings and id(sub) not in model.equation_references:
                model.equation_references[id(sub)] = model._equation_clone(sub)
        unit_names = tuple(self.system.units)
        state_names = self.model.state_labels()
        initial = self.model.get_initial_values().tolist()
        initialized = self._initial_values(model)
        event_tags, event_members, event_methods, discrete_initialization = [], [], [], []
        t0 = self.p.simulation.initial.t
        for name, subsystem in self.system.event_subsystems:
            tag = f"model_{model.prefix[id(subsystem)]}"
            clock = subsystem.clock
            continued = name in self.simulation._continued
            index = int(clock.start_index(t0, continued))
            assignments = model.discrete_update_assignments(subsystem)
            event_tags.append(tag)
            event_members += [
                f"long long {tag}_index = {index};",
                f"bool {tag}_pending = false;",
                *(f"{_CPP_TYPES[model.record_types[id(subsystem.state), field]]} "
                  f"{tag}_next_{position} = {{}};"
                  for position, field in enumerate(subsystem.get_state())),
            ]
            event_methods.append("\n".join([
                f"double next_{tag}() const noexcept {{ return "
                f"{_number(clock.at(_Expression(f'{tag}_index', 'real')))}; }}",
                f"bool sense_{tag}(double t) {{",
                f"    {tag}_pending = next_{tag}() <= t + time_eps;",
                f"    if ({tag}_pending) {{",
                *(f"        {tag}_next_{position} = {value.code};"
                  for position, (_target, value) in enumerate(assignments)),
                "    }",
                "    return false;",
                "}",
                f"bool actuate_{tag}(double) {{",
                f"    if ({tag}_pending) {{",
                *(f"        {target} = {tag}_next_{position};"
                  for position, (target, _value) in enumerate(assignments)),
                f"        ++{tag}_index;",
                f"        {tag}_pending = false;",
                "    }",
                "    return false;",
                "}",
            ]))
            for field in subsystem.get_state():
                key = f"{name}.{field}"
                if key in initialized:
                    discrete_initialization.append(
                        f"{model.value(subsystem.state, field)} = {_literal(initialized[key])};"
                    )
        state_names_by_record = {(id(sub.state), field): f"{name}.{field}"
                                 for name, sub in zip(self.model.names, self.model.subsystems)
                                 for field in sub.state_names}
        for record, field, index, complex_value in self.model._state_ops:
            key = state_names_by_record[id(record), field]
            value = initialized.get(key, self.runtime.initial_value(record, field))
            initial[index] = value.real if complex_value else value
            if complex_value:
                initial[index + 1] = value.imag
        public_names, state_values = self._state_layout(model, generators)
        labels = ",\n        ".join(_cpp_string(name) for name in public_names)
        values = ", ".join(_number(value) for value in initial)
        projection_lines = []
        for index, lower, upper in self.model._state_bounds:
            if lower is not None:
                projection_lines.append(f"y[{index}] = std::max(y[{index}], {_number(lower)});")
            if upper is not None:
                projection_lines.append(f"y[{index}] = std::min(y[{index}], {_number(upper)});")
        for project in self.model._state_projections:
            projection_lines.extend(model.trace_transition(project.__self__, "project_state", timed=False))
        projection_body = "\n        ".join(projection_lines)
        projection_method = (
            f"    inline void project_state() {{\n        {projection_body}\n    }}\n"
            if projection_lines else ""
        )
        projection_call = "project_state();" if projection_lines else ""
        diode_conduction = Commutation(self.model, self.simulation.solver)
        if (diode_conduction.located and self.p.simulation.solver.type != "fixed"
                and not math.isfinite(self.p.simulation.solver.max_step)):
            raise ConfigError(
                "simulation.solver.max_step must be finite to export an adaptive solver with "
                "commutating subsystems"
            )
        diode_current_states = diode_conduction.current_states
        diode_blocking_guards = []
        for subsystem, _index in diode_current_states:
            enabled = model.enabled_by.get(id(subsystem))
            attributes = ({"enabled": _Expression(enabled, "bool")}
                          if enabled is not None else None)
            guard = model.trace_solver_method(
                subsystem, "diode_blocks_reverse_current", attributes
            )
            diode_blocking_guards.append(guard)
        solver_step_limits = []
        for subsystem in self.model.subsystems:
            if not callable(getattr(subsystem, "solver_maximum_step", None)):
                continue
            enabled = model.enabled_by.get(id(subsystem))
            attributes = ({"enabled": _Expression(enabled, "bool")}
                          if enabled is not None else None)
            solver_step_limits.append(model.trace_solver_method(
                subsystem, "solver_maximum_step", attributes
            ))
        commutation_margins, commutation_times, commutation_transitions = [], [], []
        for sub in diode_conduction.commutating:
            commutation_margins.append(model.trace_solver_method(sub, "commutation_margin"))
            commutation_times.append(model.trace_solver_method(sub, "next_commutation_time")
                                    if callable(getattr(sub, "next_commutation_time", None))
                                    else "std::numeric_limits<double>::infinity()")
            commutation_transitions.append(model.trace_transition(sub, "commutate"))
        native_conduction = bool(
            diode_current_states or commutation_margins
        )
        boundary_members, boundary_method = self._circuit_boundaries(model)
        boundary_call = "reconcile_circuits(t);" if boundary_method else ""
        raw_projection_call = "" if native_conduction else projection_call
        member_lines = model.members(generators.values())
        member_lines.extend(event_members)
        member_lines.extend(boundary_members)
        history_types = []
        for signal in model.accepted_histories:
            kind = model.history_proxies[id(signal.history)].kind
            scalar = _CPP_TYPES[kind]
            member = model.history_members[id(signal.history)]
            member_lines.append(
                f"DelayHistory<{scalar}> {member}{{{_number(signal.history.delay)}, "
                f"{_literal(signal.history.initial)}}};"
            )
            history_types.append(f"DelayHistory<{scalar}>::Snapshot")
        for generator in (*sampled.values(), *(item for item in continuous.values() if item.ctrl is None)):
            member_lines.extend(generator.members())
        for generator in generators.values():
            member_lines.extend(generator.reference_members())
        direct_guards = {}
        rhs = "\n        ".join(model.body(direct_guards=direct_guards))
        fallback_method = ""
        if direct_guards:
            # Dispatch before declaring equation locals: capturing them in a per-loop fallback
            # forces stack stores even when the direct path never needs an iterative solve.
            fallback_rhs = "\n        ".join(model.body())
            fallback_method = ("    PESLITE_NOINLINE void evaluate_feedback(double t, "
                               "const State& y, State& dy) {\n        "
                               + fallback_rhs + "\n    }\n")
            guard = " && ".join(dict.fromkeys(direct_guards.values()))
            rhs = f"if (!({guard})) {{ evaluate_feedback(t, y, dy); return; }}\n        " + rhs
        sync_body = "\n        ".join(model.body(derivatives=False))
        native_implicit = isinstance(self.simulation.solver, ImplicitSolver)
        structure = self.model.linear_structure()
        # A custom model without an assembled partition factors its Newton matrix whole.
        groups, interface = ((), ()) if structure is None else (structure.groups, structure.interface)
        circuit_plans = tuple(
            circuit._structure_plan for circuit in self.system.circuits
            if circuit._structure_plan is not None
        )
        solver_check_plans = tuple(
            plan for plan in circuit_plans
            if plan.local_to_model.size
        )
        stiff_fallback = (
            isinstance(self.simulation.solver, FixedStepSolver)
            and bool(solver_check_plans)
        )
        uses_implicit_linearization = native_implicit or stiff_fallback
        mode_size = 0
        mode_lines: list[str] = []
        step_check_layout: dict[int, list[int]] = {}
        step_check_regions: dict[
            int, list[tuple[float, list[tuple[int, float, float]]]]
        ] = {}
        step_check_equations: dict[int, list[str]] = {}
        if uses_implicit_linearization:
            entries: list[str] = []

            def entry(value: _Expression) -> tuple[int, ...]:
                """Register one structural value and return its real-valued positions."""
                code = model.solver_expression(value.code)
                start = len(entries)
                if value.kind == "complex":
                    entries.extend((f"std::real({code})", f"std::imag({code})"))
                else:
                    entries.append(f"static_cast<double>({code})")
                return tuple(range(start, len(entries)))

            for circuit, mode_values, regions in model.structural_mode_values():
                positions = step_check_layout[id(circuit.netlist)] = []
                region_positions = [[] for _region in regions]
                for index, value in enumerate(mode_values):
                    selected = entry(value)
                    positions.extend(selected)
                    for region, expected in zip(regions, region_positions):
                        covered = region[1][index]
                        if covered is not None:
                            if len(selected) != 1:
                                raise ValueError("a solver-check region field must be scalar")
                            expected.append((selected[0], *covered))
                step_check_regions[id(circuit.netlist)] = [
                    (region[0], expected)
                    for region, expected in zip(regions, region_positions)
                ]
            mode_size = len(entries)
            if stiff_fallback:
                step_check_equations = {
                    id(plan): model.trace_step_check_derivatives(plan.circuit)
                    for plan in solver_check_plans
                }
            mode_lines = [
                "StructuralMode structural_mode() {",
                "    return {{" + ", ".join(entries) + "}};",
                "}",
            ]
        history_values = [
            model.solver_expression(model.value(signal.record, signal.field))
            for signal in model.accepted_histories
        ]
        model.observations(generators)
        tracking = {generator.name: generator.tracking_method()
                    for generator in generators.values()}
        initial_tracking = [f"if ({generator.initial_connection()}) {{ "
                            f"sync({_number(self.p.simulation.initial.t)}); track_{generator.tag}(); }}"
                            for generator in generators.values()
                            if tracking[generator.name] and generator.name not in self.simulation._continued]
        checkpoint_type = f"std::tuple<{', '.join(history_types)}>" if history_types else "std::tuple<>"
        history_members = [model.history_members[id(signal.history)]
                           for signal in model.accepted_histories]
        history_method = "\n".join([
            f"using HistoryCheckpoint = {checkpoint_type};",
            "HistoryCheckpoint history_checkpoint() const {",
            "    return {" + ", ".join(f"{member}.checkpoint()" for member in history_members) + "};",
            "}",
            "void history_restore(const HistoryCheckpoint& value) {",
            *(f"    {member}.restore(std::get<{index}>(value));"
              for index, member in enumerate(history_members)),
            "}",
            "void accept_history(double t) {",
            *(["    sync(t);"] if history_members else []),
            *(f"    {member}.accept(t, {value});"
              for member, value in zip(history_members, history_values)),
            "}",
        ])
        methods = [boundary_method, *tracking.values()]
        for generator in sampled.values():
            methods += [generator.controller_method(), generator.switching_method(),
                        generator.event_methods(), generator.adc_methods(),
                        generator.protection_method()]
        methods += [method for generator in continuous.values()
                    for method in (generator.sense_method(), generator.actuate_method(),
                                   generator.protection_method(), generator.adc_methods())]
        methods += event_methods
        if mode_lines:
            methods.append("\n".join(mode_lines))
        energy_method, energy_columns = self._energy_method(model)
        if energy_method:
            methods.append(energy_method)
        methods.extend(model.runtime_network_methods())
        methods_text = "\n\n    ".join(method.replace("\n", "\n    ") for method in methods if method)
        circuit_times = [
            f"next_{tag}()"
            for tag in (*(generator.tag for generator in sampled.values()), *event_tags)
        ]
        next_circuit = (f"circuit_boundary = std::min({{{', '.join(circuit_times)}}});"
                        if circuit_times else "")
        # A continuous unit's own clock and owned ADC timing sample only that unit.
        clocks = {name: [generator._clock_time(), *(
            generator._adc_next_values() if generator.adc is not None and generator.adc.clocked
            else [])] for name, generator in continuous.items()}
        owner_tags = (*(generators[name].tag for name in unit_names), *event_tags)
        sense = [f"if (sense_{tag}(t)) sync(t);" for tag in owner_tags]
        actuate = [f"trip_now = actuate_{tag}(t) || trip_now;" for tag in owner_tags]
        protect = [f"trip_now = protect_{generators[name].tag}(t) || trip_now;" for name in unit_names]
        adc_accumulate = [generator.adc_accumulate_call("t")
                          for generator in generators.values()]
        adc_accumulate = [line for line in adc_accumulate if line]
        # A window integrates where the circuit changes, where its own unit samples, and
        # before a trip changes the plant.
        adc_nodes = [
            f"if (circuit_due{' || std::min({' + ', '.join(clocks[name]) + '}) <= t + time_eps' if name in clocks else ''}) {call}"
            for name, generator in generators.items()
            if (call := generator.adc_accumulate_call("t"))]
        adc_seed = [line for generator in generators.values()
                    for line in generator.adc_seed_lines()]
        adc_initialization = [line for generator in generators.values()
                              for line in generator.adc_initialization_lines()]
        connection_initialization = [line for generator in generators.values()
                                     if f"units.{generator.name}.connected" in self.runtime.by_path
                                     for line in generator._terminal_lines]
        if adc_initialization:
            # Held conversions read the observation stores; window anchors use the seeding sync.
            t0 = _number(self.p.simulation.initial.t)
            adc_initialization[:0] = [f"sync({t0});", *([f"sync<true>({t0});"] if adc_seed else [])]
        # Exact-edge loops have a larger event body; keep their observation refresh out of line.
        sync_qualifier = ("PESLITE_NOINLINE" if any(unit.bridge.has_switching_events
                          for unit in self.system.units.values()) else "inline")
        sync_template = "template <bool seed_adc = false>" if adc_seed else ""
        snapshot_values = "\n            ".join(f"states << ',' << ({value});" for value in state_values)
        output = self.p.simulation.output
        output_precision = self.runtime.value("simulation.output.precision", output.precision)
        resolved_template, resolved_replacements = self.runtime.resolved_template(
            self.simulation.interface_text,
        )
        resolved_text = _cpp_string(resolved_template)
        resolved_replace = "\n    ".join(
            f"replace_all(text, {_cpp_string(marker)}, {expression});"
            for marker, expression in resolved_replacements
        )
        plant_names, plant_values = (
            self._signal_layout(model, generators) if output.signals else ([], [])
        )
        plant_snapshot = (self._csv_values("plant", plant_values, "                ")
                          if output.signals else "")
        signal_declarations: list[str] = []
        signal_headers: list[str] = []
        sampled_ctrl_rows: list[str] = []
        continuous_ctrl_rows: list[str] = []
        if output.signals:
            signal_declarations += ["CsvStream plant(out / \"plant.csv\");",
                                    "if (!plant) throw std::runtime_error(\"cannot open plant.csv\");",
                                    "plant.precision(csv_precision);"]
            signal_headers.append(f"plant << {self._csv_header(plant_names)};")
            for name in unit_names:
                generator = generators[name]
                if generator.ctrl is None:
                    continue
                stream = "ctrl_" + _identifier(name)
                log_names = list(generator.ctrl.log_names())
                signal_declarations += [f"CsvStream {stream}(out / {_cpp_string('ctrl.' + name + '.csv')});",
                                        f"if (!{stream}) throw std::runtime_error(\"cannot open ctrl.{name}.csv\");",
                                        f"{stream}.precision(csv_precision);"]
                signal_headers.append(f"{stream} << {self._csv_header(log_names)};")
                expressions = [generator.m("log_" + key) for key in log_names]
                row = self._csv_values(stream, expressions, "                ")
                if name in sampled:
                    sampled_ctrl_rows += [
                        f"if (std::abs(t - {generator.m('t_interrupt')}) < time_eps && "
                        f"{generator.m('pwm_k')} % std::max<long long>(1, {output.record_every}) == 0) {{",
                        row,
                        "}",
                    ]
                else:
                    continuous_ctrl_rows += [
                        *generator.log_observation_lines(),
                        f"if (snapshot_index % std::max<long long>(1, {output.record_every}) == 0) {{",
                        row,
                        "}",
                    ]
        signal_declarations_text = "\n        ".join(signal_declarations)
        signal_headers_text = "\n        ".join(signal_headers)
        sampled_ctrl_text = "\n            ".join(sampled_ctrl_rows)
        continuous_ctrl_text = "\n                ".join(continuous_ctrl_rows)
        continuous_limit_text = "\n            ".join(
            line for generator in continuous.values() for line in generator.limit_observation()
        )
        energy_on = bool(energy_method)
        energy_declarations: list[str] = []
        energy_header = ""
        energy_row = ""
        if energy_on and output.energy:
            energy_declarations = [
                'CsvStream energy(out / "energy.csv");',
                'if (!energy) throw std::runtime_error("cannot open energy.csv");',
                'energy.precision(csv_precision);',
            ]
            energy_header = f"energy << {self._csv_header(energy_columns)};"
            energy_row = self._csv_values(
                "energy", [f"energy_values[{index}]" for index in range(len(energy_columns))],
                "                    ")
        energy_declarations_text = "\n        ".join(energy_declarations)
        energy_snapshot = ""
        if energy_on:
            energy_snapshot = "\n".join([
                f"if (snapshot_index % {self.p.simulation.solver.phs_check_step} == 0 || final) {{",
                "    const auto energy_values = energy_sample(t);",
                *([energy_row] if energy_row else []),
                f"    energy_tellegen_max_rel = std::max(energy_tellegen_max_rel, energy_values[{len(energy_columns)}]);",
                f"    energy_balance_max_rel = std::max(energy_balance_max_rel, energy_values[{len(energy_columns) + 1}]);",
                "}",
            ])
        global_tripped = " || ".join(
            generators[name].m("tripped") for name in unit_names
        ) or "false"
        summary_rows: list[str] = []
        for name in unit_names:
            generator = generators[name]
            summary_rows += generator.summary_lines()
        for name, sub in zip(self.model.names, self.model.subsystems):
            if callable(getattr(sub, "diagnostics", None)):
                diagnostics = model._trace(lambda: model._equation_clone(sub).diagnostics())
                summary_rows += [f'summary << {_cpp_string("," + chr(10) + "  " + json.dumps(name + "." + key) + ": ")} '
                                 f'<< {model.solver_expression(value.code)};'
                                 for key, value in diagnostics.items()]
        summary_text = "\n        ".join(summary_rows)
        ph_summary = ""
        if self.simulation.ph_report is not None:
            report = self.simulation.ph_report
            fragment = (",\n  \"ph_verdict\": " + json.dumps(report.verdict)
                        + ",\n  \"ph_defaulted\": " + json.dumps(list(report.defaulted))
                        + ",\n  \"ph_report\": " + json.dumps(report.to_dict(), separators=(",", ":")))
            ph_summary = f"summary << {_cpp_string(fragment)};"
        energy_summary = ""
        if energy_on:
            problems = _cpp_string(json.dumps(list(self.simulation.energy_problems)))
            energy_summary = (
                'summary << ",\\n  \\\"energy_tellegen_max_rel\\\": " << energy_tellegen_max_rel'
                ' << ",\\n  \\\"energy_balance_max_rel\\\": " << energy_balance_max_rel'
                f' << ",\\n  \\\"energy_problems\\\": " << {problems};'
            )
        solver = self.p.simulation.solver
        fixed = solver.type == "fixed"
        implicit = native_implicit
        runtime_declarations = self.runtime.declarations()
        runtime_setters = self.runtime.setters()
        runtime_listing = self.runtime.listing()
        fixed_dt = self.runtime.value("simulation.solver.dt", solver.dt)
        adaptive_max_step = self.runtime.value("simulation.solver.max_step", solver.max_step)
        adaptive_atol = self.runtime.value("simulation.solver.atol", solver.atol)
        adaptive_rtol = self.runtime.value("simulation.solver.rtol", solver.rtol)
        adaptive_safety = "" if fixed else _number(self.simulation.solver.safety)
        run_end = self.runtime.value("simulation.t_end", self.p.simulation.t_end)
        output_period_value = self.runtime.value("simulation.output.period", output.period)
        integration_name = "integrate_solver" if native_conduction else "integrate"
        local_limit = bool(solver_step_limits)
        accepted_step = "accept_history(t);" if history_members else ""
        accepted_implicit = (
            "accept_history(begin + (k + 1) * h);" if history_members else ""
        )
        integration_args = (", double maximum_step = std::numeric_limits<double>::infinity()"
                            if local_limit else "")
        if local_limit:
            fixed_dt = f"std::min({fixed_dt}, maximum_step)"
            adaptive_max_step = f"std::min({adaptive_max_step}, maximum_step)"
        if implicit:
            solver_code = _implicit_solver(solver.method, integration_name, integration_args,
                                           fixed_dt, adaptive_atol, adaptive_rtol, raw_projection_call,
                                           n_states=self.model.n_states,
                                           mode_size=mode_size,
                                           groups=groups, interface=interface,
                                           accepted=accepted_implicit)
        elif fixed:
            step_code = _fixed_step(solver.method, accepted_step)
            if stiff_fallback:
                implicit_code = _implicit_solver(
                    "radau", "integrate_stiff", integration_args,
                    fixed_dt, adaptive_atol, adaptive_rtol, raw_projection_call,
                    n_states=self.model.n_states,
                    mode_size=mode_size,
                    groups=groups, interface=interface,
                    accepted=accepted_implicit,
                )
                step_check_code = _explicit_step_check(solver.method, [
                    (
                        plan.circuit.n_states,
                        step_check_equations[id(plan)],
                        step_check_layout[id(plan.circuit.netlist)],
                        step_check_regions[id(plan.circuit.netlist)],
                    )
                    for plan in solver_check_plans
                ])
                stiff_call = (
                    "integrate_stiff(t, target, maximum_step);"
                    if local_limit else "integrate_stiff(t, target);"
                )
                stiffness = f'''{implicit_code}
{step_check_code}
'''
                stiffness_dispatch = f'''
        if (!explicit_step_allowed(t, h)) {{ {stiff_call} return; }}'''
            else:
                stiffness = ""
                stiffness_dispatch = ""
            solver_code = stiffness + step_code + f'''

    void {integration_name}(double& t, double target{integration_args}) {{
        const double span = target - t;
        if (span <= 0.0) return;
        const std::size_t count = std::max<std::size_t>(1, static_cast<std::size_t>(std::ceil(span / {fixed_dt} - 1e-9)));
        const double h = span / static_cast<double>(count);
        {stiffness_dispatch}
        for (std::size_t k = 0; k < count; ++k) step(t, h);
        {raw_projection_call}
        t = target;
    }}'''
        else:
            actual = self.simulation.solver
            c, a, b, e = actual._c, actual._a, actual._b, actual._e
            names = tuple(f"k{index + 1}[i]" for index in range(len(c)))
            stages = []
            for index in range(1, len(c) - 1):
                stages += ["            for (std::size_t i = 0; i < state_count; ++i) "
                           f"x[i] = y[i] + h * ({_weighted_sum(a[index], names)});",
                           f"            rhs(t + h * {_number(c[index])}, x, k{index + 1});"]
            solver_code = f'''    void {integration_name}(double& t, double target{integration_args}) {{
        const double span = target - t;
        if (span <= 0.0) return;
        double h = std::isfinite(adaptive_h) ? adaptive_h : span;
        h = std::min(h, std::min(span, {adaptive_max_step}));
        State k1{{}}, k2{{}}, k3{{}}, k4{{}}, k5{{}}, k6{{}}, k7{{}}, x{{}}, y1{{}};
        rhs(t, y, k1);
        const double end_epsilon = 1e-15 * std::max(1.0, std::abs(target));
        while (t < target - end_epsilon) {{
            if (t + h > target) h = target - t;
{chr(10).join(stages)}
            for (std::size_t i = 0; i < state_count; ++i) y1[i] = y[i] + h * ({_weighted_sum(b, names)});
            rhs(t + h, y1, k7);
            double error = 0.0;
            for (std::size_t i = 0; i < state_count; ++i) {{
                const double estimate = std::abs(h * ({_weighted_sum(e, names)}));
                error = std::max(error, estimate / ({adaptive_atol} + {adaptive_rtol} * std::max(std::abs(y[i]), std::abs(y1[i]))));
            }}
            if (error <= 1.0 || h <= 1e-15) {{
                t += h;
                y = y1;
                k1 = k7;
                {accepted_step}
                double factor = error == 0.0 ? 5.0 : {adaptive_safety} * std::pow(error, -0.14) * std::pow(adaptive_error, 0.08);
                factor = std::clamp(factor, 0.2, 5.0);
                adaptive_error = std::max(error, 1e-4);
                h = std::min(h * factor, {adaptive_max_step});
            }} else {{
                ++n_rejected;
                h *= std::max(0.1, {adaptive_safety} * std::pow(error, -0.25));
            }}
        }}
        adaptive_h = h;
        {raw_projection_call}
        t = target;
    }}'''
        step_limit_code = ""
        if local_limit:
            limit_callbacks = [
                f"double solver_maximum_step_{k}() {{ return {value}; }}"
                for k, value in enumerate(solver_step_limits)
            ]
            step_limit_code = "\n".join([
                *limit_callbacks,
                "double solver_maximum_step() {",
                "    double value = std::numeric_limits<double>::infinity();",
                *(f"    value = std::min(value, solver_maximum_step_{k}());"
                  for k in range(len(solver_step_limits))),
                "    if (!(value > 0.0)) throw std::runtime_error("
                '        "a component integration step is below time resolution");',
                "    return value;",
                "}",
            ])
            solver_code += "\n" + step_limit_code
        advance_method = "integrate"
        if local_limit and not native_conduction:
            solver_code += (
                "\nvoid integrate_limited(double& t, double target) { "
                "sync(t); integrate(t, target, solver_maximum_step()); }"
            )
            advance_method = "integrate_limited"
        diode_declaration = ""
        conduction_sync = ""
        if native_conduction:
            callbacks = [f"bool diode_blocks_reverse_current_{k}() {{ return {guard}; }}"
                         for k, guard in enumerate(diode_blocking_guards)]
            callbacks += ["double commutation_margin(std::size_t index, double t) { switch (index) {",
                          *[f"case {k}: return {expression};"
                            for k, expression in enumerate(commutation_margins)],
                          "default: return std::numeric_limits<double>::infinity(); } }"]
            callbacks += ["double commutation_next(std::size_t index) { switch (index) {",
                          *[f"case {k}: return {expression};"
                            for k, expression in enumerate(commutation_times)],
                          "default: return std::numeric_limits<double>::infinity(); } }"]
            callbacks += ["void commutate(std::size_t index, double t) { switch (index) {",
                          *[f"case {k}: {{ " + " ".join(lines) + "; break; }"
                            for k, lines in enumerate(commutation_transitions)],
                          "default: break; } }"]
            raw = "sim.integrate_solver(at, end);"
            if local_limit:
                raw = ("sim.sync(begin); "
                       "sim.integrate_solver(at, end, sim.solver_maximum_step());")
            tolerance = model._trace(lambda: commutation_tolerance(_Expression("t", "real"))).code
            probe = (self.runtime.value("simulation.solver.dt", solver.dt) if fixed else
                     self.runtime.value("simulation.solver.max_step", solver.max_step))
            callbacks.append(f"double commutation_probe() const {{ return {probe}; }}")
            substitutions = {
                "COMMUTATIONS": str(len(commutation_margins)),
                "CURRENTS": str(len(diode_current_states)),
                "TOLERANCE": tolerance,
                "RAW_ADVANCE": raw,
                "CURRENT_MARGINS": " ".join(
                    f"if (guarded[{k}]) value = std::min(value, state[{index}]);"
                    for k, (_sub, index) in enumerate(diode_current_states)),
                "CLAMP_CURRENTS": " ".join(
                    f"if (guarded[{k}] && trial[{index}] < 0.0) trial[{index}] = 0.0;"
                    for k, (_sub, index) in enumerate(diode_current_states)),
                "GUARDS": ", ".join(f"sim.diode_blocks_reverse_current_{k}() && initial[{index}] > 0.0"
                                    for k, (_sub, index) in enumerate(diode_current_states)),
                "MAX_COMMUTATIONS": str(max_commutation_transitions),
                "LOCATOR_ITERATIONS": str(commutation_locator_iterations),
                "PROBE": "sim.commutation_probe()" if commutation_margins else "std::numeric_limits<double>::infinity()",
                "PROJECT": "sim.project_state();" if projection_lines else "",
            }
            kernel = _CONDUCTION_KERNEL
            for key, value in substitutions.items():
                kernel = kernel.replace("@@" + key + "@@", value)
            solver_code += "\n" + "\n".join(callbacks) + "\n" + kernel
            advance_method = "diode_conduction.advance"
            diode_declaration = "Commutation diode_conduction(*this);"
            if commutation_margins:
                conduction_sync = "diode_conduction.synchronize(t);"
        adaptive_members = (f'''std::size_t n_rejected = 0;
    double adaptive_h = {_number(math.nan if self.simulation.solver._h is None else self.simulation.solver._h)};
    double adaptive_error = {_number(self.simulation.solver._err_prev)};''' if not fixed else "")
        # The execution backend is deliberately emitted as one TU: whole-program optimisation can
        # inline the configured RHS and remove unused output paths without crossing a library ABI.
        action_times, action_cases = self._actions(model, generators)
        times = ", ".join(_number(value) for value in action_times)
        parameter_domains = " || ".join(
            f"key == {_cpp_string(name)}" for name in PARAMETER_DOMAINS
        )
        observation_members, observation_assignments = model.observation_code()
        members = "\n    ".join([*member_lines, *observation_members])
        observations = "\n        ".join(observation_assignments)
        sync_update = observations
        if adc_seed:
            # Share one model body; each instantiation retains only its required stores.
            sync_update = ("if constexpr (seed_adc) {\n" + "\n".join(adc_seed)
                           + "\n} else {\n" + observations + "\n}")
        source = f'''// Generated by PESLite.  Do not edit: regenerate from the source simulation file.
// Standalone C++17; no Python, NumPy, SciPy or YAML dependency at run time.
#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstring>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sstream>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

// Keep observation refreshes out of the numerical hot loop's instruction footprint.
#if defined(_MSC_VER)
#define PESLITE_NOINLINE __declspec(noinline)
#elif defined(__GNUC__) || defined(__clang__)
#define PESLITE_NOINLINE __attribute__((noinline))
#else
#define PESLITE_NOINLINE
#endif

namespace peslite_generated {{

using Complex = std::complex<double>;
constexpr std::size_t state_count = {len(state_names)};
using State = std::array<double, state_count>;
constexpr double pi = 3.141592653589793238462643383279502884;
constexpr double time_eps = {_number(TIME_EPS)};

{_DELAY_HISTORY if history_members else ""}

{_ALGEBRAIC_SOLVER if any(len(loop.tears) == 1 for loop in self.model.algebraic_loops)
 else _INLINE_ATTRIBUTES}

{_MOVING_WINDOW}

{_CSV_STREAM}

{_DENSE_SOLVER}

template <std::size_t N> struct RMSWindow {{
    MovingWindow<N> window;
    double area = 0.0, duration = 0.0, last = 0.0, total = 0.0;
    mutable double cached_value = std::numeric_limits<double>::quiet_NaN();
    void accumulate(double dt, double square) {{
        area += 0.5 * dt * (last + square);
        duration += dt;
        last = square;
    }}
    void sample(double period) {{
        if (duration >= period * (1.0 - 1e-9)) {{
            const double mean = area / duration;
            total += mean - window.push(mean);
            cached_value = std::numeric_limits<double>::quiet_NaN();
        }}
        area = duration = 0.0;
    }}
    double value() const {{
        if (window.count != N) return std::numeric_limits<double>::quiet_NaN();
        if (std::isnan(cached_value)) cached_value = std::sqrt(std::max(0.0, total / N));
        return cached_value;
    }}
}};

{runtime_declarations}

inline std::string_view trim(std::string_view text) {{
    while (!text.empty() && std::isspace(static_cast<unsigned char>(text.front()))) text.remove_prefix(1);
    while (!text.empty() && std::isspace(static_cast<unsigned char>(text.back()))) text.remove_suffix(1);
    return text;
}}

inline double parse_number(std::string_view text) {{
    text = trim(text);
    if (text.size() >= 2 && ((text.front() == static_cast<char>(39) && text.back() == static_cast<char>(39)) ||
                             (text.front() == static_cast<char>(34) && text.back() == static_cast<char>(34)))) {{
        text.remove_prefix(1); text.remove_suffix(1);
    }}
    if (text == ".inf" || text == "+.inf") return std::numeric_limits<double>::infinity();
    if (text == "-.inf") return -std::numeric_limits<double>::infinity();
    if (text == ".nan") return std::numeric_limits<double>::quiet_NaN();
    std::string value(text);
    std::size_t used = 0;
    double result = 0.0;
    try {{ result = std::stod(value, &used); }}
    catch (const std::exception&) {{ throw std::runtime_error("invalid numeric value '" + value + "'"); }}
    if (used != value.size()) throw std::runtime_error("invalid numeric value '" + value + "'");
    return result;
}}

inline bool try_set_parameter(RuntimeParameters& parameters, std::string_view path,
                              std::string_view text) {{
    path = trim(path);
    text = trim(text);
    {runtime_setters}
    return false;
}}

inline void set_parameter(RuntimeParameters& parameters, std::string_view assignment) {{
    const auto equal = assignment.find('=');
    if (equal == std::string_view::npos || equal == 0 || equal + 1 == assignment.size())
        throw std::runtime_error("--set expects PATH=VALUE");
    const auto path = assignment.substr(0, equal);
    if (!try_set_parameter(parameters, path, assignment.substr(equal + 1)))
        throw std::runtime_error("parameter '" + std::string(trim(path)) + "' is not variable");
}}

inline std::string yaml_key(std::string_view value) {{
    value = trim(value);
    if (value.size() >= 2 && ((value.front() == static_cast<char>(39) && value.back() == static_cast<char>(39)) ||
                              (value.front() == static_cast<char>(34) && value.back() == static_cast<char>(34))))
        value = value.substr(1, value.size() - 2);
    return std::string(value);
}}

inline void load_config(RuntimeParameters& parameters, const std::filesystem::path& file) {{
    std::ifstream input(file);
    if (!input) throw std::runtime_error("cannot open config '" + file.string() + "'");
    std::vector<std::pair<std::size_t, std::string>> levels;
    std::size_t ignored = 0;
    bool in_view = false;
    std::string line;
    while (std::getline(input, line)) {{
        std::size_t indent = 0;
        while (indent < line.size() && line[indent] == ' ') ++indent;
        std::string_view content = trim(std::string_view(line).substr(indent));
        if (content.empty() || content.front() == '#' || content == "---" ||
                content == "..." || content.front() == '-') continue;
        if (indent == 0 && content.front() == '@') {{
            in_view = true;
            levels.clear();
            continue;
        }}
        const auto colon = content.find(':');
        if (in_view) {{
            if (indent != 0 || colon == std::string_view::npos) continue;
            const std::string key = yaml_key(content.substr(0, colon));
            if (!({parameter_domains})) continue;
            in_view = false;
        }}
        if (colon == std::string_view::npos) continue;
        const std::string key = yaml_key(content.substr(0, colon));
        std::string_view value = trim(content.substr(colon + 1));
        while (!levels.empty() && levels.back().first >= indent) levels.pop_back();
        std::string path;
        for (const auto& level : levels) {{ if (!path.empty()) path += '.'; path += level.second; }}
        if (!path.empty()) path += '.';
        path += key;
        if (value.empty()) {{ levels.emplace_back(indent, key); continue; }}
        const auto comment = value.find(" #");
        if (comment != std::string_view::npos) value = trim(value.substr(0, comment));
        if (!try_set_parameter(parameters, path, value)) ++ignored;
    }}
    if (ignored)
        std::cerr << "peslite: warning: " << ignored << " parameter"
                  << (ignored == 1 ? " in '" : "s in '") << file.string()
                  << (ignored == 1 ? "' is" : "' are")
                  << " not variable and were ignored\\n";
}}

inline void list_parameters(const RuntimeParameters& parameters) {{
    {runtime_listing}
}}

inline void replace_all(std::string& text, std::string_view from, const std::string& to) {{
    std::size_t position = 0;
    while ((position = text.find(from, position)) != std::string::npos) {{
        text.replace(position, from.size(), to);
        position += to.size();
    }}
}}

inline std::string yaml_number(double value) {{
    if (std::isnan(value)) return ".nan";
    if (std::isinf(value)) return value < 0.0 ? "-.inf" : ".inf";
    std::ostringstream stream;
    stream << std::setprecision(17) << value;
    return stream.str();
}}

inline std::string resolved_parameters(const RuntimeParameters& parameters) {{
    std::string text = {resolved_text};
    {resolved_replace}
    return text;
}}

{_CONTROL_MATH}

{"".join(dict.fromkeys(code for generator in sampled.values() for code in generator.shared_code()))}

inline double carrier_position(double t, double frequency, double phase) noexcept {{
    double value = std::fmod(t * frequency + phase, 1.0);
    if (value < 0.0) value += 1.0;
    if (value > 1.0 - {_number(_SNAP)} || value < {_number(_SNAP)}) return 0.0;
    if (std::abs(value - 0.5) < {_number(_SNAP)}) return 0.5;
    return value;
}}

inline double carrier_value(double position) noexcept {{
    return position < 0.5 ? -1.0 + 4.0 * position : 3.0 - 4.0 * position;
}}

constexpr std::array<std::string_view, {len(public_names)}> state_names{{
        {labels}
}};

class Simulator {{
public:
    RuntimeParameters configured_parameters;
    RuntimeParameters parameters;
    double event_time = {_number(self.p.simulation.initial.t)};
    {chr(10).join('    ' + line for line in self.runtime.initialization_members())}
    State y{{{values}}};
    std::size_t n_rhs = 0;
    {adaptive_members}
    {members}

    void validate_parameters() const {{
        {self.runtime.validation()}
    }}

    explicit Simulator(RuntimeParameters configured = {{}})
            : configured_parameters(configured), parameters(std::move(configured)) {{
        validate_parameters();
        {' '.join(discrete_initialization)}
        {chr(10).join(connection_initialization)}
        {'reconcile_circuits<false>(' + _number(self.p.simulation.initial.t) + ');' if boundary_method else ''}
        {'Commutation initial_conduction(*this); initial_conduction.synchronize(' + _number(self.p.simulation.initial.t) + ');' if conduction_sync else ''}
        {projection_call}
        {chr(10).join(initial_tracking)}
        {chr(10).join(adc_initialization)}
    }}

    inline void evaluate(double t, const State& y, State& dy) {{
        {rhs}
    }}

{fallback_method}
    inline void rhs(double t, const State& y, State& dy) {{
        ++n_rhs;
        evaluate(t, y, dy);
    }}

{projection_method}
    {sync_template}
    {sync_qualifier} void sync(double t) {{
        {sync_body}
        {sync_update}
    }}

{history_method}

{solver_code}

    {methods_text}

    void apply_action(std::size_t action, double t) {{
        event_time = t;
        switch (action) {{
{action_cases}
        default: break;
        }}
    }}

    int run(const std::filesystem::path& out) {{
        const auto wall_start = std::chrono::steady_clock::now();
        std::filesystem::create_directories(out);
        const int csv_precision = static_cast<int>({output_precision});
        if (csv_precision < 1 || csv_precision > 17)
            throw std::runtime_error("simulation.output.precision must be between 1 and 17");
        CsvStream states;
        if constexpr ({'true' if output.states else 'false'}) {{
            states.open(out / "states.csv");
            if (!states) throw std::runtime_error("cannot open states.csv");
            states << "t";
            for (const auto name : state_names) states << ',' << name;
            states << '\\n';
        }}
        {signal_declarations_text}
        {signal_headers_text}
        {energy_declarations_text}
        {energy_header}
        double t = {_number(self.p.simulation.initial.t)};
        {diode_declaration}
        {conduction_sync}
        {projection_call}
        {"accept_history(t);" if history_members else ""}
        const double end = {run_end};
        const double output_period = {output_period_value};
        long long output_index = std::max<long long>(0, static_cast<long long>(std::ceil(t / output_period - 1e-9)));
        double next_output = output_index * output_period;
        constexpr std::array<double, {len(action_times)}> action_times{{{times}}};
        std::size_t action_index = 0;
        std::size_t snapshot_index = 0;
        double energy_tellegen_max_rel = 0.0;
        double energy_balance_max_rel = 0.0;
        auto snapshot = [&](bool final = false) {{
            sync(t);
            {continuous_limit_text}
            if constexpr ({'true' if output.signals else 'false'}) {{
                {continuous_ctrl_text}
                {plant_snapshot}
            }}
            if constexpr ({'true' if output.states else 'false'}) {{
                states.precision(final ? 17 : csv_precision);
                states << t;
                {snapshot_values}
                states << '\\n';
            }}
            {energy_snapshot}
            ++snapshot_index;
        }};
        while (true) {{
            double circuit_boundary = std::numeric_limits<double>::infinity();
            {next_circuit}
            if (action_index < action_times.size())
                circuit_boundary = std::min(circuit_boundary, action_times[action_index]);
            const double physical_boundary = {'std::min({circuit_boundary, ' + ', '.join(value for values in clocks.values() for value in values) + '})' if clocks else 'circuit_boundary'};
            const double boundary = std::min({{end, next_output, physical_boundary}});
            if (boundary > t + time_eps) {{
                {advance_method}(t, boundary);
            }} else {{
                t = boundary;
            }}
            sync(t);
            const bool circuit_due = circuit_boundary <= t + time_eps;
            const bool physical_due = physical_boundary <= t + time_eps;
            if (physical_due) {{
                {' '.join(adc_nodes)}
                bool actions_applied = false;
                while (action_index < action_times.size() && action_times[action_index] <= t + time_eps) {{
                    apply_action(action_index, t);
                    actions_applied = true;
                    ++action_index;
                }}
                if (actions_applied) {{ {boundary_call} sync(t); {'implicit_invalidate();' if uses_implicit_linearization else ''} }}
                {conduction_sync}
                bool trip_now = false;
                {' '.join(protect)}
                {'if (trip_now) { ' + boundary_call + ' }' if boundary_call else ''}
                {'if (trip_now) { ' + ' '.join(adc_accumulate) + ' }' if adc_accumulate else ''}
                if constexpr ({'true' if self.p.simulation.stop_on_trip else 'false'}) {{
                    if (trip_now) {{ snapshot(true); break; }}
                }}
                if (trip_now) sync(t);
                {' '.join(sense)}
                if constexpr ({'true' if output.signals else 'false'}) {{
                    {sampled_ctrl_text}
                }}
                {' '.join(actuate)}
                {boundary_call}
                {'if (trip_now) { ' + ' '.join(adc_accumulate) + ' }' if adc_accumulate else ''}
                {conduction_sync}
                if constexpr ({'true' if self.p.simulation.stop_on_trip else 'false'}) {{
                    if (trip_now) {{ snapshot(true); break; }}
                }}
                {'if (circuit_due || trip_now) sync<true>(t);' if adc_seed else ''}
            }}
            {"accept_history(t);" if history_members else ""}
            if (t >= end - time_eps) {{ snapshot(true); break; }}
            if (std::abs(next_output - t) < time_eps) {{
                snapshot();
                ++output_index;
                next_output = output_index * output_period;
            }}
        }}
        std::ofstream summary(out / "summary.json");
        const double wall_time = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - wall_start).count();
        summary << std::setprecision(17)
                << "{{\\n  \\"wall_time\\": " << wall_time << ','
                << "\\n  \\"n_rhs\\": " << n_rhs
                << ",\\n  \\"t_start\\": {_number(self.p.simulation.initial.t)},"
                << "\\n  \\"t_stop\\": " << t
                << ",\\n  \\"status\\": \\"" << (t >= end - time_eps ? "completed" : "stopped") << '\"'
                << ",\\n  \\"tripped\\": " << ({global_tripped} ? 1 : 0);
        {summary_text}
        {ph_summary}
        {energy_summary}
        summary << "\\n}}\\n";
        std::ofstream resolved(out / "simulation.pes");
        resolved << resolved_parameters(configured_parameters);
        return 0;
    }}
}};

int run(const std::filesystem::path& out, RuntimeParameters parameters = {{}}) {{
    return Simulator{{std::move(parameters)}}.run(out);
}}

}}  // namespace peslite_generated

int main(int argc, char** argv) {{
    try {{
        peslite_generated::RuntimeParameters parameters;
        std::filesystem::path out = {_cpp_string('output/' + self.name)};
        std::filesystem::path config;
        bool out_given = false;
        bool config_given = false;
        bool list_params = false;
        std::vector<std::string> assignments;
        for (int index = 1; index < argc; ++index) {{
            const std::string_view argument(argv[index]);
            if (argument == "--set") {{
                if (++index >= argc) throw std::runtime_error("--set expects PATH=VALUE");
                assignments.emplace_back(argv[index]);
            }} else if (argument.substr(0, 6) == "--set=") {{
                assignments.emplace_back(argument.substr(6));
            }} else if (argument == "--config") {{
                if (++index >= argc) throw std::runtime_error("--config expects PESFILE");
                config = argv[index]; config_given = true;
            }} else if (argument.substr(0, 9) == "--config=") {{
                config = std::string(argument.substr(9)); config_given = true;
            }} else if (argument == "--out") {{
                if (++index >= argc) throw std::runtime_error("--out expects DIRECTORY");
                out = argv[index]; out_given = true;
            }} else if (argument.substr(0, 6) == "--out=") {{
                out = std::string(argument.substr(6)); out_given = true;
            }} else if (argument == "--list-params") {{
                list_params = true;
            }} else if (argument == "--help" || argument == "-h") {{
                std::cout << "usage: peslite [--config PESFILE] [--set PATH=VALUE]... "
                             "[--out DIRECTORY] [--list-params]\\n";
                return 0;
            }} else if (!argument.empty() && argument.front() != '-' && !out_given) {{
                out = std::string(argument); out_given = true;
            }} else {{
                throw std::runtime_error("unknown argument '" + std::string(argument) + "'");
            }}
        }}
        if (config_given) peslite_generated::load_config(parameters, config);
        for (const auto& assignment : assignments)
            peslite_generated::set_parameter(parameters, assignment);
        if (list_params) {{ peslite_generated::list_parameters(parameters); return 0; }}
        return peslite_generated::run(out, std::move(parameters));
    }} catch (const std::exception& error) {{
        std::cerr << "peslite: " << error.what() << '\\n';
        return 1;
    }}
}}
'''
        return source


def _prepare_export(simulation, variables, reusable, *, params=None):
    """Rebuild privately and record the ordinary factories for either C++ target."""
    from ..solver.simulation import Simulation

    if not simulation._rebuildable:
        raise TypeError(
            "C++ export cannot safely reconstruct supplied instances; use parts factories instead"
        )
    p = simulation.p if params is None else params
    event_parameters = {
        path
        for change in p.changes
        for path in change.values
        if path not in change.connections
    }
    parameterized = bool(variables or event_parameters)
    initializations = []
    recorder = lambda part, factory, parameters: initializations.append((part, factory, parameters))
    token = _PARAMETER_RECORDER.set(recorder if parameterized else None)
    try:
        prepared = (simulation if reusable and not parameterized and p is simulation.p else
                    Simulation(p, parts=simulation._factories,
                               interface_text=simulation.interface_text))
    finally:
        _PARAMETER_RECORDER.reset(token)
    return prepared, initializations


def _parameter_generator(prepared, name, variables, initializations, *, constants=None):
    """Combine target constants and common specialization in one shared parameter rebuild."""
    prepared.system.plan_export()
    common = "common" in variables
    variables = tuple("all" if path == "common" else path for path in variables)
    generator = _CppGenerator(prepared, name, variables, initializations)
    excluded = set(constants(generator.runtime)) if constants is not None else set()
    model = None
    diagnostics = []
    if common:
        model = _ModelGenerator(
            prepared, generator.runtime, zoh_initial=generator.zoh_initial
        )
        sensitive = {path for item in model.diagnostics for path in item["parameters"]}
        if sensitive:
            diagnostics.append({
                "code": "common-constants",
                "parameters": tuple(sorted(sensitive)),
                "message": "common keeps detected structure-sensitive parameters constant: "
                + ", ".join(sorted(sensitive)),
            })
            excluded.update(sensitive)
    if excluded:
        generator = _CppGenerator(prepared, name, variables, initializations, exclude=excluded)
        model = None
    return generator, model, diagnostics


@_exporter("cpp")
def _export_cpp(simulation: Any, out_dir: Path, name: str,
                variables: tuple[str, ...], reusable: bool) -> ExportResult:
    """Write one self-contained, parameter-specialised C++17 translation unit."""
    prepared, initializations = _prepare_export(simulation, variables, reusable)
    settings = prepared.p.simulation.solver
    actual = prepared.solver
    implicit = _uses_implementation(actual, ImplicitSolver)
    supported = ((_uses_implementation(actual, FixedStepSolver) or implicit)
                 and settings.type == "fixed"
                 and actual.method == settings.method and actual.dt == settings.dt
                 and (not implicit or (actual.rtol, actual.atol) == (settings.rtol, settings.atol)))
    supported = supported or (_uses_implementation(actual, DormandPrince45)
                              and settings.type == "adaptive" and settings.method == "DP45"
                              and (actual.rtol, actual.atol, actual.max_step)
                              == (settings.rtol, settings.atol, settings.max_step))
    if not supported:
        raise TypeError("C++ export needs a supported solver matching simulation.solver; "
                        "multirate schedules are not lowered, and a solver replacement cannot be silently substituted")
    t0 = prepared.p.simulation.initial.t
    model = prepared.system.model
    y = prepared._apply_initial(t0)
    # Native initialization settles natural modes before applying state projections. Building
    # timer metadata must not project an uninitialized mode and alter another initial state.
    plant = Plant(model, y)
    # Native control initialization always runs in the executable, including constant exports.
    for unit in prepared.system.units.values():
        unit.begin_timing(t0, plant, unit.name in prepared._continued,
                          unit.name in prepared._windows_given)
    plant.read_state()
    plant.outputs(t0)

    # Capture held inputs only after the ordinary Python initialization contract has restored
    # states, selected circuit modes and refreshed every same-time sampled value.
    generator, generated_model, diagnostics = _parameter_generator(
        prepared, name, variables, initializations
    )

    if generated_model is None:
        generated_model = _ModelGenerator(
            prepared, generator.runtime, zoh_initial=generator.zoh_initial
        )
    code = generator.source(generated_model)
    out_dir.mkdir(parents=True, exist_ok=True)
    source = out_dir / "peslite.cpp"
    source.write_text(code, encoding="utf-8")
    return ExportResult("cpp", out_dir, (source,), tuple(diagnostics + generator.diagnostics))


_COMPILE_FLAGS = ("-O3", "-DNDEBUG", "-std=c++17")


@dataclass(frozen=True)
class _CppBuild:
    executable: Path
    cache_hit: bool


def _compiler(command: str | None = None) -> tuple[str, ...]:
    words = tuple(shlex.split(command or os.environ.get("CXX", "c++")))
    if not words:
        raise ValueError("CXX must name a C++ compiler")
    resolved = shutil.which(words[0])
    if resolved is None:
        raise OSError(f"C++ compiler {words[0]!r} was not found")
    return (str(Path(resolved).resolve()), *words[1:])


def _compiler_identity(command: tuple[str, ...]) -> bytes:
    result = subprocess.run(
        [*command, "--version"], check=True, capture_output=True, text=False, timeout=15
    )
    return (b"\0".join((os.fsencode(command[0]), *map(os.fsencode, command[1:])))
            + b"\0" + result.stdout)


@contextmanager
def _build_lock(path: Path, timeout: float = 120.0):
    started = time.monotonic()
    while True:
        try:
            descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            if time.monotonic() - started >= timeout:
                raise TimeoutError(f"timed out waiting for C++ build lock {path}") from None
            time.sleep(0.05)
        else:
            os.close(descriptor)
            break
    try:
        yield
    finally:
        path.unlink(missing_ok=True)


def compile_source(
    source: str | Path,
    *,
    cache_dir: str | Path | None = None,
    compiler: str | None = None,
) -> _CppBuild:
    """Compile exported C++ through a cache keyed by source and toolchain identity."""
    source = Path(source)
    command = _compiler(compiler)
    base = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    root = Path(cache_dir) if cache_dir is not None else base / "peslite" / "cpp"
    root.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    digest.update(source.read_bytes())
    digest.update(b"\0compiler\0")
    digest.update(_compiler_identity(command))
    digest.update(b"\0flags\0")
    digest.update(b"\0".join(map(os.fsencode, _COMPILE_FLAGS)))
    digest.update(b"\0platform\0")
    digest.update(f"{platform.system()}-{platform.machine()}".encode())
    executable = root / digest.hexdigest()
    if executable.is_file():
        return _CppBuild(executable, True)
    with _build_lock(root / f"{executable.name}.lock"):
        if executable.is_file():
            return _CppBuild(executable, True)
        with tempfile.TemporaryDirectory(prefix=f".{executable.name}-", dir=root) as directory:
            candidate = Path(directory) / "peslite"
            result = subprocess.run(
                [*command, *_COMPILE_FLAGS, str(source), "-o", str(candidate)],
                capture_output=True,
                text=True,
            )
            if result.returncode:
                detail = result.stderr.strip() or result.stdout.strip()
                raise RuntimeError(
                    f"C++ compilation failed with exit code {result.returncode}: {detail}"
                )
            candidate.chmod(0o755)
            os.replace(candidate, executable)
    return _CppBuild(executable, False)
