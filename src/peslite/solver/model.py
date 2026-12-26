"""Continuous-time model: what a subsystem is, subsystems connected by signals into one model, and
named states and automatically solved algebraic signal loops.

A subsystem has ``state``, ``input`` and ``output`` records (:class:`Bag`) and state derivatives; the
:class:`Model` packs the states of its subsystems into a flat real vector (two entries per complex
state) named ``<subsystem>.<state>`` and evaluates their outputs and connections in signal order.
Strongly connected output/input dependencies are detected during assembly and reduced to
internally solved algebraic groups; individual subsystems do not need case-specific break rules.
Every part with a state (a model, a controller, a PWM peripheral, a solver) is :class:`Stateful`: it
gives its state by name, parts are composed by dotted names (``vsc.ctrl.SRFPLL``), flattened to the
real columns of ``states.csv`` and resolved from ``initial.states`` values.
"""

from __future__ import annotations

import cmath
import inspect
import keyword
import linecache
import math
import numbers
import re
import sys
import weakref
from collections import Counter, deque
from dataclasses import Field, dataclass, field
from functools import lru_cache
from hashlib import blake2b
from types import MethodType
from typing import (Any, Callable, ClassVar, Iterable, Mapping, Protocol, Sequence,
                    get_args, get_origin, get_type_hints, runtime_checkable)

import numpy as np
from numpy.typing import NDArray

from ..defaults import (DEFAULT_ALGEBRAIC_ATOL, DEFAULT_ALGEBRAIC_MAX_ITERATIONS,
                        DEFAULT_ALGEBRAIC_RTOL, DEFAULT_PH_REPORT_RTOL)
from . import energy as _energy
from .differentiation import directional_derivative
from .timing import TIME_EPS, PeriodicClock

__all__ = ["ConfigError", "LocatedZero", "Bag", "Empty", "record_type", "OutputMethod", "Subsystem",
           "BlackBoxSubsystem", "Model", "SolverCheck", "SolverRegion", "SpectralBound",
           "GroupPlan", "Stateful", "StateRegistry", "join", "gather", "scatter", "flatten", "resolve",
           "expand_aliases", "assign"]


# ------------------------------------------------------------------ subsystems

class ConfigError(ValueError):
    """Invalid model or solver configuration."""


def _resolved_hints(cls: type) -> dict[str, Any]:
    """Type hints of ``cls``, resolved in the modules and namespaces of its whole MRO."""
    namespace, localns = {}, {}
    for base in reversed(cls.__mro__):
        namespace.update(vars(sys.modules[base.__module__]))
        localns.update(vars(base))
    return get_type_hints(cls, globalns=namespace, localns=localns)


def _parameter_type(cls: type, *, type_name: str | None = None) -> type:
    """Make a plain parameter declaration immutable and keyword-only.

    Existing dataclasses keep their established constructor contract. New component, loop and
    event parameter declarations need only annotations and defaults; every registration and
    syntax-construction path applies this policy once.
    """
    if not isinstance(cls, type):
        raise TypeError("parameters must be declared by a class")
    if cls.__dict__.get("_peslite_parameter_type", False):
        return cls
    parameters = cls.__dict__.get("__dataclass_params__")
    if parameters is not None:
        if not parameters.frozen:
            raise TypeError(f"{cls.__name__} parameters must be frozen")
    else:
        annotations = inspect.get_annotations(cls)
        if type_name is not None and "type" not in annotations:
            cls.__annotations__ = {"type": str, **annotations}
            cls.type = field(default=type_name, metadata={"structural": True})
        for base in cls.__bases__:
            if base is not object and getattr(base, "__annotations__", None):
                _parameter_type(base)

    def visit(annotation: Any) -> None:
        origin = get_origin(annotation)
        if origin is not None:
            for argument in get_args(annotation):
                visit(argument)
        elif (isinstance(annotation, type)
              and annotation is not cls
              and (any(isinstance(value, Field) for value in vars(annotation).values())
                   or annotation.__name__ == "Params"
                   or (annotation.__module__ == cls.__module__
                       and annotation.__qualname__.startswith(cls.__qualname__ + ".")))
              and getattr(annotation, "__annotations__", None)):
            _parameter_type(annotation)

    for annotation in _resolved_hints(cls).values():
        visit(annotation)
    if parameters is None:
        cls = dataclass(frozen=True, kw_only=True)(cls)
    cls._peslite_parameter_type = True
    return cls


def commutation_tolerance(t: float) -> float:
    """Absolute time resolution shared by commutation owners and their dispatcher."""
    return 1e-15 * max(1.0, abs(t))


class LocatedZero:
    """The sign of a signal (a current) between its exactly located zeros.

    Values are compared with the *residual* the signal had at its last located zero, not with
    zero, so the solver's residual at that instant does not register as another crossing.
    ``sign`` is +1 or -1 while the signal keeps that sign and 0 while it is held at its zero.
    """

    __slots__ = ("sign", "residual")

    def __init__(self, sign: float = 0.0, residual: float = 0.0) -> None:
        self.sign = float(sign)
        self.residual = float(residual)

    def offset(self, value: float) -> float:
        return value - self.residual

    def margin(self, value: float, tolerance: float = 0.0) -> float:
        """Nonnegative while ``value`` remains within ``tolerance`` of its valid half-line."""
        offset = value - self.residual
        return tolerance + self.sign * offset if self.sign else tolerance - abs(offset)

    def locate(self, value: float, sign: float) -> None:
        """Record a located zero with residual ``value``; the signal continues with ``sign``."""
        self.residual = _real(value)
        self.sign = _real(sign)


def _real(value):
    """Normalize scalar numbers while preserving their arithmetic semantics."""
    if type(value) is float:
        return value
    if hasattr(value, "item"):
        scalar = value.item()
        if scalar is value:
            return scalar
        value = scalar
    return value if isinstance(value, numbers.Real) else float(value)


def _complex(value):
    """Normalize complex numbers while preserving their arithmetic semantics."""
    if hasattr(value, "item"):
        value = value.item()
    return value + 0j if isinstance(value, numbers.Number) else complex(value)


def _integer(value):
    """Integral scalar normalization without erasing a number's arithmetic semantics."""
    if isinstance(value, numbers.Integral):
        return value
    truncate = getattr(value, "__trunc__", None)
    return truncate() if truncate is not None else int(value)


class Bag:
    """Record whose fields default to ``0.0`` unless supplied as keywords."""

    __slots__ = ()

    def __init__(self, **kwargs):
        for name in self.__slots__:
            setattr(self, name, kwargs.get(name, 0.0))


class Empty(Bag):
    """Record with no fields."""

    __slots__ = ()


@lru_cache(maxsize=None)
def record_type(name: str, fields: tuple[str, ...]) -> type[Bag]:
    """Return one shared fixed-record class for a name and ordered field layout."""
    return type(name, (Bag,), {"__slots__": fields})


def _record_fields(record: Any) -> tuple[str, ...]:
    """Return stored fields in declaration order for any PESLite record.

    Fixed records declare ``__slots__`` (or named-tuple ``_fields``), while extension records may
    add instance attributes dynamically. This is the single field-discovery contract used by the
    model, circuit compiler and native exporter.
    """
    names: list[str] = []
    for cls in reversed(type(record).__mro__):
        declared = getattr(cls, "__slots__", ())
        if isinstance(declared, str):
            declared = (declared,)
        names.extend(name for name in declared if name not in names)
    names.extend(name for name in getattr(type(record), "_fields", ()) if name not in names)
    dynamic = vars(record) if hasattr(record, "__dict__") else {}
    names.extend(name for name in dynamic if name not in names)
    return tuple(names)


def _public_fields(record: Any) -> tuple[str, ...]:
    """Return the public, non-callable fields exposed by a model record."""
    return tuple(
        name for name in _record_fields(record)
        if not name.startswith("_") and not callable(getattr(record, name))
    )


@dataclass(frozen=True)
class OutputMethod:
    """One output method of a subsystem and its direct input dependencies.

    ``method``: name of a method taking ``t``; ``inputs``: ``input`` fields it reads;
    ``outputs``: ``output`` fields it writes. Every output field needs exactly one producer.
    ``rhs`` may be false when no state derivative of the owning subsystem reads the stage.  The
    model still includes it when an RHS-required downstream signal depends on its outputs. A
    state-derivative preparation stage may have no outputs when ``rhs`` is true.
    """

    method: str
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    rhs: bool = True


_IDENTIFIERS = re.compile(r"\b[A-Za-z_]\w*\b")


@dataclass(frozen=True)
class _InlineProgram:
    """Straight-line implementation of a generated subsystem method.

    Generated physical models may expose their already compiled statements to :class:`Model`.
    The model scheduler then places those statements directly in its evaluation program instead
    of calling through one Python method per component. ``results`` contains the expressions
    returned by an RHS method; output methods leave it empty.
    """

    statements: tuple[str, ...]
    results: tuple[str, ...]
    namespace: Mapping[str, Any]

    @classmethod
    def capture(cls, statements, results, namespace):
        """Retain just the bindings referenced by the generated code."""
        used = set(_IDENTIFIERS.findall("\n".join((*statements, *results))))
        return cls(tuple(statements), results, {k: v for k, v in namespace.items() if k in used})

    def substitute(self, names, records=()):
        """Rename identifiers in one pass, without rewriting replacement text."""
        def rename(match):
            return names.get(match[0], match[0])

        def rewrite(source):
            for name, replacement in records:
                source = source.replace(name, replacement)
            return _IDENTIFIERS.sub(rename, source)

        return [rewrite(line) for line in self.statements], tuple(map(rewrite, self.results))


@runtime_checkable
class Subsystem(Protocol):
    """Continuous block with ``state``, ``input`` and ``output`` records and state derivatives.

    ``state_names``: packing order (a complex state takes two real entries);
    ``outputs_need_inputs``: whether ``set_outputs`` reads ``input``; optional ``output_stages``
    (tuple of :class:`OutputMethod`) replaces ``set_outputs``. A subsystem may declare real-state
    unilateral constraints as ``state_bounds = {name: (lower, upper)}``, using ``None`` for an
    open side. An optional ``project_state()`` enforces coupled constraints on the component's
    own state. The host applies projections after integration and when preparing audit states;
    they must be idempotent and must not change other components or discrete modes.
    ``output`` and connected ``input`` fields are current when ``rhs`` runs.
    """

    state: Any
    input: Any
    output: Any
    state_names: ClassVar[tuple[str, ...]]
    outputs_need_inputs: ClassVar[bool]

    def set_outputs(self, t: float) -> None:
        """Update ``output`` from ``state`` (and ``input`` if ``outputs_need_inputs``)."""

    def rhs(self, t: float) -> Sequence[complex | float]:
        """Time derivatives of the states, in ``state_names`` order."""


def _black_box_record(
    spec: Sequence[str] | Mapping[str, Any], label: str,
) -> tuple[tuple[str, ...], Bag]:
    """Build one named :class:`Bag` record from names or initial values."""
    if isinstance(spec, Mapping):
        entries = tuple(spec.items())
    else:
        if isinstance(spec, (str, bytes)):
            raise TypeError(f"{label} must be a sequence of names or a mapping of initial values")
        entries = tuple((name, 0.0) for name in spec)
    names = tuple(name for name, _value in entries)
    if any(not isinstance(name, str) or not name.isidentifier() or keyword.iskeyword(name)
           for name in names):
        raise ValueError(f"{label} names must be valid identifiers")
    if len(set(names)) != len(names):
        raise ValueError(f"{label} names must be unique")
    for name, value in entries:
        if not isinstance(value, numbers.Number):
            raise TypeError(f"{label} field {name!r} must have a scalar numeric initial value")
    record_class = record_type(f"_BlackBox_{label}", names)
    return names, record_class(**dict(entries))


def _black_box_values(record: Any, names: Sequence[str]) -> NDArray:
    """Allocate a real or complex floating vector for a fixed named record."""
    values = [getattr(record, name) for name in names]
    dtype = complex if any(np.iscomplexobj(value) for value in values) else float
    return np.asarray(values, dtype=dtype)


def _black_box_scalar_type(value: numbers.Number) -> type:
    """Canonical scalar type retained when a black-box state is restored or updated."""
    if isinstance(value, bool):
        return bool
    if isinstance(value, numbers.Integral):
        return int
    return complex if np.iscomplexobj(value) else float


class BlackBoxSubsystem:
    """Adapt array-valued callables to the ordinary continuous :class:`Subsystem` protocol.

    ``inputs`` and ``outputs`` are ordered names or mappings to initial scalar values. With no
    ``state``, ``output`` is called as ``output(t, inputs)`` and the subsystem is stateless. A
    stateful model supplies initial values as a mapping, or a vector whose entries are registered
    as ``state_0``, ``state_1`` and so on. Continuous state supplies ``rhs``; discrete state supplies
    ``update`` and ``period``. Their callables use ``function(t, state, inputs)``. PESLite owns and
    passes the state on every evaluation, so the callables must not keep hidden dynamic state.

    The callables accept and return scalar or one-dimensional array-like values. ``feedthrough``
    names the current inputs read by ``output`` and defaults to all inputs. The declaration becomes
    an ordinary :class:`OutputMethod`, so dependency sorting and algebraic-loop handling remain in
    :class:`Model`.

    A discrete model uses the same ``begin``, ``next_time``, ``sense`` and ``actuate`` event phases
    as a converter unit. The optional energy declaration uses the ordinary
    :class:`~peslite.solver.energy.Energetic` members, or ``observer=True`` for a non-loading model.
    Set ``cpp_export=False`` when a callable depends on a runtime that native export cannot lower.
    """

    def __init__(
        self,
        output: Callable[..., Any],
        *,
        inputs: Sequence[str] | Mapping[str, Any],
        outputs: Sequence[str] | Mapping[str, Any],
        state: NDArray | Sequence[complex | float] | Mapping[str, complex | float] | None = None,
        rhs: Callable[..., Any] | None = None,
        update: Callable[..., Any] | None = None,
        period: float | None = None,
        offset: float = 0.0,
        feedthrough: Sequence[str] | None = None,
        cpp_export: bool = True,
        observer: bool = False,
        ports: Sequence[_energy.Port] | None = None,
        storage: Sequence[_energy.StoragePort] | None = None,
        dissipated_power: Callable[[Any], float] | None = None,
        supplied_power: Callable[[Any], float] | None = None,
    ) -> None:
        if not callable(output):
            raise TypeError("output must be callable")
        if not isinstance(cpp_export, bool):
            raise TypeError("cpp_export must be a boolean")
        self.cpp_export = cpp_export
        self.input_names, self.input = _black_box_record(inputs, "inputs")
        self.output_names, self.output = _black_box_record(outputs, "outputs")
        if not self.output_names:
            raise ValueError("outputs must contain at least one name")

        if state is None:
            state_values: Mapping[str, complex | float] = {}
        elif isinstance(state, Mapping):
            state_values = state
        else:
            if isinstance(state, (str, bytes)):
                raise TypeError("state must be a numeric sequence or a mapping of initial values")
            state_values = {f"state_{index}": value for index, value in enumerate(state)}
        all_state_names, self.state = _black_box_record(state_values, "state")
        continuous = rhs is not None
        discrete = update is not None or period is not None
        if all_state_names:
            if continuous == discrete:
                raise TypeError("a stateful black box requires exactly one of rhs or update with period")
            if continuous and not callable(rhs):
                raise TypeError("rhs must be callable")
            if discrete and (not callable(update) or period is None):
                raise TypeError("a discrete black box requires a callable update and period")
        elif rhs is not None or update is not None or period is not None:
            raise TypeError("a stateless black box does not use rhs, update or period")

        self._state_names = all_state_names
        self._state_types = tuple(
            _black_box_scalar_type(getattr(self.state, name)) for name in all_state_names
        )
        self.state_names = all_state_names if continuous else ()
        self._sampled_state_names = all_state_names if discrete else ()
        self.clock = None
        self._clock_index = 0
        self._pending = None
        self._call_output = output if all_state_names else lambda t, _x, u: output(t, u)
        self._call_rhs = rhs if continuous else None
        self._call_update = update if discrete else None
        if discrete:
            if not math.isfinite(period) or period <= 0.0:
                raise ValueError("period must be finite and positive")
            if not (math.isfinite(offset) and 0.0 <= offset < period):
                raise ValueError(f"offset must be in [0, period), got {offset}")
            self.clock = PeriodicClock(period, offset)
        elif offset:
            raise ValueError("offset is only valid for a discrete black box")

        declared = (ports, storage, dissipated_power, supplied_power)
        if observer:
            if any(item is not None for item in declared):
                raise ValueError("an observer black box declares no ports, storage or power")
            self.observer = True
        elif any(item is not None for item in declared):
            def zero_power(_subsystem):
                return 0.0

            self.ports, self.storage = tuple(ports or ()), tuple(storage or ())
            self.dissipated_power = MethodType(dissipated_power or zero_power, self)
            self.supplied_power = MethodType(supplied_power or zero_power, self)

        dependencies = self.input_names if feedthrough is None else tuple(feedthrough)
        if len(set(dependencies)) != len(dependencies):
            raise ValueError("feedthrough input names must be unique")
        unknown = set(dependencies) - set(self.input_names)
        if unknown:
            raise ValueError(f"feedthrough contains unknown inputs {sorted(unknown)}")
        self.outputs_need_inputs = bool(dependencies)

        rate_fields: dict[int, str] = {}
        rate_by_source: dict[str, str] = {}
        used_names = set(self.output_names)
        if not dependencies:
            for port in tuple(ports or ()):
                effort_record, _, effort_field = (port.effort or "").partition(".")
                flow_record, _, flow_field = (port.flow or "").partition(".")
                if (effort_record, flow_record) == ("input", "output"):
                    rate_attribute, source_field = "flow_rate", flow_field
                elif (effort_record, flow_record) == ("output", "input"):
                    rate_attribute, source_field = "effort_rate", effort_field
                else:
                    continue
                if getattr(port, rate_attribute) is not None:
                    continue
                if source_field not in self.output_names:
                    raise ValueError(
                        f"physical port source {source_field!r} is not a black-box output"
                    )
                rate_name = rate_by_source.get(source_field)
                if rate_name is None:
                    rate_name = f"_rate_{source_field}"
                    suffix = 1
                    while rate_name in used_names:
                        suffix += 1
                        rate_name = f"_rate_{source_field}_{suffix}"
                    used_names.add(rate_name)
                    rate_by_source[source_field] = rate_name
                    rate_fields[self.output_names.index(source_field)] = rate_name
                setattr(port, rate_attribute, f"output.{rate_name}")

        if rate_fields:
            initial = {name: getattr(self.output, name) for name in self.output_names}
            initial.update({name: 0.0 for name in rate_fields.values()})
            _all_output_names, self.output = _black_box_record(initial, "outputs")
        self._rate_fields = tuple(rate_fields.items())
        stages = [OutputMethod("set_outputs", tuple(dependencies), self.output_names)]
        if self._rate_fields:
            rate_inputs = self.input_names if continuous else ()
            stages.append(OutputMethod(
                "set_output_rates", tuple(rate_inputs),
                tuple(name for _index, name in self._rate_fields),
            ))
        self.output_stages = tuple(stages)

        self._input_values = _black_box_values(self.input, self.input_names)
        self._state_values = _black_box_values(self.state, self._state_names)

    @staticmethod
    def _result(values: Any, size: int, label: str) -> NDArray:
        result = np.asarray(values).reshape(-1)
        if result.size != size:
            raise ValueError(f"black-box {label} returned {result.size} values; expected {size}")
        return result

    @staticmethod
    def _scalar(value: Any) -> Any:
        return value.item() if isinstance(value, np.generic) else value

    @staticmethod
    def _read(record: Any, names: Sequence[str], values: NDArray) -> NDArray:
        for index, name in enumerate(names):
            value = getattr(record, name)
            if (values.dtype.kind not in ("c", "O")
                    and not isinstance(value, numbers.Number)):
                values = values.astype(object)
            elif values.dtype.kind != "c" and np.iscomplexobj(value):
                values = values.astype(complex)
            values[index] = value
        return values

    def _arguments(self) -> tuple[NDArray, NDArray]:
        self._state_values = self._read(self.state, self._state_names, self._state_values)
        self._input_values = self._read(self.input, self.input_names, self._input_values)
        return self._state_values, self._input_values

    def set_outputs(self, t: float) -> None:
        state, inputs = self._arguments()
        values = self._result(self._call_output(t, state, inputs), len(self.output_names), "output")
        for name, value in zip(self.output_names, values):
            setattr(self.output, name, self._scalar(value))

    def set_output_rates(self, t: float) -> None:
        """Publish total rates of non-feedthrough physical outputs."""
        state, inputs = self._arguments()
        state_rate = (
            self._result(self._call_rhs(t, state, inputs), len(self._state_names), "rhs")
            if self._call_rhs is not None else np.zeros(len(self._state_names))
        )
        point = np.concatenate(([t], state))
        direction = np.concatenate(([1.0], state_rate))

        def evaluate(candidate: np.ndarray) -> NDArray:
            return self._result(
                self._call_output(candidate[0], candidate[1:], inputs),
                len(self.output_names),
                "output",
            )

        rates = directional_derivative(evaluate, point, direction)
        for index, name in self._rate_fields:
            setattr(self.output, name, self._scalar(rates[index]))

    def rhs(self, t: float) -> Sequence[complex | float]:
        if self._call_rhs is None:
            return ()
        state, inputs = self._arguments()
        values = self._result(self._call_rhs(t, state, inputs), len(self.state_names), "rhs")
        return tuple(self._scalar(value) for value in values)

    def get_state(self) -> dict[str, complex | float]:
        """Return discrete state; continuous state is already owned by :class:`Model`."""
        return {name: getattr(self.state, name) for name in self._sampled_state_names}

    def set_state(self, values: Mapping[str, Any]) -> None:
        """Restore any subset of the registered discrete state."""
        unknown = set(values) - set(self._sampled_state_names)
        if unknown:
            raise KeyError(f"unknown discrete black-box states {sorted(unknown)}")
        for name, scalar_type in zip(self._state_names, self._state_types):
            if name in values:
                setattr(self.state, name, scalar_type(values[name]))

    def begin(self, t: float, plant: Any, continued: bool, window_given: bool) -> None:
        """Position the update clock for a fresh or continued run."""
        self._clock_index = int(self.clock.start_index(t, continued))
        self._pending = None

    def next_time(self) -> float:
        """Return the next update time."""
        return self.clock.at(self._clock_index)

    def next_state(self, t: float) -> NDArray:
        """Calculate, without committing, the state after the update at ``t``."""
        state, inputs = self._arguments()
        return self._result(self._call_update(t, state, inputs), len(self._state_names), "update")

    def sense(self, t: float, plant: Any) -> None:
        """Sample a due update before any event owner commits at ``t``."""
        if self.next_time() <= t + TIME_EPS:
            plant.outputs(t)
            self._pending = self.next_state(t)

    def actuate(self, t: float, plant: Any) -> bool:
        """Commit a sampled update as a plant change; a model subsystem never trips."""
        if self._pending is not None:
            with plant.change(t):
                for name, value, scalar_type in zip(
                        self._state_names, self._pending, self._state_types):
                    setattr(self.state, name, scalar_type(value))
            self._pending = None
            self._clock_index += 1
        return False


# ------------------------------------------------------------------ named states

@runtime_checkable
class Stateful(Protocol):
    """Named state access for initialization and continuation.

    ``get_state()`` returns ``{name: float | complex | bool}`` (``""`` names the part itself);
    ``set_state(values)`` accepts any subset of those names.
    """

    def get_state(self) -> dict[str, Any]: ...

    def set_state(self, values: Mapping[str, Any]) -> None: ...


@dataclass(frozen=True)
class _RegisteredState:
    """One state whose public path and table columns were fixed during assembly."""

    local_name: str
    name: str
    columns: tuple[str, ...]
    kind: str


@dataclass(frozen=True)
class _RegisteredPart:
    """One state owner and its fixed local schema."""

    prefix: str
    part: Any
    states: tuple[_RegisteredState, ...]


def _state_kind(value: Any) -> str:
    if isinstance(value, complex):
        return "complex"
    if isinstance(value, bool):
        return "bool"
    return "real"


class StateRegistry:
    """The immutable state-name layout of one assembled simulation.

    Part names and their local state names are read once while the registry is built.  Later reads
    use that registered layout: a part may change state *values*, but it may not add, remove or
    change the representation of states during a run.  This makes ownership and the columns of the
    state table construction-time properties instead of consequences of repeated dictionary merges.
    """

    def __init__(self, parts: Mapping[str, Any] | Iterable[tuple[str, Any]]) -> None:
        groups: list[_RegisteredPart] = []
        names: dict[str, str] = {}
        columns: dict[str, str] = {}
        bools: set[str] = set()
        prefixes: dict[str, str] = {}
        items = parts.items() if isinstance(parts, Mapping) else parts
        for prefix, part in items:
            owner = type(part).__name__
            if prefix in prefixes:
                raise ConfigError(
                    f"state prefix {prefix!r} is assigned to both {prefixes[prefix]!r} and {owner!r}"
                )
            prefixes[prefix] = owner
            get = getattr(part, "get_state", None)
            if get is None:
                continue
            values = get()
            if not isinstance(values, Mapping):
                raise TypeError(f"{type(part).__name__}.get_state() must return a mapping")
            registered: list[_RegisteredState] = []
            owner = prefix or type(part).__name__
            for local_name, value in values.items():
                if not isinstance(local_name, str):
                    raise TypeError(
                        f"{type(part).__name__}.get_state() returned non-string name {local_name!r}"
                    )
                name = join(prefix, local_name)
                if name in names:
                    raise ConfigError(
                        f"state name {name!r} is produced by both {names[name]!r} and {owner!r}"
                    )
                kind = _state_kind(value)
                state_columns = ((name + ".re", name + ".im") if kind == "complex" else (name,))
                for column in state_columns:
                    if column in columns:
                        raise ConfigError(
                            f"state-table column {column!r} is produced by both "
                            f"{columns[column]!r} and {name!r}"
                        )
                    columns[column] = name
                names[name] = owner
                if kind == "bool":
                    bools.add(name)
                registered.append(_RegisteredState(local_name, name, state_columns, kind))
            groups.append(_RegisteredPart(prefix, part, tuple(registered)))
        self._groups = tuple(groups)
        self.names = tuple(names)
        self.columns = tuple(columns)
        self.boolean_names = frozenset(bools)

    def read(self, prefixes: Iterable[str] | None = None) -> dict[str, Any]:
        """Read current values using the paths registered during assembly."""
        selected = None if prefixes is None else set(prefixes)
        out: dict[str, Any] = {}
        for group in self._groups:
            if selected is not None and group.prefix not in selected:
                continue
            values = group.part.get_state()
            for state in group.states:
                out[state.name] = values[state.local_name]
        return out

    @property
    def discrete_names(self) -> frozenset[str]:
        """Discrete coordinates from state values and optional owner lifecycle declarations.

        This view is requested by post-run loop maps, not maintained as another state layout.
        Float-valued lifecycle state such as a protection timer must be declared by its owner;
        boolean and integer state is discrete without a declaration.
        """
        names = set()
        for group in self._groups:
            declared = set(getattr(group.part, "discrete_state_names", ()))
            values = group.part.get_state()
            for state in group.states:
                if state.local_name in declared or isinstance(values[state.local_name], (bool, int)):
                    names.add(state.name)
        return frozenset(names)

    @property
    def angle_names(self) -> frozenset[str]:
        """States an owner declares as angles (rad) in ``angle_state_names``: compared and
        differenced modulo a turn by post-run loop maps."""
        names = set()
        for group in self._groups:
            declared = set(getattr(group.part, "angle_state_names", ()))
            names.update(state.name for state in group.states if state.local_name in declared)
        return frozenset(names)

    @property
    def linearization_columns(self) -> tuple[str, ...]:
        """Existing columns retained by an owner's optional smooth-coordinate declaration.

        Non-modal history remains in restart and recurrence checks without becoming an
        independent smooth coordinate. Owners without a declaration retain their complete schema.
        """
        columns = []
        for group in self._groups:
            selected = getattr(group.part, "linearization_state_names", None)
            selected = None if selected is None else set(selected)
            for state in group.states:
                if selected is None or state.local_name in selected:
                    columns.extend(state.columns)
        return tuple(columns)

    def periodic_state(self, row: Mapping[str, float]) -> dict[str, float]:
        """Compare existing snapshots in an owner's logical, rather than storage, order.

        An optional ``periodic_state(values)`` projects an owner's local named states onto
        equivalent existing columns, for example a ring buffer in chronological order.
        The original restart row and registered layout are not changed.
        """
        result = dict(row)
        for group in self._groups:
            project = getattr(group.part, "periodic_state", None)
            if project is None:
                continue
            local = {state.local_name: (complex(*(row[key] for key in state.columns))
                                       if state.kind == "complex" else row[state.name])
                     for state in group.states}
            projected = flatten(project(local))
            for state in group.states:
                for key in state.columns:
                    local_key = key[len(group.prefix) + 1:] if group.prefix else key
                    if local_key in projected:
                        result[key] = projected[local_key]
                    else:
                        result.pop(key, None)
        return result

    def overwritten_columns(self, period: float) -> frozenset[str]:
        """Registered columns an owner proves are overwritten before any read in a map.

        Owners without the optional declaration retain exhaustive differentiation. These
        columns remain in restart, recurrence checks and the resulting transition matrix.
        """
        columns = set()
        for group in self._groups:
            declare = getattr(group.part, "overwritten_state_names", None)
            if declare is None:
                continue
            overwritten = set(declare(period))
            for state in group.states:
                if state.local_name in overwritten:
                    columns.update(state.columns)
        return frozenset(columns)

    def read_flat(self, prefixes: Iterable[str] | None = None) -> dict[str, float]:
        """Read the fixed real-valued state-table columns using the registered layout.

        Construction fixes each owner's names, representations and output columns.  The normal
        snapshot path therefore trusts that contract: it avoids rebuilding a set of names or
        rediscovering every value's kind.  A custom owner must not change its state schema after
        the registry has been constructed.
        """
        selected = None if prefixes is None else set(prefixes)
        out: dict[str, float] = {}
        for group in self._groups:
            if selected is not None and group.prefix not in selected:
                continue
            values = group.part.get_state()
            for state in group.states:
                value = values[state.local_name]
                if state.kind == "complex":
                    out[state.columns[0]] = value.real
                    out[state.columns[1]] = value.imag
                elif state.kind == "bool":
                    out[state.columns[0]] = 1.0 if value else 0.0
                else:
                    out[state.columns[0]] = float(value)
        return out

    def load(self, values: Mapping[str, Any], prefixes: Iterable[str] | None = None) -> None:
        """Load a subset of registered values into selected owners."""
        if not values:
            return
        selected = None if prefixes is None else set(prefixes)
        for group in self._groups:
            if selected is not None and group.prefix not in selected:
                continue
            own = {state.local_name: values[state.name]
                   for state in group.states if state.name in values}
            if not own:
                continue
            set_state = getattr(group.part, "set_state", None)
            if set_state is None:
                owner = group.prefix or type(group.part).__name__
                raise ConfigError(f"state owner {owner!r} does not support loading states")
            set_state(own)


def join(prefix: str, name: str) -> str:
    """Join two name parts with a dot; an empty part is dropped."""
    if not prefix:
        return name
    return f"{prefix}.{name}" if name else prefix


def gather(parts: Mapping[str, Any]) -> dict[str, Any]:
    """Return the states of the named parts with keys prefixed by the part names.

    Parts without ``get_state`` are skipped; an empty part name adds no prefix.
    """
    out: dict[str, Any] = {}
    owners: dict[str, str] = {}
    for pname, part in parts.items():
        get = getattr(part, "get_state", None)
        if get is None:
            continue
        for key, value in get().items():
            name = join(pname, key)
            if name in out:
                raise ConfigError(
                    f"state name {name!r} is produced by both {owners[name]!r} and {pname!r}"
                )
            out[name] = value
            owners[name] = pname
    return out


def scatter(parts: Mapping[str, Any], values: Mapping[str, Any]) -> None:
    """Pass each part the entries of ``values`` prefixed with its name."""
    if not values:
        return
    for pname, part in parts.items():
        if not isinstance(part, Stateful):
            continue
        own = {key: values[join(pname, key)] for key in part.get_state() if join(pname, key) in values}
        if own:
            part.set_state(own)


def flatten(states: Mapping[str, Any]) -> dict[str, float]:
    """Convert states to real columns: complex ``x`` -> ``x.re``, ``x.im``; flags -> 0.0 / 1.0."""
    out: dict[str, float] = {}
    for key, value in states.items():
        if isinstance(value, complex):
            out[key + ".re"] = value.real
            out[key + ".im"] = value.imag
        elif isinstance(value, bool):
            out[key] = 1.0 if value else 0.0
        else:
            out[key] = float(value)
    return out


def expand_aliases(given: Mapping[str, Any], aliases: Mapping[str, str]) -> dict[str, Any]:
    """Rename alias keys (and their ``.re`` / ``.im`` parts) to canonical names."""
    out: dict[str, Any] = {}
    for key, value in given.items():
        for alias, canonical in aliases.items():
            if key == alias or key.startswith(alias + "."):
                key = canonical + key[len(alias):]
                break
        if key in out:
            raise ValueError(f"state {key!r} is given twice (directly and through an alias)")
        out[key] = value
    return out


def _convert(where: str, target: Any, value: Any, presets: Any, name: str = "") -> Any:
    if isinstance(value, str):
        word = value.strip()
        if callable(presets):  # presets(state name, keyword)
            try:
                value = presets(name or where, word)
            except ValueError as exc:
                raise ValueError(f"{where}: {exc.args[0] if exc.args else exc}") from None
        elif word in presets:
            value = presets[word]
        else:
            known = ", ".join(sorted(presets)) or "none"
            raise ValueError(f"{where}: unknown keyword {value!r} (keywords here: {known})")
    if isinstance(value, (list, tuple)):
        if not isinstance(target, complex) or len(value) != 2:
            raise ValueError(f"{where}: a [re, im] pair only fits a complex state")
        return complex(float(value[0]), float(value[1]))
    if isinstance(target, complex):
        return _complex(value)
    if isinstance(value, complex):
        raise ValueError(f"{where}: complex value {value} for a real state")
    if isinstance(target, bool):
        return bool(round(float(value)))
    return _real(value)


def resolve(template: Mapping[str, Any], given: Mapping[str, Any],
            presets: Any = None, where: str = "simulation.initial.states") -> dict[str, Any]:
    """Convert the entries of ``given`` to the types of the matching ``template`` entries.

    ``template``: state name -> current value. ``given``: state names or ``x.re``/``x.im`` parts;
    values are a number, ``[re, im]``, 0/1 or true/false for a flag, or a keyword of ``presets``.
    ``presets``: mapping keyword -> value, or callable ``(state name, keyword) -> value``.
    Raises KeyError for unknown names.
    """
    presets = presets or {}
    out: dict[str, Any] = {}
    parts: dict[str, dict[str, float]] = {}
    for name, value in given.items():
        if name in template:
            out[name] = _convert(f"{where}.{name}", template[name], value, presets, name)
            continue
        base, _, part = name.rpartition(".")
        if part in ("re", "im") and isinstance(template.get(base), complex):
            parts.setdefault(base, {})[part] = _convert(f"{where}.{name}", 0.0, value, presets, base)
            continue
        known = ", ".join(flatten(template))
        raise KeyError(f"{where}: unknown state {name!r}. Known states: {known}")
    for base, pr in parts.items():
        if base in out:
            raise ValueError(f"{where}: {base!r} is given both whole and by its .re/.im parts")
        t = template[base]
        out[base] = complex(pr.get("re", t.real), pr.get("im", t.imag))
    return out


def assign(obj: Any, values: Mapping[str, Any], names: tuple[str, ...] | Mapping[str, str]) -> None:
    """Set attributes from named states.

    ``names`` is either a tuple whose state and attribute names agree, or a
    mapping from public state names to internal attribute names.
    """
    attrs = names if isinstance(names, Mapping) else {name: name for name in names}
    for key, value in values.items():
        if key not in attrs:
            raise KeyError(f"{type(obj).__name__} has no state {key!r} (states: {', '.join(attrs)})")
        setattr(obj, attrs[key], value)


# ------------------------------------------------------------------ the model

Connection = tuple[Any, str]


def _copy_value(operation: tuple) -> Any:
    """Value produced by one connection-copy operation, without assigning it."""
    _dst, _field, src, src_field, fanin = operation
    if fanin is None:
        return getattr(src, src_field)
    total = 0
    for out, name, gain in fanin:
        total += gain * getattr(out, name)
    return total


def _run_output_operation(operation: tuple, t: float) -> None:
    """Execute one uncompiled output, algebraic-loop or copy operation."""
    kind, item = operation
    if kind == "copy":
        setattr(item[0], item[1], _copy_value(item))
    else:
        item(t)


def _source_writers(env: dict[str, Any]):
    """Writers for generated source executed in ``env``.

    ``ref(obj)`` names ``obj`` in ``env``; ``put`` assigns a field; ``value`` is a copy operation's
    value; ``step`` writes one output-plan operation.
    """
    refs: dict[int, str] = {}

    def ref(obj: Any) -> str:
        key = refs.get(id(obj))
        if key is None:
            key = refs[id(obj)] = f"_{len(refs)}"
            env[key] = obj
        return key

    def plain(field: str) -> bool:
        return field.isidentifier() and not keyword.iskeyword(field)

    def get(obj: Any, field: str) -> str:
        return f"{ref(obj)}.{field}" if plain(field) else f"getattr({ref(obj)}, {field!r})"

    def put(obj: Any, field: str, value: str) -> str:
        return f"{ref(obj)}.{field} = {value}" if plain(field) else f"setattr({ref(obj)}, {field!r}, {value})"

    def value(item: tuple) -> str:
        _dst, _field, src, src_field, fanin = item
        if fanin is None:
            return get(src, src_field)
        expression = "0"
        for out, name, gain in fanin:
            expression = f"({expression} + {ref(gain)} * {get(out, name)})"
        return expression

    def step(operation: tuple) -> str:
        kind, item = operation
        return put(item[0], item[1], value(item)) if kind == "copy" else f"{ref(item)}(t)"

    return ref, put, value, step


class _PlanCodeEmitter:
    """Lower model operations and derivatives into straight-line Python statements."""

    __slots__ = ("ref", "put", "_step", "_operation_cache")

    def __init__(self, env: dict[str, Any]) -> None:
        self.ref, self.put, _value, self._step = _source_writers(env)
        self._operation_cache: dict[int, tuple[str, ...]] = {}

    def load(self, state_ops):
        return [self.put(st, name, f"complex(v[{i}], v[{i + 1}])" if is_complex else f"v[{i}]")
                for st, name, i, is_complex in state_ops]

    def inline(self, method: Callable) -> tuple[list[str], tuple[str, ...]] | None:
        """Bind an explicitly generated method body to its owning subsystem."""
        function = getattr(method, "__func__", method)
        program = getattr(function, "_peslite_inline_program", None)
        owner = getattr(method, "__self__", None)
        if not isinstance(program, _InlineProgram) or owner is None:
            return None
        records = {
            "self.state": getattr(owner, "state", None),
            "self.input": getattr(owner, "input", None),
            "self.output": getattr(owner, "output", None),
        }
        records = {
            name: self.ref(value) for name, value in records.items() if value is not None
        }
        replacements = {"self": self.ref(owner)}
        replacements.update(
            {name: self.ref(value) for name, value in program.namespace.items()}
        )
        return program.substitute(replacements, records.items())

    def operation(self, operation: tuple) -> tuple[str, ...]:
        """Return the statements for one output, copy or algebraic operation."""
        key = id(operation)
        cached = self._operation_cache.get(key)
        if cached is not None:
            return cached
        kind, method = operation
        program = self.inline(method) if kind == "output" else None
        lines = (tuple(program[0]) if program is not None and not program[1]
                 else (self._step(operation),))
        self._operation_cache[key] = lines
        return lines

    def derivative(
        self, subsystem: Any, count: int, prefix: str,
    ) -> tuple[list[str], tuple[str, ...]]:
        """Return one RHS evaluation and names holding its derivative values."""
        if not count:
            return [], ()
        values = tuple(f"{prefix}_{index}" for index in range(count))
        program = self.inline(subsystem.rhs)
        if program is None or len(program[1]) != count:
            return [f"{', '.join(values)}, = {self.ref(subsystem)}.rhs(t)"], values
        statements, expressions = program
        return [*statements, *(f"{name} = {expression}"
                                for name, expression in zip(values, expressions))], values


@lru_cache(maxsize=128)
def _compile_generated(source: str, filename: str):
    """Share bytecode across builds while each execution binds its own namespace."""
    return compile(source, filename, "exec")


def _straight_line_source(programs: Sequence[tuple[str, Sequence[str]]]) -> str:
    lines = []
    for signature, body in programs:
        lines.append(f"def {signature}:")
        lines.extend("    " + line for line in body or ("pass",))
    return "\n".join(lines) + "\n"


def _compile_straight_line(
    env: dict[str, Any], filename: str,
    programs: Sequence[tuple[str, Sequence[str]]],
) -> str:
    """Compile ordered straight-line functions and return their generated source."""
    source = _straight_line_source(programs)
    exec(_compile_generated(source, filename), env)
    return source


_source_users: Counter[str] = Counter()


def _release_source(filename: str) -> None:
    _source_users[filename] -= 1
    if not _source_users[filename]:
        del _source_users[filename]
        linecache.cache.pop(filename, None)


def _signal_error(a: Any, b: Any) -> tuple[float, float]:
    """Absolute error and scale of two real, complex or array-valued signals."""
    if isinstance(a, (int, float, complex)) and isinstance(b, (int, float, complex)):
        return abs(a - b), max(1.0, abs(a), abs(b))
    aa, bb = np.asarray(a), np.asarray(b)
    delta = float(np.max(np.abs(aa - bb))) if aa.size else 0.0
    scale = max(1.0,
                float(np.max(np.abs(aa))) if aa.size else 0.0,
                float(np.max(np.abs(bb))) if bb.size else 0.0)
    return delta, scale


class _AlgebraicLoop:
    """Automatically solved strongly connected group of output stages and signal copies.

    A small set of connection copies is selected as tear variables while the model is assembled.
    The remaining operations are acyclic. Scalar groups use warm-started secant iteration,
    groups of real scalars use a cached Newton iteration and other groups use Gauss--Seidel
    sweeps. No participating subsystem owns the loop solve.
    """

    __slots__ = ("operations", "tears", "owners", "labels", "max_sweeps", "rtol", "atol",
                 "_inverse", "_vector_inverse", "_scalar_sweep", "_hooks")
    step_limit = 10.0

    def __init__(self, operations: tuple, tears: tuple, owners: tuple,
                 labels: tuple[str, ...],
                 max_sweeps: int = DEFAULT_ALGEBRAIC_MAX_ITERATIONS,
                 rtol: float = DEFAULT_ALGEBRAIC_RTOL,
                 atol: float = DEFAULT_ALGEBRAIC_ATOL) -> None:
        self.tears = tears
        torn = {id(item) for item in tears}
        self.operations = tuple(operation for operation in operations
                                if not (operation[0] == "copy" and id(operation[1]) in torn))
        self.owners = owners
        self._hooks = tuple(
            (owner.begin_algebraic, owner.end_algebraic)
            for owner in owners
            if getattr(owner, "begin_algebraic", None) is not None
        )
        self.labels = labels
        self.max_sweeps = max_sweeps
        self.rtol = rtol
        self.atol = atol
        self._inverse: complex | float | None = None
        self._vector_inverse: NDArray[np.float64] | None = None
        self._scalar_sweep = self._compile_scalar_sweep() if len(tears) == 1 else None

    def _compile_scalar_sweep(self):
        """Compile the torn scalar assignment and its acyclic operations into one Python call."""
        env: dict[str, Any] = {}
        _ref, put, value, step = _source_writers(env)
        tear = self.tears[0]
        body = [put(tear[0], tear[1], "x"), *map(step, self.operations), "return " + value(tear)]
        _compile_straight_line(env, "<peslite algebraic scalar>", (("sweep(t, x)", body),))
        return env["sweep"]

    def _scalar(self, t: float) -> None:
        """Warm-started secant solve for a scalar feedback system."""
        dst, field, _src, _src_field, _fanin = self.tears[0]
        sweep, atol, rtol, limit = self._scalar_sweep, self.atol, self.rtol, self.step_limit
        x0 = getattr(dst, field)
        y0 = sweep(t, x0)
        r0 = y0 - x0
        scale = max(1.0, abs(x0), abs(y0))
        inverse = self._inverse
        if abs(r0) <= atol + rtol * scale:
            if inverse is not None:
                corrected = x0 - inverse * r0
                if cmath.isfinite(corrected) and abs(corrected - x0) <= limit * scale:
                    sweep(t, corrected)
            return
        x1 = x0 - inverse * r0 if inverse is not None else y0
        if not cmath.isfinite(x1) or abs(x1 - x0) > limit * scale:
            x1 = y0
        for _iteration in range(self.max_sweeps - 1):
            y1 = sweep(t, x1)
            r1 = y1 - x1
            denominator = r1 - r0
            if denominator != 0:
                estimate = (x1 - x0) / denominator
                if cmath.isfinite(estimate):
                    self._inverse = estimate
            scale = max(1.0, abs(x1), abs(y1))
            if abs(r1) <= atol + rtol * scale:
                inverse = self._inverse
                corrected = x1 - inverse * r1 if inverse is not None else x1
                if cmath.isfinite(corrected) and abs(corrected - x1) <= limit * scale:
                    sweep(t, corrected)
                return
            inverse = self._inverse
            x2 = x1 - inverse * r1 if inverse is not None else y1
            if not cmath.isfinite(x2) or abs(x2 - x1) > limit * scale:
                x2 = y1
            x0, r0, x1 = x1, r1, x2
        raise FloatingPointError(
            "algebraic loop did not converge after "
            f"{self.max_sweeps} scalar iterations: " + ", ".join(self.labels)
        )

    def _vector(self, t: float) -> None:
        """Newton solve for a feedback group whose tear signals are real scalars."""
        tears, atol, rtol, limit = self.tears, self.atol, self.rtol, self.step_limit

        def sweep(values: NDArray[np.float64]) -> NDArray[np.float64]:
            for value, item in zip(values, tears):
                setattr(item[0], item[1], float(value))
            for operation in self.operations:
                _run_output_operation(operation, t)
            return np.fromiter((_copy_value(item) for item in tears), float, len(tears))

        def converged(values: NDArray[np.float64], targets: NDArray[np.float64]) -> bool:
            scale = np.maximum(1.0, np.maximum(np.abs(values), np.abs(targets)))
            return bool(np.all(np.abs(targets - values) <= atol + rtol * scale))

        def acceptable(candidate: NDArray[np.float64], reference: NDArray[np.float64]) -> bool:
            scale = np.maximum(1.0, np.abs(reference))
            return bool(np.isfinite(candidate).all()
                        and np.all(np.abs(candidate - reference) <= limit * scale))

        def inverse_jacobian(
            values: NDArray[np.float64], residual: NDArray[np.float64]
        ) -> NDArray[np.float64]:
            jacobian = np.empty((len(values), len(values)))
            for column in range(len(values)):
                step = np.cbrt(np.finfo(float).eps) * max(
                    1.0, abs(values[column]), float(np.max(np.abs(residual), initial=0.0))
                )
                shifted = values.copy()
                shifted[column] += step
                jacobian[:, column] = (sweep(shifted) - shifted - residual) / step
            return np.linalg.pinv(jacobian)

        values = np.fromiter(
            (getattr(item[0], item[1]) for item in tears), float, len(tears)
        )
        targets = sweep(values)
        residual = targets - values
        if converged(values, targets):
            inverse = self._vector_inverse
            candidate = values - inverse @ residual if inverse is not None else values
            sweep(candidate if acceptable(candidate, values) else values)
            return
        for _iteration in range(self.max_sweeps - 1):
            inverse = self._vector_inverse
            if inverse is None:
                inverse = self._vector_inverse = inverse_jacobian(values, residual)
            candidate = values - inverse @ residual
            if not acceptable(candidate, values):
                self._vector_inverse = inverse = inverse_jacobian(values, residual)
                candidate = values - inverse @ residual
                if not acceptable(candidate, values):
                    candidate = targets
            targets = sweep(candidate)
            if converged(candidate, targets):
                return
            values, residual = candidate, targets - candidate
            self._vector_inverse = inverse_jacobian(values, residual)
        raise FloatingPointError(
            "algebraic loop did not converge after "
            f"{self.max_sweeps} vector iterations: " + ", ".join(self.labels)
        )

    def __call__(self, t: float) -> None:
        for begin, _end in self._hooks:
            begin()
        try:
            if len(self.tears) == 1:
                item = self.tears[0]
                dst, field, _src, _src_field, _fanin = item
                if isinstance(getattr(dst, field), (int, float, complex)):
                    self._scalar(t)
                    return
            if all(
                isinstance(getattr(item[0], item[1]), numbers.Real)
                and not isinstance(getattr(item[0], item[1]), (bool, np.bool_))
                for item in self.tears
            ):
                self._vector(t)
                return
            worst = math.inf
            for _sweep in range(self.max_sweeps):
                for item in self.tears:
                    dst, field, _src, _src_field, _fanin = item
                    setattr(dst, field, _copy_value(item))
                for operation in self.operations:
                    _run_output_operation(operation, t)
                worst = 0.0
                converged = True
                for item in self.tears:
                    dst, field, _src, _src_field, _fanin = item
                    current = getattr(dst, field)
                    target = _copy_value(item)
                    error, scale = _signal_error(current, target)
                    worst = max(worst, error / scale)
                    if error > self.atol + self.rtol * scale:
                        converged = False
                if converged:
                    return
            raise FloatingPointError(
                "algebraic loop did not converge after "
                f"{self.max_sweeps} sweeps (relative residual {worst:.3g}): "
                + ", ".join(self.labels)
            )
        finally:
            for _begin, end in self._hooks:
                end()


class GroupPlan:
    """Subsystem group and its evaluation plans (see :meth:`Model.groups`).

    ``mask``: the group's entries of the state vector. ``plan``: updates all member inputs.
    ``own``: member outputs and intra-group copies only. ``feed``: copies from outside the group.
    """

    __slots__ = (
        "members", "mask", "plan", "own", "feed", "inputs", "rhs",
        "run_feed", "run_rhs_plan", "run_rhs_own",
    )

    def __init__(self, members: tuple, mask: NDArray[np.bool_], plan: tuple, own: tuple, feed: tuple,
                 inputs: tuple, rhs: tuple) -> None:
        self.members, self.mask, self.plan, self.own, self.feed, self.inputs, self.rhs = (
            members, mask, plan, own, feed, inputs, rhs)
        env: dict[str, Any] = {}
        emitter = _PlanCodeEmitter(env)

        def operations(items: tuple) -> list[str]:
            return [line for operation in items for line in emitter.operation(operation)]

        def rhs_program(items: tuple) -> list[str]:
            lines = operations(items)
            for index, (subsystem, entries) in enumerate(rhs):
                derive, values = emitter.derivative(
                    subsystem, len(entries), f"_group_d{index}"
                )
                lines.extend(derive)
                for value, (position, is_complex) in zip(values, entries):
                    lines.append(
                        f"dy[{position}] = {value}.real" if is_complex
                        else f"dy[{position}] = {value}"
                    )
                    if is_complex:
                        lines.append(f"dy[{position + 1}] = {value}.imag")
            return lines

        names = ("run_feed", "run_rhs_plan", "run_rhs_own")
        _compile_straight_line(env, "<peslite group plan>", (
            ("run_feed(t)", operations(feed)),
            ("run_rhs_plan(t, dy)", rhs_program(plan)),
            ("run_rhs_own(t, dy)", rhs_program(own)),
        ))
        self.run_feed, self.run_rhs_plan, self.run_rhs_own = (env[name] for name in names)


def _snake(name: str) -> str:
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", "_", name).lower()


def _auto_names(subsystems: Sequence[Any]) -> list[str]:
    """Snake-case names from class names; repeated classes are numbered from 1."""
    base = [_snake(type(s).__name__) for s in subsystems]
    total, seen = Counter(base), Counter()
    names = []
    for b in base:
        seen[b] += 1
        names.append(f"{b}_{seen[b]}" if total[b] > 1 else b)
    return names


def _topological_order(dependencies, successors):
    """Kahn order and the nodes still blocked by cycles (not necessarily in cycles)."""
    indegree = [len(deps) for deps in dependencies]
    ready = deque(node for node, degree in enumerate(indegree) if degree == 0)
    order = []
    while ready:
        node = ready.popleft()
        order.append(node)
        for nxt in successors[node]:
            indegree[nxt] -= 1
            if indegree[nxt] == 0:
                ready.append(nxt)
    return order, [node for node, degree in enumerate(indegree) if degree]


def _strong_components(successors, nodes):
    """Iterative Tarjan on the induced subgraph of unsorted nodes only."""
    selected = set(nodes)
    indices, low = {}, {}
    stack, on_stack, components = [], set(), []
    for root in nodes:
        if root in indices:
            continue
        indices[root] = low[root] = len(indices)
        stack.append(root)
        on_stack.add(root)
        frames = [(root, iter(successors[root]))]
        while frames:
            node, edges = frames[-1]
            nxt = next(edges, None)
            if nxt is not None:
                if nxt not in selected:
                    continue
                if nxt not in indices:
                    indices[nxt] = low[nxt] = len(indices)
                    stack.append(nxt)
                    on_stack.add(nxt)
                    frames.append((nxt, iter(successors[nxt])))
                elif nxt in on_stack:
                    low[node] = min(low[node], indices[nxt])
                continue
            frames.pop()
            if frames:
                parent = frames[-1][0]
                low[parent] = min(low[parent], low[node])
            if low[node] == indices[node]:
                component = []
                while True:
                    member = stack.pop()
                    on_stack.remove(member)
                    component.append(member)
                    if member == node:
                        break
                components.append(tuple(sorted(component)))
    return components


@dataclass(frozen=True)
class _DependencyPlan:
    """One instantaneous dependency graph and its reusable scheduling analysis."""

    dependencies: tuple[tuple[int, ...], ...]
    successors: tuple[tuple[int, ...], ...]
    order: tuple[int, ...]
    residual: tuple[int, ...]
    components: tuple[tuple[int, ...], ...]


def _dependency_plan(dependencies) -> _DependencyPlan:
    """Build one graph, running SCC analysis only on the topological residual."""
    dependencies = tuple(tuple(sorted(map(int, item))) for item in dependencies)
    successors = [[] for _ in dependencies]
    for node, required in enumerate(dependencies):
        for dependency in required:
            successors[dependency].append(node)
    order, residual = _topological_order(dependencies, successors)
    components = _strong_components(successors, residual) if residual else ()
    return _DependencyPlan(
        dependencies,
        tuple(tuple(item) for item in successors),
        tuple(order),
        tuple(residual),
        tuple(components),
    )


def _condense(graph: _DependencyPlan):
    """Collapse each SCC once and retain the ordering and dependencies of the resulting DAG."""
    components = tuple(sorted(
        tuple((node,) for node in graph.order) + graph.components,
        key=lambda component: min(component),
    ))
    owner = {
        node: index for index, component in enumerate(components) for node in component
    }
    compact = tuple(tuple(sorted({
        owner[dependency]
        for node in component
        for dependency in graph.dependencies[node]
        if owner[dependency] != index
    })) for index, component in enumerate(components))
    condensation = _dependency_plan(compact)
    if condensation.residual:
        raise RuntimeError("internal error while ordering dependency components")
    return components, owner, condensation


def _component_plan(dependencies) -> tuple[tuple[int, ...], ...]:
    """Analyze dependencies and return their ordered strongly connected components."""
    graph = _dependency_plan(dependencies)
    if not graph.residual:
        return tuple((node,) for node in graph.order)
    components, _, condensation = _condense(graph)
    return tuple(components[index] for index in condensation.order)


def _no_linear_mode():
    return None


def _no_linear_data():
    return ()


@dataclass(frozen=True)
class SpectralBound:
    """A proved upper bound on the spectral radius of one equation region."""

    identity: object
    maximum: float


@dataclass(frozen=True)
class SolverRegion:
    """One discrete equation region covered over continuous coefficient ranges."""

    selectors: tuple[bool, ...]
    coefficient_ranges: tuple[tuple[float, float] | None, ...]
    coefficient_guarantees: tuple[bool, ...]
    spectral_bound: float


class SolverCheck:
    """Numerical checks shared by assembled Python solvers and generated backends."""

    def __init__(
        self,
        exact_modes: Callable[[], Sequence[tuple]],
        spectral_bounds: Callable[[], Sequence[SpectralBound | None]] | None = None,
        regions: Callable[[Any], Sequence[SolverRegion]] | None = None,
    ) -> None:
        self._exact_modes = exact_modes
        self._spectral_bounds = spectral_bounds or _no_linear_data
        self._regions = regions

    def exact_modes(self) -> tuple:
        return tuple(self._exact_modes())

    def spectral_bounds(self) -> tuple[SpectralBound | None, ...]:
        return tuple(self._spectral_bounds())

    def regions(self, owner: Any) -> tuple[SolverRegion, ...]:
        return () if self._regions is None else tuple(self._regions(owner))


class _LinearModelView:
    """Solver metadata projected onto a fixed subset of an assembled model's states."""

    def __init__(self, model: "Model", selected: NDArray[np.bool_]) -> None:
        self.model = model
        indices = np.flatnonzero(selected)
        self.positions = np.full(model.n_states, -1, dtype=np.intp)
        self.positions[indices] = np.arange(indices.size)
        self._mode_positions = tuple(
            self._selected_positions(block[0]) for block in model.linear_blocks()
        )
        self.solver_check = (
            None if model.solver_check is None else
            SolverCheck(self._exact_modes, self._spectral_bounds)
        )

    def _selected_positions(self, indices: Sequence[int]) -> NDArray[np.intp]:
        mapped = self.positions[np.asarray(indices, dtype=np.intp)]
        return np.flatnonzero(mapped >= 0)

    def _project(self, block: Sequence[Any]) -> tuple:
        indices = np.asarray(block[0], dtype=np.intp)
        selected = self._selected_positions(indices)
        compact = self.positions[indices[selected]]
        matrix = np.asarray(block[1], dtype=float)[np.ix_(selected, selected)]
        entries = indices if len(block) == 2 else np.asarray(block[2], dtype=np.intp)
        skipped = entries if len(block) < 4 else np.asarray(block[3], dtype=np.intp)
        return (
            compact,
            matrix,
            self.positions[entries[self.positions[entries] >= 0]],
            self.positions[skipped[self.positions[skipped] >= 0]],
        )

    def linear_structure(self):
        return None

    def linear_mode_key(self):
        return self.model.linear_mode_key()

    def linear_blocks(self) -> tuple:
        return tuple(
            projected for block in self.model.linear_blocks()
            if (projected := self._project(block))[0].size
        )

    def _exact_modes(self) -> tuple:
        modes = self.model.solver_check.exact_modes()
        if len(modes) != len(self._mode_positions):
            raise RuntimeError("linear modes and blocks describe different circuits")
        projected = []
        for mode, selected in zip(modes, self._mode_positions):
            if not selected.size:
                continue
            key, build = mode
            item = (key, lambda build=build, selected=selected:
                    np.asarray(build())[np.ix_(selected, selected)])
            projected.append(item)
        return tuple(projected)

    def _spectral_bounds(self) -> tuple[SpectralBound | None, ...]:
        bounds = self.model.solver_check.spectral_bounds()
        if not bounds:
            return ()
        if len(bounds) != len(self._mode_positions):
            raise RuntimeError("solver bounds and blocks describe different circuits")
        return tuple(
            bound for bound, selected in zip(bounds, self._mode_positions) if selected.size
        )


class Model:
    """Connected subsystems evaluated as ``rhs(t, y)`` on a flat real state vector.

    ``subsystems``: sequence (named from class names) or mapping name -> subsystem;
    dots in names form namespaces.
    ``connections``: ``(dst, input) -> (src, output[, gain])`` or a list of these (summed).
    ``zoh_connections``: ``(dst, input) -> label`` for held inputs set by :meth:`set_zoh_input`.
    Assembly may supply the state structure and exact linear circuit blocks used by solvers.
    """

    def __init__(
        self,
        subsystems: Sequence[Subsystem] | Mapping[str, Subsystem],
        connections: Mapping[Connection, Connection | Sequence[Connection]],
        zoh_connections: Mapping[Connection, str] | None = None,
        *, linear_structure: Callable[[Model], Any] | None = None,
        linear_mode_key: Callable[[], Any] | None = None,
        linear_blocks: Callable[[], Sequence[Any]] | None = None,
        solver_check: SolverCheck | Callable[[Model], SolverCheck] | None = None,
    ) -> None:
        self._linear_structure_builder = linear_structure
        self._solver_check_builder = solver_check
        self.solver_check = solver_check if not callable(solver_check) else None
        self.linear_mode_key = linear_mode_key or _no_linear_mode
        self.linear_blocks = linear_blocks or _no_linear_data
        self.equation_revision = 0
        if isinstance(subsystems, Mapping):
            names = [str(n) for n in subsystems]
            subsystems = list(subsystems.values())
        else:
            subsystems = list(subsystems)
            names = _auto_names(subsystems)
        for name in names:
            if not name or any(not part for part in name.split(".")):
                raise ValueError(f"subsystem name {name!r} must be non-empty and have no empty part "
                                 f"(a dot separates namespaces: 'vsc1.branch_f')")
        if len(set(names)) != len(names):
            raise ValueError(f"subsystem names must be unique, got {names}")
        if len(set(map(id, subsystems))) != len(subsystems):
            raise ValueError("a subsystem appears more than once")
        self.names: list[str] = names
        for sub in subsystems:
            if not isinstance(sub, Subsystem):
                raise TypeError(
                    f"{type(sub).__name__} does not satisfy the Subsystem protocol "
                    "(needs state/input/output, state_names, outputs_need_inputs, set_outputs, rhs)")
            prepare = getattr(type(sub), "prepare_model", None)
            if callable(prepare):
                prepare(sub)
        self.subsystems: list[Subsystem] = list(subsystems)
        self.connections = dict(connections)
        self.zoh_connections = dict(zoh_connections or {})
        self._zoh_targets: dict[str, list[tuple[Any, str]]] = {}
        for (dst, name), label in self.zoh_connections.items():
            self._zoh_targets.setdefault(label, []).append((dst.input, name))
        self._check_connections()
        self._build_state_layout()
        self.plan_revision = 0
        self._external_state_dependency_cache: dict[frozenset[int], bool] = {}
        self._prepare_plan()
        # energy declaration per subsystem (default if none declared)
        self.energy_specs: dict[str, _energy.EnergySpec] = {n: _energy.spec_of(s) for n, s in zip(names, subsystems)}
        self._held_input_refresh = tuple(
            refresh for subsystem in subsystems
            if callable(refresh := getattr(subsystem, "held_inputs_changed", None))
        )

    def _prepare_plan(self) -> None:
        self._build_evaluation_plan()
        self._compile()
        self._structure = (self._linear_structure_builder(self)
                           if self._linear_structure_builder is not None else None)
        if callable(self._solver_check_builder):
            self.solver_check = self._solver_check_builder(self)

    def rebuild_evaluation_plan(self) -> None:
        """Rebuild scheduling after a subsystem changes its declared output stages."""
        self._energy_balance_plan = None
        self._external_state_dependency_cache.clear()
        self._prepare_plan()
        self.plan_revision += 1

    def linear_structure(self):
        """Return the state partition supplied by assembly, or use the solver's dense default."""
        return self._structure

    def linear_view(self, selected: NDArray[np.bool_]) -> _LinearModelView:
        """Return solver metadata projected onto ``selected`` state entries."""
        selected = np.asarray(selected, dtype=bool)
        if selected.shape != (self.n_states,):
            raise ValueError("a linear model view needs one selection flag per model state")
        return _LinearModelView(self, selected)

    def invalidate_equations(self) -> None:
        """Record a boundary change which may select different continuous equations."""
        self.equation_revision += 1

    def has_external_state_dependency(self, members: Sequence[Any]) -> bool:
        """Whether outputs of ``members`` reach another stateful subsystem's RHS plan."""
        member_ids = {id(member) for member in members}
        key = frozenset(member_ids)
        cached = self._external_state_dependency_cache.get(key)
        if cached is not None:
            return cached
        external = {
            id(subsystem) for subsystem in self.subsystems
            if id(subsystem) not in member_ids and subsystem.state_names
        }
        if not member_ids or not external:
            self._external_state_dependency_cache[key] = False
            return False
        successors = [[] for _ in self._plan]
        for node, dependencies in enumerate(self._plan_dependencies):
            for dependency in dependencies:
                successors[dependency].append(node)
        pending = [
            node for node, (owners, _sources) in enumerate(self._plan_owners)
            if any(id(owner) in member_ids for owner in owners)
        ]
        reached = set(pending)
        while pending:
            node = pending.pop()
            owners, _sources = self._plan_owners[node]
            if self._plan_rhs[node] and any(id(owner) in external for owner in owners):
                self._external_state_dependency_cache[key] = True
                return True
            for successor in successors[node]:
                if successor not in reached:
                    reached.add(successor)
                    pending.append(successor)
        self._external_state_dependency_cache[key] = False
        return False

    # ---------------------------------------------------------------- setup
    def _check_connections(self) -> None:
        known = set(map(id, self.subsystems))
        for (dst, dst_name), src in self.connections.items():
            if id(dst) not in known:
                raise ValueError(f"connection target {type(dst).__name__} is not in the subsystem list")
            if not hasattr(dst.input, dst_name):
                raise ValueError(f"{type(dst).__name__}.input has no field {dst_name!r}")
            sources = src if isinstance(src, list) else [src]
            for entry in sources:
                s_obj, s_name = entry[0], entry[1]
                if id(s_obj) not in known:
                    raise ValueError(f"connection source {type(s_obj).__name__} is not in the subsystem list")
                if not hasattr(s_obj.output, s_name):
                    raise ValueError(f"{type(s_obj).__name__}.output has no field {s_name!r}")
        for (dst, dst_name) in self.zoh_connections:
            if not hasattr(dst.input, dst_name):
                raise ValueError(f"{type(dst).__name__}.input has no field {dst_name!r}")

    def _build_state_layout(self) -> None:
        """Map every state field to a slice of the flat real vector."""
        ops: list[tuple[Any, str, int, bool]] = []
        rhs_layout = []
        self._state_slices: dict[tuple[int, str], slice] = {}
        index = 0
        for sub in self.subsystems:
            entries = []
            for name in sub.state_names:
                is_complex = isinstance(getattr(sub.state, name), complex)
                ops.append((sub.state, name, index, is_complex))
                state_slice = self._state_slices.setdefault(
                    (id(sub.state), name),
                    slice(index, index + (2 if is_complex else 1)),
                )
                entries.append((state_slice.start, is_complex))
                index += 2 if is_complex else 1
            rhs_layout.append((sub, tuple(entries)))
        self._state_ops = tuple(ops)
        self.n_states = index
        self._rhs_layout = tuple(rhs_layout)
        self._state_entries = {
            id(subsystem): (subsystem, entries)
            for subsystem, entries in rhs_layout
            if entries
        }
        bounds = []
        for sub, entries in rhs_layout:
            declared = getattr(sub, "state_bounds", {})
            if not isinstance(declared, Mapping):
                raise TypeError(f"{type(sub).__name__}.state_bounds must be a mapping")
            unknown = set(declared) - set(sub.state_names)
            if unknown:
                raise ValueError(
                    f"{type(sub).__name__}.state_bounds contains unknown states {sorted(unknown)}"
                )
            for name, limits in declared.items():
                if not isinstance(limits, (tuple, list)) or len(limits) != 2:
                    raise TypeError(
                        f"{type(sub).__name__}.state_bounds[{name!r}] must be (lower, upper)"
                    )
                lower, upper = limits
                lower = None if lower is None else float(lower)
                upper = None if upper is None else float(upper)
                if ((lower is not None and not math.isfinite(lower))
                        or (upper is not None and not math.isfinite(upper))):
                    raise ValueError(
                        f"{type(sub).__name__}.state_bounds[{name!r}] must be finite"
                    )
                if lower is not None and upper is not None and lower > upper:
                    raise ValueError(
                        f"{type(sub).__name__}.state_bounds[{name!r}] has lower > upper"
                    )
                entry = entries[sub.state_names.index(name)]
                if entry[1]:
                    raise TypeError(
                        f"{type(sub).__name__}.state_bounds cannot constrain complex state {name!r}"
                    )
                bounds.append((entry[0], lower, upper))
        self._state_bounds = tuple(bounds)
        self._state_projections = tuple(sub.project_state for sub in self.subsystems
                                        if callable(getattr(sub, "project_state", None)))
        # stateful subsystems with complex flags, in vector order
        self._rhs_flags = tuple((sub, tuple(is_c for _idx, is_c in entries))
                                for sub, entries in rhs_layout if entries)
        self._rhs_plan = tuple((sub, flags, all(flags)) for sub, flags in self._rhs_flags)

    def _output_stages(self, sub: Subsystem, name: str):
        """Validate a subsystem's ``output_stages`` and return them, or None if absent."""
        stages = getattr(sub, "output_stages", None)
        if stages is None:
            return None
        if not isinstance(stages, (tuple, list)) or not stages:
            raise ValueError(f"{name}.output_stages must be a nonempty sequence of OutputMethod declarations")
        produced, methods = set(), set()
        for stage in stages:
            if not isinstance(stage, OutputMethod):
                raise TypeError(f"{name}.output_stages: expected OutputMethod, got {type(stage).__name__}")
            where = f"{name}.output_stages[{stage.method!r}]"
            if not isinstance(stage.method, str) or not callable(getattr(sub, stage.method, None)):
                raise ValueError(f"{where}: method must name a callable on the subsystem")
            if stage.method in methods:
                raise ValueError(f"{where}: duplicate stage method")
            methods.add(stage.method)
            for label, fields, record in (("inputs", stage.inputs, sub.input), ("outputs", stage.outputs, sub.output)):
                if not isinstance(fields, (tuple, list)) or any(not isinstance(f, str) for f in fields):
                    raise ValueError(f"{where}.{label}: expected a sequence of field names")
                if len(set(fields)) != len(fields):
                    raise ValueError(f"{where}.{label}: duplicate field")
                for field in fields:
                    if not hasattr(record, field):
                        raise ValueError(f"{where}.{label}: unknown field {field!r}")
            if not stage.outputs and not stage.rhs:
                raise ValueError(f"{where}: an output-free stage must be required by rhs")
            if produced.intersection(stage.outputs):
                raise ValueError(f"{where}: an output has more than one producer")
            produced.update(stage.outputs)
        outputs = set(_public_fields(sub.output))
        missing = outputs - produced
        if missing:
            raise ValueError(f"{name}.output_stages: outputs without a producer: {sorted(missing)}")
        return stages

    def _build_evaluation_plan(self) -> None:
        """Sort output-method calls and individual input copies by signal dependency."""
        names = {id(s): n for n, s in zip(self.names, self.subsystems)}
        connected = {id(s): [] for s in self.subsystems}
        for sub, field in self.connections:
            connected[id(sub)].append(field)

        operations, owners, dependencies, labels, rhs_required = [], [], [], [], []

        def add(operation, owner, sources, label, rhs=True):
            index = len(operations)
            operations.append(operation)
            owners.append((owner if isinstance(owner, tuple) else (owner,), sources))
            dependencies.append(set())
            labels.append(label)
            rhs_required.append(rhs)
            return index

        producers, legacy, stages, stage_nodes = {}, {}, [], {}
        for name, sub in zip(self.names, self.subsystems):
            declared = self._output_stages(sub, name)
            if declared is None:
                node = None
                if sub.outputs_need_inputs or sub.output is not sub.state:
                    node = add(("output", sub.set_outputs), sub, (), f"{name}.set_outputs")
                    stages.append((node, sub, connected[id(sub)] if sub.outputs_need_inputs else ()))
                legacy[id(sub)] = node  # state aliases need no output evaluation
            else:
                for stage in declared:
                    stage_owners = getattr(sub, "_output_stage_owners", {}).get(
                        stage.method, (sub,)
                    )
                    node = add(("output", getattr(sub, stage.method)), stage_owners, (),
                               f"{name}.{stage.method}", stage.rhs)
                    stage_nodes[id(sub), stage.method] = node
                    stages.append((node, sub, stage.inputs))
                    for field in stage.outputs:
                        producers[id(sub), field] = node

        for sub in self.subsystems:
            for method, requirements in getattr(sub, "_output_dependencies", {}).items():
                node = stage_nodes[id(sub), method]
                for source, source_method in requirements:
                    dependencies[node].add(stage_nodes[id(source), source_method])

        def producer(sub, field):
            key = (id(sub), field)
            if key in producers:
                return producers[key]
            if id(sub) in legacy:
                return legacy[id(sub)]
            raise ValueError(f"{names[id(sub)]}.output.{field}: no output stage produces this signal")

        copies = {}
        for (dst, field), spec in self.connections.items():
            entries = spec if isinstance(spec, list) else [spec]
            sources = tuple(entry[0] for entry in entries)
            if len(entries) == 1 and (len(entries[0]) < 3 or entries[0][2] == 1.0):
                src, src_field = entries[0][:2]
                operation = (dst.input, field, src.output, src_field, None)
            else:
                terms = tuple((entry[0].output, entry[1], float(entry[2]) if len(entry) > 2 else 1.0)
                              for entry in entries)
                operation = (dst.input, field, None, None, terms)
            node = add(
                ("copy", operation), dst, sources, f"{names[id(dst)]}.input.{field}",
                rhs=bool(dst.state_names),
            )
            copies[id(dst), field] = node
            for entry in entries:
                source = producer(entry[0], entry[1])
                if source is not None:
                    dependencies[node].add(source)
        for node, sub, fields in stages:
            for field in fields:
                copy = copies.get((id(sub), field))
                if copy is not None:
                    dependencies[node].add(copy)

        # Reuse the scheduling pass: DAGs need neither SCC analysis nor a condensed graph.
        graph = _dependency_plan(dependencies)
        order, residual = list(graph.order), graph.residual
        output_nodes = dict(producers)
        for sub in self.subsystems:
            node = legacy.get(id(sub))
            if node is not None:
                output_nodes.update(
                    ((id(sub), field), node) for field in _public_fields(sub.output)
                )
        if residual:
            # Residual nodes can be downstream of a loop. Only cyclic SCCs become solver groups.
            components, component_of, graph = _condense(graph)
            compact_ops, compact_owners, compact_rhs = [], [], []
            for component in components:
                members = set(component)
                cyclic = len(component) > 1 or any(node in dependencies[node] for node in component)
                if not cyclic:
                    node = component[0]
                    operation = operations[node]
                    own_group, srcs = owners[node]
                else:
                    # Retain the existing connection tearing and algebraic solver unchanged.
                    pending = {node: set(dependencies[node]) & members for node in component}
                    internal_order: list[int] = []
                    tears: list[tuple] = []
                    while pending:
                        ready = sorted(node for node, deps in pending.items() if not deps)
                        if not ready:
                            candidates = sorted(node for node in pending if operations[node][0] == "copy")
                            if not candidates:
                                raise ValueError(
                                    "algebraic output cycle has no connected signal to solve: "
                                    + ", ".join(labels[node] for node in component)
                                )
                            torn = candidates[0]
                            pending[torn].clear()
                            tears.append(operations[torn][1])
                            ready = [torn]
                        for node in ready:
                            if node not in pending:
                                continue
                            internal_order.append(node)
                            pending.pop(node)
                            for deps in pending.values():
                                deps.discard(node)
                    own_group = tuple(dict.fromkeys(owner for node in component
                                                     for owner in owners[node][0]))
                    srcs = tuple(dict.fromkeys(source for node in component
                                               for source in owners[node][1]))
                    operation = ("algebraic", _AlgebraicLoop(
                        tuple(operations[node] for node in internal_order), tuple(tears),
                        own_group, tuple(labels[node] for node in component),
                    ))
                compact_ops.append(operation)
                compact_owners.append((own_group, srcs))
                compact_rhs.append(any(rhs_required[node] for node in component))
            operations, owners, rhs_required = compact_ops, compact_owners, compact_rhs
            output_nodes = {key: component_of[node] for key, node in output_nodes.items()}
            dependencies, order = graph.dependencies, graph.order
        # An observational producer is still part of the derivative plan when a required
        # downstream copy or output stage consumes it.  Propagate liveness towards producers in
        # reverse topological order; this retains continuous-control signal paths while pruning
        # unconnected measurements from sampled plant RHS calls.
        for node in reversed(order):
            if rhs_required[node]:
                for dependency in dependencies[node]:
                    rhs_required[dependency] = True
        position = {node: i for i, node in enumerate(order)}
        self._plan = tuple(operations[i] for i in order)
        self._plan_rhs = tuple(rhs_required[i] for i in order)
        self._plan_owners = tuple(owners[i] for i in order)
        self._plan_dependencies = tuple(
            tuple(position[d] for d in sorted(dependencies[i])) for i in order
        )
        self._output_plan_nodes = {
            key: position[node] for key, node in output_nodes.items()
        }
        self.algebraic_loops = tuple(
            operations[i][1] for i in order if operations[i][0] == "algebraic"
        )
        # Minimal output plan reached by a held-input change.  States, time and ordinary
        # parameters are unchanged in this path, so unrelated subsystem outputs need no refresh.
        zoh_owners = {id(sub) for sub, _field in self.zoh_connections}
        affected: set[int] = set()
        for i, (op_owners, _sources) in enumerate(self._plan_owners):
            if (any(id(owner) in zoh_owners for owner in op_owners)
                    or any(dependency in affected for dependency in self._plan_dependencies[i])):
                affected.add(i)
        self._zoh_plan = tuple(sorted(affected))

    def _operation_closure(self, seeds: Sequence[int]) -> tuple[int, ...]:
        """Return plan operations required by ``seeds``, in execution order."""
        needed = set(seeds)
        pending = list(needed)
        while pending:
            for dependency in self._plan_dependencies[pending.pop()]:
                if dependency not in needed:
                    needed.add(dependency)
                    pending.append(dependency)
        return tuple(sorted(needed))

    def output_evaluator(
        self, requirements: Sequence[tuple[Any, str]],
    ) -> Callable[[float, NDArray[np.float64]], None]:
        """Compile the minimal output plan producing the requested public fields."""
        nodes = []
        for subsystem, field in requirements:
            node = self._output_plan_nodes.get((id(subsystem), field))
            if node is None:
                if subsystem.output is subsystem.state and hasattr(subsystem.output, field):
                    continue
                name = next((name for name, item in zip(self.names, self.subsystems)
                             if item is subsystem), None)
                if name is None:
                    raise KeyError("an output requirement is not a model subsystem") from None
                raise KeyError(f"{name}.output.{field}: no output producer")
            nodes.append(node)
        return self._selected_evaluator(self._operation_closure(nodes), load_state=True)

    def time_input_evaluator(self, subsystem, fields):
        """Return the input plan if it depends on time and held values alone."""
        seeds = []
        for i, (kind, item) in enumerate(self._plan):
            if kind == "algebraic":
                if subsystem in self._plan_owners[i][0]:
                    return None
            elif kind == "copy" and item[0] is subsystem.input and item[1] in fields:
                seeds.append(i)
        selected = self._operation_closure(seeds)
        for i in selected:
            kind = self._plan[i][0]
            owners, sources = self._plan_owners[i]
            if kind == "algebraic" or any(sub.state_names for sub in (
                    owners if kind == "output" else sources)):
                return None
        return self._selected_evaluator(selected, load_state=False)

    def _selected_evaluator(self, selected, *, load_state):
        env: dict[str, Any] = {}
        emitter = _PlanCodeEmitter(env)
        lines = emitter.load(self._state_ops) if load_state else []
        for index in selected:
            lines.extend(emitter.operation(self._plan[index]))
        signature = "evaluate(t, v)" if load_state else "evaluate(t)"
        _compile_straight_line(env, "<peslite selected outputs>", ((signature, lines or ["pass"]),))
        return env["evaluate"]

    def _compile(self) -> None:
        """Generate and compile ``_load``, ``_outputs``, ``rhs_list`` (source in ``compiled_source``)."""
        owners = {id(s): n for n, s in zip(self.names, self.subsystems)}
        env: dict[str, Any] = {}
        emitter = _PlanCodeEmitter(env)
        load = emitter.load(self._state_ops)

        plan_by_operation, derivative_by_operation = [], []
        for operation, (op_owners, _srcs), rhs_required in zip(
                self._plan, self._plan_owners, self._plan_rhs):
            comment = ", ".join(owners[id(owner)] for owner in op_owners)
            lines = list(emitter.operation(operation))
            if lines:
                lines[-1] += f"  # {comment}"
            plan_by_operation.append(lines)
            derivative_by_operation.append(lines if rhs_required else [])

        plan = [line for lines in plan_by_operation for line in lines]
        derivative_plan = [line for lines in derivative_by_operation for line in lines]
        zoh_plan = [line for index in self._zoh_plan for line in plan_by_operation[index]]

        derive, packed = [], []
        for j, (sub, flags, _all_complex) in enumerate(self._rhs_plan):
            lines, got = emitter.derivative(sub, len(flags), f"d{j}")
            if lines:
                lines[-1] += f"  # {owners[id(sub)]}"
            derive.extend(lines)
            for d, is_c in zip(got, flags):
                packed += [f"{d}.real", f"{d}.imag"] if is_c else [d]

        source = _straight_line_source((
            ("_load(v)", load),
            ("_outputs(t)", plan),
            ("_zoh_outputs(t)", zoh_plan),
            ("rhs_list(t, v)", load + derivative_plan + derive
             + [f"return [{', '.join(packed)}]"]),
        ))
        filename = f"<peslite model {blake2b(source.encode(), digest_size=16).hexdigest()}>"
        exec(_compile_generated(source, filename), env)
        if source != getattr(self, "compiled_source", None):
            if hasattr(self, "_source_cleanup"):
                self._source_cleanup()
            _source_users[filename] += 1
            self._source_cleanup = weakref.finalize(self, _release_source, filename)
            self.compiled_source = source
        if filename not in linecache.cache:
            linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)
        names = ("_load", "_outputs", "_zoh_outputs", "rhs_list")
        compiled = tuple(env[name] for name in names)
        previous = getattr(self, "_compiled_plan_functions", None)
        if previous is None:
            active = compiled
            for name, function in zip(names, active):
                setattr(self, name, function)
        else:
            active = previous
            for old, new in zip(active, compiled):
                old.__globals__.update(new.__globals__)
                old.__code__ = new.__code__
                old.__defaults__ = new.__defaults__
                old.__kwdefaults__ = new.__kwdefaults__
            for name, function in zip(names, active):
                if getattr(self, name) in previous:
                    setattr(self, name, function)
        self._compiled_plan_functions = active

    # -------------------------------------------------------------- groups
    def groups(self, assignment: Mapping[str, str], system: str = "system") -> dict[str, GroupPlan]:
        """Split subsystems into groups and return ``{label: GroupPlan}``.

        ``assignment`` maps subsystem names or namespaces (``"vsc1"`` for ``vsc1.*``) to
        group labels; unassigned subsystems go to ``system``.
        """
        resolved: dict[str, str] = {}
        for key, label in assignment.items():
            members = self.select(key)
            if not members:
                raise KeyError(f"unknown subsystem(s) or namespace(s) [{key!r}]; this model has {self.names}")
            for name in members:
                if resolved.get(name, label) != label:
                    raise KeyError(f"subsystem {name!r} is assigned to both {resolved[name]!r} and {label!r}")
                resolved[name] = label
        labels: dict[str, list] = {}
        for name, sub in zip(self.names, self.subsystems):
            labels.setdefault(resolved.get(name, system), []).append(sub)
        labels.setdefault(system, [])
        return {label: self._group_plan(members) for label, members in labels.items()}

    def _group_plan(self, members: Sequence[Any]) -> GroupPlan:
        member_ids = {id(m) for m in members}
        mask = np.zeros(self.n_states, dtype=bool)
        for st, name, idx, is_c in self._state_ops:
            if any(st is m.state for m in members):
                mask[idx:idx + (2 if is_c else 1)] = True

        member_ops = [i for i, (owners, _) in enumerate(self._plan_owners)
                      if any(id(owner) in member_ids for owner in owners)]
        plan = tuple(self._plan[i] for i in self._operation_closure(member_ops))
        own = tuple(item for item, (owners, srcs) in zip(self._plan, self._plan_owners)
                    if any(id(owner) in member_ids for owner in owners)
                    and (item[0] in ("output", "algebraic")
                         or all(id(x) in member_ids for x in srcs)))
        boundary = [i for i, ((kind, _), (owners, srcs))
                    in enumerate(zip(self._plan, self._plan_owners))
                    if kind == "copy" and any(id(owner) in member_ids for owner in owners)
                    and any(id(x) not in member_ids for x in srcs)]
        inputs = tuple(self._plan[i] for i in boundary)
        # only the stages producing boundary signals
        feed = tuple(self._plan[i] for i in self._operation_closure(boundary))
        rhs = tuple((sub, entries) for sub, entries in self._rhs_layout if entries and id(sub) in member_ids)
        return GroupPlan(tuple(members), mask, plan, own, feed, inputs, rhs)

    def rhs_group(self, t: float, y: NDArray[np.float64], group: GroupPlan, own: bool = False) -> NDArray[np.float64]:
        """Return the derivatives of one group's states (zeros elsewhere) for the full state ``y``.

        ``own=True`` keeps inputs from outside the group unchanged.
        """
        self.set_states(y)
        dy = np.zeros(self.n_states)
        (group.run_rhs_own if own else group.run_rhs_plan)(t, dy)
        return dy

    # ------------------------------------------------------------- packing
    def get_initial_values(self) -> NDArray[np.float64]:
        y = np.empty(self.n_states)
        for st, name, idx, is_c in self._state_ops:
            v = getattr(st, name)
            if is_c:
                y[idx] = v.real
                y[idx + 1] = v.imag
            else:
                y[idx] = v
        return y

    def update_state_values(
        self, values: NDArray[np.float64], subsystems: Sequence[Any]
    ) -> None:
        """Write committed state changes from selected subsystems into ``values`` in place."""
        for subsystem in subsystems:
            entry = self._state_entries.get(id(subsystem))
            if entry is None or entry[0] is not subsystem:
                raise ValueError("a committed state owner is not a stateful model subsystem")
            for name, (index, is_complex) in zip(subsystem.state_names, entry[1]):
                value = getattr(subsystem.state, name)
                values[index] = value.real if is_complex else value
                if is_complex:
                    values[index + 1] = value.imag

    def set_states(self, y: NDArray[np.float64]) -> None:
        self._load(y.tolist())

    @property
    def has_state_bounds(self) -> bool:
        """Whether any subsystem declares bounds or a state projection."""
        return bool(self._state_bounds or self._state_projections)

    def project_states(self, y: NDArray[np.float64]) -> NDArray[np.float64]:
        """Apply declared bounds and component-owned state constraints in place."""
        for index, lower, upper in self._state_bounds:
            if lower is not None and y[index] < lower:
                y[index] = lower
            elif upper is not None and y[index] > upper:
                y[index] = upper
        if self._state_projections:
            self.set_states(y)
            for project in self._state_projections:
                project()
            y[:] = self.get_initial_values()
        return y

    def state_labels(self) -> list[str]:
        """One label per entry of the flat vector (``<subsystem>.<state>[.re|.im]``)."""
        labels = []
        for sname, (sub, entries) in zip(self.names, self._rhs_layout):
            for name, (_idx, is_c) in zip(sub.state_names, entries):
                base = f"{sname}.{name}"
                labels += [base + ".re", base + ".im"] if is_c else [base]
        return labels

    def select(self, prefix: str) -> list[str]:
        """Return the subsystem named ``prefix`` or all subsystems named ``prefix.*``."""
        head = prefix + "."
        return [n for n in self.names if n == prefix or n.startswith(head)]

    def name_of(self, sub: Subsystem) -> str:
        for name, s in zip(self.names, self.subsystems):
            if s is sub:
                return name
        raise KeyError(f"{type(sub).__name__} is not in this model")

    def get_state(self) -> dict[str, complex | float]:
        """Return all continuous states as ``{"<subsystem>.<state>": value}``.

        Reads the subsystem records; call :meth:`sync` or :meth:`set_states` first.
        """
        out: dict[str, complex | float] = {}
        for sname, sub in zip(self.names, self.subsystems):
            st = sub.state
            for name in sub.state_names:
                out[f"{sname}.{name}"] = getattr(st, name)
        return out

    @property
    def angle_state_names(self) -> tuple[str, ...]:
        """Qualified continuous states declared as angles by their owning subsystems."""
        return tuple(
            f"{prefix}.{name}"
            for prefix, subsystem in zip(self.names, self.subsystems)
            for name in getattr(subsystem, "angle_state_names", ())
            if name in subsystem.state_names
        )

    def set_state(self, values: Mapping[str, Any]) -> None:
        """Write named states into the subsystem records (repack with :meth:`get_initial_values`)."""
        index = {f"{sname}.{name}": (sub.state, name)
                 for sname, sub in zip(self.names, self.subsystems) for name in sub.state_names}
        for key, value in values.items():
            if key not in index:
                raise KeyError(f"unknown model state {key!r}; known: {', '.join(index)}")
            st, name = index[key]
            setattr(st, name, complex(value) if isinstance(getattr(st, name), complex) else float(value))

    def state_slice(self, sub: Subsystem, name: str) -> slice:
        """Position of a subsystem's state field in the flat vector."""
        try:
            return self._state_slices[id(sub.state), name]
        except KeyError:
            raise KeyError(f"{type(sub).__name__} has no state {name!r}") from None

    # --------------------------------------------------------- evaluation
    def set_zoh_input(
        self, label: str, value: Any, t: float | None = None
    ) -> tuple[Any, ...]:
        """Set a held external input (e.g. the switching state) by label."""
        targets = self._zoh_targets[label]
        if isinstance(value, np.generic):  # generated equations run on Python scalars
            value = value.item()
        changed = []
        for input, name in targets:
            previous = getattr(input, name)
            setattr(input, name, value)
            if self._held_input_refresh:
                equal = previous == value
                same = bool(np.all(equal)) if isinstance(equal, np.ndarray) else bool(equal)
                if not same:
                    changed.append((input, name))
        if not changed:
            return ()
        state_owners = []
        for refresh in self._held_input_refresh:
            reported = refresh(changed, t)
            if reported is None:
                continue
            for owner in reported:
                if not any(owner is existing for existing in state_owners):
                    state_owners.append(owner)
        self.invalidate_equations()
        return tuple(state_owners)

    def evaluate_outputs(self, t: float) -> None:
        """Run the ordered output-method / input-copy plan for the current states."""
        self._outputs(t)

    def rhs(self, t: float, y: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return ``dy/dt`` at time ``t`` (s) for the flat real state vector ``y``."""
        return np.array(self.rhs_list(t, y.tolist()))

    def sync_zoh(self, t: float) -> None:
        """Refresh only outputs reached by held inputs after a full sync at the same instant."""
        self._zoh_outputs(t)

    def sync(self, t: float, y: NDArray[np.float64]) -> None:
        """Load ``y`` into the subsystems and refresh all outputs (for sampling/logging)."""
        self._load(y.tolist() if hasattr(y, "tolist") else y)
        self._outputs(t)

    # ---------------------------------------------------------------- energy
    def energy_balance(self, t: float, y: NDArray[np.float64]) -> "_energy.EnergyReport":
        """Energy accounting at ``(t, y)`` from the subsystems' declarations (see :mod:`peslite.solver.energy`)."""
        return _energy.balance(self, t, y)

    def energy_powers(self, t: float, y: NDArray[np.float64]) -> tuple[float, float]:
        """Return continuous supplied and dissipated power without evaluating derivatives."""
        return _energy.powers(self, t, y)

    def ph_report(self, zoh: Mapping[str, Any] | None = None, groups: Mapping[str, Any] | None = None,
                  rtol: float = DEFAULT_PH_REPORT_RTOL,
                  hold: Mapping[str, float] | None = None) -> "_energy.PHReport":
        """Return the port-Hamiltonian report of the model (:class:`peslite.solver.energy.PHReport`).

        ``groups``: result of :meth:`groups`; ``hold``: ``{"step": dt, "window": W}`` hold times in s.
        """
        return _energy.ph_report(self, zoh=dict(zoh) if zoh else None, rtol=rtol,
                                 groups=dict(groups) if groups else None, hold=dict(hold) if hold else None)
