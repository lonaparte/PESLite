"""Simulation-file syntax, typed construction and checked event-variable writes.

Electrical inputs without suffix are SI values; ``_pu`` names are per unit. Plant quantities are
stored in SI, controller quantities in pu. A field with ``quantity`` metadata may be given in SI
or pu. :func:`from_dict` builds the checked :class:`Params` from a mapping in one pass: it
converts each section's inputs on the bases in force there (the system base, or a unit's own), checks
fields, types and choices, and builds registered loop, element and event parameter types;
:func:`to_dict` converts back.

pu bases, AC: Vb = sqrt(2/3)*v_ll_rms (phase peak), Ib = S/(1.5*Vb), Zb = Vb/Ib, w0 = 2*pi*f0;
DC: Vdc = vdc_ref, Idc = S/Vdc, Zdc = Vdc**2/S. L base = Z/w0, C base = 1/(w0*Z).
``v_ll_rms`` and ``f0`` are optional until an AC quantity or frequency-based pu quantity needs
them; scalar SI models use the same base schema with only ``s_base``.
"""

from __future__ import annotations

import csv
import dataclasses
import functools
import json
import math
import re
import warnings
from collections.abc import Mapping, Mapping as _Mapping
from copy import deepcopy
from contextvars import ContextVar
from dataclasses import dataclass, field, fields, is_dataclass, make_dataclass, replace
from pathlib import Path
from types import MappingProxyType, UnionType
from typing import Any, Callable, Literal, Optional, Union, get_args, get_origin

import numpy as np
import yaml
from yaml.constructor import ConstructorError

from .elements import (ELEMENT_TYPES, GROUND, UnitTypeSpec, element_buses,
                       register_unit_type, unit_type)
from .adc import ADC
from ..components.cable import CableModel
from ..components.bridge import BridgeModel, make_topology
from ..components.dclink import DCLink
from ..components.onnx import ONNXModel
from ..components.passive import Bus, Capacitor, ParallelRLC, Resistor, RLBranch, SeriesRLC
from ..components.pwm import PWM, validate_modulator
from ..components.source import ACVoltageSource, DCVoltageSource
from ..defaults import (DEFAULT_CONTROL_COMPUTATION, DEFAULT_MULTIRATE_SWEEPS,
                        DEFAULT_OUTPUT_PRECISION,
                        DEFAULT_OUTPUT_WRITE_LENGTH, DEFAULT_SOLVER_ATOL,
                        DEFAULT_SOLVER_MAX_STEP, DEFAULT_SOLVER_RTOL,
                        DEFAULT_SOLVER_WARM_START, DEFAULT_SPLIT_LINEARIZATION_ROWS)
from ..control.loops import SignalType
from .control import (LOOP_TYPES, ControlInterface, ControlTypeSpec, ReferenceBinding,
                      ReferenceParams, loop_key_type, loop_type,
                      continuous_control, control_profile, control_profiles, control_type,
                      explicit_wiring)
from ..solver.signals import TableSignal
from ..solver.integrators import (ADAPTIVE_METHODS, CIRCUIT_MODELS,
                                  EXPLICIT_FIXED_METHODS, FIXED_METHODS,
                                  IMPLICIT_ADAPTIVE_METHODS, IMPLICIT_FIXED_METHODS,
                                  canonical_method)
from ..solver.model import ConfigError, _parameter_type, _resolved_hints
from ..solver.multirate import own_schedule, parse_step
from ..solver.timing import TIME_EPS, PeriodicClock
from .events import EVENT_TYPES, NAMED, SWITCHABLE, SWITCHING, events_for
from .addons import register_installed, register_project, simulation_formats, simulation_readers


PARAMETER_DOMAINS = (
    "base", "buses", "branches", "sources", "units", "elements", "signals",
    "events", "simulation", "meta",
)

NAME_PATTERN = r"[A-Za-z_][A-Za-z0-9_-]*"
PATH_PATTERN = r"[A-Za-z_][A-Za-z0-9_.-]*"
QUOTED_KEY_PATTERN = r"'(?:[^']|'')*'" + "|" + r'"(?:[^"\\]|\\.)*"'
_VIEW_HEADER = re.compile(rf"^@({NAME_PATTERN})(?:\s+#.*)?\s*$")
_VIEW_DEFINITION = re.compile(
    rf"^{NAME_PATTERN}\s*:\s*{PATH_PATTERN}(?:\s*,\s*{PATH_PATTERN})?\s*$"
)
_REFERENCE = rf"{NAME_PATTERN}(?:\.{NAME_PATTERN})?"
_GROUP = re.compile(
    rf"^&{NAME_PATTERN}\s*:\s*&?{_REFERENCE}(?:\s*,\s*&?{_REFERENCE})*\s*$"
)
_CONNECTION = re.compile(rf"^{_REFERENCE}(?:\s*(?:--|->)\s*{_REFERENCE})+\s*$")
_KEY = re.compile(rf"^({NAME_PATTERN}|{QUOTED_KEY_PATTERN})\s*:\s*(.*)$")
_READERS: list[Callable[[str, Path], Mapping[str, Any] | None]] = []


class SimulationFileError(ValueError):
    """Invalid native syntax or an unavailable compatibility function."""

    def __init__(self, message: str, *, path: str | Path | None = None,
                 line: int = 0, column: int = 0) -> None:
        self.message, self.path = message, path
        self.line, self.column = line, column
        location = (f" at line {line}, column {column}" if column else
                    f" at line {line}" if line else "")
        prefix = f"{path}: " if path is not None else ""
        super().__init__(f"{prefix}{message}{location}")


class _UniqueKeyLoader(yaml.SafeLoader):
    """Safe YAML loader which rejects a key instead of silently replacing it."""


def _construct_mapping(loader: _UniqueKeyLoader, node, deep: bool = False):
    mapping = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        try:
            duplicate = key in mapping
        except TypeError as exc:
            raise ConstructorError("while constructing a mapping", node.start_mark,
                                   "found an unhashable key", key_node.start_mark) from exc
        if duplicate:
            raise ConstructorError("while constructing a mapping", node.start_mark,
                                   f"duplicate key: {key}", key_node.start_mark)
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


_UniqueKeyLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_mapping,
)


def register_simulation_reader(
        reader: Callable[[str, Path], Mapping[str, Any] | None],
) -> Callable[[str, Path], Mapping[str, Any] | None]:
    """Register one fallback reader for a non-native simulation-file format."""
    if reader not in _READERS:
        _READERS.append(reader)
    return reader


def is_native_source(text: str) -> bool:
    """Whether a source buffer contains top-level native interface syntax."""
    return any(line.startswith("@") for line in text.removeprefix("\ufeff").splitlines())


def _location(exc: Exception) -> tuple[int, int]:
    mark = getattr(exc, "problem_mark", None)
    if mark is not None:
        return mark.line + 1, mark.column + 1
    if isinstance(exc, json.JSONDecodeError):
        return exc.lineno, exc.colno
    return 0, 0


def parse_parameter_mapping(text: str, path: str | Path = "<string>", *,
                            domains: tuple[str, ...] | None = None) -> dict[str, Any]:
    """Parse a JSON or YAML mapping, rejecting duplicate and unknown keys when requested."""
    try:
        if Path(path).suffix.lower() == ".json":
            data = json.loads(text)
        else:
            data = yaml.load(text, Loader=_UniqueKeyLoader)
    except (json.JSONDecodeError, yaml.YAMLError) as exc:
        message = getattr(exc, "problem", None) or getattr(exc, "msg", None)
        message = message or str(exc).splitlines()[0]
        line, column = _location(exc)
        raise SimulationFileError(message, path=path, line=line, column=column) from None
    if not isinstance(data, dict):
        raise SimulationFileError("top level must be a mapping", path=path)
    if domains is not None:
        unknown = next((key for key in data if key not in domains), None)
        if unknown is not None:
            raise SimulationFileError(
                f"unknown parameter domain: {unknown}; known: {', '.join(domains)}", path=path,
            )
    return data


def _blank(line: str) -> str:
    if line.endswith("\r\n"):
        return "\r\n"
    if line.endswith(("\n", "\r")):
        return line[-1]
    return ""


def _content(line: str) -> str:
    """Remove a trailing comment without interpreting view expressions."""
    quote = ""
    escaped = False
    index = 0
    while index < len(line):
        character = line[index]
        if quote:
            if (quote == "'" and character == "'" and index + 1 < len(line)
                    and line[index + 1] == "'"):
                index += 2
                continue
            if quote == '"' and character == "\\" and not escaped:
                escaped = True
                index += 1
                continue
            if character == quote and not escaped:
                quote = ""
            escaped = False
        elif character in "'\"":
            quote = character
        elif character == "#" and (index == 0 or line[index - 1].isspace()):
            return line[:index].rstrip()
        index += 1
    return line.rstrip()


def parse_view_declaration(statement: str) -> tuple[str, tuple[str, ...]] | None:
    """Return the name and displayed types from one native view declaration."""
    content = _content(statement).strip()
    if not _VIEW_DEFINITION.fullmatch(content):
        return None
    name, written = (part.strip() for part in content.split(":", 1))
    return name, tuple(part.strip() for part in written.split(","))


def _starts_parameters(statement: str) -> bool:
    """Recognize a parameter domain without treating a bare view declaration as one."""
    content = _content(statement).strip()
    if content in {"---", "..."}:
        return True
    match = _KEY.fullmatch(content)
    if match is None:
        return False
    written, value = match.groups()
    if written[:1] in "'\"":
        return True
    if written in PARAMETER_DOMAINS:
        return True
    return bool(value.strip()) and not _VIEW_DEFINITION.fullmatch(content)


def _validate_view(name: str, body: list[tuple[int, str]], path: str | Path) -> None:
    """Validate the common structural grammar; rendering remains a GUI concern."""
    declaration_indent: int | None = None
    for number, raw in body:
        statement = raw.rstrip("\r\n")
        if not statement.strip() or statement.lstrip().startswith("#"):
            continue
        prefix = statement[:len(statement) - len(statement.lstrip(" \t"))]
        if "\t" in prefix:
            raise SimulationFileError("tab indentation is not supported", path=path, line=number)
        level = len(prefix)
        expression = _content(statement).strip()
        if not expression:
            continue
        if level:
            if declaration_indent is None or level <= declaration_indent:
                raise SimulationFileError(
                    "indented content requires a declaration", path=path, line=number,
                )
            continue
        declaration_indent = None
        if _GROUP.fullmatch(expression) or _CONNECTION.fullmatch(expression):
            continue
        if parse_view_declaration(expression) is not None:
            declaration_indent = level
            continue
        if re.fullmatch(rf"{NAME_PATTERN}\s*:\s*", expression):
            raise SimulationFileError(
                f"{expression.split(':', 1)[0]}: requires a displayed type",
                path=path, line=number,
            )
        raise SimulationFileError(f"invalid statement in @{name} view", path=path, line=number)


def split_simulation_text(text: str, path: str | Path = "<string>") -> tuple[str, str]:
    """Split native source into a line-preserving parameter body and raw interface text."""
    source = text.removeprefix("\ufeff")
    lines = source.splitlines(keepends=True)
    parameters = list(lines)
    interface: list[str] = []
    names: set[str] = set()
    active_name: str | None = None
    active_start = 0

    def finish(end: int) -> None:
        nonlocal active_name
        if active_name is None:
            return
        _validate_view(
            active_name,
            [(index + 1, lines[index]) for index in range(active_start + 1, end)],
            path,
        )
        interface.append("".join(lines[active_start:end]).rstrip("\r\n"))
        active_name = None

    for index, line in enumerate(lines):
        statement = line.rstrip("\r\n")
        if statement.startswith("@"):
            finish(index)
            match = _VIEW_HEADER.fullmatch(statement)
            if match is None:
                raise SimulationFileError(
                    "invalid interface view header", path=path, line=index + 1,
                )
            name = match.group(1)
            if name in names:
                raise SimulationFileError(
                    f"duplicate @{name} view", path=path, line=index + 1,
                )
            names.add(name)
            active_name, active_start = name, index
            parameters[index] = _blank(line)
        elif active_name is not None and not statement[:1].isspace() and _starts_parameters(statement):
            finish(index)
        elif active_name is not None:
            parameters[index] = _blank(line)
    finish(len(lines))
    if "circuit" not in names:
        raise SimulationFileError("native simulation files require an @circuit view", path=path)
    return "".join(parameters), "\n\n".join(interface) + "\n"


def parse_native_text(text: str, path: str | Path = "<string>") -> tuple[dict[str, Any], str]:
    """Return the parameter mapping and untouched interface source of a native file."""
    parameters, interface = split_simulation_text(text, path)
    return parse_parameter_mapping(parameters, path, domains=PARAMETER_DOMAINS), interface


def simulation_format(path: Path):
    """Native files need no addon lookup."""
    suffix = path.suffix.lower()
    return None if suffix == ".pes" else simulation_formats().get(suffix)


def parse_simulation_text(text: str, path: str | Path = "<string>") -> tuple[dict[str, Any], str]:
    """Read an explicit file format, native syntax or a parameter-only buffer."""
    source = Path(path)
    if module := simulation_format(source):
        return module.read_simulation(text, source)
    if is_native_source(text):
        return parse_native_text(text, source)

    errors: list[SimulationFileError] = []
    for reader in (*_READERS, *simulation_readers()):
        try:
            parameters = reader(text, source)
        except SimulationFileError as exc:
            errors.append(exc)
            continue
        if parameters is not None:
            unknown = next((key for key in parameters if key not in PARAMETER_DOMAINS), None)
            if unknown is not None:
                raise SimulationFileError(
                    f"unknown parameter domain: {unknown}; known: {', '.join(PARAMETER_DOMAINS)}",
                    path=path,
                )
            return dict(parameters), ""
    if errors:
        raise errors[0]
    raise SimulationFileError(
        "native simulation files require an @circuit view; "
        "this source needs a compatible syntax function", path=path,
    )


def read_simulation_file(path: str | Path) -> tuple[dict[str, Any], str]:
    """Read a simulation file as parameters plus optional raw interface text."""
    source = Path(path)
    return parse_simulation_text(source.read_text(encoding="utf-8"), source)


__all__ = [
    "NAME_PATTERN", "PARAMETER_DOMAINS", "SimulationFileError", "is_native_source",
    "parse_native_text", "parse_parameter_mapping", "parse_simulation_text",
    "parse_view_declaration", "read_simulation_file", "register_simulation_reader",
    "split_simulation_text",
    "ConfigError", "load", "dump", "dumps", "read_tree", "read_initial", "from_dict", "to_dict",
    "BaseValues", "DCBase",
    "FilterParams", "ReferenceParams", "ControlParams", "OvercurrentParams", "VoltageLimitParams",
    "FrequencyLimitParams", "DCVoltageLimitParams", "RocofParams", "ProtectionParams",
    "UnitParams",
    "RUNTIME", "Change", "runtime_changeable", "event_changes",
    "SolverParams", "SimulationParams", "InitialParams", "OutputParams", "ProgressParams",
    "MetaParams", "Params",
]


_PARAMETER_RECORDER: ContextVar[Any] = ContextVar("peslite_parameter_recorder", default=None)
_ASSET_DIRECTORY: ContextVar[Optional[Path]] = ContextVar(
    "peslite_asset_directory", default=None,
)
_REFERENCE_SIGNAL_CONTEXT: ContextVar[tuple[dict[str, TableSignal], float] | None] = ContextVar(
    "peslite_reference_signal_context", default=None,
)


def _parameterized(factory, parameters):
    """Construct a part normally, optionally recording its parameter initialization.

    The callable is the construction itself, not a second binding table. Exporters can replay it
    with parameter expressions; ordinary simulations retain neither the callable nor a shadow part.
    """
    part = factory(parameters)
    recorder = _PARAMETER_RECORDER.get()
    if recorder is not None:
        recorder(part, factory, parameters)
    return part


def parameter_leaves(value, prefix="", defaulted=frozenset()):
    """Stored numerical input paths, excluding schema-declared structural fields.

    This describes parameters, not a backend's private list of supported device families.
    Collections defining layout and boolean feature switches remain structural.
    """
    if isinstance(value, Params):
        defaulted = defaulted | value.derived_defaults
    if isinstance(value, UnitParams):
        yield from parameter_leaves(value._unit_fields, prefix, defaulted)
        items = ((item.name, getattr(value, item.name), item.metadata)
                 for item in fields(value) if item.init and not item.name.startswith("_"))
    elif is_dataclass(value):
        items = ((item.name, getattr(value, item.name), item.metadata)
                 for item in fields(value) if item.init and not item.metadata.get("internal"))
    elif isinstance(value, dict):
        items = ((key, item, {}) for key, item in value.items())
    else:
        if isinstance(value, (float, int)) and not isinstance(value, bool):
            yield prefix, value, prefix in defaulted
        return
    for name, item, metadata in items:
        if not metadata.get("structural", False):
            yield from parameter_leaves(item, f"{prefix}.{name}" if prefix else name, defaulted)


def connection_defaults(p):
    """Initial leaf-unit commands, before scheduled event writes are applied."""
    from .events import _initial_connection, switching_schedule

    if not getattr(p, "units", None):
        return
    schedule = switching_schedule(p.changes)
    for name, unit in _unit_items(p.units):
        path = f"units.{name}.connected"
        steps = schedule.get(f"units.{name}", ())
        yield path, _initial_connection(steps, unit.connected)


# ------------------------------------------------------------------ pu bases and SI/pu inputs

@dataclass(frozen=True)
class DCBase:
    """DC-side bases derived from the rated DC voltage and the power base."""

    v: float  # rated dc voltage (V)
    i: float  # s_base / v (A)
    z: float  # v / i (ohm)


@dataclass(frozen=True)
class BaseValues:
    """Shared rating and optional AC base used by system and unit parameter scopes.

    ``s_base`` is always available. ``v_ll_rms`` and ``f0`` are required only by quantities whose
    SI/pu conversion or physical model uses them; scalar models written in SI therefore do not
    need placeholder AC values.
    """

    s_base: float = field(metadata={"exclusive_minimum": 0.0})
    v_ll_rms: Optional[float] = field(default=None, metadata={"exclusive_minimum": 0.0})
    f0: Optional[float] = field(default=None, metadata={"exclusive_minimum": 0.0})

    @functools.cached_property
    def v_phase_peak(self):
        return (None if self.v_ll_rms is None
                else math.sqrt(2.0 / 3.0) * self.v_ll_rms)

    @functools.cached_property
    def i_phase_peak(self):
        voltage = self.v_phase_peak
        return None if voltage is None else self.s_base / (1.5 * voltage)

    @functools.cached_property
    def z_base(self):
        voltage = self.v_phase_peak
        return None if voltage is None else voltage / self.i_phase_peak

    @functools.cached_property
    def w0(self):
        return None if self.f0 is None else 2.0 * math.pi * self.f0

    def require(self, *names: str, where: str) -> "BaseValues":
        """Return this base after checking fields required by the requesting model."""
        missing = [f"base.{name}" for name in names if getattr(self, name) is None]
        if missing:
            raise ConfigError(f"{where} requires {', '.join(missing)}")
        return self

    def dc(self, vdc_ref: float) -> DCBase:
        """Return the DC base for the rated DC voltage ``vdc_ref`` (V)."""
        i = self.s_base / vdc_ref if vdc_ref > 0.0 else 0.0
        return DCBase(v=vdc_ref, i=i, z=vdc_ref / i if i > 0.0 else 0.0)

    def parameter_scales(self, vdc_ref: float = 1.0) -> dict[str, float]:
        """Return the SI value of one pu for every quantity defined by this base."""
        dc = self.dc(vdc_ref)
        scales = {"1": 1.0}
        if self.v_phase_peak is not None:
            scales.update(voltage=self.v_phase_peak, current=self.i_phase_peak)
        scales["power"] = self.s_base
        if self.w0 is not None:
            scales["frequency"] = self.w0
        if self.z_base is not None:
            scales["resistance"] = self.z_base
        if self.z_base is not None and self.w0 is not None:
            scales.update(inductance=self.z_base / self.w0,
                          capacitance=1.0 / (self.w0 * self.z_base))
        scales.update(dc_voltage=dc.v, dc_current=dc.i, dc_resistance=dc.z)
        if self.w0 is not None:
            scales["dc_capacitance"] = 1.0 / (self.w0 * dc.z)
        return scales


def _parameter_schema(
        cls,
) -> tuple[dict[str, dataclasses.Field], dict[str, str]]:
    """Compile one parameter declaration into stored fields and accepted input names."""
    if (not isinstance(cls, type)
            or (not is_dataclass(cls) and not getattr(cls, "__annotations__", None))):
        return {}, {}
    schema = cls.__dict__.get("_peslite_parameter_schema")
    if schema is not None:
        return schema
    cls = _parameter_type(cls)
    parameters = {item.name: item for item in fields(cls)}
    names = {name: name for name in parameters}
    for target, item in parameters.items():
        if "quantity" in item.metadata:
            si = target.removesuffix("_pu")
            names[si] = target
            names[si + "_pu"] = target
    for target, item in parameters.items():
        for alias in item.metadata.get("aliases", ()):
            names[alias] = target
    schema = parameters, names
    cls._peslite_parameter_schema = schema
    return schema


def quantity_name(cls, name: str) -> str:
    """Return the stored field name for the SI or ``_pu`` spelling of a parameter."""
    return _parameter_schema(cls)[1].get(name, name)


def convert_quantities(data: dict, cls, scales: dict[str, float], where: str) -> dict:
    """Convert SI/pu inputs of one section to its storage units.

    Raises ConfigError if both the SI and the pu spelling of a parameter are given.
    """
    parameters = _parameter_schema(cls)[0]
    out, seen = {}, {}
    for name, value in data.items():
        spelling = name
        target = quantity_name(cls, name)
        if target in seen:
            raise ConfigError(f"{where}.{target}: both {seen[target]!r} and {name!r} specify the same parameter")
        seen[target] = name
        quantity = parameters.get(target).metadata.get("quantity") if target in parameters else None
        if quantity is not None and value is not None:
            if isinstance(value, bool):
                raise ConfigError(f"{where}.{name}: expected a number")
            try:
                if not isinstance(value, (int, float)):
                    value = float(value)
            except (TypeError, ValueError):
                raise ConfigError(f"{where}.{name}: expected a number, got {value!r}") from None
            if spelling.endswith("_pu") != target.endswith("_pu"):
                try:
                    scale = _scale(quantity, scales)
                except ConfigError as exc:
                    raise ConfigError(f"{where}.{name}: {exc}") from None
                value = value * scale if spelling.endswith("_pu") else value / scale
        out[target] = value
    return out


def _scale(expression: str, scales: dict[str, float]) -> float:
    numerator, *denominators = expression.split("/")
    try:
        value = math.prod(scales[name] for name in numerator.split("*"))
        for denominator in denominators:
            value /= math.prod(scales[name] for name in denominator.split("*"))
    except KeyError as exc:
        raise ConfigError(
            f"a per-unit {exc.args[0].replace('_', ' ')} value needs the corresponding base"
        ) from None
    return value


# ------------------------------------------------------------------ a converter unit

@dataclass(frozen=True)
class FilterParams:
    """Series R-L branch at a converter port (``l_f`` H, ``r_f`` ohm).

    The shunt capacitor is set on the connected bus (:class:`Bus.Params`).
    """

    l_f: float = field(metadata={"quantity": "inductance", "aliases": ("x_f_pu",)})
    r_f: float = field(default=0.0, metadata={"quantity": "resistance"})


@dataclass(frozen=True, kw_only=True)
class ControlParams:
    """Digital controller fields shared by every controller architecture.

    For sampled control, ``period`` defaults to one carrier period and ``computation`` defaults
    to 1 us: the time from the ADC sample until the new command may be loaded. An ideal averaging
    bridge uses these fields only when its active graph contains sampled-only loops.

    Optional ``type`` selects a reference schema and supplies default wiring. ``connections`` and
    ``outputs`` override those defaults; without a type they form the graph directly. A ``loops``
    key names a registered loop class. The optional
    ``ClassName[label]`` form distinguishes repeated uses of the same class. Standalone
    control types may omit loops and declare a typed ``options`` section in their registry entry.
    """

    type: Optional[str] = field(default=None, metadata={"structural": True})
    period: Optional[float] = field(default=None, metadata={"runtime": False})
    offset: Optional[float] = field(default=None, metadata={"runtime": False})
    computation: Optional[float] = field(default=None, metadata={"runtime": False})
    loops: dict[str, Any] = field(default_factory=dict, metadata={"entries": "loop"})
    connections: dict = field(default_factory=dict)
    outputs: dict = field(default_factory=dict)
    references: Any = None  # built from the schema selected by type
    options: Optional[Any] = None  # built from the optional schema selected by type
    _reference_bindings: dict[str, ReferenceBinding] = field(
        default_factory=dict, repr=False, metadata={"internal": True},
    )
    _control_overlay: Any = field(default=None, repr=False, compare=False,
                                  metadata={"internal": True})
    _profile: Any = field(default=None, repr=False, compare=False,
                          metadata={"internal": True})


def _control_period(control: ControlParams, pwm: PWM.Params) -> float:
    """Resolve the sampled-control period from its configuration."""
    return pwm.switching_period if control.period is None else control.period


def _control_computation(control: ControlParams) -> float:
    """Resolve the sampled-control computation delay from its configuration."""
    return (DEFAULT_CONTROL_COMPUTATION
            if control.computation is None else control.computation)


def _control_offset(control: ControlParams, pwm: PWM.Params, *, pwm_timed: bool) -> float:
    """Resolve the sampled-control interrupt offset from its configuration."""
    if control.offset is not None:
        return control.offset
    default = pwm.grid_offset if pwm_timed else 0.0
    return default % _control_period(control, pwm)


@dataclass(frozen=True)
class OvercurrentParams:
    enable: bool = False
    limit_pu: Optional[float] = field(default=None, metadata={"quantity": "current"})


@dataclass(frozen=True)
class VoltageLimitParams:
    enable: bool = False
    limit_pu: Optional[float] = field(default=None, metadata={"quantity": "voltage"})


@dataclass(frozen=True)
class FrequencyLimitParams:
    enable: bool = False
    limit: Optional[float] = None  # Hz


@dataclass(frozen=True)
class DCVoltageLimitParams:
    enable: bool = False
    limit_pu: Optional[float] = field(default=None, metadata={"quantity": "dc_voltage"})


@dataclass(frozen=True)
class RocofParams:
    enable: bool = False
    limit: Optional[float] = None  # Hz/s
    window: float = 0.1  # s


@dataclass(frozen=True)
class ProtectionParams:
    """Trip criteria and the ROCOF alarm, each switched by ``enable`` (1/0)."""

    overcurrent: OvercurrentParams = field(default_factory=OvercurrentParams)
    rms_current: OvercurrentParams = field(default_factory=OvercurrentParams)
    undervoltage: VoltageLimitParams = field(default_factory=VoltageLimitParams)
    overvoltage: VoltageLimitParams = field(default_factory=VoltageLimitParams)
    frequency: FrequencyLimitParams = field(default_factory=FrequencyLimitParams)
    dc_voltage: DCVoltageLimitParams = field(default_factory=DCVoltageLimitParams)
    rocof: RocofParams = field(default_factory=RocofParams)
    hold: float = 0.02  # s


@dataclass(frozen=True, init=False)
class UnitParams:
    """Common converter-unit parameters plus one ``type``-selected field set."""

    type: str = field(default="vsc", metadata={"structural": True})
    pwm: Optional[PWM.Params] = None
    ctrl: Optional[ControlParams] = None
    dclink: Optional[DCLink.Params] = None
    bus: Optional[str] = field(default=None, metadata={"connection": True, "runtime": False})
    connected: Optional[bool] = field(default=None, metadata={"runtime": False})
    bridge: BridgeModel.Params = field(default_factory=BridgeModel.Params)
    meas: ADC.Params = field(default_factory=ADC.Params)
    protection: ProtectionParams = field(default_factory=ProtectionParams)
    s_base: Optional[float] = field(default=None, metadata={"structural": True})
    _unit_fields: Any = field(repr=False, default=None)
    base: BaseValues = field(init=False, default=None)
    events: tuple = field(init=False, default=(), compare=False)

    def __init__(self, *, type: str, _unit_fields: Any, **values: Any) -> None:
        schema = fields(UnitParams)
        known = {item.name for item in schema if item.init}
        changes = {name: value for name, value in values.items() if name not in known}
        selected = replace(_unit_fields, **changes) if changes else _unit_fields
        values = {**values, "type": type, "_unit_fields": selected}
        composite = unit_type(type).composite
        for item in schema:
            if item.init and item.name in values:
                value = values[item.name]
            elif item.default_factory is not dataclasses.MISSING:
                value = None if composite else item.default_factory()
            else:
                value = item.default
            object.__setattr__(self, item.name, value)

    @functools.cached_property
    def continuous(self) -> bool:
        """Whether this immutable unit configuration uses continuous control."""
        return self.ctrl is None or continuous_control(self)

    @classmethod
    def _common_fields(cls, *, composite: bool = False) -> frozenset[str]:
        """Public common fields, interpreted from this one schema at every boundary."""
        return frozenset(item.name for item in fields(cls)
                         if item.init and item.name not in {"type", "ctrl", "_unit_fields"}
                         and (not composite or item.name == "s_base"))

    def __getattr__(self, name: str) -> Any:
        """Expose the selected schema's fields without storing a second copy."""
        return getattr(object.__getattribute__(self, "_unit_fields"), name)

    @staticmethod
    def _bases(data: dict, base: BaseValues, where: str,
               spec: Any) -> tuple[BaseValues, dict[str, float]]:
        """Resolve the common rating and the electrical scaling base of a unit of type ``spec``.

        A scalar unit's voltage and current are its DC quantities, the bases of its protection.
        """
        if data.get("s_base") is not None:
            base = _build(
                BaseValues,
                {"s_base": data["s_base"], "v_ll_rms": base.v_ll_rms, "f0": base.f0},
                where,
                None,
                None,
            )
        if spec.composite:
            return base, base.parameter_scales()
        dclink = data.get("dclink")
        voltage = _numeric_string(dclink.get("vdc_ref")) if isinstance(dclink, dict) else None
        label = "dclink.vdc_ref"
        if (isinstance(voltage, bool) or not isinstance(voltage, (int, float))
                or not math.isfinite(voltage) or voltage <= 0.0):
            raise ConfigError(f"{where}.{label} must be finite and positive")
        scales = base.parameter_scales(voltage)
        if spec.phases == 1:
            scales.update(voltage=scales["dc_voltage"], current=scales["dc_current"])
        return base, scales

    def resolved(self, system_base: BaseValues, events: tuple = (), *,
                 defaults: set[str] | None = None) -> "UnitParams":
        derived = set()
        ctrl = self.ctrl
        if ctrl is not None:
            assert self.pwm is not None and self.bridge is not None
            continuous = self.continuous
            if not continuous and ctrl.period is None:
                ctrl = replace(ctrl, period=_control_period(ctrl, self.pwm))
                derived.add("ctrl.period")
            if not continuous and ctrl.computation is None:
                ctrl = replace(ctrl, computation=_control_computation(ctrl))
                derived.add("ctrl.computation")
            if not continuous and ctrl.offset is None:
                ctrl = replace(
                    ctrl,
                    offset=_control_offset(
                        ctrl, self.pwm, pwm_timed=self.bridge.pwm_timed,
                    ),
                )
                derived.add("ctrl.offset")
            frequency_reference = control_profile(ctrl).grid_frequency_reference
            if (frequency_reference is not None
                    and getattr(ctrl.references, frequency_reference) is None):
                references = replace(
                    ctrl.references, **{frequency_reference: system_base.w0},
                )
                ctrl = replace(ctrl, references=references)
                derived.add(f"ctrl.references.{frequency_reference}")
            loops = dict(ctrl.loops)
            if loops and not continuous:
                roles = {LOOP_TYPES[loop.type].role for loop in loops.values()}
                for role, name in control_profile(ctrl).default_loops.items():
                    if role not in roles:
                        loops[name] = loop_key_type(name).Params(period=ctrl.period)
                        derived.add(f"ctrl.loops.{name}")
            for name, loop in loops.items():
                if not continuous and loop.period is None:
                    loops[name] = replace(loop, period=ctrl.period)
                    derived.add(f"ctrl.loops.{name}.period")
            ctrl = replace(ctrl, loops=loops)
        dclink = self.dclink
        if dclink is not None and dclink.source.v is None:
            voltage = dclink.vdc_ref if dclink.source.type == "voltage" else 0.0
            dclink = replace(dclink, source=replace(dclink.source, v=voltage))
            derived.add("dclink.source.v")
        unit = replace(self, ctrl=ctrl, dclink=dclink)
        base = system_base if self.s_base is None else replace(system_base, s_base=self.s_base)
        object.__setattr__(unit, "base", base)
        object.__setattr__(unit, "events", tuple(events))
        if defaults is not None:
            defaults.update(derived)
        return unit

    @functools.cached_property
    def dc_base(self) -> DCBase:
        if unit_type(self.type).composite:
            raise AttributeError("a composite unit has no single DC base")
        return self.base.dc(self.dclink.vdc_ref)


def _unit_items(units: _Mapping[str, UnitParams], *, leaves_only: bool = True,
                prefix: str = ""):
    """Iterate the configured unit tree without storing a second flattened mapping."""
    for name, unit in units.items():
        path = f"{prefix}.{name}" if prefix else name
        spec = unit_type(unit.type)
        if not leaves_only or not spec.composite:
            yield path, unit
        if spec.composite:
            children = {child: getattr(unit, child) for child in spec.children}
            yield from _unit_items(children, leaves_only=leaves_only, prefix=path)


def _unit_at(units: _Mapping[str, UnitParams], path: str) -> Optional[UnitParams]:
    """Return one node from the configured unit tree, or ``None`` when absent."""
    parts = path.split(".")
    unit = units.get(parts[0]) if parts and parts[0] else None
    for part in parts[1:]:
        if unit is None or part not in unit_type(unit.type).children:
            return None
        unit = getattr(unit, part)
    return unit


def _unit_path(units: _Mapping[str, UnitParams], value: str) -> Optional[str]:
    """Return the longest configured unit path which prefixes ``value``."""
    return next(
        (name for name, _unit in sorted(
            _unit_items(units, leaves_only=False), key=lambda item: len(item[0]), reverse=True,
        ) if value == name or value.startswith(name + ".")),
        None,
    )


def _split_path(p: Params, path: str) -> tuple[str, str, str]:
    """Split ``section.name.rest``; a unit name is the longest configured unit path."""
    section, _, rest = path.partition(".")
    name = (_unit_path(p.units, rest) if section == "units" else None) or rest.partition(".")[0]
    return section, name, rest[len(name) + 1:]


def _unit_leaves(units: _Mapping[str, UnitParams], path: str) -> tuple[str, ...]:
    """Return leaf paths below ``path`` directly from the authoritative unit tree."""
    unit = _unit_at(units, path)
    if unit is None:
        return ()
    spec = unit_type(unit.type)
    if not spec.composite:
        return (path,)
    children = {child: getattr(unit, child) for child in spec.children}
    return tuple(name for name, _child in _unit_items(children, prefix=path))


@dataclass(frozen=True)
class _VSCUnitFields:
    """Fields unique to a voltage-source converter.

    Plant fields are stored in SI; controller parameters are pu on the unit's rating
    ``s_base`` (VA) and DC base (``dclink.vdc_ref``).
    """

    ac_filter: FilterParams


@dataclass(frozen=True, kw_only=True)
class _DCConverterUnitFields:
    """Fields unique to a scalar converter unit.

    A series ``filter`` exposes the bridge through the common named ``bus``. A composite may omit
    both and attach the bridge to one of its scoped internal buses.
    """

    filter: Optional[FilterParams] = None


# ------------------------------------------------------------------ the run

@dataclass(frozen=True)
class SolverParams:
    """Integrator settings.

    ``subsystems`` (fixed-step only) maps subsystem names to a step relative to ``dt``
    (integer N, or 1/N) or to ``{step, method}``, e.g. ``{dclink: 10, network: 0.1}``.
    """

    circuit_model: str = field(
        default="device", metadata={"choices": CIRCUIT_MODELS, "normalize": str.casefold},
    )
    type: str = field(
        default="fixed", metadata={"choices": ("fixed", "adaptive"), "normalize": str.casefold},
    )
    method: str = field(default="RK4", metadata={"normalize": canonical_method})
    dt: float = 1e-6  # s; fixed: maximum system step
    rtol: float = DEFAULT_SOLVER_RTOL  # adaptive error; fixed implicit Newton convergence
    atol: float = DEFAULT_SOLVER_ATOL  # adaptive error; fixed implicit Newton convergence
    max_step: float = DEFAULT_SOLVER_MAX_STEP
    warm_start: bool = DEFAULT_SOLVER_WARM_START  # adaptive: reuse the last step size across intervals
    subsystems: dict = field(default_factory=dict)  # fixed only: {name: step relative to dt | {step, method}}
    sweeps: int = DEFAULT_MULTIRATE_SWEEPS  # coupling sweeps for sub-stepped subsystems (>= 1)
    linearisations: int = DEFAULT_SPLIT_LINEARIZATION_ROWS  # split-error linearisation points
    write_length: int = DEFAULT_OUTPUT_WRITE_LENGTH  # streamed CSV rows per write batch (>= 1)
    phs_check_step: int = 1000  # snapshots between port-Hamiltonian energy audits (>= 1)


@dataclass(frozen=True)
class InitialParams:
    """Start time ``t`` (s) and overrides of initial state values.

    ``states`` maps dotted state names to a number, ``[re, im]`` or ``.re``/``.im`` entries,
    or a keyword: ``source`` (bus source voltage at ``t``) or ``rated`` (unit DC reference).
    A run starts at ``t`` exactly; each unit resumes its own timer grid around that instant.
    """

    t: float = 0.0
    states: dict = field(default_factory=dict)


@dataclass(frozen=True)
class OutputParams:
    """Histories streamed by ``Simulation.run`` into its output directory."""

    period: float = 5e-4  # plant snapshot interval, s
    record_every: int = 1  # keep every n-th controller sample
    precision: int = DEFAULT_OUTPUT_PRECISION  # significant digits in CSV history rows
    states: bool = True  # states.csv
    signals: bool = False  # plant.csv and ctrl.<unit>.csv
    energy: bool = False  # energy.csv


@dataclass(frozen=True)
class ProgressParams:
    """Progress bar, controlled by ``enable``.

    ``watch`` names state-table or plant-table quantities to append to the bar; a complex state
    may be named without ``.re``/``.im`` to report its magnitude.
    """

    enable: bool = False
    watch: list = field(default_factory=list)


@dataclass(frozen=True)
class SimulationParams:
    """How the model is simulated: time span, solver, initial state and output."""

    t_end: float
    solver: SolverParams = field(default_factory=SolverParams)
    initial: InitialParams = field(default_factory=InitialParams, metadata={"structural": True})
    output: OutputParams = field(default_factory=OutputParams)
    stop_on_trip: bool = True
    progress: ProgressParams = field(default_factory=ProgressParams)
    energy_check: Literal["warn", "strict", "off"] = "warn"


@dataclass(frozen=True)
class MetaParams:
    """Optional human-readable notes which do not affect the simulation."""

    title: Optional[str] = None
    description: Optional[str] = None

    _text = ("title", "description")
    _unknown_hint = "meta holds only a title and a description"


@dataclass(frozen=True)
class Params:
    """Complete configuration: system base, network elements, units and run settings.

    ``buses``, ``branches``, ``sources``, ``units``, ``elements`` and ``signals`` map names to
    entries. Names are scoped by section and prefix state names.
    """

    base: BaseValues  # system base, used for network pu inputs
    units: dict[str, UnitParams] = field(
        default_factory=dict, metadata={"entries": "unit"}, kw_only=True,
    )
    simulation: SimulationParams
    buses: dict[str, Bus.Params] = field(default_factory=dict)
    sources: dict[str, ACVoltageSource.Params] = field(default_factory=dict)
    branches: dict[str, RLBranch.Params] = field(default_factory=dict)
    elements: dict[str, Any] = field(default_factory=dict, metadata={"entries": "element"})
    events: dict[str, Any] = field(default_factory=dict,
                                   metadata={"entries": "event", "structural": True})
    signals: dict[str, TableSignal] = field(default_factory=dict)
    meta: MetaParams = field(default_factory=MetaParams)
    derived_defaults: frozenset[str] = field(
        default=frozenset(), compare=False, repr=False, kw_only=True,
        metadata={"internal": True},
    )

    def unit(self, name: Optional[str] = None) -> UnitParams:
        """Return the unit ``name``, or the only unit if ``name`` is None."""
        if name is None:
            if len(self.units) != 1:
                raise ConfigError(f"this system has {len(self.units)} units {sorted(self.units)}: "
                                  f"name the one you mean")
            name = next(iter(self.units))
        if name in self.units:
            return self.units[name]
        unit = _unit_at(self.units, name)
        if unit is not None:
            return unit
        known = sorted(name for name, _unit in _unit_items(self.units, leaves_only=False))
        raise ConfigError(f"unknown unit {name!r}; known: {known}")

    def sections_of(self, name: str) -> tuple[str, ...]:
        """Return every section containing ``name``; nested unit paths belong to ``units``."""
        sections = [section for section in NAMED if name in getattr(self, section)]
        if _unit_at(self.units, name) is not None and "units" not in sections:
            sections.append("units")
        return tuple(sections)

    @functools.cached_property
    def changes(self) -> tuple["Change", ...]:
        """Checked variable writes for every event, in time/file order."""
        return event_changes(self)

    @staticmethod
    def _bases(data: dict, base: Any, where: str) -> tuple[Any, Optional[dict[str, float]]]:
        """The system base and its pu scales, for the network (``None`` without a base: reported as missing)."""
        if not isinstance(data.get("base"), dict):
            return None, None
        base = _build(BaseValues, data["base"], "base", None, None)
        return base, base.parameter_scales()

    def replace(self, **path_values: Any) -> "Params":
        """Return a copy with dotted paths replaced, for example a loop-class gain path."""
        d = to_dict(self)
        assigned = set()
        free = ("simulation.initial.states.", "simulation.solver.subsystems.")  # dotted keys themselves
        for path, value in path_values.items():
            head = next((h for h in free if path.startswith(h)), None)
            if head is None and path.startswith("events.") and ".set." in path:
                head = path[:path.index(".set.") + 5]
            if head is not None:  # remainder is one key
                node = d
                for k in head.rstrip(".").split("."):
                    node = node.setdefault(k, {})
                node[path[len(head):]] = value
                continue
            node = d
            obj = self
            keys = path.split(".")
            for k in keys[:-1]:
                node = node.setdefault(k, {})
                obj = obj.get(k) if isinstance(obj, dict) else getattr(obj, k, None)
            canonical = quantity_name(type(obj), keys[-1]) if obj is not None else keys[-1]
            identity = (*keys[:-1], canonical)
            if identity in assigned:
                raise ConfigError(f"{path}: both actual and pu values specify the same parameter")
            assigned.add(identity)
            if obj is not None:
                for existing in tuple(node):
                    if quantity_name(type(obj), existing) == canonical:
                        node.pop(existing)
            node[keys[-1]] = value
        return from_dict(d)


# ------------------------------------------------------------------ construction from mappings

_parameter_type(Params)

def from_dict(data: dict) -> Params:
    """Build, validate and resolve parameters and every event's explicit variable bindings."""
    register_installed()
    normalized = _normalize(data)
    if not isinstance(normalized, dict):
        return _build(Params, normalized, "", None, None)
    raw_signals = normalized.get("signals", {})
    signals = _build_named(TableSignal, raw_signals, "signals", None, None, normalized)
    simulation = normalized.get("simulation")
    initial = simulation.get("initial", {}) if isinstance(simulation, dict) else {}
    initial_t = initial.get("t", 0.0) if isinstance(initial, dict) else 0.0
    if isinstance(initial_t, bool) or not isinstance(initial_t, (int, float)):
        initial_t = 0.0  # the ordinary simulation parser reports the precise type error
    prepared = {**normalized, "signals": signals}
    token = _REFERENCE_SIGNAL_CONTEXT.set((signals, float(initial_t)))
    try:
        p = _build(Params, prepared, "", None, None)
    finally:
        _REFERENCE_SIGNAL_CONTEXT.reset(token)
    _validate_structure(p)
    defaults: set[str] = set()
    sources = {}
    for name, source in p.sources.items():
        local: set[str] = set()
        sources[name] = source.resolved(p.base, defaults=local)
        defaults.update(f"sources.{name}.{path}" for path in local)
    units = {
        name: _resolve_unit(unit, p.base, defaults, name)
        for name, unit in p.units.items()
    }
    p = replace(p, sources=sources, units=units)
    object.__setattr__(p, "derived_defaults", frozenset(defaults))
    changes = p.changes
    for name, unit in _unit_items(p.units, leaves_only=False):
        object.__setattr__(unit, "events", tuple(events_for(changes, f"units.{name}")))
    return p


def _resolve_unit(unit: UnitParams, system_base: BaseValues,
                  defaults: set[str], path: str) -> UnitParams:
    """Resolve ratings and defaults once through the configured unit tree."""
    local: set[str] = set()
    resolved = unit.resolved(system_base, defaults=local)
    defaults.update(f"units.{path}.{field}" for field in local)
    spec = unit_type(unit.type)
    if spec.composite:
        selected = replace(resolved._unit_fields, **{
            child: _resolve_unit(
                getattr(unit, child), resolved.base, defaults, f"{path}.{child}",
            )
            for child in spec.children
        })
        object.__setattr__(resolved, "_unit_fields", selected)
    return resolved


def to_dict(p: Any, derived: bool = False) -> dict:
    """Convert a dataclass tree to mappings, omitting non-init fields.

    Values filled from other parameters are written as ``None`` unless ``derived`` is true,
    so rebuilding the mapping derives them from any replacements again.
    """
    if isinstance(p, UnitParams):
        common = p._common_fields(composite=unit_type(p.type).composite)
        d = {
            "type": p.type,
            **to_dict(p._unit_fields, derived),
            **{item.name: to_dict(getattr(p, item.name), derived) for item in fields(p)
               if item.name in common or (item.name == "ctrl" and p.ctrl is not None)},
        }
    elif is_dataclass(p) and not isinstance(p, type):
        d = {f.name: to_dict(getattr(p, f.name), derived) for f in fields(p)
             if f.init and not f.metadata.get("internal")}
        if isinstance(p, ControlParams):
            if p.type is None:
                d.pop("type", None)
            for name, loop in p.loops.items():
                direct = loop_key_type(name)
                if direct is not None and direct.type == loop.type:
                    d["loops"][name].pop("type", None)
            for field_name, binding in p._reference_bindings.items():
                d["references"].pop(field_name, None)
                d["references"][binding.input_name] = f"signals.{binding.name}"
    elif isinstance(p, dict):
        return {k: to_dict(v, derived) for k, v in p.items()}
    else:
        return p
    if isinstance(p, Params) and not derived:
        for path in p.derived_defaults:
            *head, last = path.split(".")
            node = d
            for key in head:
                node = node[key]
            node[last] = None
    return d


def _numeric_string(value: Any) -> Any:
    """Convert a numeric string to float; return other values unchanged."""
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            pass
    return value


def flat_paths(values: Any, where: str = "", prefix: str = "") -> dict:
    """Flatten nested mappings to dotted paths; lists and scalars remain values."""
    if not isinstance(values, dict):
        raise ConfigError(f"{where}{'.' + prefix if prefix else ''}: expected a mapping")
    out: dict = {}
    for key, value in values.items():
        name = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, dict):
            out.update(flat_paths(value, where, name))
        else:
            out[name] = value
    return out


def _normalize(data: dict) -> dict:
    """A copy of the mapping with nested initial states flattened to dotted names and numeric strings read."""
    data = deepcopy(data)
    if not isinstance(data, dict):
        return data  # type error reported by the construction
    simulation = data.get("simulation")
    init = simulation.get("initial") if isinstance(simulation, dict) else None
    if isinstance(init, dict) and init.get("states") is not None:
        init["states"] = {key: _numeric_string(value)
                          for key, value in flat_paths(init["states"], "simulation.initial.states").items()}
    events = data.get("events")
    if isinstance(events, dict):
        for name, event in events.items():
            if isinstance(event, dict) and "set" in event:
                event["set"] = flat_paths(event["set"], f"events.{name}.set")
    solver = simulation.get("solver") if isinstance(simulation, dict) else None
    subsystems = solver.get("subsystems") if isinstance(solver, dict) else None
    if isinstance(subsystems, dict):
        for name, value in subsystems.items():
            if isinstance(value, dict):
                if "step" in value:
                    value["step"] = _numeric_string(value["step"])
            else:
                subsystems[name] = _numeric_string(value)
    return data


def _is_optional(tp) -> tuple[bool, Any]:
    if get_origin(tp) in (Union, UnionType):  # Optional[X] or X | None
        args = [a for a in get_args(tp) if a is not type(None)]
        if len(args) == 1 and len(get_args(tp)) == 2:
            return True, args[0]
    return False, tp


_TYPED = {
    "loop": (LOOP_TYPES, ""),
    "element": (ELEMENT_TYPES, ". Define it in an imported component module"),
    "event": (EVENT_TYPES, ". Register a custom event type with peslite.register_event_type before loading the file"),
}


_UNKNOWN_SIGNAL = SignalType("unknown")


@functools.cache
def _explicit_reference_schema(items: tuple[tuple[str, SignalType], ...]) -> type:
    """Create the ordinary typed parameter schema implied by explicit reference connections."""
    invalid = [name for name, _signal in items if not name.isidentifier()]
    if invalid:
        raise ConfigError(f"ctrl.references: unusable names {invalid}")
    schema = make_dataclass(
        "ExplicitReferenceParams",
        [
            (
                name,
                int if signal.frame == "mode" else float,
                field(metadata={"quantity": signal.unit[3:]})
                if name.endswith("_pu") and signal.unit.startswith("pu_")
                else field(),
            )
            for name, signal in items
        ],
        frozen=True,
    )
    return schema


def _merged_control_ports(profiles: tuple[ControlTypeSpec, ...], boundary: str,
                          owner: str | None = None) -> dict[str, SignalType]:
    """Merge compatible registered boundary declarations for an explicit graph."""
    merged: dict[str, SignalType] = {}
    for profile in profiles:
        for interface in (profile.interface, profile.continuous_interface):
            if interface is None:
                continue
            ports = getattr(interface, boundary)
            for name, signal in ports.items():
                if owner is not None and not name.startswith(owner + "."):
                    continue
                previous = merged.get(name)
                if previous is not None and previous != signal:
                    raise ConfigError(
                        f"registered control profiles disagree on {name!r}: {previous} and {signal}"
                    )
                merged[name] = signal
    return merged


def _reference_signal(existing: SignalType | None, incoming: SignalType, where: str) -> SignalType:
    """Combine the types inferred for one reference or report the real wiring ambiguity."""
    if existing is None or existing == _UNKNOWN_SIGNAL:
        return incoming
    if incoming == _UNKNOWN_SIGNAL or existing == incoming:
        return existing
    if not existing.compatible(incoming):
        raise ConfigError(f"{where}: incompatible uses require both {existing} and {incoming}")
    generic = {"current", "voltage"}
    return incoming if existing.unit in generic and incoming.unit not in generic else existing


def _explicit_profile(data: dict, path: str, unit_kind: str,
                      loops: dict[str, Any]) -> ControlTypeSpec:
    """Derive one typed boundary from an explicit graph without inventing controller families."""
    profiles = control_profiles(unit_kind)
    factories = {profile.controller_factory for profile in profiles if profile.requires_loops
                 if profile.controller_factory is not None}
    if len(factories) != 1:
        raise ConfigError(
            f"{path}: compatible control profiles do not define one controller runtime"
        )
    factory, = factories

    connections = data.get("connections", {})
    outputs = data.get("outputs", {})
    references = data.get("references", {})
    for name, value in (("connections", connections), ("outputs", outputs),
                        ("references", references)):
        if not isinstance(value, dict):
            raise ConfigError(f"{path}.{name}: expected a mapping, got {type(value).__name__}")

    classes = {name: loop_type(loop.type) for name, loop in loops.items()}
    targets = {f"{name}.{port}": signal
               for name, cls in classes.items() for port, signal in cls.inputs.items()}
    loop_outputs = {f"{name}.{port}": signal
                    for name, cls in classes.items() for port, signal in cls.outputs.items()}
    measurements = _merged_control_ports(profiles, "inputs", "meas")
    command_types = _merged_control_ports(profiles, "outputs")
    reference_types: dict[str, SignalType] = {
        str(name): _UNKNOWN_SIGNAL for name in references
    }
    used_measurements: dict[str, SignalType] = {}

    for target, source in connections.items():
        if not isinstance(source, str):
            continue
        expected = targets.get(target, _UNKNOWN_SIGNAL)
        if source.startswith("references."):
            name = source[11:]
            reference_types[name] = _reference_signal(
                reference_types.get(name), expected, f"{path}.references.{name}"
            )
        elif source.startswith("meas.") and source in measurements:
            used_measurements[source] = measurements[source]

    output_types: dict[str, SignalType] = {}
    for port, source in outputs.items():
        expected = command_types.get(port, _UNKNOWN_SIGNAL)
        actual = loop_outputs.get(source, measurements.get(source, _UNKNOWN_SIGNAL))
        if isinstance(source, str) and source.startswith("references."):
            name = source[11:]
            reference_types[name] = _reference_signal(
                reference_types.get(name), expected, f"{path}.references.{name}"
            )
            actual = reference_types[name]
        output_types[str(port)] = expected if expected != _UNKNOWN_SIGNAL else actual

    reference_inputs = {
        f"references.{name}": signal for name, signal in reference_types.items()
    }
    interface = ControlInterface(
        inputs=MappingProxyType({**used_measurements, **reference_inputs}),
        outputs=MappingProxyType(output_types),
        optional_outputs=frozenset(set(output_types) - set(command_types)),
    )
    output_names = set(outputs)
    matching = []
    for profile in profiles:
        for candidate in (profile.interface, profile.continuous_interface):
            if candidate is None:
                continue
            required = set(candidate.outputs) - set(candidate.optional_outputs)
            if required <= output_names:
                matching.append(profile)
                break
    bridge_choices = {
        profile.default_bridge for profile in (matching or profiles)
        if profile.default_bridge is not None
    }
    modulator_choices = {profile.modulator for profile in matching}
    modulator = next(iter(modulator_choices)) if len(modulator_choices) == 1 else None
    reference_schema = _explicit_reference_schema(tuple(sorted(reference_types.items())))
    return ControlTypeSpec(
        name="explicit",
        references=reference_schema,
        interface=interface,
        wiring=explicit_wiring,
        log_sources=MappingProxyType({}),
        default_bridge=(next(iter(bridge_choices)) if len(bridge_choices) == 1 else None),
        controller_factory=factory,
        modulator=modulator,
    )


def _build_control_params(data: Any, path: str, base: BaseValues,
                          scales: dict[str, float], unit_type: str) -> ControlParams:
    """Build one controller, resolving defaults and explicit graphs to the same profile."""
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: expected a mapping, got {type(data).__name__}")
    kind = data.get("type")
    values = dict(data)
    loops = _build_named(
        "loop", values.get("loops", {}), f"{path}.loops", base, scales, values,
    )
    values["loops"] = loops
    spec = (_explicit_profile(values, path, unit_type, loops) if kind is None
            else control_type(kind, f"{path}.type"))
    if kind is not None and spec not in control_profiles(unit_type):
        raise ConfigError(
            f"{path}.type: unit type {unit_type!r} cannot use control type {kind!r}"
        )
    references = values.get("references", {})
    if not isinstance(references, dict):
        raise ConfigError(f"{path}.references: expected a mapping, got {type(references).__name__}")
    references = dict(references)
    bindings: dict[str, ReferenceBinding] = {}
    context = _REFERENCE_SIGNAL_CONTEXT.get()
    if context is not None:
        signals, initial_t = context
        parameters = _parameter_schema(spec.references)[0]
        for input_name, value in tuple(references.items()):
            if not isinstance(value, str) or not value.startswith("signals."):
                continue
            signal_name = value[8:]
            if not signal_name or "." in signal_name or signal_name not in signals:
                raise ConfigError(
                    f"{path}.references.{input_name}: unknown signal {value!r}; "
                    f"known: {sorted(signals)}"
                )
            spelling = input_name
            target = quantity_name(spec.references, input_name)
            factor = 1.0
            quantity = parameters.get(target).metadata.get("quantity") if target in parameters else None
            if quantity is not None and spelling.endswith("_pu") != target.endswith("_pu"):
                conversion = _scale(quantity, scales)
                factor = conversion if spelling.endswith("_pu") else 1.0 / conversion
            signal = signals[signal_name]
            try:
                references[input_name] = signal(initial_t)
            except ValueError as exc:
                raise ConfigError(
                    f"{path}.references.{input_name}: signals.{signal_name}: {exc}"
                ) from None
            bindings[target] = ReferenceBinding(
                signal_name, signal, input_name, factor,
            )
    values["references"] = _build(
        spec.references,
        references,
        f"{path}.references",
        base,
        scales,
    )
    for target, binding in tuple(bindings.items()):
        current = getattr(values["references"], target)
        integer = isinstance(current, int) and not isinstance(current, bool)
        bindings[target] = replace(binding, integer=integer)
    if spec.options is not None:
        values["options"] = _build(
            spec.options, values.get("options", {}), f"{path}.options", base, scales,
        )
    elif values.get("options") is not None:
        scope = "an explicit control graph" if kind is None else f"control type {kind!r}"
        raise ConfigError(f"{path}.options: {scope} does not accept options")
    return replace(
        _build(ControlParams, values, path, base, scales),
        _reference_bindings=bindings,
        _profile=spec,
    )


def _build_unit_params(data: Any, path: str, base: BaseValues) -> UnitParams:
    """Build common unit fields and one explicitly scoped set of unique fields."""
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: expected a mapping, got {type(data).__name__}")
    kind = data.get("type", UnitParams.type)
    spec = unit_type(kind, f"{path}.type")
    common_names = UnitParams._common_fields(composite=spec.composite)
    unit_field_names = {item.name for item in fields(spec.params) if item.init}
    known = {"type", *common_names, *unit_field_names}
    if not spec.composite:
        known.add("ctrl")
    unknown = set(data) - known
    if unknown:
        raise ConfigError(f"{path}: unknown key(s) {sorted(unknown)}; known: {sorted(known)}")

    unit_base, unit_scales = UnitParams._bases(data, base, path, spec)
    common = _build_fields(
        UnitParams,
        {name: data[name] for name in common_names if name in data},
        path,
        unit_base,
        unit_scales,
        names=common_names,
    )
    # Device-only conduction has no controller or PWM peripheral.
    diode_rectifier = not spec.composite and not common["bridge"].controlled
    if diode_rectifier:
        if common["bridge"].type is None:
            raise ConfigError(
                f"{path}.bridge.type: required when no devices are controlled"
            )
        from ..components.bridge import make_topology
        topology = make_topology(common["bridge"])
        if not callable(getattr(topology, "initialize_model", None)):
            raise ConfigError(f"{path}.bridge: the selected topology has no natural-conduction model")
        for name in ("ctrl", "pwm"):
            if data.get(name) is not None:
                raise ConfigError(f"{path}.{name}: a diode full-bridge rectifier has no {name}")
    elif "pwm" in common_names and common.get("pwm") is None:
        raise ConfigError(f"{path}.pwm: required value missing")
    unit_fields = _build(
        spec.params,
        {name: data[name] for name in unit_field_names if name in data},
        path,
        unit_base,
        unit_scales,
    )
    if not spec.composite and not diode_rectifier:
        control = _build_control_params(
            data.get("ctrl"), f"{path}.ctrl", unit_base, unit_scales, kind
        )
        bridge = common["bridge"]
        selected_bridge = bridge.type or spec.bridge_for(control)
        if selected_bridge is None:
            raise ConfigError(
                f"{path}.bridge.type: required because the explicit control graph does not "
                "select one unique bridge topology"
            )
        common["bridge"] = replace(bridge, type=selected_bridge)
        common["ctrl"] = control
    return UnitParams(
        type=kind,
        _unit_fields=unit_fields,
        **common,
    )


def _typed_class(what: str, data: Any, path: str) -> type:
    registry, hint = _TYPED[what]
    kind = data.get("type") if isinstance(data, dict) else None
    if what == "loop":
        return loop_type(kind, f"{path}.type").Params
    if not isinstance(kind, str) or kind not in registry:
        raise ConfigError(f"{path}.type: unknown {what} type {kind!r}; known: {sorted(registry)}{hint}")
    return registry[kind].params if what == "element" else registry[kind].Params


def _loop_entry(name: str, item: Any, path: str) -> Any:
    """Resolve a class-qualified loop entry without creating a loop object.

    YAML parses a bare ``ClassName:`` entry as ``None``. In this one scope it is the concise
    spelling of an empty parameter mapping.
    """
    if item is None:
        item = {}
    if is_dataclass(item):
        item = to_dict(item)
    if not isinstance(item, dict):
        raise ConfigError(f"{path}: expected a mapping, got {type(item).__name__}")
    values = dict(item)
    direct = loop_key_type(name, path)
    selected = values.get("type")
    if direct is None:
        if selected is None:
            raise ConfigError(
                f"{path}: loop {name!r} is not registered; install or register its add-on, "
                "or specify a registered type"
            )
        values["type"] = loop_type(selected, f"{path}.type").type
        return values
    if selected is not None and loop_type(selected, f"{path}.type") is not direct:
        raise ConfigError(
            f"{path}.type: {selected!r} conflicts with loop class {name!r}"
        )
    values["type"] = direct.type
    return values


def _target_scales(event: Any, parent: dict, base: Any) -> Optional[dict]:
    """Use the target Unit port's base, following a composite's default port."""
    target = event.get("target") if isinstance(event, dict) else None
    units = parent.get("units")
    if not isinstance(target, str) or not isinstance(units, dict):
        return None
    parts = target.split(".")
    if not parts or not isinstance(units.get(parts[0]), dict):
        return None

    path = parts[0]
    unit = units[parts[0]]
    current_base = base
    index = 1
    while True:
        spec = unit_type(unit.get("type", UnitParams.type), f"units.{path}.type")
        current_base, scales = UnitParams._bases(unit, current_base, f"units.{path}", spec)
        if index < len(parts) and parts[index] in spec.children:
            child = parts[index]
            value = unit.get(child)
            if not isinstance(value, dict):
                return None
            path += f".{child}"
            unit = value
            index += 1
            continue
        if spec.composite:
            port = spec.default_port
            if port is None or port not in spec.children:
                raise ConfigError(
                    f"units.{path}: composite type {spec.name!r} needs a default port"
                )
            value = unit.get(port)
            if not isinstance(value, dict):
                raise ConfigError(f"units.{path}.{port}: default port Unit is missing")
            path += f".{port}"
            unit = value
            continue
        return scales


def _build_named(item_cls, data: Any, path: str, base: Any, scales: Optional[dict], parent: dict,
                 *, literal_keys: bool = False) -> dict:
    """Build a name -> entry mapping; scoped names are nonempty and contain no dots.

    ``item_cls`` is a dataclass, a raw type, or a registered typed entry (``loop``/``event``).
    Literal-key mappings preserve nonempty string keys such as external tensor names.
    """
    if isinstance(item_cls, type) and (
            is_dataclass(item_cls) or getattr(item_cls, "__annotations__", None)):
        item_cls = _parameter_type(item_cls)
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: expected a mapping of names to entries, got {type(data).__name__}")
    out = {}
    for name, item in data.items():
        if literal_keys:
            if not isinstance(name, str) or not name:
                raise ConfigError(f"{path}: mapping keys must be nonempty strings")
        else:
            name = str(name)
        if not literal_keys and (not name or "." in name):
            raise ConfigError(f"{path}: {name!r} is not a usable name (non-empty, no '.')")
        where = f"{path}.{name}"
        if isinstance(item_cls, type) and is_dataclass(item_cls) and isinstance(item, item_cls):
            _validate_parameter_tree(item, where)
            out[name] = item
        elif item_cls == "loop" and is_dataclass(item):
            _validate_parameter_tree(item, where)
            out[name] = item
        elif item_cls == "unit":
            out[name] = _build_unit_params(item, where, base)
        elif item_cls in _TYPED:
            if item_cls == "loop":
                item = _loop_entry(name, item, where)
            elif is_dataclass(item):
                item = to_dict(item)
            here = (_target_scales(item, parent, base) if item_cls == "event" else None) or scales
            out[name] = _build(_typed_class(item_cls, item, where), item, where, base, here)
        else:
            out[name] = _build(item_cls, item, where, base, scales) if is_dataclass(item_cls) else item
    return out


def _boolean(value: Any, path: str) -> bool:
    """Use the same switch syntax for fields and runtime connection commands."""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    raise ConfigError(f"{path}: expected 1 (on) or 0 (off), got {value!r}")


def _validate_field_constraints(value: Any, path: str) -> None:
    """Normalize and validate constraints declared by one parameter schema."""
    for item in fields(value):
        if not item.init or item.metadata.get("internal"):
            continue
        current = getattr(value, item.name)
        normalizer = item.metadata.get("normalize")
        if normalizer is not None and current is not None:
            current = normalizer(current)
            object.__setattr__(value, item.name, current)
        where = f"{path}.{item.name}" if path else item.name
        choices = item.metadata.get("choices")
        if choices is not None and current not in choices:
            raise ConfigError(f"{where}: {current!r} not in {choices}")
        bounds = tuple(
            name for name in ("minimum", "exclusive_minimum", "maximum", "exclusive_maximum")
            if name in item.metadata
        )
        if current is None or not (item.metadata.get("finite") or bounds):
            continue
        if isinstance(current, bool) or not isinstance(current, (int, float)) \
                or not np.isfinite(current):
            raise ConfigError(f"{where}: must be a finite number")
        if "minimum" in item.metadata and current < item.metadata["minimum"]:
            raise ConfigError(f"{where}: must be >= {item.metadata['minimum']}")
        if "exclusive_minimum" in item.metadata and current <= item.metadata["exclusive_minimum"]:
            raise ConfigError(f"{where}: must be > {item.metadata['exclusive_minimum']}")
        if "maximum" in item.metadata and current > item.metadata["maximum"]:
            raise ConfigError(f"{where}: must be <= {item.metadata['maximum']}")
        if "exclusive_maximum" in item.metadata and current >= item.metadata["exclusive_maximum"]:
            raise ConfigError(f"{where}: must be < {item.metadata['exclusive_maximum']}")


def _validate_parameter_tree(value: Any, path: str = "") -> None:
    """Apply every field schema to an already constructed parameter tree."""
    if isinstance(value, UnitParams):
        _validate_parameter_tree(value._unit_fields, path)
    if is_dataclass(value) and not isinstance(value, type):
        _validate_field_constraints(value, path)
        for item in fields(value):
            if not item.init or item.name.startswith("_") or item.metadata.get("internal"):
                continue
            child = getattr(value, item.name)
            _validate_parameter_tree(child, f"{path}.{item.name}" if path else item.name)
    elif isinstance(value, dict):
        for name, child in value.items():
            _validate_parameter_tree(child, f"{path}.{name}" if path else str(name))
    elif isinstance(value, (tuple, list)):
        for index, child in enumerate(value):
            _validate_parameter_tree(child, f"{path}.{index}" if path else str(index))


def _build(cls, data: Any, path: str, base: Any, scales: Optional[dict]):
    """Build the dataclass ``cls`` from a mapping at ``path``: convert its inputs with ``scales`` (SI
    values of one pu; ``None``: no conversion), then check its fields strictly and build its sections.

    A class with ``_bases(data, base, path)`` sets the base and scales of its sections.
    """
    cls = _parameter_type(cls)
    if data is None:
        raise ConfigError(f"{path}: section is required")
    if is_dataclass(data):
        data = to_dict(data)
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: expected a mapping, got {type(data).__name__}")
    if hasattr(cls, "_bases"):
        base, scales = cls._bases(data, base, path)
    if scales is not None:
        data = convert_quantities(data, cls, scales, path)
    kwargs = _build_fields(cls, data, path, base, scales)
    try:
        obj = cls(**kwargs)
    except ConfigError as exc:
        raise ConfigError(f"{path}.{exc}" if path else str(exc)) from None
    _validate_field_constraints(obj, path)
    return obj


# A class's annotations do not change once it is defined; evaluating their strings dominated loading.
_type_hints = functools.cache(_resolved_hints)


def _build_fields(cls, data: dict, path: str, base: Any, scales: Optional[dict],
                  *, names: Optional[frozenset[str]] = None) -> dict:
    """Parse selected dataclass fields through the same rules as an ordinary section."""
    hints = _type_hints(cls)
    selected = tuple(
        f for f in fields(cls)
        if f.init and not f.metadata.get("internal") and (names is None or f.name in names)
    )
    known = {f.name for f in selected}
    unknown = set(data) - known
    if unknown:
        hint = getattr(cls, "_unknown_hint", "")
        raise ConfigError(f"{path}: unknown key(s) {sorted(unknown)}; known: {sorted(known)}"
                          + (f". {hint}" if hint else ""))
    kwargs = {}
    for f in selected:
        key = f"{path}.{f.name}" if path else f.name
        tp = hints[f.name]
        optional, inner = _is_optional(tp)
        if isinstance(inner, type) and (
                is_dataclass(inner) or getattr(inner, "__annotations__", None)):
            inner = _parameter_type(inner)
        if f.name in data:
            value = data[f.name]
            if value is None:
                if not optional:
                    raise ConfigError(f"{key}: null is not allowed")
                kwargs[f.name] = None
            elif f.metadata.get("unit"):
                kwargs[f.name] = _build_unit_params(value, key, base)
            elif "types" in f.metadata:
                choices = f.metadata["types"]
                kind = value.get("type") if isinstance(value, dict) else None
                if kind not in choices:
                    raise ConfigError(
                        f"{key}.type: unknown type {kind!r}; known: {sorted(choices)}"
                    )
                kwargs[f.name] = _build(choices[kind], value, key, base, scales)
            elif is_dataclass(inner) and isinstance(inner, type):
                kwargs[f.name] = _build(inner, value, key, base, scales)
            elif get_origin(inner) is Literal:
                choices = get_args(inner)
                if value not in choices:
                    raise ConfigError(f"{key}: {value!r} not in {choices}")
                kwargs[f.name] = value
            elif get_origin(inner) in (dict, _Mapping):
                kwargs[f.name] = _build_named(f.metadata.get("entries", get_args(inner)[1]), value, key,
                                              base, scales, data,
                                              literal_keys=f.metadata.get("literal_keys", False))
            elif inner is float:
                if isinstance(value, str):  # YAML 1.1 reads "2.0e6" as a string
                    try:
                        value = float(value)
                    except ValueError:
                        raise ConfigError(f"{key}: expected a number, got {value!r}") from None
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise ConfigError(f"{key}: expected a number, got {value!r}")
                kwargs[f.name] = float(value)
            elif inner is int:
                if isinstance(value, bool) or not isinstance(value, (int, float)) or int(value) != value:
                    raise ConfigError(f"{key}: expected an integer, got {value!r}")
                kwargs[f.name] = int(value)
            elif inner is bool:
                kwargs[f.name] = _boolean(value, key)
            elif inner is str:
                if f.name in getattr(cls, "_text", ()) and not isinstance(value, str):
                    raise ConfigError(f"{key}: expected text, got {value!r}")
                if f.metadata.get("asset"):
                    if not isinstance(value, str) or not value:
                        raise ConfigError(f"{key}: expected a nonempty path")
                    directory = _ASSET_DIRECTORY.get()
                    asset = Path(value).expanduser()
                    if directory is not None:
                        asset = asset if asset.is_absolute() else directory / asset
                        value = str(asset.resolve())
                kwargs[f.name] = str(value)
            elif inner is dict:
                kwargs[f.name] = dict(value)
            else:
                kwargs[f.name] = value
        elif f.default is not dataclasses.MISSING:
            kwargs[f.name] = f.default
        elif f.default_factory is not dataclasses.MISSING:  # type: ignore[misc]
            kwargs[f.name] = f.default_factory()  # type: ignore[misc]
        else:
            raise ConfigError(f"{key}: required value missing")
    return kwargs


# ------------------------------------------------------------------ set events

RUNTIME = (
    *(f"{section}.*.connected" for section in SWITCHABLE),
    "a scalar parameter field not declared structural or runtime-disabled",
)


@dataclass(frozen=True)
class Change:
    """One checked event; command-only writes do not need a parameter snapshot."""

    t: float
    event: str
    params: Any
    paths: tuple[str, ...]
    values: dict = field(default_factory=dict)
    connections: tuple[str, ...] = ()
    ramp: float = 0.0

    def touches(self, prefix: str) -> list[str]:
        """Return the parameter paths below ``prefix``; connection commands are switched instead."""
        return [path[len(prefix):] for path in self.paths
                if path.startswith(prefix) and path not in self.connections]


def runtime_changeable(path: str, p: Params) -> bool:
    """Whether a stored parameter or connection command may be written during a run."""
    if _connection_variable(p, path) is not None:
        return True
    section, name, rest = _split_path(p, path)
    if section not in NAMED or not rest:
        return False
    if section == "units":
        owner = p.unit(name)
    else:
        owner = getattr(p, section).get(name)
    if owner is None:
        return False
    keys = rest.split(".")
    for index, key in enumerate(keys):
        if isinstance(owner, _Mapping):
            if key not in owner or index == len(keys) - 1:
                return False
            owner = owner[key]
            continue
        schema = _parameter_schema(type(owner))[0]
        item = schema.get(key)
        if item is None:
            return False
        metadata = item.metadata
        if (not metadata.get("runtime", True) or metadata.get("structural", False)
                or metadata.get("connection", False)):
            return False
        value = getattr(owner, key)
        if index == len(keys) - 1:
            requirement = metadata.get("requires")
            return (not isinstance(value, _Mapping) and not is_dataclass(value)
                    and (not metadata.get("presence_structural") or value is not None)
                    and (requirement is None or getattr(owner, requirement) is not None))
        owner = value
        if owner is None:
            return False
    return False


def _event_assignments(p: Params, event: Any):
    """Resolve every event through the same parameter and connection-command variables."""
    values = EVENT_TYPES[event.type].variables(event, p)
    if not isinstance(values, _Mapping) or not values:
        raise ConfigError("event variable bindings must be a nonempty mapping; nothing to change")
    for path, value in values.items():
        parts = path.split(".") if isinstance(path, str) else ()
        if len(parts) < 3 or parts[0] not in NAMED or not all(parts):
            raise ConfigError(f"{path}: cannot change during a run; an event needs a scoped variable")
        connection = _connection_variable(p, path)
        if connection is not None:
            value = _boolean(value, path)
            section, name = connection
            targets = _unit_leaves(p.units, name) if section == "units" else (name,)
            for target in targets:
                yield f"{section}.{target}.connected", value
            continue
        *head, name = parts
        owner = p
        try:
            for key in head:
                owner = owner[key] if isinstance(owner, dict) else getattr(owner, key)
        except (AttributeError, KeyError):
            raise ConfigError(f"{path}: unknown writable variable") from None
        scales = p.base.parameter_scales()
        if head[0] == "units":
            unit_path = _unit_path(p.units, ".".join(head[1:]))
            unit = p.unit(unit_path)
            _base, scales = UnitParams._bases(to_dict(unit), unit.base, f"units.{unit_path}",
                                              unit_type(unit.type))
        target = quantity_name(type(owner), name)
        converted = convert_quantities({name: value}, type(owner), scales, path)
        yield ".".join((*head, target)), converted[target]


def _connection_variable(p: Params, path: str):
    """Identify a writable connection command, not an arbitrary field named connected."""
    section, _, rest = path.partition(".")
    name, _, field = rest.rpartition(".")
    if section not in SWITCHABLE or field != "connected":
        return None
    if section == "units":
        exists = _unit_at(p.units, name) is not None
    else:
        exists = name in getattr(p, section)
    return (section, name) if exists else None


def event_changes(p: Params) -> tuple[Change, ...]:
    """Bind every event to checked variable writes, in time/file order, once at assembly."""
    events = [(event.t, index, name, event)
              for index, (name, event) in enumerate(p.events.items())]
    if not events:
        return ()
    current = replace(p, events={})
    flat = None
    changed_by: dict[tuple[float, str], str] = {}
    switched: dict[str, tuple[str, bool]] = {}
    out: list[Change] = []
    for event_t, _index, name, event in sorted(events, key=lambda item: item[:2]):
        where = f"events.{name}"
        try:
            values = {}
            for path, value in _event_assignments(current, event):
                if path in values:
                    raise ConfigError(f"{path}: more than one binding writes the same variable")
                values[path] = value
            connections = tuple(path for path in values if _connection_variable(current, path) is not None)
            ramp = getattr(event, "ramp", 0.0)
            if connections and (isinstance(ramp, bool) or not isinstance(ramp, (int, float))
                                or not math.isfinite(ramp) or ramp < 0.0):
                raise ConfigError(f"{where}.ramp must be finite and >= 0")
            if not connections and ramp != 0.0:
                raise ConfigError(f"{where}.ramp requires a connection command")
            parameters = {path: value for path, value in values.items() if path not in connections}
            if parameters and flat is None:
                flat = flat_paths(to_dict(current, derived=True))
            after = current.replace(**parameters) if parameters else current
        except (ConfigError, AttributeError, KeyError) as exc:
            raise ConfigError(f"{where}: after this event, {exc}") from None
        new = flat_paths(to_dict(after, derived=True)) if parameters else flat
        changed = (path for path in new if new[path] != flat.get(path)) if parameters else ()
        paths = tuple(dict.fromkeys([*changed, *values]))
        for path in paths:
            if path not in connections and not runtime_changeable(path, current):
                raise ConfigError(f"{where}: {path} cannot change during a run; an event changes "
                                  f"{', '.join(RUNTIME)}")
            key = (event_t, path)
            if key in changed_by:
                action = "switched" if path in connections else "set"
                raise ConfigError(f"{where}: {path} is also {action} at t = {event_t} "
                                  f"by events.{changed_by[key]}")
            changed_by[key] = name
            if path in connections:
                previous = switched.get(path)
                if previous is not None and previous[1] == values[path]:
                    state = "connected" if values[path] else "disconnected"
                    raise ConfigError(f"{where}: {path} is already {state} by events.{previous[0]}")
                switched[path] = name, values[path]
        out.append(Change(event_t, name, after if parameters else None, paths, values, connections, ramp))
        current, flat = after, new
    return tuple(out)


# ------------------------------------------------------------------ files

def _load_case(path: str | Path, initial: str | Path | None = None,
               initial_time: Optional[float] = None,
               **overrides: Any) -> tuple[Params, str]:
    """Load parameters and return their untouched native interface source."""
    register_project(path)
    token = _ASSET_DIRECTORY.set(Path(path).resolve().parent)
    try:
        try:
            tree, interface_text = read_simulation_file(path)
        except SimulationFileError as exc:
            raise ConfigError(str(exc)) from None
        p = from_dict(tree)
        if initial is not None:
            init = read_initial(initial, initial_time)
            merged = to_dict(p)
            merged["simulation"]["initial"] = init
            if merged["simulation"]["t_end"] <= init.get("t", 0.0):
                # keep the configured duration after the new start time
                merged["simulation"]["t_end"] = init.get("t", 0.0) + p.simulation.t_end
            p = from_dict(merged)
        return (p.replace(**overrides) if overrides else p), interface_text
    finally:
        _ASSET_DIRECTORY.reset(token)


def load(path: str | Path, initial: str | Path | None = None,
         initial_time: Optional[float] = None, **overrides: Any) -> Params:
    """Load a simulation file, optionally replace its initial state, and apply overrides.

    ``initial``: states CSV (last row, or the row at ``initial_time`` in s) or YAML/JSON.
    ``overrides``: dotted paths, e.g. ``load("case.pes", **{"simulation.t_end": 5.0})``.
    """
    return _load_case(path, initial, initial_time, **overrides)[0]


def _read(path: Path) -> Any:
    """Read a YAML or JSON data mapping."""
    try:
        return parse_parameter_mapping(path.read_text(encoding="utf-8"), path)
    except SimulationFileError as exc:
        raise ConfigError(str(exc)) from None


def read_initial(path: str | Path, t: Optional[float] = None) -> dict:
    """Read an ``initial`` mapping (``t``, ``states``) from YAML/JSON or a states CSV.

    CSV: last row, or the row at ``t`` (s); empty/NaN cells are omitted.
    YAML/JSON: a simulation file's ``simulation.initial`` block or the mapping itself;
    ``t`` overrides its time.
    """
    path = Path(path)
    if path.suffix.lower() == ".csv":
        with path.open(newline="") as fh:
            rows = list(csv.reader(fh))
        if len(rows) < 2 or rows[0][0] != "t":
            raise ConfigError(f"{path}: not a states table (first column must be 't')")
        header, body = rows[0], rows[1:]
        if t is None:
            row = body[-1]
        else:
            times = [float(r[0]) for r in body]
            k = min(range(len(times)), key=lambda i: abs(times[i] - t))
            if abs(times[k] - t) > 1e-9 * max(1.0, abs(t)):
                raise ConfigError(f"{path}: no row at t = {t} (nearest: {times[k]})")
            row = body[k]
        states = {}
        for name, cell in zip(header[1:], row[1:]):
            if cell.strip() == "":
                continue
            value = float(cell)
            if not math.isnan(value):
                states[name] = value
        return {"t": float(row[0]), "states": states}
    simulation_file = path.suffix.lower() == ".pes" or simulation_format(path) is not None
    data = read_tree(path) if simulation_file else _read(path)
    if isinstance(data, dict) and isinstance(data.get("simulation"), dict):
        if "initial" not in data["simulation"]:
            raise ConfigError(f"{path}: a simulation file without a simulation.initial section")
        data = data["simulation"]["initial"]
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: expected an initial mapping (t, states)")
    if t is not None:
        data = {**data, "t": t}
    return data


def read_tree(path: str | Path) -> dict:
    """Return the parameter mapping from a simulation file."""
    try:
        return read_simulation_file(path)[0]
    except SimulationFileError as exc:
        raise ConfigError(str(exc)) from None


_FILE_ORDER = PARAMETER_DOMAINS


def _written_out(p: Params) -> dict:
    """Return ``p`` in file order, including defaults derived from other values."""
    d = to_dict(p, derived=True)
    for name, u in _unit_items(p.units, leaves_only=False):
        keys = name.split(".")
        unit = d["units"][keys[0]]
        for key in keys[1:]:
            unit = unit[key]
        if unit["s_base"] is None:
            unit["s_base"] = u.base.s_base
        if "meas" in unit and u.ctrl is not None:
            meas = unit["meas"]
            if meas["period"] is None:
                meas["period"] = u.ctrl.period
            if meas["window"] is None and meas["average"]:
                meas["window"] = u.ctrl.period
    return _switches({key: d[key] for key in _FILE_ORDER})


def _switches(value: Any) -> Any:
    """Write switches as 1 or 0, including switches nested in mappings and lists."""
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, dict):
        return {key: _switches(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_switches(item) for item in value]
    return value


class _NativeDumper(yaml.SafeDumper):
    """Keep lists and matrices inline for the graphical interface."""

    def represent_sequence(self, tag, sequence, flow_style=None):
        return super().represent_sequence(tag, sequence, flow_style=True)


def native_text(tree: dict[str, Any], interface_text: str = "") -> str:
    """Render a parameter mapping and interface as a native simulation file."""
    interface = interface_text.strip() or "@circuit"
    body = yaml.dump(tree, Dumper=_NativeDumper, sort_keys=False, width=math.inf)
    return f"{interface}\n\n{body}"


def _native_text(body: str, interface_text: str = "") -> str:
    """Wrap a parameter body as a resolved native simulation file."""
    from .. import __version__
    header = (f"# PESLite {__version__} simulation file with every value written out (plant values in SI).\n"
              f"# null: not used, or derived when the case is built (for example loop gains from bandwidth).\n"
              f"# Run it with: peslite <this file>\n")
    interface = interface_text.strip() or "@circuit"
    return f"{header}\n{interface}\n\n---\n{body}"


def dumps(p: Params, interface_text: str = "") -> str:
    """Return a complete resolved native simulation file."""
    return _native_text(yaml.safe_dump(_written_out(p), sort_keys=False), interface_text)


def dump(p: Params, path: str | Path, interface_text: str = "") -> None:
    """Write a complete resolved simulation file (see :func:`dumps`)."""
    target = Path(path)
    if module := simulation_format(target):
        text = module.write_simulation(_written_out(p), target.stem)
    else:
        text = dumps(p, interface_text)
    target.write_text(text, encoding="utf-8")


# ------------------------------------------------------------------ whole-tree validation
def _actuation_clock(control, pwm, *, pwm_timed: bool) -> PeriodicClock:
    """Resolve the command-application grid while validating raw parameters."""
    if pwm_timed:
        return PeriodicClock(pwm.load_period, pwm.grid_offset)
    period = _control_period(control, pwm)
    offset = (_control_offset(control, pwm, pwm_timed=False)
              + _control_computation(control)) % period
    return PeriodicClock(period, offset)


def _whole(r: float) -> bool:
    """Is ``r`` a whole number of at least one?"""
    n = round(r)
    return n >= 1 and abs(r - n) <= 1e-9 * np.maximum(1.0, r)


def _switched(section, where: str) -> None:
    """Validate a section controlled by an ``enable`` switch."""
    if not section.enable:
        return
    for f in fields(section):
        value = getattr(section, f.name)
        if f.name == "enable" or not f.init:
            continue
        if value is None:
            raise ConfigError(f"{where}.{f.name}: required when enable is 1")
        if isinstance(value, (int, float)) and (not math.isfinite(value) or value <= 0):
            raise ConfigError(f"{where}.{f.name} must be finite and positive, got {value}")


def _dclink(cfg, where):
    cap, source = cfg.capacitor, cfg.source
    if not math.isfinite(cfg.vdc_ref) or cfg.vdc_ref <= 0:
        raise ConfigError(f"{where}.vdc_ref must be finite and positive")
    if cap is not None:
        if not math.isfinite(cap.c) or cap.c <= 0:
            raise ConfigError(f"{where}.capacitor.c must be finite and positive")
        if not math.isfinite(cap.r_esr) or cap.r_esr < 0:
            raise ConfigError(f"{where}.capacitor.r_esr must be finite and nonnegative")
    # An omitted voltage-source emf is resolved from vdc_ref, checked above.
    values = {"i": source.i, "k": source.k, "v": 0.0 if source.v is None else source.v,
              "r": source.r}
    for key, value in values.items():
        if not math.isfinite(value):
            raise ConfigError(f"{where}.source.{key} must be finite")
    if values["v"] < 0 or source.r < 0:
        raise ConfigError(f"{where}.source.v and r must be nonnegative")
    allowed = {
        "current": {"i", "k"},
        "voltage": {"v", "r"},
        "none": set(),
    }[source.type]
    for key, value in values.items():
        if key not in allowed and value != 0.0:
            raise ConfigError(f"{where}.source.{key} is not used by source.type = {source.type!r}")
    voltage_source = source.type == "voltage"
    if cap is None and not voltage_source:
        raise ConfigError(f"{where}: without a capacitor, a voltage source is required")
    if cap is not None and voltage_source and cap.r_esr + source.r <= 0:
        raise ConfigError(f"{where}: a voltage source with a capacitor requires positive source resistance or ESR")


def _pwm(w, base, where: str, carrier_unused: bool = False, *,
         dead_time_active: bool = True) -> None:
    """Check switching frequency, phase and synchronous pulse ratio."""
    if not math.isfinite(w.f_sw) or w.f_sw <= 0.0:
        raise ConfigError(f"{where}.f_sw must be finite and positive, got {w.f_sw}")
    if not math.isfinite(w.carrier_phase):
        raise ConfigError(f"{where}.carrier_phase must be finite, got {w.carrier_phase}")
    if not math.isfinite(w.dead_time) or w.dead_time < 0.0:
        raise ConfigError(f"{where}.dead_time must be finite and nonnegative, got {w.dead_time}")
    if not dead_time_active and (w.dead_time > 0.0 or w.dead_time_compensation):
        reason = ("ideal averaging" if carrier_unused
                  else "a bridge without a complementary controlled pair")
        warnings.warn(
            f"{where}.dead_time and {where}.dead_time_compensation are ignored by {reason}",
            stacklevel=4,
        )
    if dead_time_active and w.dead_time >= 0.5 * w.switching_period:
        raise ConfigError(f"{where}.dead_time must be shorter than half a switching period")
    if not carrier_unused and w.sync == "synchronous":
        base.require("f0", where=f"{where}.sync = 'synchronous'")
        ratio = w.f_sw / base.f0
        if abs(ratio - round(ratio)) > 1e-9 * np.maximum(1.0, ratio):
            raise ConfigError(f"{where}.sync = 'synchronous' needs an integer pulse ratio "
                              f"pwm.f_sw / base.f0, got {w.f_sw} / {base.f0} = {ratio}")


def _timing(c, pwm, where: str, continuous: bool = False, *,
            pwm_timed: bool = True) -> None:
    """Check the carrier-triggered control interrupt and computation time."""
    if continuous:
        if c.period is not None and (not math.isfinite(c.period) or c.period <= 0.0):
            raise ConfigError(f"{where}.period must be finite and positive, got {c.period}")
        if c.computation is not None and (not math.isfinite(c.computation) or c.computation < 0.0):
            raise ConfigError(
                f"{where}.computation must be finite and nonnegative, got {c.computation}"
            )
        if c.offset is not None and (not math.isfinite(c.offset) or c.offset < 0.0):
            raise ConfigError(f"{where}.offset must be finite and nonnegative, got {c.offset}")
        return
    T_c = _control_period(c, pwm)
    if not math.isfinite(T_c) or T_c <= 0.0:
        raise ConfigError(f"{where}.period must be finite and positive, got {T_c}")
    offset = _control_offset(c, pwm, pwm_timed=pwm_timed)
    if not math.isfinite(offset) or not 0.0 <= offset < T_c:
        raise ConfigError(f"{where}.offset must be in [0, ctrl.period), got {offset}")
    half = pwm.switching_period / 2.0
    if pwm_timed and not _whole(T_c / half):
        raise ConfigError(f"{where}.period = {T_c:.6g} s is not a multiple of half the carrier period "
                          f"({half:.6g} s at pwm.f_sw = {pwm.f_sw:g} Hz): the carrier triggers the "
                          f"interrupt at its valleys and peaks")
    tau = _control_computation(c)
    if not math.isfinite(tau) or tau < 0.0 or tau >= T_c:
        raise ConfigError(f"{where}.computation = {tau} s must be at least 0 and shorter than the "
                          f"control period {T_c:.6g} s")


def _control(c, pwm, where: str, continuous: bool = False) -> None:
    """Check shared controller fields and the registered controller configuration."""
    profile = control_profile(c)
    if profile.requires_loops and not c.loops:
        raise ConfigError(f"{where}.loops must contain at least one loop")
    T_c = None if continuous else _control_period(c, pwm)
    for name, cfg in c.loops.items():
        if name in {"meas", "references", "held", "command", "prot", "startup"}:
            raise ConfigError(f"{where}.loops.{name}: reserved loop name")
        T = cfg.period
        if T is not None and (not math.isfinite(T) or T <= 0):
            raise ConfigError(f"{where}.loops.{name}.period must be finite and positive")
        if not continuous and T is not None and not _whole(T / T_c):
            raise ConfigError(f"{where}.loops.{name}.period = {T:.6g} s is not a multiple of "
                              f"ctrl.period = {T_c:.6g} s: a loop runs at every n-th control interrupt")
        for key, value in vars(cfg).items():
            if isinstance(value, (int, float)) and not math.isfinite(value):
                raise ConfigError(f"{where}.loops.{name}.{key} must be finite")
            if is_dataclass(value) and hasattr(value, "enable"):
                _switched(value, f"{where}.loops.{name}.{key}")
        if (hasattr(cfg, "minimum") and hasattr(cfg, "maximum")
                and cfg.minimum >= cfg.maximum):
            raise ConfigError(
                f"{where}.loops.{name}.minimum must be below maximum"
            )
    for name, value in vars(c.references).items():
        if name == "omega" and value is None:
            continue
        if not isinstance(name, str) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ConfigError(f"{where}.references: expected finite scalar references")
    reference_validator = profile.reference_validator
    if reference_validator is not None:
        reference_validator(c.references, f"{where}.references")
    bindings = c._reference_bindings
    if bindings:
        reference_inputs = {
            path.partition(".")[2]
            for path in (profile.interface.inputs if profile.interface else ())
            if path.startswith("references.")
        }
        unsupported = set(bindings) - reference_inputs
        if unsupported:
            raise ConfigError(
                f"{where}.references: control type {c.type!r} does not expose dynamic input(s) "
                f"{sorted(unsupported)}"
            )
    for target, binding in bindings.items():
        values = tuple(binding.scale * value for value in binding.signal.value)
        varying = any(value != values[0] for value in values[1:])
        if binding.integer and varying and binding.signal.interpolation != "zero_order_hold":
            raise ConfigError(
                f"{where}.references.{binding.input_name}: an integer reference requires "
                "zero_order_hold interpolation"
            )
        if binding.integer and varying and binding.signal.extrapolation == "linear":
            raise ConfigError(
                f"{where}.references.{binding.input_name}: an integer reference cannot use "
                "linear extrapolation"
            )
        if binding.integer and any(int(value) != value for value in values):
            raise ConfigError(
                f"{where}.references.{binding.input_name}: an integer reference requires "
                "integer table values"
            )
    if profile.validator is not None:
        profile.validator(c, where)


def _measurement(m, T_c: Optional[float], where: str,
                 channels: frozenset[str]) -> None:
    """Validate source bindings, ADC timing and multi-period RMS windows."""
    if not isinstance(m.average, (list, tuple)):
        raise ConfigError(f"{where}.average: expected a list of channels, got {m.average!r}")
    unknown = set(m.average) - channels
    if unknown:
        raise ConfigError(f"{where}.average: unknown channel(s) {sorted(unknown)}; "
                          f"known: {sorted(channels)}")
    if len(set(m.average)) != len(m.average):
        raise ConfigError(f"{where}.average: channels must not be repeated")
    for name in ("sources", "rms"):
        values = getattr(m, name)
        if not isinstance(values, dict) or set(values) - channels:
            raise ConfigError(f"{where}.{name}: expected a mapping of known channels")
    if any(not isinstance(value, str) or not value for value in m.sources.values()):
        raise ConfigError(f"{where}.sources: expected physical output names")
    for channel, window in m.rms.items():
        if not isinstance(window, (int, float)) or not math.isfinite(window) or window <= 0:
            raise ConfigError(f"{where}.rms.{channel}: expected a positive window in seconds")
        if T_c is not None and not _whole(window / T_c):
            raise ConfigError(f"{where}.rms.{channel}: window must contain whole sample periods")
    for key in ("period", "window"):
        value = getattr(m, key)
        if value is not None and (not math.isfinite(value) or value <= 0.0):
            raise ConfigError(f"{where}.{key} must be finite and positive, got {value}")
    if m.offset is not None and (not math.isfinite(m.offset) or m.offset < 0.0):
        raise ConfigError(f"{where}.offset must be finite and nonnegative, got {m.offset}")
    if T_c is None:
        return
    sample_period = T_c if m.period is None else m.period
    if m.offset is not None and m.offset >= sample_period:
        raise ConfigError(
            f"{where}.offset must be below the ADC period {sample_period:.6g} s, got {m.offset}"
        )
    for key in ("period", "window"):
        value = getattr(m, key)
        if value is None:
            continue
        if value > T_c * (1.0 + 1e-9):
            raise ConfigError(f"{where}.{key} = {value:.6g} s is longer than the sampling period "
                              f"({T_c:.6g} s)")
    if m.period is not None and not _whole(T_c / m.period):
        raise ConfigError(f"{where}.period = {m.period:.6g} s does not divide ctrl.period = "
                          f"{T_c:.6g} s into whole samples")
    if not m.average and m.window is not None:
        warnings.warn(f"{where}.window has no effect: no quantity is window-averaged", stacklevel=4)


def _converter(u, base, where: str):
    """Validate fields shared by every non-composite converter unit."""
    spec = unit_type(u.type, f"{where}.type")
    if u.bridge.type not in spec.bridge_types:
        raise ConfigError(
            f"{where}.bridge.type: unit type {u.type!r} requires one of "
            f"{sorted(spec.bridge_types)}"
        )
    topology = make_topology(u.bridge)
    topology_fields = getattr(topology, "config_fields", frozenset())
    unused = [
        item.name for item in fields(u.bridge)
        if item.name not in {
            "model", "type", "switch_resistance", "diode_resistance",
            "parallel_capacitance", *topology_fields,
        }
        and getattr(u.bridge, item.name) != item.default
    ]
    if unused:
        raise ConfigError(
            f"{where}.bridge: fields {unused} do not apply to {u.bridge.type!r}"
        )
    for field in ("switch_resistance", "diode_resistance", "parallel_capacitance"):
        value = getattr(u.bridge, field)
        if not math.isfinite(value) or value < 0.0:
            raise ConfigError(f"{where}.bridge.{field} must be finite and >= 0")
    if (u.bridge.model != "switching"
            and u.bridge.switch_resistance != u.bridge.diode_resistance):
        raise ConfigError(
            f"{where}.bridge: unequal switch and diode resistance requires "
            "bridge.model: switching"
        )
    if not topology.controlled and u.bridge.switch_resistance != 0.0:
        raise ConfigError(
            f"{where}.bridge.switch_resistance does not apply to a diode bridge"
        )
    if u.bridge.parallel_capacitance > 0.0 and (
            u.bridge.diode_resistance == 0.0
            or (topology.controlled and u.bridge.switch_resistance == 0.0)):
        raise ConfigError(
            f"{where}.bridge.parallel_capacitance requires positive conducting-device resistance"
        )
    _dclink(u.dclink, f"{where}.dclink")
    continuous = u.continuous
    if u.ctrl is not None:
        profile = control_profile(u.ctrl)
        if profile.supported_models is not None and u.bridge.model not in profile.supported_models:
            raise ConfigError(
                f"{where}.bridge.model: control type {u.ctrl.type!r} supports only "
                f"{sorted(profile.supported_models)}, got {u.bridge.model!r}"
            )
        pwm_timed = u.bridge.pwm_timed
        dead_time_active = pwm_timed and not topology.unilateral
        _pwm(u.pwm, base, f"{where}.pwm", carrier_unused=not pwm_timed,
             dead_time_active=dead_time_active)
        validate_modulator(
            u, topology, where, kind=profile.modulator,
            dead_time_active=dead_time_active,
        )
        _timing(u.ctrl, u.pwm, f"{where}.ctrl", continuous, pwm_timed=pwm_timed)
        _control(u.ctrl, u.pwm, f"{where}.ctrl", continuous)
    protection = u.protection
    for item in fields(protection):
        name = item.name
        criterion = getattr(protection, name)
        if not hasattr(criterion, "enable"):
            continue
        if criterion.enable and not topology.controlled:
            raise ConfigError(
                f"{where}.protection.{name}: the bridge has no gates to block, "
                "so a trip could not act on it"
            )
        _switched(criterion, f"{where}.protection.{name}")
        if (criterion.enable and name in ("frequency", "rocof")
                and (u.ctrl is None or "omega" not in control_profile(u.ctrl).interface.outputs)):
            raise ConfigError(
                f"{where}.protection.{name}: the control graph does not provide omega"
            )
    if not math.isfinite(protection.hold) or protection.hold < 0:
        raise ConfigError(
            f"{where}.protection.hold must be finite and >= 0, got {protection.hold}"
        )
    if not math.isfinite(protection.rocof.window) or protection.rocof.window <= 0:
        raise ConfigError(f"{where}.protection.rocof.window must be finite and positive, "
                          f"got {protection.rocof.window}")
    if protection.rms_current.enable:
        current = spec.current_channel
        if current not in u.meas.rms:
            raise ConfigError(f"{where}.protection.rms_current requires meas.rms.{current}")
    return topology, continuous


def _unit(u, base, where: str, *, nested: bool = False) -> None:
    """Check one converter unit."""
    base.require("v_ll_rms", "f0", where=f"{where}: a VSC")
    _topology, _continuous = _converter(u, base, where)
    if u.bus is None:
        raise ConfigError(f"{where}.bus: a VSC needs a three-phase bus")
    if u.ac_filter.l_f <= 0.0:
        raise ConfigError(f"{where}.ac_filter.l_f must be > 0")


def _dc_converter(u, base, where: str, *, nested: bool = False) -> None:
    """Check one open scalar converter."""
    topology, continuous = _converter(u, base, where)
    if (u.bus is None) != (u.filter is None):
        raise ConfigError(f"{where}: bus and filter must be specified together")
    if (getattr(topology, "external_port", None) == "lower_rail"
            and (u.bus is None or u.filter is None)):
        raise ConfigError(
            f"{where}.bridge.external_port: lower_rail needs a bus and a midpoint filter"
        )
    if nested and u.bus is not None:
        raise ConfigError(f"{where}: a composite child uses its parent's scoped power bus")
    if u.filter is not None and u.filter.l_f <= 0.0:
        raise ConfigError(f"{where}.filter.l_f must be > 0")
    if (u.pwm is not None and u.bridge.pwm_timed
            and u.pwm.sync != "asynchronous"):
        raise ConfigError(f"{where}.pwm.sync: scalar converters require asynchronous PWM")



def _network(p: Params) -> None:
    """Check element identities, network values and bus references."""
    connected_units = {
        name: unit for name, unit in _unit_items(p.units)
        if unit.bus is not None
    }
    if GROUND in p.buses:
        raise ConfigError(f"buses.{GROUND}: {GROUND!r} is the reserved electrical reference")
    for name, bus in p.buses.items():
        if bus.phases == 3:
            p.base.require("v_ll_rms", where=f"buses.{name}: a three-phase bus")
    def _bus_of(where: str, bus: str) -> None:
        if bus not in p.buses:
            raise ConfigError(f"{where}: unknown bus {bus!r}; known: {sorted(p.buses)}")

    def _element_bus(where: str, bus: str, *, allow_ground: bool = False) -> None:
        if allow_ground and bus == GROUND:
            return
        name = _unit_path(p.units, bus)
        if name is not None:
            spec = unit_type(p.unit(name).type)
            if bus == name or bus[len(name) + 1:] in (spec.children or spec.ports):
                return
        _bus_of(where, bus)
    for name, br in p.branches.items():
        _element_bus(f"branches.{name}.bus1", br.bus1, allow_ground=True)
        _element_bus(f"branches.{name}.bus2", br.bus2, allow_ground=True)
    for name, src in p.sources.items():
        _element_bus(f"sources.{name}.bus", src.bus)
        p.base.require("f0", where=f"sources.{name}: an AC source")
        if src.v is None:
            p.base.require("v_ll_rms", where=f"sources.{name}.v: the default 1 pu emf")
    for name, u in connected_units.items():
        _bus_of(f"units.{name}.bus", u.bus)
        expected = unit_type(u.type).phases
        if p.buses[u.bus].phases != expected:
            phase_name = "single" if expected == 1 else str(expected)
            raise ConfigError(
                f"units.{name}.bus: unit type {u.type!r} needs a {phase_name}-phase bus"
            )
    for name, element in p.elements.items():
        endpoints = element_buses(element)
        if endpoints and all(bus == GROUND for bus in endpoints.values()):
            raise ConfigError(f"elements.{name}: an electrical component cannot connect only to ground")
        for key, bus in endpoints.items():
            _element_bus(f"elements.{name}.{key}", bus, allow_ground=True)
        for key, value in vars(element).items():
            if isinstance(value, float) and not math.isfinite(value):
                raise ConfigError(f"elements.{name}.{key} must be finite")


def _solver(s) -> None:
    """Check solver methods and subsystem step ratios."""
    if s.type == "fixed" and s.method not in FIXED_METHODS:
        raise ConfigError(f"simulation.solver.method {s.method!r} is not one of {FIXED_METHODS}")
    if s.type == "adaptive" and s.method not in ADAPTIVE_METHODS:
        raise ConfigError(f"simulation.solver.method {s.method!r} is not one of {ADAPTIVE_METHODS}")
    fixed = s.type == "fixed"
    implicit = s.method in (IMPLICIT_FIXED_METHODS if fixed else IMPLICIT_ADAPTIVE_METHODS)
    if fixed:
        names = ("dt", "rtol", "atol") if implicit else ("dt",)
    else:
        names = ("rtol", "atol", "max_step")
    for name in names:
        value = getattr(s, name)
        if value <= 0.0 or math.isnan(value) or (name != "max_step" and not math.isfinite(value)):
            raise ConfigError(f"simulation.solver.{name} must be positive")
    if s.sweeps < 1:
        raise ConfigError("simulation.solver.sweeps must be >= 1")
    if s.linearisations < 0:
        raise ConfigError("simulation.solver.linearisations must be >= 0")
    if s.write_length < 1:
        raise ConfigError("simulation.solver.write_length must be >= 1")
    if s.phs_check_step < 1:
        raise ConfigError("simulation.solver.phs_check_step must be >= 1")
    for name, value in s.subsystems.items():
        where = f"simulation.solver.subsystems.{name}"
        if s.type != "fixed":
            raise ConfigError(f"{where}: subsystems on their own step need the fixed-step solver")
        if isinstance(value, dict) and (set(value) - {"step", "method"} or "step" not in value):
            raise ConfigError(f"{where}: expected {{step, method}} (step required), got {sorted(value)}")
        try:
            ratio, method = parse_step(value)
        except ValueError as exc:
            raise ConfigError(f"{where}: {exc}") from None
        if own_schedule(ratio, method, s.method) and s.method not in EXPLICIT_FIXED_METHODS:
            raise ConfigError(
                f"{where}: a subsystem on its own step needs an explicit system method "
                f"{EXPLICIT_FIXED_METHODS}, got {s.method!r}"
            )
        if method is not None and method not in FIXED_METHODS + ADAPTIVE_METHODS:
            raise ConfigError(f"{where}.method: {method!r} is not one of {FIXED_METHODS + ADAPTIVE_METHODS}")


def _events(p: Params) -> None:
    """Check event payloads; the common variable binder checks writes and switching order."""
    for name, event in sorted(p.events.items(), key=lambda item: item[1].t):
        where = f"events.{name}"
        for key, value in vars(event).items():
            if isinstance(value, float) and not math.isfinite(value):
                raise ConfigError(f"{where}.{key} must be finite")
        if event.type not in SWITCHING:
            continue
        target = getattr(event, "target", None)
        sections = p.sections_of(target) if isinstance(target, str) else ()
        if target is not None and not sections:
            known = sorted(name for named in NAMED for name in getattr(p, named))
            raise ConfigError(f"{where}.target: unknown name {target!r}; known: {known}")
        candidates = tuple(section for section in sections if section in SWITCHABLE)
        if not candidates:
            raise ConfigError(f"{where}.target: {target!r} is a bus, which has no breaker; {event.type} "
                              f"switches a unit, source, branch or element")
        if len(candidates) > 1:
            raise ConfigError(
                f"{where}.target: {target!r} is ambiguous across {list(candidates)}"
            )


def _initial(p: Params) -> None:
    """Check the start/end times and the shape of initial state values."""
    t0 = p.simulation.initial.t
    if not math.isfinite(p.simulation.output.period) or p.simulation.output.period <= 0.0:
        raise ConfigError("simulation.output.period must be finite and positive")
    if not 1 <= p.simulation.output.precision <= 17:
        raise ConfigError("simulation.output.precision must be between 1 and 17")
    if t0 < 0.0:
        raise ConfigError("simulation.initial.t must be >= 0")
    for name, u in _unit_items(p.units):
        m = u.meas
        if u.continuous or not u.bridge.controlled:
            continue
        T_c = _control_period(u.ctrl, u.pwm)
        given = p.simulation.initial.states
        bridge_prefix = f"{name}.{'pwm' if u.bridge.model != 'averaging' else 'command'}."
        continued = any(key.startswith((f"{name}.ctrl.", bridge_prefix)) for key in given)
        if not continued and not any(key.startswith(f"{name}.meas.") for key in given):
            continue
        pwm_timed = u.bridge.pwm_timed
        offset = _control_offset(u.ctrl, u.pwm, pwm_timed=pwm_timed)
        interrupts = PeriodicClock(T_c, offset)
        loads = _actuation_clock(u.ctrl, u.pwm, pwm_timed=pwm_timed)
        k, j, tau = (interrupts.index_after(t0), loads.index_after(t0),
                     _control_computation(u.ctrl))
        # A pending command overwritten during computation is not part of the saved state.
        if continued and (interrupts.at(k - 1) + tau > loads.at(j) + TIME_EPS
                          and interrupts.at(k - 2) + tau > loads.at(j - 1) + TIME_EPS):
            raise ConfigError(f"simulation.initial.t = {t0} is inside the computation of a control interrupt "
                              f"of {name!r}, before an actuation boundary that would apply the pending "
                              f"command replaced by that interrupt: continue from outside a controller "
                              f"computation window")
        if m.period is None or m.period >= T_c * (1.0 - 1e-9):
            continue
        k = round((t0 - offset) / T_c)
        if abs(offset + k * T_c - t0) > 1e-10:
            raise ConfigError(f"simulation.initial.t = {t0} is between two control interrupts of {name!r}, "
                              f"whose oversampled ADC (units.{name}.meas.period) took samples before it "
                              f"that are not states: continue from an interrupt")
    if p.simulation.t_end <= t0:
        raise ConfigError(f"simulation.t_end = {p.simulation.t_end} must be after simulation.initial.t = {t0}")
    for key, value in p.simulation.initial.states.items():
        if isinstance(value, str):
            continue  # a keyword, resolved when the plant is built
        elif isinstance(value, (list, tuple)):
            if len(value) != 2 or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in value):
                raise ConfigError(f"simulation.initial.states.{key}: expected [re, im], got {value!r}")
        elif not isinstance(value, (int, float)):
            raise ConfigError(f"simulation.initial.states.{key}: expected a number, [re, im], a flag or a keyword, "
                              f"got {value!r}")


def _progress(progress) -> None:
    """Check progress settings; watched names are resolved at the first bar update."""
    _switched(progress, "simulation.progress")
    watch = progress.watch
    if not isinstance(watch, list) or not all(isinstance(name, str) and name for name in watch):
        raise ConfigError(f"simulation.progress.watch: expected a list of quantity names, got {watch!r}")


def _reference_signals(p: Params) -> None:
    """Validate each bound signal over the actual simulation window."""
    # Check the configured window without specializing an exported duration to its default.
    window = tuple(getattr(t, "_peslite_numeric_value", t)
                   for t in (p.simulation.initial.t, p.simulation.t_end))
    for name, unit in _unit_items(p.units):
        control = unit.ctrl
        if control is None or not control._reference_bindings:
            continue
        profile = control_profile(control)
        for target, binding in control._reference_bindings.items():
            where = f"units.{name}.ctrl.references.{binding.input_name}"
            try:
                bounds = binding.bounds(*window)
            except ValueError as exc:
                raise ConfigError(f"{where}: signals.{binding.name}: {exc}") from None
            # A general addon validator may couple several references. Its admissible joint
            # trajectory cannot be inferred from independent scalar ranges, so such graphs keep
            # the ordinary runtime validation. With one varying input the two extrema are exact.
            if profile.reference_validator is None or len(control._reference_bindings) != 1:
                continue
            for value in bounds:
                candidate = replace(control.references, **{target: value})
                try:
                    profile.reference_validator(candidate, f"units.{name}.ctrl.references")
                except ConfigError as exc:
                    raise ConfigError(
                        f"signals.{binding.name} reaches {value:.6g} during the run: {exc}"
                    ) from None


def _validate_structure(p: Params) -> Params:
    """Validate relationships in an already field-validated parameter tree."""
    _network(p)
    for name, unit in p.units.items():
        unit_type(unit.type, f"units.{name}.type").validator(unit, p.base, f"units.{name}")
    for name, unit in _unit_items(p.units):
        continuous = unit.continuous
        period = ((unit.meas.period or p.simulation.output.period) if unit.ctrl is None
                  else None if continuous else _control_period(unit.ctrl, unit.pwm))
        if period is not None and (not math.isfinite(period) or period <= 0):
            raise ConfigError(f"units.{name}.meas: sampling period must be finite and positive")
        _measurement(unit.meas, period, f"units.{name}.meas",
                     unit_type(unit.type).measurement_channels)
        if continuous and unit.ctrl is not None and unit.meas.rms:
            period = unit.meas.period or p.simulation.output.period
            if not math.isfinite(period) or period <= 0:
                raise ConfigError("simulation.output.period must be finite and positive")
            for channel, window in unit.meas.rms.items():
                if not _whole(window / period):
                    raise ConfigError(f"units.{name}.meas.rms.{channel}: window must contain "
                                      "whole protection periods (meas.period, default "
                                      "simulation.output.period) in continuous mode")
    _solver(p.simulation.solver)
    _events(p)
    _progress(p.simulation.progress)
    _initial(p)
    _reference_signals(p)
    return p


def validate(p: Params) -> Params:
    """Check a :class:`Params` tree and return it unchanged; raise ConfigError if invalid."""
    _validate_parameter_tree(p)
    return _validate_structure(p)
