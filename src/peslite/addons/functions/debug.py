"""File-backed control-graph debugging built on the ordinary PESLite runtime."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import operator
import re
import shutil
import textwrap
from dataclasses import dataclass, field, is_dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np
import yaml

from ... import __version__
from ...defaults import DEFAULT_OUTPUT_DIRECTORY
from ...assembly.syntax import Params, _unit_items, flat_paths, to_dict, unit_type
from ...assembly.syntax import NAME_PATTERN, parse_parameter_mapping, parse_view_declaration
from ...assembly.control import (LOOP_TYPES, ControlGraphOverlay, continuous_control,
                                 control_profile, resolved_control_interface)
from ...solver.signals import TableSignal
from ...solver.model import ConfigError
from ...solver.simulation import Simulation, validate_model
from ...solver.timing import TIME_EPS


_MAPPING_SECTIONS = ("probe", "analysis", "checks", "record")
_HEADER = re.compile(rf"^@({NAME_PATTERN})\s*(?:#.*)?$")
_NAME = re.compile(rf"^{NAME_PATTERN}$")
_PATH = rf"{NAME_PATTERN}(?:\.{NAME_PATTERN})+"
_PATH_NAME = re.compile(rf"^{_PATH}$")
_WIRE = re.compile(rf"^([+-])\s*({_PATH})\s*->\s*({_PATH})\s*$")
_SET = re.compile(rf"^~\s*({_PATH})\s*=\s*(.+)$")
_SET_SHORT = re.compile(rf"^({_PATH})\s*=\s*(.+)$")
_RUN_ID = re.compile(r"^\d{6}T\d{4}-\d{3}$")
_OPERATORS = {
    "<": operator.lt, "<=": operator.le, ">": operator.gt, ">=": operator.ge,
    "==": operator.eq, "!=": operator.ne,
}
_SEVERITY = {"error": 0, "warning": 1, "info": 2}


@dataclass(frozen=True)
class DebugOperation:
    """One connection edit or parameter replacement from ``@debug``."""

    kind: str
    source: str = ""
    target: str = ""
    path: str = ""
    value: Any = None
    scope: str = ""


@dataclass(frozen=True)
class DebugPlan:
    """Parsed, serializable debug overlay; the simulation file remains unchanged."""

    model: str = ""
    state_policy: str = "continue"
    event_policy: str = "keep"
    operations: tuple[DebugOperation, ...] = ()
    sources: Mapping[str, Any] = field(default_factory=dict)
    probes: Mapping[str, str] = field(default_factory=dict)
    analyses: Mapping[str, Any] = field(default_factory=dict)
    checks: Mapping[str, Any] = field(default_factory=dict)
    record: Mapping[str, Any] = field(default_factory=dict)

    def with_updates(self, *, model: str | None = None,
                     operations: tuple[DebugOperation, ...] = (),
                     probes: Mapping[str, str] | None = None,
                     analyses: tuple[str, ...] = ()) -> "DebugPlan":
        analysis_values = dict(self.analyses)
        for name in analyses:
            analysis_values.setdefault(name, {"type": name})
        return replace(
            self,
            model=self.model if model is None else model,
            operations=(*self.operations, *operations),
            probes={**self.probes, **(probes or {})},
            analyses=analysis_values,
        )

    def to_text(self) -> str:
        lines = [f"model: {_scalar(self.model)}", f"state_policy: {self.state_policy}",
                 f"event_policy: {self.event_policy}"]
        lines.extend(("", "@debug"))
        lines.extend(_source_text(name, values) for name, values in self.sources.items())
        lines.extend(_operation_text(operation) for operation in self.operations
                     if not operation.scope)
        scopes = dict.fromkeys(operation.scope for operation in self.operations if operation.scope)
        for scope in scopes:
            lines.extend(("", f"@{scope}"))
            lines.extend(_operation_text(operation) for operation in self.operations
                         if operation.scope == scope)
        for name, values in (("probe", self.probes), ("analysis", self.analyses),
                             ("checks", self.checks), ("record", self.record)):
            lines.extend(("", f"@{name}"))
            if values:
                lines.extend(yaml.safe_dump(dict(values), sort_keys=False,
                                            default_flow_style=False).rstrip().splitlines())
        return "\n".join(lines).rstrip() + "\n"


@dataclass(frozen=True)
class PreparedDebug:
    """Effective parameters and observation names produced from a debug plan."""

    params: Params
    operations: tuple[DebugOperation, ...]
    probes: Mapping[str, tuple[str, ...]]
    state_probes: Mapping[str, str]
    parameter_overrides: Mapping[str, Any]

    @property
    def watch(self) -> tuple[str, ...]:
        return tuple(name for names in self.probes.values() for name in names)


class StepTrace:
    """Accepted solver states in one bounded interval, with rollback support."""

    def __init__(self, start: float, stop: float, columns: tuple[str, ...]) -> None:
        self.start, self.stop, self.columns = start, stop, columns
        self.rows: list[tuple[float, np.ndarray]] = []
        self.last_t = -math.inf

    def begin_interval(self, t: float, values: np.ndarray) -> None:
        self.accept(t, values)

    def accept(self, t: float, values: np.ndarray) -> None:
        self.last_t = float(t)
        if t < self.start - TIME_EPS or t > self.stop + TIME_EPS:
            return
        row = (float(t), np.asarray(values, dtype=float).copy())
        if self.rows and abs(self.rows[-1][0] - t) <= TIME_EPS:
            self.rows[-1] = row
        else:
            self.rows.append(row)

    def checkpoint(self) -> tuple[float, int]:
        return self.last_t, len(self.rows)

    def checkpoint_at(self, t: float) -> tuple[float, int]:
        size = sum(when <= t + TIME_EPS for when, _values in self.rows)
        return float(t), size

    def restore(self, checkpoint: tuple[float, int]) -> None:
        self.last_t, size = checkpoint
        del self.rows[size:]

    def write(self, path: Path) -> int:
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(("t", *self.columns))
            for t, values in self.rows:
                writer.writerow((f"{t:.17g}", *(f"{float(value):.17g}" for value in values)))
        return len(self.rows)

def _scalar(value: Any) -> str:
    try:
        return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"debug value is not serializable: {exc}") from None


def _operation_text(operation: DebugOperation) -> str:
    if operation.kind == "set":
        return f"~ {operation.path} = {_scalar(operation.value)}"
    symbol = "+" if operation.kind == "connect" else "-"
    return f"{symbol} {operation.source} -> {operation.target}"


def _source_text(name: str, written: Any) -> str:
    if isinstance(written, (int, float)) and not isinstance(written, bool):
        values = {"value": written}
        kind = "constant"
    elif isinstance(written, Mapping):
        values = dict(written)
        kind = values.pop("type", "constant")
    else:
        raise ConfigError(f"debug source {name!r} must be a number or mapping")
    if not isinstance(kind, str) or not kind:
        raise ConfigError(f"debug source {name!r} type must be text")
    lines = [f"{name}: {kind}"]
    if values:
        body = yaml.safe_dump(values, sort_keys=False, default_flow_style=False).rstrip()
        lines.extend("  " + line for line in body.splitlines())
    return "\n".join(lines)


def parse_operation(text: str, *, where: str = "debug operation",
                    scope: str = "") -> DebugOperation:
    """Parse one connection or parameter operation."""
    statement = text.strip()
    match = _WIRE.fullmatch(statement)
    if match is not None:
        symbol, source, target = match.groups()
        return DebugOperation("connect" if symbol == "+" else "disconnect",
                              source=source, target=target, scope=scope)
    match = _SET.fullmatch(statement) or _SET_SHORT.fullmatch(statement)
    if match is not None:
        path, written = match.groups()
        try:
            value = parse_parameter_mapping(f"value: {written}\n", where)["value"]
        except (KeyError, ValueError) as exc:
            raise ConfigError(f"{where}: invalid parameter value: {exc}") from None
        return DebugOperation("set", path=path, value=value, scope=scope)
    raise ConfigError(
        f"{where}: expected '+ source -> target', '- source -> target', or 'path = value'"
    )


def _validate_plan(plan: DebugPlan, where: str = "debug plan") -> DebugPlan:
    """Validate plans from files, the CLI and the Python interface identically."""
    if not isinstance(plan.model, str):
        raise ConfigError(f"{where}: model must be a path string")
    if (not isinstance(plan.state_policy, str)
            or plan.state_policy not in {"continue", "freeze", "tracking"}):
        raise ConfigError(f"{where}: state_policy must be continue, freeze, or tracking")
    if plan.event_policy not in {"keep", "omit_future"}:
        raise ConfigError(f"{where}: event_policy must be keep or omit_future")
    for name, values in (("sources", plan.sources), ("probe", plan.probes),
                         ("analysis", plan.analyses), ("checks", plan.checks),
                         ("record", plan.record)):
        if not isinstance(values, Mapping):
            raise ConfigError(f"{where}: @{name} must be a mapping")
    if any(not isinstance(name, str) or _NAME.fullmatch(name) is None
           for name in plan.sources):
        raise ConfigError(f"{where}: source names must be simple identifiers")
    if any(not isinstance(name, str) or _NAME.fullmatch(name) is None
           or not isinstance(value, str) for name, value in plan.probes.items()):
        raise ConfigError(f"{where}: @probe aliases need simple names and dotted-path values")
    for operation in plan.operations:
        if not isinstance(operation, DebugOperation):
            raise ConfigError(f"{where}: operations must be DebugOperation values")
        if operation.scope and _NAME.fullmatch(operation.scope) is None:
            valid = False
        elif operation.kind == "set":
            valid = _PATH_NAME.fullmatch(operation.path) is not None
        elif operation.kind in {"connect", "disconnect"}:
            valid = (_PATH_NAME.fullmatch(operation.source) is not None
                     and _PATH_NAME.fullmatch(operation.target) is not None)
        else:
            valid = False
        if not valid:
            raise ConfigError(f"{where}: invalid {operation.kind!r} operation")
    return plan


def _parse_debug_view(body: list[tuple[int, str]], path: str | Path, scope: str
                      ) -> tuple[list[DebugOperation], dict[str, Any]]:
    """Parse native declarations and debug operations from one interface view."""
    operations: list[DebugOperation] = []
    sources: dict[str, Any] = {}
    declaration: tuple[str, str, int] | None = None
    fields: list[str] = []

    def finish() -> None:
        nonlocal declaration, fields
        if declaration is None:
            return
        name, kind, number = declaration
        values = parse_parameter_mapping(
            textwrap.dedent("\n".join(fields)) or "{}", f"{path}:{number} {name}",
        )
        if "type" in values:
            raise ConfigError(f"{path}:{number}: source type is already declared after {name}:")
        if name in sources:
            raise ConfigError(f"{path}:{number}: duplicate debug source {name!r}")
        sources[name] = {"type": kind, **values}
        declaration, fields = None, []

    for number, raw in body:
        statement = raw.rstrip()
        if not statement.strip() or statement.lstrip().startswith("#"):
            continue
        if statement[:1].isspace():
            if declaration is None:
                raise ConfigError(f"{path}:{number}: indented content requires a source declaration")
            fields.append(statement)
            continue
        finish()
        parsed = parse_view_declaration(statement)
        if parsed is not None:
            name, kinds = parsed
            if len(kinds) != 1:
                raise ConfigError(f"{path}:{number}: a debug source requires one type")
            declaration = (name, kinds[0], number)
            continue
        operations.append(parse_operation(statement, where=f"{path}:{number}", scope=scope))
    finish()
    return operations, sources


def parse_debug_text(text: str, path: str | Path = "<string>") -> DebugPlan:
    """Parse a ``.pesdbg`` file without interpreting its referenced simulation."""
    bodies: dict[str, list[tuple[int, str]]] = {}
    preamble: list[str] = []
    active: str | None = None
    seen: set[str] = set()
    for number, raw in enumerate(text.removeprefix("\ufeff").splitlines(), 1):
        match = _HEADER.fullmatch(raw)
        if match is not None:
            active = match.group(1)
            if active in seen:
                raise ConfigError(f"{path}: duplicate @{active} section at line {number}")
            seen.add(active)
            bodies[active] = []
            continue
        if active is None:
            preamble.append(raw)
        else:
            bodies[active].append((number, raw))
    header = parse_parameter_mapping("\n".join(preamble) or "{}", path)
    unknown = set(header) - {"model", "state_policy", "event_policy"}
    if unknown:
        raise ConfigError(f"{path}: unknown debug fields {sorted(unknown)}")
    model = header.get("model", "")
    state_policy = header.get("state_policy", "continue")
    event_policy = header.get("event_policy", "keep")
    operations: list[DebugOperation] = []
    sources: dict[str, Any] = {}
    for name, body in bodies.items():
        if name in _MAPPING_SECTIONS:
            continue
        parsed_operations, parsed_sources = _parse_debug_view(
            body, path, "" if name == "debug" else name,
        )
        duplicate = set(sources) & set(parsed_sources)
        if duplicate:
            raise ConfigError(f"{path}: duplicate debug sources {sorted(duplicate)}")
        operations.extend(parsed_operations)
        sources.update(parsed_sources)
    mappings = {}
    for section in _MAPPING_SECTIONS:
        body = "\n".join(raw for _number, raw in bodies.get(section, ()))
        mappings[section] = parse_parameter_mapping(body or "{}", f"{path} @{section}")
    return _validate_plan(DebugPlan(
        model=model, state_policy=state_policy, event_policy=event_policy,
        operations=tuple(operations), sources=sources, probes=mappings["probe"],
        analyses=mappings["analysis"], checks=mappings["checks"],
        record=mappings["record"],
    ), str(path))


def read_debug_plan(path: str | Path) -> DebugPlan:
    source = Path(path)
    try:
        return parse_debug_text(source.read_text(encoding="utf-8"), source)
    except OSError as exc:
        raise ConfigError(f"cannot read debug plan {source}: {exc}") from None


def _controlled_units(p: Params) -> dict[str, Any]:
    return {name: unit for name, unit in _unit_items(p.units) if unit.ctrl is not None}


def _split_control_path(path: str, units: Mapping[str, Any], *, default: str | None = None
                        ) -> tuple[str, str]:
    matches = [name for name in units if path.startswith(name + ".")]
    if matches:
        name = max(matches, key=len)
        return name, path[len(name) + 1:]
    if default is not None:
        return default, path
    if len(units) == 1:
        return next(iter(units)), path
    raise ConfigError(f"control path {path!r} must name one of the units {sorted(units)}")


def _parameter_path(p: Params, written: str, scope: str = "") -> str:
    values = flat_paths(to_dict(p, derived=True))
    if written in values:
        return written
    candidates = [path for path in values if path.endswith("." + written)]
    if scope:
        prefix = f"units.{scope}."
        candidates = [path for path in candidates if path.startswith(prefix)]
    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        raise ConfigError(f"debug parameter {written!r} is unknown")
    raise ConfigError(f"debug parameter {written!r} is ambiguous: {candidates}")


def _number(config: Mapping[str, Any], name: str, default: float | None = None, *,
            positive: bool = False) -> float:
    value = config.get(name, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ConfigError(f"debug source {name!r} must be a finite number")
    value = float(value)
    if positive and value <= 0.0:
        raise ConfigError(f"debug source {name!r} must be positive")
    return value


def _source_signal(config: Any, *, directory: Path, start: float, stop: float,
                   period: float) -> Callable[[float], Any]:
    """Build one source using existing table generators where sampling is intrinsic."""
    if isinstance(config, (int, float)) and not isinstance(config, bool):
        config = {"type": "constant", "value": config}
    if not isinstance(config, Mapping):
        raise ConfigError("debug source must be a number or mapping")
    config = dict(config)
    kind = str(config.pop("type", "constant")).casefold()
    if kind == "constant":
        value = _number(config, "value")
        signal = lambda _t, value=value: value
    elif kind == "step":
        before = _number(config, "initial", 0.0)
        after = _number(config, "final", config.get("value"))
        at = _number(config, "time", start)
        signal = lambda t, before=before, after=after, at=at: (
            after if t >= at - TIME_EPS else before
        )
    elif kind == "ramp":
        initial = _number(config, "initial", 0.0)
        slope = _number(config, "slope")
        begin = _number(config, "start", start)
        end = _number(config, "stop", stop)
        if end < begin:
            raise ConfigError("debug ramp stop must not precede start")
        signal = lambda t, initial=initial, slope=slope, begin=begin, end=end: (
            initial + slope * (min(max(t, begin), end) - begin)
        )
    elif kind == "sine":
        amplitude = _number(config, "amplitude", 1.0)
        frequency = _number(config, "frequency", positive=True)
        phase = _number(config, "phase", 0.0)
        offset = _number(config, "offset", 0.0)
        begin = _number(config, "start", start)
        signal = lambda t, a=amplitude, f=frequency, ph=phase, o=offset, begin=begin: (
            o if t < begin - TIME_EPS else o + a * math.sin(math.tau * f * (t - begin) + ph)
        )
    elif kind == "pulse":
        low = _number(config, "low", 0.0)
        high = _number(config, "high", 1.0)
        width = _number(config, "width", config.get("duty", 0.5))
        cycle = _number(config, "period", positive=True)
        delay = _number(config, "delay", start)
        if not 0.0 <= width <= 1.0:
            raise ConfigError("debug pulse width must be between 0 and 1")
        signal = lambda t, lo=low, hi=high, w=width, cycle=cycle, delay=delay: (
            lo if t < delay - TIME_EPS else hi if ((t - delay) % cycle) < w * cycle else lo
        )
    elif kind == "phasor":
        amplitude = _number(config, "amplitude", positive=True)
        frequency = _number(config, "frequency")
        phase = _number(config, "phase", 0.0)
        phase_step = _number(config, "phase_step", 0.0)
        at = _number(config, "time", start)
        signal = lambda t, a=amplitude, f=frequency, ph=phase, jump=phase_step, at=at: (
            a * np.exp(1j * (math.tau * f * t + ph
                             + (jump if t >= at - TIME_EPS else 0.0)))
        )
    else:
        from .reference_signals import (
            reference_chirp, reference_multitone, reference_prbs,
        )
        from .reference_signals import reference_csv, reference_table

        builders = {"chirp": reference_chirp, "prbs": reference_prbs,
                    "multitone": reference_multitone}
        if kind in builders:
            config.setdefault("start", start)
            config.setdefault("stop", stop)
            config.setdefault("period", period)
            table = builders[kind](**config)
        elif kind == "table":
            table = reference_table(**config)
        elif kind == "csv":
            if "file" in config and "path" in config:
                raise ConfigError("debug CSV source accepts file or path, not both")
            key = "file" if "file" in config else "path"
            file = config.pop(key, None)
            if not isinstance(file, str) or not file:
                raise ConfigError("debug CSV source requires file")
            source = Path(file).expanduser()
            if not source.is_absolute():
                source = directory / source
            table = reference_csv(source, **config)
        else:
            raise ConfigError(
                "debug source type must be constant, step, ramp, sine, pulse, chirp, "
                "phasor, prbs, multitone, table, or csv"
            )
        signal = TableSignal(**table)
    unused = set(config) - {
        "value", "initial", "final", "time", "slope", "start", "stop", "amplitude",
        "frequency", "phase", "offset", "low", "high", "width", "duty", "period", "delay",
        "phase_step",
    }
    if kind in {"constant", "step", "ramp", "sine", "pulse", "phasor"} and unused:
        raise ConfigError(f"debug {kind} source has unknown fields {sorted(unused)}")
    return signal


def _replace_units(units: Mapping[str, Any], overlays: Mapping[str, ControlGraphOverlay],
                   prefix: str = "") -> dict[str, Any]:
    result = {}
    for name, unit in units.items():
        path = f"{prefix}.{name}" if prefix else name
        spec = unit_type(unit.type)
        changes = {}
        if path in overlays:
            changes["ctrl"] = replace(unit.ctrl, _control_overlay=overlays[path])
        if spec.composite:
            children = {child: getattr(unit, child) for child in spec.children}
            changes.update(_replace_units(children, overlays, path))
        if changes:
            updated = replace(unit, **changes)
            for attribute in ("base", "events"):
                object.__setattr__(updated, attribute, getattr(unit, attribute))
            result[name] = updated
        else:
            result[name] = unit
    return result


def _install_overlays(p: Params, overlays: Mapping[str, ControlGraphOverlay]) -> Params:
    return replace(p, units=_replace_units(p.units, overlays))


def prepare_debug(p: Params, plan: DebugPlan, *, directory: str | Path = ".") -> PreparedDebug:
    """Apply a plan before assembly and return the ordinary simulation parameters."""
    _validate_plan(plan)
    overrides = {}
    operations: list[DebugOperation | None] = []
    previous_sets: dict[str, int] = {}
    for operation in plan.operations:
        if operation.kind != "set":
            operations.append(operation)
            continue
        path = _parameter_path(p, operation.path, operation.scope)
        previous = previous_sets.get(path)
        if previous is not None:
            operations[previous] = None
        previous_sets[path] = len(operations)
        operations.append(replace(operation, path=path, scope=""))
        overrides[path] = operation.value
    canonical_operations = tuple(operation for operation in operations if operation is not None)
    if overrides:
        p = p.replace(**overrides)
    if plan.event_policy == "omit_future":
        start = p.simulation.initial.t
        p = p.replace(events={name: to_dict(event) for name, event in p.events.items()
                              if event.t <= start + TIME_EPS})
    p = p.replace(**{
        "simulation.output.states": False,
        "simulation.output.signals": False,
        "simulation.output.energy": False,
        "simulation.progress.enable": False,
    })
    changes = p.changes
    units = _controlled_units(p)
    if not units and (plan.sources or plan.probes
                      or any(operation.kind != "set" for operation in plan.operations)):
        raise ConfigError("debug control operations require at least one controlled unit")

    descriptions = {}
    for name, unit in units.items():
        profile = control_profile(unit.ctrl)
        is_continuous = continuous_control(unit)
        defaults, outputs = profile.wiring(unit, continuous=is_continuous)
        interface = resolved_control_interface(profile, is_continuous)
        classes = {loop_name: LOOP_TYPES[loop.type]
                   for loop_name, loop in unit.ctrl.loops.items()}
        source_types = dict(interface.inputs)
        source_types.update({f"{loop_name}.{port}": signal
                             for loop_name, cls in classes.items()
                             for port, signal in cls.outputs.items()})
        targets = {f"{loop_name}.{port}": signal
                   for loop_name, cls in classes.items()
                   for port, signal in cls.inputs.items()}
        descriptions[name] = {
            "unit": unit, "connections": {**defaults, **unit.ctrl.connections},
            "outputs": outputs, "sources": source_types, "targets": targets,
            "overrides": {}, "external": {}, "retained": set(), "policies": {},
            "probes": {},
        }

    used_sources: dict[str, set[str]] = {name: set() for name in plan.sources}
    for operation in plan.operations:
        if operation.kind == "set":
            continue
        unit_name, target = _split_control_path(
            operation.target, units, default=operation.scope or None,
        )
        data = descriptions[unit_name]
        if target not in data["targets"]:
            raise ConfigError(f"debug target {operation.target!r} is not a loop input")
        source_name, source = _split_control_path(operation.source, units, default=unit_name)
        if source_name != unit_name:
            raise ConfigError("debug connections cannot cross controller boundaries")
        external_name = source.removesuffix(".out") if source.endswith(".out") else ""
        if external_name in plan.sources:
            source = f"debug.{external_name}"
            signal_type = data["targets"][target]
            previous = data["external"].get(source)
            if previous is not None and previous != signal_type:
                raise ConfigError(f"debug source {external_name!r} is used with incompatible ports")
            data["external"][source] = signal_type
            used_sources[external_name].add(unit_name)
        elif source not in data["sources"]:
            raise ConfigError(f"debug source {operation.source!r} is unknown")
        if operation.kind == "disconnect":
            if external_name:
                raise ConfigError("a debug source cannot be disconnected from the original graph")
            if data["connections"].get(target) != source:
                raise ConfigError(
                    f"debug disconnect {operation.source} -> {operation.target} does not exist"
                )
            data["connections"].pop(target)
            data["overrides"][target] = None
            data["retained"].add(source)
            owner = source.partition(".")[0]
            if owner in unit.ctrl.loops and plan.state_policy != "continue":
                data["policies"][owner] = plan.state_policy
        else:
            if target in data["connections"]:
                raise ConfigError(
                    f"debug target {operation.target!r} is already connected; disconnect it first"
                )
            source_type = data["external"].get(source, data["sources"].get(source))
            if source_type is None or not source_type.compatible(data["targets"][target]):
                raise ConfigError(
                    f"debug connection {operation.source} -> {operation.target} has incompatible ports"
                )
            data["connections"][target] = source
            data["overrides"][target] = source

    probe_names: dict[str, tuple[str, ...]] = {}
    state_probes: dict[str, str] = {}
    for alias, written in plan.probes.items():
        if written.startswith("state."):
            state = written.removeprefix("state.")
            if not state:
                raise ConfigError(f"debug probe {alias!r}: state path is empty")
            state_probes[alias] = state
            continue
        unit_name, source = _split_control_path(written, units)
        data = descriptions[unit_name]
        external_name = source.removesuffix(".out") if source.endswith(".out") else ""
        if external_name in plan.sources:
            source = f"debug.{external_name}"
            if source not in data["external"]:
                raise ConfigError(
                    f"debug probe {alias!r}: source {external_name!r} is not connected"
                )
            used_sources[external_name].add(unit_name)
        resolved = data["connections"].get(source, source)
        signal_type = data["external"].get(resolved, data["sources"].get(resolved))
        if signal_type is None:
            raise ConfigError(f"debug probe {alias!r}: unknown source {written!r}")
        data["probes"][alias] = source
        suffixes = (".re", ".im", ".abs") if signal_type.complex_value else ("",)
        probe_names[alias] = tuple(f"{unit_name}.{alias}{suffix}" for suffix in suffixes)

    unused = [name for name, consumers in used_sources.items() if not consumers]
    if unused:
        raise ConfigError(f"debug sources are not connected or probed: {unused}")
    signal_cache = {}
    overlays = {}
    directory = Path(directory)
    for unit_name, data in descriptions.items():
        if not (data["overrides"] or data["probes"] or data["retained"]):
            continue
        sources = {}
        for local, signal_type in data["external"].items():
            external_name = local.partition(".")[2]
            written = plan.sources[external_name]
            source_kind = (str(written.get("type", "constant")).casefold()
                           if isinstance(written, Mapping) else "constant")
            if source_kind == "phasor" and not signal_type.complex_value:
                raise ConfigError(
                    f"debug phasor source {external_name!r} requires a complex target"
                )
            signal = signal_cache.get(external_name)
            if signal is None:
                try:
                    signal = _source_signal(
                        written, directory=directory,
                        start=p.simulation.initial.t, stop=p.simulation.t_end,
                        period=p.simulation.output.period,
                    )
                except (TypeError, ValueError) as exc:
                    raise ConfigError(f"debug source {external_name!r}: {exc}") from None
                signal_cache[external_name] = signal
            sources[local] = (signal_type, signal)
        overlays[unit_name] = ControlGraphOverlay(
            connections=data["overrides"], sources=sources,
            probes=data["probes"], retained=frozenset(data["retained"]),
            policies=data["policies"], initial_t=p.simulation.initial.t,
        )
    p = _install_overlays(p, overlays)
    adjusted = tuple(replace(change, params=_install_overlays(change.params, overlays)
                             if change.params is not None else None)
                     for change in changes)
    p.__dict__["changes"] = adjusted
    return PreparedDebug(p, canonical_operations, probe_names, state_probes, overrides)


def _json_safe(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, complex):
        return {"real": _json_safe(value.real), "imaginary": _json_safe(value.imag)}
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if is_dataclass(value):
        return {name: _json_safe(getattr(value, name))
                for name in value.__dataclass_fields__}
    if isinstance(value, Mapping):
        return {str(name): _json_safe(item) for name, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_safe(item) for item in value]
    return value


def _signal(data: Mapping[str, list[float]], name: str) -> list[float]:
    if name in data:
        return data[name]
    raise ConfigError(f"debug signal {name!r} is unknown; known: {sorted(data)}")


def _required(config: dict[str, Any], field: str, context: str) -> Any:
    if field not in config:
        raise ConfigError(f"{context} requires {field}")
    return config.pop(field)


def _analyses(plan: DebugPlan, simulation: Simulation,
              series: Mapping[str, list[float]]) -> dict[str, Any]:
    results = {}
    time = series["t"]
    for name, written in plan.analyses.items():
        if isinstance(written, str):
            config = {"type": written}
        elif written is None or isinstance(written, Mapping):
            config = dict(written or {})
        else:
            raise ConfigError(f"debug analysis {name!r} must be text or a mapping")
        kind = str(config.pop("type", name)).casefold()
        if kind == "operating_point":
            from .online_analysis import detect_operating_point
            try:
                result = detect_operating_point(simulation, **config)
            except TypeError as exc:
                raise ConfigError(f"debug analysis {name!r}: {exc}") from None
            results[name] = {"type": kind, **result.to_dict()}
            continue
        if kind == "small_signal":
            from .online_analysis import small_signal
            try:
                result = small_signal(simulation, **config)
            except TypeError as exc:
                raise ConfigError(f"debug analysis {name!r}: {exc}") from None
            results[name] = {
                "type": kind, "at": result.at, "period": result.period,
                "stability": result.stability, "periodic": result.periodic,
                "periodic_error": result.periodic_error,
                "coordinates": result.coordinates, "multipliers": result.multipliers,
                "evaluations": result.evaluations, "wall_time": result.wall_time,
                "diagnostics": result.diagnostics,
            }
            continue
        if kind == "dynamic":
            from .online_analysis import dynamic_performance
            response = _signal(series, _required(
                config, "response", f"debug analysis {name!r}",
            ))
            reference = config.pop("reference", None)
            if isinstance(reference, str):
                reference = _signal(series, reference)
            try:
                metrics = dynamic_performance(
                    time, response, reference=reference, **config,
                )
            except TypeError as exc:
                raise ConfigError(f"debug analysis {name!r}: {exc}") from None
            results[name] = {"type": kind, **metrics.to_dict()}
            continue
        if kind in {"frequency_response", "impedance", "loop_gain"}:
            from .offline_analysis import frequency_response, loop_gain_sweep
            context = f"debug analysis {name!r}"
            input_name = _required(config, "input", context)
            output_name = _required(config, "output", context)
            excitation = _signal(series, input_name)
            response = _signal(series, output_name)
            feedback_sign = config.pop("feedback_sign", None)
            if kind == "loop_gain":
                feedback_sign = -1.0 if feedback_sign is None else feedback_sign
            elif feedback_sign is not None:
                raise ConfigError(f"{context}: feedback_sign is only valid for loop_gain")
            frequencies = config.pop("frequencies", None)
            if frequencies is None:
                frequencies = (_required(config, "frequency", context),)
            elif "frequency" in config:
                raise ConfigError(
                    f"debug analysis {name!r}: use frequency or frequencies, not both"
                )
            elif isinstance(frequencies, (int, float)) and not isinstance(frequencies, bool):
                frequencies = (frequencies,)
            if isinstance(frequencies, (str, bytes)):
                raise ConfigError(f"{context}: frequencies must be numbers")
            try:
                selected = tuple(float(frequency) for frequency in frequencies)
            except (TypeError, ValueError):
                raise ConfigError(f"{context}: frequencies must be numbers") from None
            try:
                measurements = {
                    frequency: frequency_response(
                        time, excitation, response, frequency=frequency, **config,
                    ) for frequency in selected
                }
                if kind == "loop_gain":
                    from .offline_analysis import _signed_return_ratio
                    measurements = {
                        frequency: _signed_return_ratio(
                            measurement, feedback_sign, output_name, input_name,
                        )
                        for frequency, measurement in measurements.items()
                    }
            except (TypeError, ValueError) as exc:
                raise ConfigError(f"{context}: {exc}") from None
            if kind == "loop_gain":
                result = loop_gain_sweep(measurements).to_dict()
            else:
                result = (next(iter(measurements.values())).to_dict()
                          if len(measurements) == 1 else
                          {str(frequency): item.to_dict()
                           for frequency, item in measurements.items()})
            results[name] = {"type": kind, "result": result}
            continue
        raise ConfigError(f"debug analysis {name!r}: unsupported type {kind!r}")
    return results


def _checks(plan: DebugPlan, series: Mapping[str, list[float]]) -> tuple[dict[str, Any], bool]:
    results = {}
    passed = True
    metrics = {
        "final": lambda values: values[-1], "min": min, "max": max,
        "mean": lambda values: float(np.mean(values)),
        "rms": lambda values: float(np.sqrt(np.mean(np.square(values)))),
        "max_abs": lambda values: max(map(abs, values)),
    }
    for name, written in plan.checks.items():
        if not isinstance(written, Mapping):
            raise ConfigError(f"debug check {name!r} must be a mapping")
        config = dict(written)
        signal = config.pop("signal", name)
        metric = config.pop("metric", "final")
        comparison = config.pop("operator", config.pop("op", "<="))
        expected = config.pop("value", None)
        tolerance = config.pop("tolerance", 0.0)
        if config or metric not in metrics or comparison not in _OPERATORS:
            raise ConfigError(f"debug check {name!r} has unsupported fields or operation")
        if (isinstance(expected, bool) or not isinstance(expected, (int, float))
                or isinstance(tolerance, bool) or not isinstance(tolerance, (int, float))
                or tolerance < 0):
            raise ConfigError(f"debug check {name!r} needs numeric value and nonnegative tolerance")
        actual = metrics[metric](_signal(series, signal))
        limit = float(expected)
        good = (abs(actual - limit) <= tolerance if comparison == "==" else
                abs(actual - limit) > tolerance if comparison == "!=" else
                _OPERATORS[comparison](actual, limit + tolerance if comparison in ("<", "<=")
                                       else limit - tolerance))
        results[name] = {"signal": signal, "metric": metric, "actual": actual,
                         "operator": comparison, "expected": limit,
                         "tolerance": tolerance, "passed": bool(good)}
        passed &= bool(good)
    return results, passed


def _finding(kind: str, category: str, severity: str, subject: str, message: str, *,
             first_t: float | None = None, since_t: float | None = None,
             persists: bool | None = None, evidence: Mapping[str, Any] | None = None
             ) -> dict[str, Any]:
    """One normalized interpretation of facts already reported by the simulation."""
    finite = lambda value: (float(value) if value is not None
                            and math.isfinite(float(value)) else None)
    return {
        "id": f"{kind}:{subject}", "kind": kind, "category": category,
        "severity": severity, "subject": subject,
        "first_t": finite(first_t), "since_t": finite(since_t), "persists": persists,
        "message": message, "evidence": dict(evidence or {}),
    }


def _interpret_summary(summary: Mapping[str, Any], params: Params) -> list[dict[str, Any]]:
    """Interpret existing run facts without observing or changing the simulation."""
    findings: list[dict[str, Any]] = []
    t_start = summary.get("t_start")
    t_stop = summary.get("t_stop")

    for item in summary.get("initial_state_adjustments", ()):
        name = str(item.get("name", "unknown"))
        findings.append(_finding(
            "initial_state", "model", "warning", f"initial.{name}",
            f"initial state {name!r} started at {item.get('actual')!r} instead of "
            f"{item.get('requested')!r}", first_t=t_start, evidence=item,
        ))
    for note in summary.get("solver_notes", ()):
        findings.append(_finding(
            "solver_note", "numerics", "info", "simulation.solver", str(note),
        ))
    for problem in dict.fromkeys(summary.get("energy_problems", ())):
        subject, separator, message = str(problem).partition(": ")
        findings.append(_finding(
            "energy_check", "numerics", "info",
            subject if separator else "simulation.energy",
            message if separator else str(problem), evidence={"problem": problem},
        ))

    any_trip = False
    for unit, _cfg in _unit_items(params.units):
        prefix = f"{unit}."
        facts = {name[len(prefix):]: value for name, value in summary.items()
                 if name.startswith(prefix)}
        cause, trip_t = summary.get(prefix + "trip_cause"), summary.get(prefix + "trip_time")
        if cause:
            any_trip = True
            findings.append(_finding(
                "trip", "result", "error", f"{unit}.protection",
                f"{unit} tripped because of {cause}", first_t=trip_t, since_t=trip_t,
                persists=True, evidence={"cause": cause},
            ))
        for name, first_t in facts.items():
            if not name.endswith("_first_t") or first_t is None:
                continue
            subject = name.removesuffix("_first_t")
            fraction = facts.get(subject + "_fraction")
            limited = subject.endswith(("_limit", "_saturation")) and fraction is not None
            findings.append(_finding(
                "saturation" if limited else "protection_threshold", "result", "warning",
                f"{unit}.{subject}" if limited else f"{unit}.protection.{subject}",
                (f"{unit} limited {subject.replace('_', ' ')} during {float(fraction):.1%} "
                 "of recorded updates" if limited else
                 f"{unit} first crossed {subject.replace('_', ' ')} at "
                 f"t = {float(first_t):.6g} s"),
                first_t=first_t, evidence={"fraction": float(fraction)} if limited
                else {"criterion": subject},
            ))

    status = str(summary.get("status", "completed"))
    stop_reason = summary.get("stop_reason")
    if status in {"diverged", "failed"}:
        findings.append(_finding(
            status, "numerics", "error", "simulation",
            str(stop_reason or f"simulation {status}"), first_t=t_stop, since_t=t_stop,
            persists=True, evidence={"status": status},
        ))
    elif status == "timed_out" or (stop_reason and "RHS evaluation limit" in str(stop_reason)):
        findings.append(_finding(
            "run_limit", "numerics", "warning", "simulation", str(stop_reason or status),
            first_t=t_stop, since_t=t_stop, persists=True, evidence={"status": status},
        ))
    elif stop_reason and not any_trip:
        findings.append(_finding(
            "stopped", "numerics", "warning", "simulation", str(stop_reason),
            first_t=t_stop, since_t=t_stop, persists=True, evidence={"status": status},
        ))

    return findings


def _assess(findings: Iterable[Mapping[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Order findings and identify the first actionable one without copying its contents."""
    findings = [dict(item) for item in findings]
    findings.sort(key=lambda item: (
        _SEVERITY[item["severity"]],
        math.inf if item["first_t"] is None else item["first_t"], item["id"],
    ))
    primary = next((item for item in findings if item["severity"] != "info"), None)
    assessment = {
        "verdict": ("error" if any(item["severity"] == "error" for item in findings)
                    else "warning" if primary is not None else "clean"),
        "primary": None if primary is None else primary["id"],
        "related": [],
    }
    return findings, assessment


def _check_findings(checks: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Turn failed debug assertions into the same finding format as run facts."""
    return [_finding(
        "check", "result", "error", f"checks.{name}",
        f"debug check {name!r} failed: {check['actual']!r} "
        f"{check['operator']} {check['expected']!r}", evidence=check,
    ) for name, check in checks.items() if not check["passed"]]


def _cost(result: Any, series: Mapping[str, list[float]]) -> dict[str, Any]:
    """Objective run costs available through the existing simulation result."""
    start, stop = result.summary.get("t_start"), result.summary.get("t_stop")
    duration = (float(stop) - float(start) if start is not None and stop is not None else None)
    return {
        "wall_time": result.wall_time,
        "rhs_evaluations": result.n_rhs,
        "simulated_duration": duration,
        "recorded_samples": len(series["t"]),
    }


def _cli_diagnostics(findings: Iterable[Mapping[str, Any]], error: Mapping[str, Any] | None
                     ) -> list[dict[str, Any]]:
    """Build the transient common-CLI view; it is not persisted in ``report.json``."""
    messages = [{
        "severity": item["severity"], "code": item["kind"],
        "subject": item["subject"], "message": item["message"],
    } for item in findings if item["severity"] != "info"]
    if error is not None:
        messages.append({
            "severity": "error", "code": f"debug_{error['stage']}_error",
            "stage": error["stage"], "message": error["message"],
        })
    return messages


def _run_id(root: Path) -> str:
    prefix = datetime.now().strftime("%y%m%dT%H%M")
    used = {path.name for path in root.glob(prefix + "-*") if path.is_dir()}
    index = next(index for index in range(1000) if f"{prefix}-{index:03d}" not in used)
    return f"{prefix}-{index:03d}"


def _recording(plan: DebugPlan, p: Params) -> dict[str, Any]:
    """Validate and normalize one optional recording window."""
    if not plan.record:
        return {}
    config = dict(plan.record)
    allowed = {"start", "stop", "solver_steps", "snapshot", "control_updates",
               "source", "finding"}
    unknown = set(config) - allowed
    if unknown:
        raise ConfigError(f"debug @record has unknown fields {sorted(unknown)}")
    start = config.get("start", p.simulation.initial.t)
    stop = config.get("stop", p.simulation.t_end)
    for name, value in (("start", start), ("stop", stop)):
        if isinstance(value, bool) or not isinstance(value, (int, float)) \
                or not math.isfinite(value):
            raise ConfigError(f"debug @record {name} must be a finite number")
    start, stop = float(start), float(stop)
    if start < p.simulation.initial.t - TIME_EPS or stop > p.simulation.t_end + TIME_EPS:
        raise ConfigError("debug @record window must lie within the simulation interval")
    if stop <= start + TIME_EPS:
        raise ConfigError("debug @record stop must be later than start")
    for name in ("solver_steps", "snapshot", "control_updates"):
        value = config.get(name, True)
        if not isinstance(value, bool):
            raise ConfigError(f"debug @record {name} must be true or false")
        config[name] = value
    for name in ("source", "finding"):
        value = config.get(name)
        if value is not None and (not isinstance(value, str) or not value):
            raise ConfigError(f"debug @record {name} must be nonempty text")
    config.update(start=start, stop=stop)
    return config


def debug_root(config: str | Path, output: str | Path = DEFAULT_OUTPUT_DIRECTORY) -> Path:
    return Path(output) / Path(config).stem / "debug"


def debug_history(config: str | Path, output: str | Path = DEFAULT_OUTPUT_DIRECTORY) -> list[Path]:
    root = debug_root(config, output)
    return sorted((path for path in root.iterdir()
                   if path.is_dir() and _RUN_ID.fullmatch(path.name)), reverse=True
                  ) if root.is_dir() else []


def remove_debug_history(config: str | Path, runs: tuple[str, ...] = (), *,
                         output: str | Path = DEFAULT_OUTPUT_DIRECTORY, all_runs: bool = False) -> list[Path]:
    """Remove selected debug-run directories from one case's current output root."""
    history = {path.name: path for path in debug_history(config, output)}
    selected = tuple(history) if all_runs else runs
    missing = [run for run in selected if run not in history]
    if missing:
        raise ConfigError(f"unknown debug run IDs: {missing}")
    paths = [history[run] for run in selected]
    if any(path.is_symlink() for path in paths):
        raise ConfigError("debug history contains a symbolic-link run directory")
    for path in paths:
        shutil.rmtree(path)
    return paths


def _saved_run(run_dir: Path, config: Path | None = None) -> tuple[DebugPlan, dict[str, Any]]:
    """Read one saved run and reject a stale or mismatched model."""
    try:
        report = json.loads((run_dir / "report.json").read_text(encoding="utf-8"))
        plan = read_debug_plan(run_dir / "debug.pesdbg")
        model = Path(report["model"]["path"]).resolve()
        digest = report["model"]["sha256"]
    except (OSError, KeyError, TypeError, json.JSONDecodeError) as exc:
        raise ConfigError(f"cannot read debug run {run_dir}: {exc}") from None
    if config is not None and model != config.resolve():
        raise ConfigError(f"debug run model {model} does not match {config.resolve()}")
    try:
        current = hashlib.sha256(model.read_bytes()).hexdigest()
    except OSError as exc:
        raise ConfigError(f"cannot read debug run model {model}: {exc}") from None
    if current != digest:
        raise ConfigError("the simulation file changed after this debug run")
    return plan, report


def zoom_plan(run_dir: str | Path, p: Params, *, finding: str | None = None,
              before: float | None = None, after: float | None = None) -> DebugPlan:
    """Build a bounded accepted-step recording from one saved debug finding."""
    run_dir = Path(run_dir)
    plan, report = _saved_run(run_dir)
    findings = {item.get("id"): item for item in report.get("findings", ())
                if isinstance(item, Mapping) and isinstance(item.get("id"), str)}
    selected = finding or (report.get("assessment") or {}).get("primary")
    if selected is None:
        raise ConfigError("the debug run has no actionable finding to zoom")
    if selected not in findings:
        raise ConfigError(f"unknown finding {selected!r}; known: {sorted(findings)}")
    item = findings[selected]
    anchor = next((item.get(name) for name in ("first_t", "since_t")
                   if item.get(name) is not None), report.get("simulation", {}).get("t_stop"))
    if isinstance(anchor, bool) or not isinstance(anchor, (int, float)) \
            or not math.isfinite(anchor):
        raise ConfigError(f"finding {selected!r} has no finite time")
    period = float(p.simulation.output.period)
    default = 10.0 * period
    before = default if before is None else before
    after = default if after is None else after
    for name, value in (("before", before), ("after", after)):
        if isinstance(value, bool) or not isinstance(value, (int, float)) \
                or not math.isfinite(value) or value < 0.0:
            raise ConfigError(f"zoom {name} must be finite and nonnegative")
    t0, t1 = p.simulation.initial.t, p.simulation.t_end
    start = max(t0, t0 + math.floor((float(anchor) - before - t0) / period + 1e-9) * period)
    stop = min(t1, t0 + math.ceil((float(anchor) + after - t0) / period - 1e-9) * period)
    if stop <= start + TIME_EPS:
        raise ConfigError(f"zoom window around {selected!r} is empty")
    operation = DebugOperation("set", path="simulation.t_end", value=stop)
    return replace(
        plan,
        operations=(*plan.operations, operation),
        analyses={}, checks={},
        record={
            "start": start, "stop": stop, "solver_steps": True,
            "snapshot": True,
            "source": run_dir.name, "finding": selected,
        },
    )


@dataclass(frozen=True)
class LoopStage:
    """One declared loop-experiment channel in inside-out execution order."""

    unit: str
    loop: str
    channel: Any
    period: float
    inner: tuple[str, ...]
    reference_source: str
    response_source: str
    frame_source: str | None = None

    @property
    def name(self) -> str:
        return f"{self.unit}.{self.loop}.{self.channel.name}"


def loop_stages(simulation: Simulation, units: tuple[str, ...] = ()) -> tuple[LoopStage, ...]:
    """Return every declared experiment channel, innermost first in each control graph."""
    selected = units or tuple(simulation.units)
    unknown = set(selected) - set(simulation.units)
    if unknown:
        raise ConfigError(f"unknown loop-test units {sorted(unknown)}")
    stages = []
    for unit_name in selected:
        ctrl = simulation.units[unit_name].ctrl
        graph = getattr(ctrl, "graph", None)
        if graph is None:
            continue
        periods = getattr(ctrl, "periods", {})
        fallback = max((value for value in periods.values() if value),
                       default=simulation.p.simulation.output.period)
        inner = []
        for loop_name in reversed(graph.order):
            node = graph.nodes[loop_name]
            experiment = getattr(node, "experiment", None)
            if experiment is None:
                continue
            for channel in experiment.channels:
                target = f"{loop_name}.{channel.reference}"
                reference_source = graph.connections.get(target)
                if reference_source is None:
                    raise ConfigError(f"loop experiment {unit_name}.{target} has no reference source")
                response = f"{loop_name}.{channel.response}"
                response_source = (response if channel.response in node.outputs
                                   else graph.connections.get(response))
                if response_source is None:
                    raise ConfigError(f"loop experiment {unit_name}.{response} has no response source")
                frame_source = None
                if channel.frame is not None:
                    frame_source = graph.connections.get(f"{loop_name}.{channel.frame}")
                    if frame_source is None:
                        raise ConfigError(
                            f"loop experiment {unit_name}.{loop_name}.{channel.frame} has no source"
                        )
                stages.append(LoopStage(
                    unit_name, loop_name, channel, float(periods.get(loop_name) or fallback),
                    tuple(inner), reference_source, response_source, frame_source,
                ))
            inner.append(loop_name)
    return tuple(stages)


def _last_signal(data: Mapping[str, list[float]], name: str) -> complex | float:
    """Last finite scalar or complex value of one recorded debug alias."""
    if name in data:
        return next((float(value) for value in reversed(data[name])
                     if value is not None and math.isfinite(value)), math.nan)
    real, imaginary = data.get(name + ".re", ()), data.get(name + ".im", ())
    for re_value, im_value in zip(reversed(real), reversed(imaginary)):
        if all(value is not None and math.isfinite(value) for value in (re_value, im_value)):
            return complex(re_value, im_value)
    return math.nan


def _series(data: Mapping[str, list[float]], name: str) -> np.ndarray:
    if name in data:
        return np.asarray(data[name], dtype=float)
    return (np.asarray(data[name + ".re"], dtype=float)
            + 1j * np.asarray(data[name + ".im"], dtype=float))


def _parameters_at(p: Params, t: float) -> Params:
    current = p
    for change in p.changes:
        if change.t > t + TIME_EPS:
            break
        if change.params is not None:
            current = change.params
    return current


def _state_at(config: Path, p: Params, interface_text: str, plan: DebugPlan,
              at: float, *, timeout: float | None, max_rhs: int | None) -> dict[str, float]:
    """Run the saved overlay normally to one explicitly requested operating instant."""
    if at <= p.simulation.initial.t + TIME_EPS or at > p.simulation.t_end + TIME_EPS:
        raise ConfigError("loop-test --at must lie after the start and within the saved run")
    candidate = replace(
        plan,
        operations=(*plan.operations, DebugOperation("set", path="simulation.t_end", value=at)),
        analyses={}, checks={}, record={},
    )
    prepared = prepare_debug(p, candidate, directory=config.parent)
    simulation = validate_model(prepared.params, interface_text=interface_text)
    result = simulation.run(out_dir=None, name="debug-loop-workpoint",
                            timeout=timeout, max_rhs=max_rhs)
    if result.summary.get("status") != "completed":
        raise ConfigError(
            f"the run did not reach the requested operating instant: "
            f"{result.summary.get('stop_reason') or result.summary.get('status')}"
        )
    return result.final_states()


def _stage_probes(stage: LoopStage, graph: Any, *, prefix: str = "",
                  outputs: bool = False) -> dict[str, str]:
    probes = {
        prefix + "reference": f"{stage.unit}.{stage.loop}.{stage.channel.reference}",
        prefix + "response": f"{stage.unit}.{stage.response_source}",
    }
    if stage.frame_source is not None:
        probes[prefix + "frame"] = f"{stage.unit}.{stage.frame_source}"
    if outputs:
        probes.update({f"{prefix}output_{name}": f"{stage.unit}.{stage.loop}.{name}"
                       for name in graph.nodes[stage.loop].outputs})
    return probes


def _stage_data(data: Mapping[str, list[float]], prefix: str) -> dict[str, list[float]]:
    return {"t": data["t"], **{
        name.removeprefix(prefix): values
        for name, values in data.items() if name.startswith(prefix)
    }}


def _stage_plan(source: DebugPlan, stage: LoopStage, graph: Any,
                baseline: Mapping[str, list[float]], *, start: float, step_at: float,
                stop: float, amount: float) -> DebugPlan:
    target = f"{stage.unit}.{stage.loop}.{stage.channel.reference}"
    operations = [*source.operations, DebugOperation(
        "disconnect", source=f"{stage.unit}.{stage.reference_source}", target=target,
    )]
    sources = dict(source.sources)
    if stage.channel.coordinate == "phase":
        measured = complex(_last_signal(baseline, "reference"))
        time = np.asarray(baseline["t"], dtype=float)
        voltage = _series(baseline, "reference")
        finite = np.isfinite(time) & np.isfinite(voltage)
        time, voltage = time[finite], voltage[finite]
        if time.size < 2:
            raise ConfigError(f"loop experiment {stage.name} needs two finite input samples")
        phase = np.unwrap(np.angle(voltage))
        frequency = float(np.polyfit(time, phase, 1)[0] / math.tau)
        sources["StageStep"] = {
            "type": "phasor", "amplitude": abs(measured), "frequency": frequency,
            "phase": math.remainder(math.atan2(measured.imag, measured.real)
                                     - math.tau * frequency * time[-1], math.tau),
            "phase_step": amount, "time": step_at,
        }
        # A replayed input makes the tested loop independent of its plant. Keep its consumers on
        # their pre-test trajectories so the experiment cannot disturb the physical operating point.
        held = 0
        omega = float(_last_signal(baseline, "output_omega")) \
            if "output_omega" in baseline else 0.0
        for downstream, upstream in graph.connections.items():
            if not upstream.startswith(stage.loop + "."):
                continue
            port = upstream.partition(".")[2]
            alias = f"output_{port}"
            value = _last_signal(baseline, alias)
            source_name = f"StageHold{held}"
            held += 1
            signal_type = graph.nodes[stage.loop].outputs[port]
            sources[source_name] = (
                {"type": "ramp", "initial": float(value), "slope": omega,
                 "start": start, "stop": stop}
                if signal_type.unit == "rad" else float(value)
            )
            full_target = f"{stage.unit}.{downstream}"
            operations.extend((
                DebugOperation("disconnect", source=f"{stage.unit}.{upstream}",
                               target=full_target),
                DebugOperation("connect", source=f"{stage.unit}.{source_name}.out",
                               target=full_target),
            ))
    else:
        initial = float(_last_signal(baseline, "reference"))
        sources["StageStep"] = {
            "type": "step", "initial": initial, "final": initial + amount, "time": step_at,
        }
    operations.append(DebugOperation(
        "connect", source=f"{stage.unit}.StageStep.out", target=target,
    ))
    operations.append(DebugOperation("set", path="simulation.t_end", value=stop))
    return replace(
        source, operations=tuple(operations), sources=sources,
        probes={"reference": f"{stage.unit}.StageStep.out",
                "response": f"{stage.unit}.{stage.response_source}",
                **({"frame": f"{stage.unit}.{stage.frame_source}"}
                   if stage.frame_source is not None else {})},
        analyses={}, checks={},
        record={"start": start, "stop": stop, "solver_steps": False,
                "snapshot": True, "control_updates": True},
    )


def _stage_response(stage: LoopStage, data: Mapping[str, list[float]], step_at: float
                    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    time = np.asarray(data["t"], dtype=float)
    reference = _series(data, "reference")
    response = _series(data, "response")
    finite = np.isfinite(time) & np.isfinite(reference) & np.isfinite(response)
    if stage.channel.frame is not None:
        finite &= np.isfinite(_series(data, "frame"))
    time, reference, response = time[finite], reference[finite], response[finite]
    if stage.channel.coordinate in {"d", "q"}:
        response = response * np.exp(-1j * _series(data, "frame")[finite])
        response = response.real if stage.channel.coordinate == "d" else response.imag
    elif stage.channel.coordinate == "phase":
        reference = np.unwrap(np.angle(reference))
        response = np.unwrap(np.asarray(response, dtype=float))
        before = time < step_at - TIME_EPS
        if np.count_nonzero(before) < 2:
            raise ConfigError(f"loop experiment {stage.name} needs two pre-step phase samples")
        slope, intercept = np.polyfit(time[before], reference[before], 1)
        course = slope * time + intercept
        reference, response = reference - course, response - course
        reference += float(np.mean(response[before] - reference[before]))
        origin = float(np.mean(response[before]))
        reference, response = reference - origin, response - origin
    return time, np.asarray(reference, dtype=float), np.asarray(response, dtype=float)


def _stage_setting(stage: LoopStage, default: float,
                   overrides: Mapping[str, float]) -> float:
    """Resolve one criterion from its full stage name or unit/loop name."""
    return overrides.get(stage.name, overrides.get(f"{stage.unit}.{stage.loop}", default))


def _stage_metrics(stage: LoopStage, data: Mapping[str, list[float]], *, step_at: float,
                   hold: float, amount: float, overshoot: float,
                   settling_band: float) -> tuple[dict[str, Any] | None, list[str], float, bool]:
    """Evaluate one declared channel without assuming that every loop tracks its input directly."""
    from .online_analysis import dynamic_performance

    reasons: list[str] = []
    try:
        time, reference, response = _stage_response(stage, data, step_at)
    except ConfigError as exc:
        return None, [str(exc)], step_at, True
    step_index = int(np.argmin(np.abs(time - step_at))) if time.size else 0
    metric_step = float(time[step_index]) if time.size else step_at
    selected = time >= metric_step - TIME_EPS
    if not time.size or step_index == 0 or np.count_nonzero(selected) < 4:
        return None, ["the stage did not record finite samples around the step"], metric_step, True
    initial = float(response[step_index - 1])
    target = reference
    static_gain = None
    if stage.channel.behavior == "incremental":
        tail = response[time >= time[-1] - 0.25 * hold - TIME_EPS]
        final = float(np.median(tail)) if tail.size else float(response[-1])
        target = np.where(time < metric_step, initial, final)
        static_gain = (final - initial) / amount
        if abs(final - initial) <= max(1e-12, settling_band * abs(amount)):
            reasons.append("the response did not change materially after the reference step")
    try:
        measured = dynamic_performance(
            time, response, reference=target, step_time=metric_step, initial=initial,
            settling_tolerance=settling_band, settling_dwell=0.25 * hold,
        )
    except ValueError as exc:
        return None, [*reasons, str(exc)], metric_step, True
    metrics = measured.to_dict()
    if static_gain is not None:
        metrics["static_gain"] = static_gain
    if measured.overshoot_percent is not None and measured.overshoot_percent > overshoot:
        reasons.append(f"overshoot {measured.overshoot_percent:.6g}% exceeds {overshoot:.6g}%")
    unsettled = measured.settling_time is None
    if unsettled:
        reasons.append("the response did not settle for the required dwell")
    return metrics, reasons, metric_step, unsettled


def debug_loops(config: str | Path, p: Params, interface_text: str, run_dir: str | Path, *,
                units: tuple[str, ...] = (), stage_names: tuple[str, ...] = (),
                at: float | None = None, period: float | None = None, step: float = 0.1,
                periods: int = 40, overshoot: float = 25.0, settling_band: float = 0.02,
                stage_overshoot: Mapping[str, float] | None = None,
                stage_settling_band: Mapping[str, float] | None = None,
                skip_events: bool = False, timeout: float | None = None,
                max_rhs: int | None = None) -> tuple[Path, dict[str, Any]]:
    """Validate one operating point, then test declared loop channels from inside out."""
    config, run_dir = Path(config).resolve(), Path(run_dir)
    stage_overshoot = stage_overshoot or {}
    stage_settling_band = stage_settling_band or {}
    source, report = _saved_run(run_dir, config)
    if not math.isfinite(step) or step == 0.0:
        raise ConfigError("loop-test step must be finite and nonzero")
    if periods < 2:
        raise ConfigError("loop-test periods must be at least two")
    if not math.isfinite(overshoot) or overshoot < 0.0:
        raise ConfigError("loop-test overshoot must be finite and nonnegative")
    if not math.isfinite(settling_band) or not 0.0 < settling_band < 1.0:
        raise ConfigError("loop-test settling band must lie between zero and one")
    if period is not None and (not math.isfinite(period) or period <= 0.0):
        raise ConfigError("loop-test period must be finite and positive")
    for values, label, predicate in (
        (stage_overshoot, "overshoot", lambda value: value >= 0.0),
        (stage_settling_band, "settling band", lambda value: 0.0 < value < 1.0),
    ):
        if any(not math.isfinite(value) or not predicate(value) for value in values.values()):
            raise ConfigError(f"every stage {label} must be finite and valid")
    final = dict(report.get("simulation", {}).get("final_states") or {})
    if at is None:
        if not final:
            raise ConfigError("the saved debug run has no final state; rerun it before testing loops")
    else:
        final = _state_at(config, p, interface_text, source, at,
                          timeout=timeout, max_rhs=max_rhs)
    operating_t = float(final.pop("t"))
    probe_sim = validate_model(prepare_debug(p, replace(
        source, analyses={}, checks={}, record={}
    ), directory=config.parent).params, interface_text=interface_text)
    stages = loop_stages(probe_sim, units)
    if not stages:
        raise ConfigError("the selected controllers declare no loop experiments")
    available = {stage.name for stage in stages}
    if stages and (unknown := set(stage_overshoot) | set(stage_settling_band)):
        loop_names = {f"{stage.unit}.{stage.loop}" for stage in stages}
        unknown -= available | loop_names
        if unknown:
            raise ConfigError(f"unknown loop-test stages {sorted(unknown)}")
    if stage_names:
        selected = set(stage_names)
        unknown = selected - available
        if unknown:
            raise ConfigError(f"unknown loop-test stages {sorted(unknown)}")
        stages = tuple(stage for stage in stages if stage.name in selected)
    longest = max(stage.period for stage in stages)
    baseline_stop = operating_t + max(4.0 * longest, 2.0 * p.simulation.output.period)
    at_params = _parameters_at(p, operating_t).replace(**{
        "simulation.initial.t": operating_t,
        "simulation.initial.states": final,
        "simulation.t_end": baseline_stop,
    })
    policy = "omit_future" if skip_events else source.event_policy
    group_root = run_dir / "loops"
    group = group_root / _run_id(group_root)
    group.mkdir(parents=True, exist_ok=False)

    def finish(result: dict[str, Any]) -> tuple[Path, dict[str, Any]]:
        (group / "loops.json").write_text(
            json.dumps(_json_safe(result), indent=2) + "\n", encoding="utf-8",
        )
        return group, result

    baseline_probes = {}
    for index, stage in enumerate(stages, 1):
        graph = probe_sim.units[stage.unit].ctrl.graph
        baseline_probes.update(_stage_probes(
            stage, graph, prefix=f"stage_{index}_", outputs=True,
        ))
    baseline_plan = replace(
        source, event_policy=policy,
        operations=(*source.operations,
                    DebugOperation("set", path="simulation.t_end", value=baseline_stop)),
        probes=baseline_probes,
        analyses={"operating_point": {
            "type": "operating_point", **({"period": period} if period is not None else {}),
        }}, checks={},
        record={"start": operating_t, "stop": baseline_stop,
                "solver_steps": False, "snapshot": True, "control_updates": True},
    )
    _baseline_dir, baseline = execute_debug(
        config, at_params, interface_text, baseline_plan, plan_directory=config.parent,
        run_dir=group / "baseline", timeout=timeout, max_rhs=max_rhs,
    )
    if baseline["status"] != "passed":
        return finish({
            "schema": "peslite.debug.loops/v1", "run": str(run_dir.resolve()),
            "operating_point": None, "events": baseline.get("events", {}),
            "order": [stage.name for stage in stages], "stages": [], "verdict": "fail",
            "problem": baseline.get("error") or "the operating-point run failed",
        })
    workpoint = baseline.get("analyses", {}).get("operating_point", {})
    if not workpoint.get("valid", False):
        return finish({
            "schema": "peslite.debug.loops/v1", "run": str(run_dir.resolve()),
            "operating_point": workpoint, "events": baseline.get("events", {}),
            "order": [stage.name for stage in stages], "stages": [], "verdict": "invalid",
            "problem": "the selected operating point is not recurrent",
        })
    stage_initial = dict(baseline["simulation"]["final_states"])
    operating_t = float(stage_initial.pop("t"))
    records = []
    verdict = "pass"
    for index, stage in enumerate(stages, 1):
        graph = probe_sim.units[stage.unit].ctrl.graph
        data = _stage_data(baseline["data"], f"stage_{index}_")
        initial_reference = _last_signal(data, "reference")
        initial_response = _last_signal(data, "response")
        signal = graph.nodes[stage.loop].inputs[stage.channel.reference]
        scale = max(abs(initial_reference), abs(initial_response), signal.nominal or 0.0)
        amount = step if stage.channel.coordinate == "phase" or scale == 0.0 else step * scale
        if not math.isfinite(amount):
            raise ConfigError(f"loop experiment {stage.name} has no finite operating value")
        stage_limit = _stage_setting(stage, overshoot, stage_overshoot)
        stage_band = _stage_setting(stage, settling_band, stage_settling_band)
        attempts = []
        current_periods = periods
        for attempt in range(3):
            hold = current_periods * stage.period
            step_at = math.ceil((operating_t + hold) / stage.period - 1e-9) * stage.period
            stop = step_at + hold
            stage_params = _parameters_at(p, operating_t).replace(**{
                "simulation.initial.t": operating_t,
                "simulation.initial.states": stage_initial,
                "simulation.t_end": stop,
            })
            plan = replace(
                _stage_plan(source, stage, graph, data, start=operating_t,
                            step_at=step_at, stop=stop, amount=amount),
                event_policy=policy,
            )
            directory = group / (
                f"{index:02d}-{stage.loop}-{stage.channel.name}-{current_periods}-periods"
            )
            path, outcome = execute_debug(
                config, stage_params, interface_text, plan, plan_directory=config.parent,
                run_dir=directory, timeout=timeout, max_rhs=max_rhs,
            )
            metrics, reasons, metric_step, retry = None, [], step_at, False
            if outcome["status"] != "passed":
                reasons.append(
                    (outcome.get("error") or {}).get("message")
                    or outcome.get("simulation", {}).get("stop_reason") or outcome["status"]
                )
            else:
                metrics, reasons, metric_step, retry = _stage_metrics(
                    stage, outcome["data"], step_at=step_at, hold=hold, amount=amount,
                    overshoot=stage_limit, settling_band=stage_band,
                )
            attempts.append({"periods": current_periods, "directory": str(path.resolve()),
                             "verdict": "pass" if not reasons else "fail",
                             "reasons": reasons})
            if not reasons or not retry or attempt == 2:
                break
            current_periods *= 10
        stage_verdict = "pass" if not reasons else "fail"
        record = {
            "stage": index, "name": stage.name, "unit": stage.unit, "loop": stage.loop,
            "channel": stage.channel.name, "coordinate": stage.channel.coordinate,
            "closed_inner_loops": list(stage.inner), "step": amount,
            "behavior": stage.channel.behavior,
            "step_time": metric_step, "stop": stop, "events": outcome.get("events", {}),
            "criteria": {"periods": current_periods, "overshoot": stage_limit,
                         "settling_band": stage_band},
            "metrics": metrics, "attempts": attempts,
            "verdict": stage_verdict, "reasons": reasons,
            "directory": str(path.resolve()),
        }
        records.append(record)
        if reasons:
            verdict = "fail"
            break
    result = {
        "schema": "peslite.debug.loops/v1", "run": str(run_dir.resolve()),
        "operating_point": workpoint, "event_policy": policy,
        "criteria": {"step": step, "period": period, "periods": periods,
                     "overshoot": overshoot, "settling_band": settling_band,
                     "stage_overshoot": dict(stage_overshoot),
                     "stage_settling_band": dict(stage_settling_band)},
        "order": [stage.name for stage in stages], "stages": records,
        "verdict": verdict,
        "problem": next((item for item in records if item["verdict"] == "fail"), None),
    }
    return finish(result)


def _canonical_plan(plan: DebugPlan, config: Path, directory: Path) -> DebugPlan:
    """Make a saved plan independent of the location from which it was loaded."""
    sources = {}
    for name, written in plan.sources.items():
        if not isinstance(written, Mapping):
            sources[name] = written
            continue
        source = dict(written)
        if str(source.get("type", "constant")).casefold() == "csv":
            keys = [key for key in ("file", "path") if key in source]
            if len(keys) > 1:
                raise ConfigError("debug CSV source accepts file or path, not both")
            if keys:
                value = source[keys[0]]
                if not isinstance(value, str) or not value:
                    raise ConfigError("debug CSV source requires a nonempty path")
                path = Path(value).expanduser()
                if not path.is_absolute():
                    path = directory / path
                source[keys[0]] = str(path.resolve())
        sources[name] = source
    return replace(plan, model=str(config), sources=sources)


def _resolve_state_probes(simulation: Simulation, probes: Mapping[str, str]
                          ) -> dict[str, tuple[str, ...]]:
    """Resolve scalar and complex controller-state columns after ordinary assembly."""
    columns = set(simulation.state_names())
    resolved = {}
    for alias, state in probes.items():
        if state in columns:
            resolved[alias] = (state,)
        elif {f"{state}.re", f"{state}.im"} <= columns:
            resolved[alias] = (f"{state}.re", f"{state}.im")
        else:
            raise ConfigError(
                f"debug probe {alias!r}: unknown state {state!r}; known: {sorted(columns)}"
            )
    return resolved


def execute_debug(config: str | Path, p: Params, interface_text: str, plan: DebugPlan, *,
                  plan_directory: str | Path = ".", output: str | Path = DEFAULT_OUTPUT_DIRECTORY,
                  timeout: float | None = None, max_rhs: int | None = None,
                  run_dir: str | Path | None = None) -> tuple[Path, dict]:
    """Run one debug overlay and write its canonical plan and structured evidence."""
    config = Path(config).resolve()
    series = {"t": []}
    root = debug_root(config, output)
    run_dir = root / _run_id(root) if run_dir is None else Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=False)
    report = {
        "schema": "peslite.debug/v1", "version": __version__,
        "model": {"path": str(config), "sha256": None},
        "plan": {**_json_safe(plan), "parameter_overrides": {},
                 "effective_configuration": None},
        "limits": {"timeout": timeout, "max_rhs": max_rhs},
        "status": "running", "simulation": {}, "data": {}, "analyses": {},
        "metrics": {}, "checks": {}, "cost": {}, "findings": [], "assessment": None,
        "evidence": {"sample_count": 0, "signals": [],
                     "analyses": list(plan.analyses)},
        "record": {}, "events": {},
        "error": None,
    }
    stage = "configuration"
    try:
        report["model"]["sha256"] = hashlib.sha256(config.read_bytes()).hexdigest()
        canonical = _canonical_plan(plan, config, Path(plan_directory).resolve())
        plan_file = run_dir / "debug.pesdbg"
        plan_file.write_text(canonical.to_text(), encoding="utf-8")
        prepared = prepare_debug(p, canonical, directory=config.parent)
        canonical = replace(canonical, operations=prepared.operations)
        plan_file.write_text(canonical.to_text(), encoding="utf-8")
        report["plan"] = {
            **_json_safe(canonical),
            "parameter_overrides": prepared.parameter_overrides,
            "effective_configuration": to_dict(prepared.params, derived=True),
        }
        start = prepared.params.simulation.initial.t
        stop = prepared.params.simulation.t_end
        report["events"] = {
            "policy": canonical.event_policy,
            "within_run": [
                {"name": change.event, "t": change.t}
                for change in prepared.params.changes
                if start < change.t <= stop + TIME_EPS
            ],
        }

        stage = "assembly"
        simulation = validate_model(prepared.params, interface_text=interface_text)
        recording = _recording(canonical, prepared.params)
        control_units = ()
        if recording.get("control_updates"):
            names = {name.partition(".")[0] for name in prepared.watch}
            control_units = tuple(
                unit for name, unit in simulation.units.items()
                if name in names and not unit.continuous
            )
        trace = (StepTrace(recording["start"], recording["stop"],
                           tuple(simulation.system.model.state_labels()))
                 if recording.get("solver_steps") else None)
        snapshots: dict[float, dict[str, Any]] = {}
        state_probes = _resolve_state_probes(simulation, prepared.state_probes)
        probe_columns = {
            full: alias + full[full.rfind(f".{alias}") + len(alias) + 1:]
            for alias, names in prepared.probes.items() for full in names
        }
        series.update((public, []) for public in probe_columns.values())
        for alias, names in state_probes.items():
            suffixes = (".re", ".im", ".abs") if len(names) == 2 else ("",)
            series.update((alias + suffix, []) for suffix in suffixes)

        def observe(t, states, read_values, *, final, stop_reason):
            values = read_values()
            if not (series["t"] and math.isclose(
                    series["t"][-1], t, rel_tol=0.0, abs_tol=1e-15)):
                series["t"].append(float(t))
                for name, column in series.items():
                    if name != "t":
                        column.append(math.nan)
            for full, public in probe_columns.items():
                if full in values:
                    series[public][-1] = float(values[full])
            if states is None:
                return
            if recording and (abs(t - recording["start"]) <= TIME_EPS
                              or abs(t - recording["stop"]) <= TIME_EPS):
                snapshots[float(t)] = dict(states)
            for alias, names in state_probes.items():
                if len(names) == 1:
                    series[alias][-1] = float(states[names[0]])
                    continue
                real, imaginary = (float(states[name]) for name in names)
                series[f"{alias}.re"][-1] = real
                series[f"{alias}.im"][-1] = imaginary
                series[f"{alias}.abs"][-1] = math.hypot(real, imaginary)
            if not final and control_units:
                upcoming = [unit.bridge.next_control_time for unit in control_units
                            if unit.bridge.next_control_time > t + TIME_EPS]
                if upcoming:
                    next_update = min(upcoming)
                    if next_update <= recording["stop"] + TIME_EPS:
                        return next_update

        stage = "simulation"
        result = simulation.run(
            out_dir=None, observe=observe, times=None, observe_values=prepared.watch,
            name=config.stem, timeout=timeout, max_rhs=max_rhs,
            step_observer=trace,
        )
        report["simulation"] = {
            "status": result.summary.get("status", "completed"),
            "t_start": prepared.params.simulation.initial.t,
            "t_stop": result.summary.get("t_stop"), "wall_time": result.wall_time,
            "rhs_evaluations": result.n_rhs, "tripped": result.tripped,
            "stop_reason": result.summary.get("stop_reason") or None,
            "summary": result.summary, "final_states": result.final_states(),
        }
        report["data"] = series
        report["evidence"] = {
            "sample_count": len(series["t"]),
            "signals": sorted(name for name in series if name != "t"),
            "analyses": list(canonical.analyses),
        }
        report["cost"] = _cost(result, series)
        if recording:
            artifacts = {}
            if trace is not None:
                path = run_dir / "steps.csv"
                artifacts["steps"] = {"path": path.name, "rows": trace.write(path)}
            if recording["snapshot"]:
                match = next((t for t in snapshots
                              if abs(t - recording["stop"]) <= TIME_EPS), None)
                if match is None and snapshots:
                    match = max(snapshots)
                if match is not None:
                    path = run_dir / "snapshot.json"
                    snapshot = {"t": match, "states": snapshots[match]}
                    path.write_text(json.dumps(_json_safe(snapshot), indent=2) + "\n",
                                    encoding="utf-8")
                    artifacts["snapshot"] = {"path": path.name, "at": match}
            report["record"] = {**recording, "artifacts": artifacts}
        report["findings"], report["assessment"] = _assess(
            _interpret_summary(result.summary, prepared.params)
        )
        stage = "analysis"
        report["analyses"] = _analyses(canonical, simulation, series)
        stage = "checks"
        checks, passed = _checks(canonical, series)
        report["checks"] = checks
        report["metrics"] = {
            name: {"value": check["actual"], "signal": check["signal"],
                   "metric": check["metric"]}
            for name, check in checks.items()
        }
        report["findings"], report["assessment"] = _assess([
            *report["findings"], *_check_findings(checks),
        ])
        stopped = bool(result.summary.get("stop_reason"))
        report["status"] = "stopped" if stopped else "passed" if passed else "failed"
    except Exception as exc:
        report["status"] = "error"
        report["error"] = {"stage": stage, "type": type(exc).__name__, "message": str(exc)}
    finally:
        report["data"] = series
        report["evidence"].update({
            "sample_count": len(series["t"]),
            "signals": sorted(name for name in series if name != "t"),
        })
        report["diagnostics"] = _cli_diagnostics(report["findings"], report["error"])
        persisted = {name: value for name, value in report.items() if name != "diagnostics"}
        (run_dir / "report.json").write_text(
            json.dumps(_json_safe(persisted), indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    return run_dir, report


__all__ = [
    "DebugOperation", "DebugPlan", "LoopStage", "PreparedDebug", "StepTrace",
    "debug_history", "debug_loops", "debug_root", "execute_debug", "loop_stages",
    "parse_debug_text", "parse_operation", "prepare_debug", "read_debug_plan",
    "remove_debug_history", "zoom_plan",
]
