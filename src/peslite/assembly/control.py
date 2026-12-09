"""Control schemas, typed loop-graph assembly and registered controller profiles."""

from __future__ import annotations

import math
import numbers
from dataclasses import dataclass, field, fields, replace
from types import MappingProxyType, MethodType
from typing import Any, Callable, Mapping, Optional

import numpy as np

from ..components.pwm import PHASE_SHIFT_MODES, make_modulator
from ..control.blocks import OutputLimit
from ..control.controller import (ContinuousStartup, GraphController, Startup,
                                  VSCController)
from ..control import loops as builtin_loops
from ..control.loops import (
    ANGLE,
    DUTY_RATIO,
    ENABLE,
    FREQUENCY,
    HERTZ,
    I,
    I_AB,
    MODE,
    MODULATION,
    POWER,
    SI_CURRENT,
    SI_POWER,
    SI_VOLTAGE,
    V,
    V_AB,
    V_DQ,
    Loop,
    SignalType,
)
from ..defaults import (DEFAULT_ALGEBRAIC_ATOL, DEFAULT_ALGEBRAIC_MAX_ITERATIONS,
                        DEFAULT_ALGEBRAIC_RTOL)
from ..solver.model import (ConfigError, _compile_straight_line, _complex,
                            _component_plan, _dependency_plan, _parameter_type,
                            _real, gather, scatter)
from ..solver.signals import TableSignal
from .elements import unit_type


LOOP_TYPES: dict[str, type[Loop]] = {}
_LOOP_ROLES = (
    "pll", "sync", "current", "dc_voltage", "impedance", "admittance",
    "damping", "modulation",
)


def _equation_sample_evaluator(cls: type[Loop]):
    """Compile one direct sampled call from a loop's declared port order."""
    arguments = (["t"] if cls.time_input else []) + [
        f"inputs[{port!r}]" for port in cls.flow_inputs
    ]
    body = [f"result = loop.equation({', '.join(arguments)})"]
    body.extend(
        f"outputs[{name!r}] = result[{index}]"
        for index, name in enumerate(cls.outputs)
    )
    environment = {}
    _compile_straight_line(environment, f"<{cls.type} sampled loop>", (
        ("evaluate(loop, t, inputs, outputs)", body),
    ))
    return environment["evaluate"]


def _evaluate_mapping_sample(loop: Loop, t: float, inputs: Mapping[str, Any],
                             outputs: dict[str, Any]) -> None:
    outputs.update(loop.sample(t, inputs))


def register_loop_type(cls: type[Loop]) -> type[Loop]:
    """Register one concrete loop class at the control-assembly boundary."""
    name = cls.__dict__.get("type")
    if not isinstance(name, str) or not name:
        raise TypeError("a loop type needs a non-empty class attribute 'type'")
    if name in LOOP_TYPES:
        raise ValueError(f"loop type {name!r} is already registered")
    if any(registered.__name__ == cls.__name__ for registered in LOOP_TYPES.values()):
        raise ValueError(f"loop class name {cls.__name__!r} is already registered")
    declaration = getattr(cls, "Params", None)
    if "Params" not in cls.__dict__:
        declaration = type("Params", (declaration,), {
            "__module__": cls.__module__, "__qualname__": f"{cls.__qualname__}.Params",
        })
    if not any("period" in base.__dict__.get("__annotations__", {})
               for base in declaration.__mro__):
        declaration.__annotations__ = {
            "period": Optional[float], **declaration.__dict__.get("__annotations__", {}),
        }
        declaration.period = field(default=None, metadata={"runtime": False})
    params = _parameter_type(declaration, type_name=name)
    cls.Params = params
    if not {"type", "period"} <= set(params.__dataclass_fields__):
        raise TypeError(f"loop type {name!r}: Params must define type and period")
    if params.__dataclass_fields__["type"].default != name:
        raise TypeError(f"loop type {name!r}: Params.type must default to {name!r}")
    if cls.role is not None and cls.role not in _LOOP_ROLES:
        raise ValueError(f"loop type {name!r}: role {cls.role!r} is not one of {_LOOP_ROLES}")
    if cls.flow_inputs is None and cls.equation is not Loop.equation:
        cls.flow_inputs = tuple(cls.inputs)
    if cls.sample_into is not Loop.sample_into:
        cls.sample_evaluator = cls.sample_into
    elif cls.sample is not Loop.sample or cls.flow_inputs is None:
        cls.sample_evaluator = _evaluate_mapping_sample
    else:
        cls.sample_evaluator = _equation_sample_evaluator(cls)
    LOOP_TYPES[name] = cls
    return cls


def loop_type(name: str, where: str = "ctrl.loops") -> type[Loop]:
    """Return a registered loop class by internal type or public Python class name."""
    if isinstance(name, str):
        cls = LOOP_TYPES.get(name)
        if cls is not None:
            return cls
        cls = next((candidate for candidate in LOOP_TYPES.values()
                    if candidate.__name__ == name), None)
        if cls is not None:
            return cls
    known = sorted({*LOOP_TYPES, *(cls.__name__ for cls in LOOP_TYPES.values())})
    raise ConfigError(f"{where}: unknown loop {name!r}; known: {known}")


def loop_key_type(name: str, where: str = "ctrl.loops") -> type[Loop] | None:
    """Resolve ``ClassName`` or ``ClassName[label]``; return ``None`` for a node name."""
    class_name = name
    if "[" in name or "]" in name:
        if not name.endswith("]") or name.count("[") != 1 or name.count("]") != 1:
            raise ConfigError(f"{where}: malformed class-qualified loop name {name!r}")
        class_name, label = name[:-1].split("[", 1)
        if not class_name or not label:
            raise ConfigError(f"{where}: malformed class-qualified loop name {name!r}")
    try:
        cls = loop_type(class_name, where)
    except ConfigError:
        return None
    return cls if cls.__name__ == class_name else None


for _loop_class in sorted((
    candidate for candidate in vars(builtin_loops).values()
    if isinstance(candidate, type) and issubclass(candidate, Loop)
    and candidate is not Loop and "type" in candidate.__dict__
), key=lambda cls: cls.__name__):
    register_loop_type(_loop_class)


@dataclass(frozen=True)
class ControlInterface:
    """Typed directed ports at the boundary of a :class:`ControlGraph`.

    ``inputs`` are sources available to loop input ports. ``outputs`` are controller output ports,
    each driven by one loop output through ``ctrl.outputs``. Direction belongs to the mapping that
    contains a port; its value is the same :class:`SignalType` used by loop port declarations.
    ``optional_inputs`` are schema ports retained at runtime only when an active path uses them.
    ``optional_outputs`` are controller outputs that exist only when ``ctrl.outputs`` wires them.
    """

    inputs: Mapping[str, SignalType]
    outputs: Mapping[str, SignalType]
    optional_inputs: frozenset[str] = frozenset()
    optional_outputs: frozenset[str] = frozenset()

    def auxiliary_outputs(self, configured):
        """Configured outputs beyond the required waveform/control boundary."""
        return tuple(sorted(set(configured) - (self.outputs.keys() - self.optional_outputs)))


_RESERVED_CONTROL_OUTPUTS = frozenset({
    "d_abc", "log", "theta", "omega", "gates", "startup_complete", "commands",
})


# ------------------------------------------------------------------ the loop network

# kinds of input source
_HELD, _MEASURED, _CONSTANT, _REFERENCE = 0, 1, 2, 3


def _compiled_input_source(kind: int, key: Any, environment: dict[str, Any],
                           suffix: str) -> str:
    """Encode one input source for either generated control runner."""
    if kind == _HELD:
        return f"_values[{key!r}]"
    if kind == _MEASURED:
        return f"meas.{key}"
    if kind == _REFERENCE:
        return f"_references[{key!r}]"
    constant = f"_constant{suffix}_{len(environment)}"
    environment[constant] = key
    return constant


@dataclass(frozen=True)
class ControlGraphOverlay:
    """Construction-time connection, source and observation changes to one control graph."""

    connections: Mapping[str, str | None] = field(default_factory=dict)
    sources: Mapping[str, tuple[SignalType, Any]] = field(default_factory=dict)
    probes: Mapping[str, str] = field(default_factory=dict)
    retained: frozenset[str] = frozenset()
    policies: Mapping[str, str] = field(default_factory=dict)
    initial_t: float = 0.0


def _control_connections(defaults: Mapping[str, str], ctrl: Any) -> dict[str, str]:
    """Apply normal and optional construction-time connection changes through one merge."""
    result = {**defaults, **ctrl.connections}
    overlay = getattr(ctrl, "_control_overlay", None)
    if overlay is None:
        return result
    for target, source in overlay.connections.items():
        if source is None:
            result.pop(target, None)
        else:
            result[target] = source
    return result


def _reference_bindings(ctrl) -> Mapping:
    """Return optional time-varying bindings from a controller configuration."""
    return getattr(ctrl, "_reference_bindings", {})


class _ReferenceValues(dict):
    """Runtime reference mapping with the attribute access expected by profile validators."""

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name) from None


def _reference_values(references, *, attributes: bool = False) -> dict:
    values = ((item.name, getattr(references, item.name)) for item in fields(references))
    return _ReferenceValues(values) if attributes else dict(values)


CONTROL_INTERFACE = ControlInterface(
    inputs=MappingProxyType({
        "meas.u_g": V_AB,
        "meas.i_c": I_AB,
        "meas.u_dc": V,
        "references.id_ref_pu": I,
        "references.iq_ref_pu": I,
        "references.theta": ANGLE,
        "references.omega": FREQUENCY,
        "references.p_ref_pu": POWER,
        "references.q_ref_pu": POWER,
        "references.v_ref_pu": V,
        "references.vdc_ref_pu": V,
        "references.zero_v_pu": V_DQ,
    }),
    outputs=MappingProxyType({"u_dq": V_DQ, "theta": ANGLE, "omega": FREQUENCY}),
)

SAMPLED_VSC_INTERFACE = replace(
    CONTROL_INTERFACE,
    outputs=MappingProxyType({
        "d_a": DUTY_RATIO,
        "d_b": DUTY_RATIO,
        "d_c": DUTY_RATIO,
        "enable": ENABLE,
        "theta": ANGLE,
        "omega": FREQUENCY,
    }),
    optional_outputs=frozenset(("enable",)),
)


def _active_loop_names(classes: Mapping[str, type[Loop]], connections: Mapping[str, str],
                       sources: Any) -> set[str]:
    """Trace the loop instances that contribute to boundary sources."""
    active = set()
    pending = list(sources)
    while pending:
        owner = pending.pop().partition(".")[0]
        if owner not in classes or owner in active:
            continue
        active.add(owner)
        for port in classes[owner].inputs:
            target = f"{owner}.{port}"
            source = connections.get(target)
            if source is None:
                raise ConfigError(
                    f"ctrl.connections.{target}: missing or unknown source {source!r}"
                )
            pending.append(source)
    return active


def continuous_control(unit: Any) -> bool:
    """Whether an averaged unit's active control graph can run as one continuous ODE."""
    if unit.bridge.pwm_timed:
        return False
    ctrl = getattr(unit, "ctrl", None)
    if ctrl is None:
        return True
    profile = ctrl._profile
    if profile.wiring is None:
        return False
    interface = (profile.continuous_interface
                 if profile.continuous_interface is not None else profile.interface)
    connections, outputs = profile.wiring(unit, continuous=True)
    connections = _control_connections(connections, ctrl)
    outputs = {**outputs, **ctrl.outputs}
    required = {
        name for name in interface.outputs
        if name not in interface.optional_outputs or name in outputs
    }
    if not required <= outputs.keys():
        return False
    classes = {name: loop_type(params.type) for name, params in ctrl.loops.items()}
    overlay = getattr(ctrl, "_control_overlay", None)
    sources = list(outputs.values())
    if overlay is not None:
        sources.extend(overlay.probes.values())
        sources.extend(overlay.retained)
        if "tracking" in overlay.policies.values():
            return False
    active = _active_loop_names(classes, connections, sources)
    return all(classes[name].supports_continuous() for name in active)


class ControlGraph:
    """The active loops of ``cfg.ctrl.loops`` wired by typed ports and run by the control interrupt.

    Loop inputs are held outputs of other loops, the pu measurement (``meas.u_g``, ``.i_c``,
    ``.u_dc``) or the references (``references.<name>``); ``connections`` and ``outputs`` are the
    default wiring, which ``cfg.ctrl.connections`` and ``.outputs`` override. Loops run in signal
    order, every interrupt or every n-th interrupt according to their periods.

    Dependencies are traced backward from controller outputs before loop objects are constructed,
    so declarations outside the active graph use no runtime object. Retuned parameters are queued
    by :meth:`schedule` and take effect at the next update. Changed active loops are rebuilt from
    their new parameters and continue from their named states.
    """

    def __init__(self, cfg, startup, connections, outputs, *, interface=CONTROL_INTERFACE,
                 continuous: bool, reference_validator=None, partial_inputs=(),
                 cycle_iterations: int = DEFAULT_ALGEBRAIC_MAX_ITERATIONS,
                 cycle_atol: float = DEFAULT_ALGEBRAIC_ATOL,
                 cycle_rtol: float = DEFAULT_ALGEBRAIC_RTOL):
        self.cfg, self.startup = cfg, startup
        self._cycle_iterations = cycle_iterations
        self._cycle_atol = cycle_atol
        self._cycle_rtol = cycle_rtol
        self.interface = interface
        self._pending: list[Any] = []
        self.on_retune = None
        self.overlay = getattr(cfg.ctrl, "_control_overlay", None)
        self.default_connections = dict(connections)
        self.connections = _control_connections(connections, cfg.ctrl)
        self.outputs = {**outputs, **cfg.ctrl.outputs}
        self.nodes = {}
        self.periods = {}
        self.continuous = bool(continuous)
        self._T = None if self.continuous else _real(cfg.ctrl.period)
        self._t0 = _real(0.0 if cfg.ctrl.offset is None else cfg.ctrl.offset)
        self.values: dict[str, Any] = {}
        self._out_specs: dict[str, tuple] = {}
        self._limits: dict[str, tuple[str, OutputLimit]] = {}
        self.updated = set()
        refs = cfg.ctrl.references
        self.reference_bindings = dict(_reference_bindings(cfg.ctrl))
        self._overlay_bindings = {}
        self._reference_validator = reference_validator
        self.references = _reference_values(
            refs, attributes=self._reference_validator is not None,
        )
        self._reference_time = None
        declared_references = {
            path.partition(".")[2] for path in self.interface.inputs
            if path.startswith("references.")
        }
        if declared_references != set(self.references):
            raise RuntimeError("controller reference fields and input ports differ")
        classes = {}
        types = dict(self.interface.inputs)
        for name, loop in cfg.ctrl.loops.items():
            cls = LOOP_TYPES.get(loop.type)
            if cls is None:
                raise ConfigError(f"ctrl.loops.{name}: no loop type {loop.type!r} is registered")
            classes[name] = cls
            types.update({f"{name}.{port}": spec for port, spec in cls.outputs.items()})
        if self.overlay is not None:
            for name, (spec, signal) in self.overlay.sources.items():
                if name in types:
                    raise ConfigError(f"control overlay source {name!r} conflicts with a controller port")
                types[name] = spec
                self.references[name] = signal(self.overlay.initial_t)
                self._overlay_bindings[name] = signal
        self._bindings = (*self.reference_bindings.items(), *self._overlay_bindings.items())
        targets = {
            f"{name}.{port}": spec
            for name, cls in classes.items()
            for port, spec in cls.inputs.items()
        }
        unknown_connections = set(self.connections) - set(targets)
        if unknown_connections:
            raise ConfigError(
                f"ctrl.connections: unknown input ports {sorted(unknown_connections)}"
            )
        for target, source in self.connections.items():
            if source not in types:
                raise ConfigError(
                    f"ctrl.connections.{target}: missing or unknown source {source!r}"
                )
            if not types[source].compatible(targets[target]):
                raise ConfigError(
                    f"ctrl.connections.{target}: incompatible signal {source!r}: "
                    f"{types[source]} -> {targets[target]}"
                )
        additional = set(self.outputs) - set(self.interface.outputs)
        conflict = additional & _RESERVED_CONTROL_OUTPUTS
        if conflict:
            raise ConfigError(
                "ctrl.outputs: command names conflict with control lifecycle fields: "
                f"{sorted(conflict)}"
            )
        for port in additional:
            source = self.outputs[port]
            if source not in types:
                raise ConfigError(f"ctrl.outputs.{port}: missing or unknown source {source!r}")
            if types[source].complex_value:
                raise ConfigError(f"ctrl.outputs.{port}: an auxiliary register needs a scalar signal")
        if additional:
            self.interface = interface = replace(
                interface,
                outputs=MappingProxyType({**interface.outputs,
                                          **{port: types[self.outputs[port]] for port in additional}}),
                optional_outputs=interface.optional_outputs | additional,
            )
        pending_sources = []
        for port, spec in self.interface.outputs.items():
            source = self.outputs.get(port)
            if source is None and port in self.interface.optional_outputs:
                continue
            if source not in types or not types[source].compatible(spec):
                raise ConfigError(f"ctrl.outputs.{port}: missing or incompatible source {source!r}")
            pending_sources.append(source)
        probes = {}
        if self.overlay is not None:
            for alias, source in self.overlay.probes.items():
                source = self.connections.get(source, source)
                if source not in types:
                    raise ConfigError(f"control overlay probe {alias!r}: unknown source {source!r}")
                probes[alias] = source
            pending_sources.extend(probes.values())
            pending_sources.extend(self.overlay.retained)
        if interface.optional_outputs:
            retained = frozenset(port for port in interface.optional_outputs
                                 if port in self.outputs)
            self.interface = interface = replace(
                interface,
                outputs=MappingProxyType({name: spec for name, spec in interface.outputs.items()
                                          if name not in interface.optional_outputs
                                          or name in retained}),
                optional_outputs=retained,
            )
        active = _active_loop_names(classes, self.connections, pending_sources)
        self.connections = {
            target: source for target, source in self.connections.items()
            if target.partition(".")[0] in active
        }
        if interface.optional_inputs:
            used = set(self.connections.values()) | set(self.outputs.values())
            self.interface = ControlInterface(
                MappingProxyType({name: spec for name, spec in interface.inputs.items()
                                  if name not in interface.optional_inputs or name in used}),
                interface.outputs,
                interface.optional_inputs,
                interface.optional_outputs,
            )
        for name, loop in cfg.ctrl.loops.items():
            if name not in active:
                continue
            cls = classes[name]
            self.nodes[name] = node = cls(loop, cfg, startup)
            self._out_specs[name] = tuple((port, f"{name}.{port}", spec.complex_value)
                                          for port, spec in node.outputs.items())
            self.periods[name] = loop.period
            self._store(name, node.initial_outputs(), real=_real, complex=_complex)
        policies = {} if self.overlay is None else dict(self.overlay.policies)
        unknown_policies = set(policies) - set(self.nodes)
        if unknown_policies:
            raise ConfigError(
                f"control overlay state policy: inactive or unknown loops {sorted(unknown_policies)}"
            )
        invalid_policies = {
            name: policy for name, policy in policies.items()
            if policy not in {"continue", "freeze", "tracking"}
        }
        if invalid_policies:
            raise ConfigError(f"control overlay state policy: unsupported values {invalid_policies}")
        if self.continuous and "tracking" in policies.values():
            raise ConfigError("control overlay state policy 'tracking' requires sampled control")
        unsupported_tracking = [
            name for name, policy in policies.items()
            if policy == "tracking" and not callable(getattr(self.nodes[name], "track", None))
        ]
        if unsupported_tracking:
            raise ConfigError(
                "control overlay state policy 'tracking' is unsupported by loops "
                f"{unsupported_tracking}"
            )
        self._frozen = frozenset(
            name for name, policy in policies.items() if policy == "freeze"
        )
        self._tracking = frozenset(
            name for name, policy in policies.items() if policy == "tracking"
        )
        self.observation_names = tuple(
            f"{name}.{field}"
            for name, node in self.nodes.items()
            for field in node.observations
        )
        for name, node in self.nodes.items():
            declared, actual = set(node.observations), set(node.observe())
            if actual != declared:
                raise RuntimeError(
                    f"control loop {name}: declared observations {sorted(declared)} "
                    f"differ from returned observations {sorted(actual)}"
                )
        self._sample_inputs, self._sample_outputs = self._port_buffers()
        self._samples = {name: self._sample_method(name, node)
                         for name, node in self.nodes.items()}
        dependencies = {name: set() for name in self.nodes}
        for name, node in self.nodes.items():
            if name in self._frozen:
                continue
            for port, spec in node.inputs.items():
                target = f"{name}.{port}"
                source = self.connections[target]
                owner = source.partition(".")[0]
                if owner in self.nodes:
                    dependencies[name].add(owner)
        names = tuple(dependencies)
        positions = {name: index for index, name in enumerate(names)}
        numeric_dependencies = tuple(
            tuple(positions[dependency] for dependency in dependencies[name])
            for name in names
        )
        if not self.continuous:
            plan = _dependency_plan(numeric_dependencies)
            if plan.residual:
                raise ConfigError(
                    "ctrl.connections: instantaneous cycle in sampled control; "
                    "store one dependency's previous sample inside its owning loop"
                )
            self.order = [names[index] for index in plan.order]
            self._continuous_plan = tuple((name,) for name in self.order)
            self._continuous_cycles = frozenset()
        else:
            # A continuous control graph may contain algebraic feedback between loops.  Collapse
            # its strongly connected components now: acyclic components retain the ordinary
            # one-pass path, while only a genuinely cyclic component is iterated at RHS time.
            component_plan = tuple(
                tuple(names[index] for index in component)
                for component in _component_plan(numeric_dependencies)
            )
            self._continuous_plan = component_plan
            self._continuous_cycles = frozenset(
                group for group in component_plan
                if len(group) > 1 or group[0] in dependencies[group[0]]
            )
            self.order = [name for group in component_plan for name in group]
        # A host may name boundary inputs that change during repeated algebraic evaluations.
        # Compile the downstream graph slice once; the graph itself does not know their semantics.
        unknown_partial = set(partial_inputs) - set(self.interface.inputs)
        if unknown_partial:
            raise ConfigError(
                f"controller partial inputs are not boundary ports: {sorted(unknown_partial)}"
            )
        affected = set()
        for group in self._continuous_plan:
            sources = (self.connections[f"{name}.{port}"]
                       for name in group for port in self.nodes[name].inputs)
            if any(source in partial_inputs or source.partition(".")[0] in affected
                   for source in sources):
                affected.update(group)
        self.partial_nodes = frozenset(affected)
        self._rewire()
        self._prepare_probes(probes, types)
        if self.continuous:
            self._prepare_flow()
        self._every = (() if self.continuous else
                       tuple((name, int(self.period_stride(T, self._T)))
                             for name, T in self.periods.items()))
        self._every_interrupt = (None if self.continuous else
                                 frozenset(name for name, every in self._every)
                                 if all(every == 1 for _name, every in self._every) else None)
        self._due = self.due if not self._frozen else self._due_without_frozen
        self._sample_runner = (
            self._compile_sample_runner()
            if self._every_interrupt is not None and not (self._frozen or self._tracking)
            else None
        )
        angles = []
        for name, node in self.nodes.items():
            node_states = node.get_state()
            for port, spec in node.outputs.items():
                if spec.unit != "rad":
                    continue
                if port in node_states:
                    angles.append(f"{name}.{port}")
                angles.append(f"held.{self._state_port(f'{name}.{port}')}")
        self.angle_state_names = tuple(angles)

    @staticmethod
    def period_stride(period, interrupt_period):
        """Interrupt count per loop update; configuration validation requires an integer ratio."""
        return np.maximum(1.0, np.rint(period / interrupt_period))

    def _sample_method(self, name, node):
        if name not in self._tracking:
            return MethodType(type(node).sample_evaluator, node)

        def tracking_sample(t, inputs, outputs):
            tracked = node.track(inputs)
            if tracked is None:
                raise FloatingPointError(
                    f"control overlay tracking failed for loop {name!r} at t = {t}"
                )
            outputs.update(tracked)

        return tracking_sample

    def limit_output(self, name, port, limit):
        """Attach a controller-owned limit to one sampled loop output."""
        if self.continuous:
            raise RuntimeError("continuous control limits are observed, not applied")
        node = self.nodes.get(name)
        if node is None or port not in node.outputs:
            raise ConfigError(f"controller limit: unknown output {name}.{port}")
        self._limits[name] = (port, limit)
        sample = self._sample_method(name, node)

        def limited_sample(t, inputs, outputs):
            sample(t, inputs, outputs)
            outputs[port] = limit.sample(t, outputs[port])

        self._samples[name] = limited_sample

    def clear_limit(self, name):
        if self._limits.pop(name, None) is not None:
            self._samples[name] = self._sample_method(name, self.nodes[name])

    def _rewire(self):
        """Resolve loop inputs and graph outputs against the current references."""
        self._boundary_sources = {}
        for path, spec in self.interface.inputs.items():
            owner, _, port = path.partition(".")
            if owner == "meas":
                self._boundary_sources[path] = (_MEASURED, port)
            elif owner == "references":
                value = self.references[port]
                self._boundary_sources[path] = (
                    (_REFERENCE, port) if port in self.reference_bindings else
                    (_CONSTANT, _complex(value) if spec.complex_value else value)
                )
            else:  # ControlInterface is a package-owned declaration, not user input.
                raise RuntimeError(f"unknown controller input owner {owner!r}")
        for name in self._overlay_bindings:
            self._boundary_sources[name] = (_REFERENCE, name)
        self._wiring = {}
        for name, node in self.nodes.items():
            wiring = tuple((port,) + self._resolve(self.connections[f"{name}.{port}"]) for port in node.inputs)
            self._wiring[name] = wiring
        self._output_source = {port: self._resolve(source) for port, source in self.outputs.items()}

    def _prepare_probes(self, sources: Mapping[str, str],
                        types: Mapping[str, SignalType]) -> None:
        """Bind the resolved overlay probes and expose a stable scalar log schema."""
        probes = []
        names = []
        for alias, source in sources.items():
            complex_value = types[source].complex_value
            probes.append((alias, self._resolve(source), complex_value))
            names.extend((f"{alias}.re", f"{alias}.im", f"{alias}.abs")
                         if complex_value else (alias,))
        self._probes = tuple(probes)
        self.probe_names = tuple(names)

    def probe_values(self, meas) -> dict[str, float]:
        """Read scalar overlay probes from the already evaluated graph."""
        values = {}
        for alias, source, complex_value in self._probes:
            value = self._read(*source, meas)
            if complex_value:
                value = complex(value)
                values.update({f"{alias}.re": value.real, f"{alias}.im": value.imag,
                               f"{alias}.abs": abs(value)})
            else:
                values[alias] = float(value)
        return values

    def _port_buffers(self):
        """Fixed per-loop input buffers and output buffers holding the current values."""
        return ({name: {port: 0.0 for port in node.inputs} for name, node in self.nodes.items()},
                {name: {port: self.values[key] for port, key, _complex in self._out_specs[name]}
                 for name in self.nodes})

    def _prepare_flow(self):
        """Build the fixed buffers and runner for continuous loop-flow evaluations."""
        self._flow_inputs, self._flow_outputs = self._port_buffers()
        self._flow_derivatives = {
            name: dict(node.flow_state())
            for name, node in self.nodes.items()
        }
        self._flow_derivative_specs = {
            name: tuple((local, f"{name}.{local}") for local in flow)
            for name, flow in self._flow_derivatives.items()
        }
        self.flow_state_names = tuple(
            key for name in self.order for _local, key in self._flow_derivative_specs[name]
        )
        self._flow_derivative_index = {
            key: index for index, key in enumerate(self.flow_state_names)
        }
        self._flow_cycle_keys = {
            group: tuple(key for name in group for _port, key, _complex in self._out_specs[name])
            for group in self._continuous_cycles
        }
        steps = {}
        for name, node in self.nodes.items():
            evaluate, wiring = node.flow_into, self._wiring[name]
            if name in self._frozen:
                def freeze(_t, _inputs, _outputs, derivatives):
                    for state in derivatives:
                        derivatives[state] = 0.0
                evaluate, wiring = freeze, ()
            steps[name] = (
                name, evaluate, wiring, self._flow_inputs[name],
                self._flow_outputs[name], self._flow_derivatives[name],
                self._out_specs[name], self._flow_derivative_specs[name],
            )
        self._flow_plan = tuple(
            (group, self._flow_cycle_keys.get(group, ()), tuple(steps[name] for name in group))
            for group in self._continuous_plan
        )
        if self._continuous_cycles:
            self._flow_runner = self._partial_flow_runner = None
        else:
            self._flow_runner = self._compile_flow_runner(None)
            self._partial_flow_runner = (
                self._compile_flow_runner(self.partial_nodes)
                if self.partial_nodes else None
            )

    def _compile_flow_runner(self, selected):
        """Compile an acyclic fixed-wiring graph into one allocation-free Python call."""
        environment = {"_values": self.values, "_references": self.references}
        body = []
        index = 0
        for group, _keys, steps in self._flow_plan:
            name, evaluate, wiring, inputs, outputs, flow, out_specs, flow_specs = steps[0]
            if selected is not None and name not in selected:
                continue
            suffix = str(index)
            index += 1
            node = self.nodes[name]
            path_ports = None if name in self._frozen else node.flow_inputs
            derivative_bindings = (node.flow_derivative_bindings()
                                   if path_ports is not None else None)
            environment[f"_evaluate{suffix}"] = (
                evaluate if path_ports is None
                else node.flow_path if derivative_bindings is None else node.equation
            )
            environment[f"_inputs{suffix}"] = inputs
            environment[f"_outputs{suffix}"] = outputs
            environment[f"_flow{suffix}"] = flow
            sources = {}
            for port, kind, key in wiring:
                value = _compiled_input_source(kind, key, environment, suffix)
                sources[port] = value
                if path_ports is not None:
                    continue
                body.append(f"_inputs{suffix}[{port!r}] = {value}")
            if path_ports is None:
                body.append(
                    f"_evaluate{suffix}(t, _inputs{suffix}, _outputs{suffix}, _flow{suffix})"
                )
                body.extend(
                    f"_values[{key!r}] = _outputs{suffix}[{port!r}]"
                    for port, key, _complex_value in out_specs
                )
                body.extend(
                    f"derivatives[{self._flow_derivative_index[key]}] = "
                    f"_flow{suffix}[{local!r}]"
                    for local, key in flow_specs
                )
            else:
                result = f"_result{suffix}"
                arguments = (("t",) if node.time_input else ()) + tuple(
                    sources[port] for port in path_ports)
                body.append(f"{result} = _evaluate{suffix}(" + ", ".join(arguments) + ")")
                output_values = {port: f"{result}[{position}]"
                                 for position, (port, _key, _complex_value) in enumerate(out_specs)}
                offset = len(out_specs)
                flow_values = {local: f"{result}[{position}]"
                               for position, (local, _key) in enumerate(flow_specs, start=offset)}
                if derivative_bindings is not None:
                    for position, (local, _key) in enumerate(flow_specs):
                        owner, attribute, item = derivative_bindings[local]
                        block = f"_block{suffix}_{position}"
                        environment[block] = owner
                        flow_values[local] = (f"{block}.{attribute}" if item is None
                                              else f"{block}.{attribute}[{item}]")
                for port, key, _complex_value in out_specs:
                    body.append(f"_values[{key!r}] = {output_values[port]}")
                for local, key in flow_specs:
                    body.append(
                        f"derivatives[{self._flow_derivative_index[key]}] = "
                        f"{flow_values[local]}"
                    )
        _compile_straight_line(environment, "<peslite continuous control>", (
            ("run(t, meas, derivatives)", body),
        ))
        return environment["run"]

    def _compile_sample_runner(self):
        """Compile an all-rates-aligned sampled graph into one allocation-free call."""
        environment = {
            "_values": self.values,
            "_samples": self._samples,
            "_inputs": self._sample_inputs,
            "_outputs": self._sample_outputs,
            "_store": self._store,
            "_references": self.references,
        }
        body = []
        for index, name in enumerate(self.order):
            inputs = f"_inputs[{name!r}]"
            for port, kind, key in self._wiring[name]:
                value = _compiled_input_source(kind, key, environment, str(index))
                body.append(f"{inputs}[{port!r}] = {value}")
            outputs = f"_outputs[{name!r}]"
            body.append(f"_samples[{name!r}](t, {inputs}, {outputs})")
            body.append(f"_store({name!r}, {outputs})")
        _compile_straight_line(environment, "<peslite sampled control>", (
            ("run(t, meas)", body),
        ))
        return environment["run"]

    def schedule(self, cfg):
        """Queue unit parameters to take effect at the next control update."""
        self._pending.append(cfg)

    def _apply_pending(self):
        """Apply queued references and rebuild loops whose parameters changed."""
        while self._pending:
            cfg = self._pending.pop(0)
            ctrl = cfg.ctrl
            bindings = _reference_bindings(ctrl)
            if (ctrl.references != self.cfg.ctrl.references
                    or bindings != _reference_bindings(self.cfg.ctrl)):
                self.reference_bindings = dict(bindings)
                self.references = _reference_values(
                    ctrl.references, attributes=self._reference_validator is not None,
                )
                for name, signal in self._overlay_bindings.items():
                    self.references[name] = signal(self.overlay.initial_t)
                self._bindings = (*self.reference_bindings.items(),
                                  *self._overlay_bindings.items())
                self._reference_time = None
                self._rewire()
                if self.continuous:
                    self._prepare_flow()
                elif self._every_interrupt is not None:
                    self._sample_runner = self._compile_sample_runner()
            changed = [name for name in self.nodes
                       if ctrl.loops[name] != self.cfg.ctrl.loops[name]]
            self.cfg = cfg
            for name in changed:
                self._retune(name)

    def _retune(self, name):
        """Rebuild one loop and continue from the old instance's state."""
        old = self.nodes[name]
        params = self.cfg.ctrl.loops[name]
        fresh = LOOP_TYPES[params.type](params, self.cfg, self.startup)
        if self.continuous:
            old_schema = set(old.flow_state())
            new_schema = set(fresh.flow_state())
            if new_schema != old_schema:
                raise ConfigError(
                    f"ctrl.loops.{name}: a set event cannot change continuous states "
                    f"from {sorted(old_schema)} to {sorted(new_schema)}"
                )
        try:
            fresh.set_state(old.get_state())
        except (KeyError, ValueError) as exc:
            raise ConfigError(
                f"ctrl.loops.{name}: with the parameters of a set event it has other "
                f"states than before ({exc}), so it cannot continue from them") from None
        fresh.retuned(old)
        self.nodes[name] = fresh
        self._samples[name] = self._sample_method(name, fresh)
        if self.continuous:
            self._prepare_flow()
        if self.on_retune is not None:
            self.on_retune(name)

    def _resolve(self, source):
        if source in self._boundary_sources:
            return self._boundary_sources[source]
        return _HELD, source

    def _read(self, kind, key, meas):
        if kind == _HELD:
            return self.values[key]
        if kind == _MEASURED:
            return getattr(meas, key)
        if kind == _REFERENCE:
            return self.references[key]
        return key

    def read(self, source, measurement):
        """Read one graph source through the same resolved boundary as a connected port."""
        return self._read(*self._resolve(source), measurement)

    def _update_references(self, t: float) -> None:
        """Evaluate every time-varying reference once at this graph boundary."""
        if self._reference_time == t:
            return
        for name, signal in self._bindings:
            try:
                value = signal(t)
            except (ArithmeticError, ValueError) as exc:
                raise FloatingPointError(
                    f"controller reference {name!r} failed at t = {t}: {exc}"
                ) from None
            finite = (math.isfinite(value.real) and math.isfinite(value.imag)
                      if isinstance(value, complex) else math.isfinite(value))
            if not finite:
                raise FloatingPointError(
                    f"controller reference {name!r} returned a non-finite value at t = {t}"
                )
            self.references[name] = value
        if self._reference_validator is not None:
            try:
                self._reference_validator(self.references, "controller references")
            except ConfigError as exc:
                raise FloatingPointError(
                    f"controller reference validation failed at t = {t}: {exc}"
                ) from None
        self._reference_time = t

    def _gather(self, wiring, meas):
        values = self.values  # _read, inlined: this runs at every loop update
        out = {}
        for port, kind, key in wiring:
            if kind == _HELD:
                out[port] = values[key]
            elif kind == _MEASURED:
                out[port] = getattr(meas, key)
            elif kind == _REFERENCE:
                out[port] = self.references[key]
            else:
                out[port] = key
        return out

    def _store(self, name, outputs, *, real=float, complex=complex):
        specs = self._out_specs[name]
        values = self.values
        isfinite = math.isfinite
        for port, key, complex_value in specs:
            value = outputs[port]
            if complex_value:
                value = complex(value)
                finite = isfinite(value.real) and isfinite(value.imag)
            else:
                value = real(value)
                finite = isfinite(value)
            if not finite:
                raise FloatingPointError(f"control loop {name}.{port} returned a non-finite value")
            values[key] = value

    def due(self, t):
        """Return the loops that run at the control interrupt at ``t``."""
        if self.continuous:
            raise RuntimeError("a continuous control graph has no interrupt grid")
        if self._every_interrupt is not None:
            return self._every_interrupt
        k = int(round((t - self._t0) / self._T))
        return {name for name, every in self._every if k % every == 0}

    def _due_without_frozen(self, t):
        return self.due(t) - self._frozen

    # ------------------------------------------------------------ running
    def track(self, meas):
        """Pre-synchronise every loop that supports ``track(inputs)``."""
        if self._bindings:
            self._update_references(meas.t)
        done = set()
        for name in self.order:
            track = getattr(self.nodes[name], "track", None)
            out = track(self._gather(self._wiring[name], meas)) if track is not None else None
            if out is not None:
                self._store(name, out)
                done.add(name)
        return done

    def reset_integrators(self):
        """Clear every loop's explicitly declared error integrator."""
        for node in self.nodes.values():
            node.reset_integrator()

    def sample(self, t, meas, finalize=None):
        """Run the loops due at ``t`` on the pu measurement ``meas``; return their names.

        ``finalize(t, meas, updated)`` runs after the due loops.
        """
        if self._pending:
            self._apply_pending()
        if self._bindings:
            self._update_references(t)
        if self._sample_runner is not None:
            self._sample_runner(t, meas)
            self.updated = updated = self._every_interrupt
            if finalize is not None:
                finalize(t, meas, updated)
            return updated
        self.updated = updated = set()
        due = self._due(t)
        if not due:
            return updated
        samples, wiring = self._samples, self._wiring
        values = self.values
        for name in self.order:
            if name not in due:
                continue
            inputs = self._sample_inputs[name]
            for port, kind, key in wiring[name]:
                if kind == _HELD:
                    inputs[port] = values[key]
                elif kind == _MEASURED:
                    inputs[port] = getattr(meas, key)
                elif kind == _REFERENCE:
                    inputs[port] = self.references[key]
                else:
                    inputs[port] = key
            outputs = self._sample_outputs[name]
            samples[name](t, inputs, outputs)
            self._store(name, outputs)
            updated.add(name)
        if finalize is not None:
            finalize(t, meas, updated)
        return updated

    def flow(self, t, meas, only=None, derivatives=None):
        """Evaluate continuous loops and return their named state derivatives.

        Acyclic components run once.  A strongly connected component is solved by warm-started
        Gauss--Seidel iteration over its typed scalar/complex outputs.  Consequently an ordinary
        controller pays no algebraic-iteration overhead, while custom continuous loops may use
        direct feedback without placing a delay in either loop.
        """
        if self._pending:
            self._apply_pending()
        if self._bindings:
            self._update_references(t)
        named = derivatives is None
        if derivatives is None:
            derivatives = [0.0] * len(self.flow_state_names)
        if self._flow_runner is not None:
            if only is None:
                self._flow_runner(t, meas, derivatives)
                return dict(zip(self.flow_state_names, derivatives)) if named else derivatives
            if only == self.partial_nodes and self._partial_flow_runner is not None:
                self._partial_flow_runner(t, meas, derivatives)
                return dict(zip(self.flow_state_names, derivatives)) if named else derivatives
        values = self.values
        for group, keys, steps in self._flow_plan:
            if only is not None and not any(name in only for name in group):
                continue
            # An acyclic component has no feedback keys, so its first pass has converged.
            previous = tuple(values[key] for key in keys)
            for _iteration in range(self._cycle_iterations):
                for (_name, evaluate, wiring, inputs, outputs, flow,
                     out_specs, flow_specs) in steps:
                    for port, kind, key in wiring:
                        if kind == _HELD:
                            inputs[port] = values[key]
                        elif kind == _MEASURED:
                            inputs[port] = getattr(meas, key)
                        elif kind == _REFERENCE:
                            inputs[port] = self.references[key]
                        else:
                            inputs[port] = key
                    evaluate(t, inputs, outputs, flow)
                    for port, key, _complex_value in out_specs:
                        values[key] = outputs[port]
                    for local, key in flow_specs:
                        derivatives[self._flow_derivative_index[key]] = flow[local]
                current = tuple(values[key] for key in keys)
                if all(abs(new - old) <= self._cycle_atol + self._cycle_rtol * max(1.0, abs(new), abs(old))
                       for new, old in zip(current, previous)):
                    break
                previous = current
            else:
                raise FloatingPointError(
                    "continuous control algebraic loop did not converge after "
                    f"{self._cycle_iterations} iterations: "
                    + ", ".join(group)
                )
        return dict(zip(self.flow_state_names, derivatives)) if named else derivatives

    def output(self, port, meas):
        """Return the graph output ``port`` (``u_dq``, ``theta`` or ``omega``)."""
        return self._read(*self._output_source[port], meas)

    def observations(self):
        """Return loop diagnostics without turning them into held graph signals."""
        return {
            f"{name}.{field}": value
            for name, node in self.nodes.items()
            for field, value in node.observe().items()
        }
    def summary(self):
        """Return the nonempty summaries supplied by active loops."""
        result = {}
        for name, node in self.nodes.items():
            if summary := node.summary():
                result[name] = summary
        return result

    def describe(self):
        return {"loops": {n: {"period": self.periods[n]}
                          for n in self.order}, "connections": dict(self.connections), "outputs": dict(self.outputs)}

    # ------------------------------------------------------------ states
    def overwritten_state_names(self, period, *, reads=None):
        """Held values overwritten before every possible read during this map.

        Aligned integer-rate consumers run after their producers whenever they are due.
        Host reads are ``(source, positive_integer_stride)`` pairs after graph updates;
        other strides denote a read before updates or at an unknown rate. Boundary outputs
        stay conservative without a host declaration. The producer must update within the
        map, including for an otherwise unused output's own final state.
        No numerical zero test or operating-point-dependent classification is used.
        """
        if self.continuous or self._pending:
            return frozenset()
        strides = dict(self._every)
        consumers = [(source, strides[target.partition(".")[0]])
                     for target, source in self.connections.items()]
        consumers.extend(((source, None) for source in self.outputs.values())
                         if reads is None else reads)
        retained = {
            source for source, stride in consumers
            if source in self.values
            and (not isinstance(stride, numbers.Integral) or isinstance(stride, bool)
                 or stride <= 0 or stride % strides[source.partition(".")[0]] != 0)
        }
        return frozenset(
            f"held.{self._state_port(source)}"
            for name in self.order if period >= self.periods[name]
            for _port, source, _complex in self._out_specs[name]
            if source not in retained
        )

    def get_state(self):
        state = gather(self.nodes)
        state.update({f"held.{self._state_port(k)}": v for k, v in self.values.items()})
        return state

    @property
    def discrete_state_names(self):
        return tuple(
            f"{name}.{local}"
            for name, node in self.nodes.items()
            for local in getattr(node, "discrete_state_names", ())
        )

    @property
    def linearization_state_names(self):
        selected = []
        for name, node in self.nodes.items():
            declared = getattr(node, "linearization_state_names", None)
            selected.extend(
                f"{name}.{local}"
                for local in (node.get_state() if declared is None else declared)
            )
        selected.extend(f"held.{self._state_port(key)}" for key in self.values)
        return tuple(selected)

    def periodic_state(self, values):
        result = dict(values)
        for name, node in self.nodes.items():
            project = getattr(node, "periodic_state", None)
            if project is None:
                continue
            prefix = name + "."
            local = {key[len(prefix):]: value for key, value in result.items()
                     if key.startswith(prefix)}
            for key in tuple(result):
                if key.startswith(prefix):
                    result.pop(key)
            result.update({prefix + key: value for key, value in project(local).items()})
        return result

    def set_state(self, values):
        unknown = set(values) - set(self.get_state())
        if unknown:
            raise KeyError(f"unknown control states {sorted(unknown)}; electrical held outputs and converted states use _pu")
        state_ports = {self._state_port(k): k for k in self.values}
        rest = {}
        for key, value in values.items():
            if key.startswith("held."):
                self.values[state_ports[key[5:]]] = value
            else:
                rest[key] = value
        scatter(self.nodes, rest)
        # held outputs that follow the loaded states, unless given themselves
        for name, node in self.nodes.items():
            if node.outputs_from_state:
                for port, value in node.initial_outputs().items():
                    if f"held.{self._state_port(name + '.' + port)}" not in values:
                        self.values[f"{name}.{port}"] = value

    def _state_port(self, key):
        name, port = key.split(".", 1)
        return key + "_pu" if self.nodes[name].outputs[port].unit.startswith("pu_") else key


def _converter_interface(references: Mapping[str, SignalType],
                         outputs: Mapping[str, SignalType] | None = None, *,
                         regulated: bool = False) -> ControlInterface:
    """Build the shared measurement, reference and output boundary of a DC converter."""
    optional = ("meas.power", "meas.duty_feedforward") if regulated else ("meas.power",)
    return ControlInterface(
        inputs=MappingProxyType({
            "meas.current": SI_CURRENT, "meas.voltage": SI_VOLTAGE, "meas.vin": SI_VOLTAGE,
            "meas.power": SI_POWER, **({"meas.duty_feedforward": DUTY_RATIO} if regulated else {}),
            **{f"references.{name}": signal for name, signal in references.items()},
        }),
        outputs=MappingProxyType({**({"duty": DUTY_RATIO} if outputs is None else outputs),
                                  **({"enable": ENABLE} if regulated else {})}),
        optional_inputs=frozenset(optional),
        optional_outputs=frozenset(("enable",) if regulated else ()),
    )


class ReferenceParams:
    """VSC controller references in the unit's per-unit bases."""

    id_ref_pu: float = field(default=0.0, metadata={"quantity": "current"})
    iq_ref_pu: float = field(default=0.0, metadata={"quantity": "current"})
    p_ref_pu: float = field(default=0.0, metadata={"quantity": "power"})
    q_ref_pu: float = field(default=0.0, metadata={"quantity": "power"})
    v_ref_pu: float = field(default=1.0, metadata={"quantity": "voltage"})
    vdc_ref_pu: float = field(default=1.0, metadata={"quantity": "dc_voltage"})
    theta: float = 0.0
    omega: Optional[float] = None
    zero_v_pu: float = field(default=0.0, metadata={"quantity": "voltage"})


class ScalarVoltageReferenceParams:
    """Output-voltage reference in volts for scalar converter control."""

    voltage: float


class ScalarCurrentReferenceParams:
    """Inductor-current reference in amperes for scalar converter control."""

    current: float


class ResonantReferenceParams:
    """Fundamental commands and an optional signed port-power reference (W)."""

    modulation: float
    frequency: float
    phase: float = 0.0
    power: float = 0.0


class DutyReferenceParams:
    """Open-loop duty-ratio command in [0, 1]."""

    duty: float


class PhaseShiftReferenceParams:
    """Square-wave width, frequency, phase, power and pulse-mode references."""

    width: float
    frequency: float
    phase: float = 0.0
    power: float = 0.0
    mode: int = 0


@dataclass(frozen=True)
class ReferenceBinding:
    """One controller-reference binding with its ordinary SI/pu conversion."""

    name: str
    signal: TableSignal
    input_name: str
    scale: float = 1.0
    integer: bool = False

    def __call__(self, t: float) -> float | int:
        return self._cast(self.scale * self.signal(t))

    def bounds(self, start: float, stop: float) -> tuple[float | int, float | int]:
        low, high = sorted(self.scale * value for value in self.signal.bounds(start, stop))
        return self._cast(low), self._cast(high)

    def _cast(self, value: float) -> float | int:
        return int(round(value)) if self.integer else value


@dataclass(frozen=True)
class ControlTypeSpec:
    """Configuration and assembly policy selected by one ``ctrl.type`` value."""

    name: str
    references: type | None = None
    interface: Any = None
    continuous_interface: Any = None
    wiring: Callable[..., Any] | None = None
    log_sources: Mapping[str, str] | None = None
    grid_following: Optional[bool] = None
    default_bridge: str | None = None
    controller_factory: Callable[..., Any] | None = None
    reference_validator: Callable[[Any, str], None] | None = None
    options: type | None = None
    requires_loops: bool = True
    supported_models: frozenset[str] | None = None
    validator: Callable[[Any, str], None] | None = None
    modulator: str | None = None
    default_loops: Mapping[str, str] = field(default_factory=dict)
    grid_frequency_reference: str | None = None
    dc_voltage_reference: str | None = None


def validate_scalar_voltage_references(references: Any, where: str) -> None:
    if not math.isfinite(references.voltage) or references.voltage <= 0.0:
        raise ConfigError(f"{where}.voltage must be finite and positive")


def _validate_modulation_references(references: Any, where: str, amplitude: str) -> None:
    value = getattr(references, amplitude)
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ConfigError(f"{where}.{amplitude} must be in [0, 1]")
    if not math.isfinite(references.frequency) or references.frequency <= 0.0:
        raise ConfigError(f"{where}.frequency must be finite and positive")
    for name in ("phase", "power"):
        if not math.isfinite(getattr(references, name)):
            raise ConfigError(f"{where}.{name} must be finite")


def validate_resonant_references(references: Any, where: str) -> None:
    _validate_modulation_references(references, where, "modulation")


def validate_duty_references(references: Any, where: str) -> None:
    if not math.isfinite(references.duty) or not 0.0 <= references.duty <= 1.0:
        raise ConfigError(f"{where}.duty must be in [0, 1]")


def validate_phase_shift_references(references: Any, where: str) -> None:
    _validate_modulation_references(references, where, "width")
    if sum(references.mode == mode for mode in PHASE_SHIFT_MODES) != 1:
        raise ConfigError(f"{where}.mode must be one of {sorted(PHASE_SHIFT_MODES)}")


CONTROL_TYPES: dict[str, ControlTypeSpec] = {}


def register_control_type(name: str, **values: Any) -> ControlTypeSpec:
    """Register one complete control profile; profiles cannot be patched later."""
    if name in CONTROL_TYPES:
        raise ValueError(f"control type {name!r} is already registered")
    for field_name in ("references", "options"):
        if values.get(field_name) is not None:
            values[field_name] = _parameter_type(values[field_name])
    try:
        spec = ControlTypeSpec(name=name, **values)
    except TypeError as exc:
        raise TypeError(f"invalid control type {name!r}: {exc}") from None
    CONTROL_TYPES[name] = spec
    return spec


def control_type(name: str, where: str = "ctrl.type") -> ControlTypeSpec:
    try:
        return CONTROL_TYPES[name]
    except KeyError:
        raise ConfigError(
            f"{where}: unknown control type {name!r}; known: {sorted(CONTROL_TYPES)}"
        ) from None


def control_profile(control: Any) -> ControlTypeSpec:
    """Return the profile resolved while building one control configuration."""
    profile = getattr(control, "_profile", None)
    if profile is not None:
        return profile
    kind = getattr(control, "type", None)
    if kind is not None:
        return control_type(kind)
    raise ConfigError("an explicit control graph has not been assembled")


def control_profiles(unit_name: str) -> tuple[ControlTypeSpec, ...]:
    """Return profiles whose declared boundary fits one Unit's ports and bridge family."""
    unit = unit_type(unit_name)
    available = unit.measurement_channels
    return tuple(
        profile for profile in CONTROL_TYPES.values()
        if (profile.default_bridge is None or profile.default_bridge in unit.bridge_types)
        and all(
            {
                name[5:]
                for name in set(interface.inputs) - set(interface.optional_inputs)
                if name.startswith("meas.")
            } <= available
            for interface in (profile.interface, profile.continuous_interface)
            if interface is not None
        )
    )


def explicit_wiring(_cfg: Any, *, continuous: bool = False) -> tuple[dict, dict]:
    return {}, {}


def _role_lookup(cfg: Any, label: str):
    roles = {
        name: getattr(LOOP_TYPES.get(params.type), "role", None)
        for name, params in cfg.ctrl.loops.items()
    }

    def find(role: str) -> str | None:
        found = [name for name, value in roles.items() if value == role]
        if len(found) > 1:
            raise ConfigError(
                f"ctrl.loops: ambiguous {label} role {found}; use explicit "
                "ctrl.connections and ctrl.outputs"
            )
        return found[0] if found else None

    return roles, find


def default_wiring(cfg: Any, family: str, *, continuous: bool = False):
    """Build the role-based default VSC graph for one registered control family."""
    loops = cfg.ctrl.loops
    roles, find = _role_lookup(cfg, family)
    pll, sync = find("pll"), find("sync")
    angle = pll if family == "gfl" else sync
    frame = f"{angle}.frame" if angle else "references.theta"
    theta = f"{angle}.theta" if angle else "references.theta"
    omega = f"{angle}.omega" if angle else "references.omega"
    dc, current = find("dc_voltage"), find("current")
    modulation = find("modulation")
    admittance, impedance, damping = find("admittance"), find("impedance"), find("damping")
    extra = f"{damping}.extra" if damping else "references.zero_v_pu"
    command = impedance if family == "gfm" and impedance else current
    ports_of = {
        "pll": {"v": "meas.u_g"},
        "dc_voltage": {"voltage": "meas.u_dc", "reference": "references.vdc_ref_pu"},
        "current": {"v": "meas.u_g", "i": "meas.i_c", "frame": frame, "omega": omega,
                    "extra": extra,
                    "id_ref": (f"{admittance}.id_ref" if admittance
                               else f"{dc}.current_reference" if dc
                               else "references.id_ref_pu"),
                    "iq_ref": (f"{admittance}.iq_ref" if admittance
                               else "references.iq_ref_pu")},
        "sync": {"v": "meas.u_g", "i": "meas.i_c", "u_dc": "meas.u_dc",
                 "p_ref": "references.p_ref_pu", "q_ref": "references.q_ref_pu",
                 "v_ref": "references.v_ref_pu"},
        "impedance": {"v_ref": f"{sync}.v_ref", "frame": frame, "omega": omega,
                      "i": "meas.i_c", "extra": extra},
        "admittance": {"v_ref": f"{sync}.v_ref", "frame": frame, "omega": omega,
                       "v": "meas.u_g"},
        "damping": {"i": "meas.i_c", "frame": frame},
        "modulation": {
            "u_dq": f"{command}.u_dq", "theta": theta, "u_dc": "meas.u_dc",
            "v": "meas.u_g", "i": "meas.i_c", "frame": frame, "omega": omega,
            "id_ref": (f"{admittance}.id_ref" if admittance
                       else f"{dc}.current_reference" if dc
                       else "references.id_ref_pu"),
            "iq_ref": (f"{admittance}.iq_ref" if admittance
                       else "references.iq_ref_pu"),
            "extra": extra,
        },
    }
    wires = {f"{name}.{port}": source for name, role in roles.items()
             for port, source in ports_of.get(role, {}).items()
             if port in LOOP_TYPES[loops[name].type].inputs}
    if continuous:
        return (wires, {}) if command is None else (
            wires, {"u_dq": f"{command}.u_dq", "theta": theta, "omega": omega},
        )
    if modulation is None:
        raise ConfigError(f"ctrl.loops: sampled {family} control needs a modulation loop")
    outputs = {"d_a": f"{modulation}.d_a", "d_b": f"{modulation}.d_b",
               "d_c": f"{modulation}.d_c", "theta": theta, "omega": omega}
    if "enable" in LOOP_TYPES[loops[modulation].type].outputs:
        outputs["enable"] = f"{modulation}.enable"
    return wires, outputs


def _modulation_wiring(cfg: Any, *, continuous: bool = False):
    profile = control_profile(cfg.ctrl)
    _, find = _role_lookup(cfg, profile.name)
    modulation = find("modulation")
    if modulation is None:
        return {}, {}
    loop = LOOP_TYPES[cfg.ctrl.loops[modulation].type]
    connections = {f"{modulation}.{port}": f"references.{port}" for port in loop.inputs
                   if f"references.{port}" in profile.interface.inputs}
    outputs = {port: f"{modulation}.{port}" for port in profile.interface.outputs
               if port in loop.outputs}
    return connections, outputs


def _dc_converter_wiring(cfg: Any, *, continuous: bool = False):
    profile = control_profile(cfg.ctrl)
    _, find = _role_lookup(cfg, profile.name)
    voltage, current = find("dc_voltage"), find("current")
    wires = {}
    if voltage is not None:
        wires.update({f"{voltage}.reference": "references.voltage",
                      f"{voltage}.voltage": "meas.voltage"})
    if current is None:
        return wires, {}
    reference = (f"{voltage}.current_reference" if voltage is not None
                 else "references.current" if "references.current" in profile.interface.inputs
                 else None)
    sources = {"reference": reference, "current": "meas.current",
               "voltage": "meas.voltage", "vin": "meas.vin",
               "feedforward": "meas.duty_feedforward"}
    loop = LOOP_TYPES[cfg.ctrl.loops[current].type]
    wires.update({f"{current}.{port}": sources[port] for port in loop.inputs
                  if port in sources and sources[port] is not None})
    outputs = {port: f"{current}.{port}" for port in profile.interface.outputs
               if port in loop.outputs}
    return wires, outputs


def _converter_log_sources(outputs: tuple[str, ...] = ("duty",),
                           **specific: str) -> Mapping[str, str]:
    return MappingProxyType({
        "current": "meas.current", "voltage": "meas.voltage", "power": "meas.power",
        **specific, **{name: name for name in outputs}, "in_service": "startup.active",
    })


_DC_LOG_SOURCES = _converter_log_sources(
    voltage_reference="references.voltage", input_voltage="meas.vin",
)
_RESONANT_LOG_SOURCES = _converter_log_sources(
    input_voltage="meas.vin", modulation="references.modulation",
    frequency="references.frequency", phase="references.phase",
    power_reference="references.power",
)
_PHASE_SHIFT_LOG_SOURCES = _converter_log_sources(
    ("width", "phase", "frequency", "mode"), input_voltage="meas.vin",
    width_reference="references.width", phase_reference="references.phase",
    power_reference="references.power",
)


def resolved_control_interface(profile: ControlTypeSpec, continuous: bool):
    return (profile.continuous_interface
            if continuous and profile.continuous_interface is not None
            else profile.interface)


def make_controller(cfg: Any, *, implementation=None, **kwargs: Any):
    """Assemble the active loop graph and its selected runtime controller."""
    profile = control_profile(cfg.ctrl)
    factory = profile.controller_factory if implementation is None else implementation
    if factory is None:
        raise ConfigError("the control graph has no controller factory for this Unit type")
    if not profile.requires_loops:
        return factory(cfg, **kwargs)
    continuous = cfg.continuous
    startup = (
        ContinuousStartup(run=False)
        if continuous else
        Startup(cfg.ctrl.period, run=bool(getattr(factory, "starts_active", False)))
    )
    connections, outputs = profile.wiring(cfg, continuous=continuous)
    interface = resolved_control_interface(profile, continuous)
    iterated_inputs = tuple(
        name for name in getattr(factory, "iterated_inputs", ())
        if name in interface.inputs
    )
    graph = ControlGraph(
        cfg, startup, connections, outputs,
        interface=interface,
        continuous=continuous,
        reference_validator=profile.reference_validator,
        partial_inputs=iterated_inputs,
    )
    return factory(cfg, graph=graph, startup=startup, **kwargs)


def make_control_modulator(cfg: Any):
    """Construct the physical modulator from one already-resolved control profile."""
    if cfg.ctrl is None:
        return None
    profile = control_profile(cfg.ctrl)
    return make_modulator(
        cfg.pwm, cfg.base.f0, cfg.bridge, profile.modulator, cfg.ctrl.references,
        profile.interface.auxiliary_outputs(cfg.ctrl.outputs),
    )


for _control_name in ("gfl", "gfm"):
    register_control_type(
        _control_name, references=ReferenceParams,
        interface=SAMPLED_VSC_INTERFACE,
        continuous_interface=CONTROL_INTERFACE,
        wiring=lambda cfg, continuous=False, family=_control_name: default_wiring(
            cfg, family, continuous=continuous,
        ),
        grid_following=_control_name == "gfl", default_bridge="three_phase_bridge",
        controller_factory=VSCController,
        default_loops={"modulation": "ThreePhaseModulation"},
        grid_frequency_reference="omega", dc_voltage_reference="vdc_ref_pu",
    )
register_control_type(
    "dc", references=ScalarVoltageReferenceParams,
    interface=_converter_interface({"voltage": SI_VOLTAGE}, regulated=True),
    wiring=_dc_converter_wiring, log_sources=_DC_LOG_SOURCES,
    default_bridge="half_bridge", controller_factory=GraphController,
    reference_validator=validate_scalar_voltage_references,
)
register_control_type(
    "current", references=ScalarCurrentReferenceParams,
    interface=_converter_interface({"current": SI_CURRENT}, regulated=True),
    wiring=_dc_converter_wiring,
    log_sources=_converter_log_sources(
        input_voltage="meas.vin", current_reference="references.current",
    ),
    default_bridge="half_bridge", controller_factory=GraphController,
)
register_control_type(
    "open_loop", references=DutyReferenceParams,
    interface=_converter_interface({"duty": DUTY_RATIO}),
    wiring=_modulation_wiring,
    log_sources=_converter_log_sources(
        input_voltage="meas.vin", duty_reference="references.duty",
    ),
    default_bridge="half_bridge", controller_factory=GraphController,
    reference_validator=validate_duty_references,
)
register_control_type(
    "phase_shift", references=PhaseShiftReferenceParams,
    interface=_converter_interface(
        {"width": MODULATION, "frequency": HERTZ, "phase": ANGLE, "power": SI_POWER, "mode": MODE},
        {"width": MODULATION, "phase": ANGLE, "frequency": HERTZ, "mode": MODE},
    ),
    wiring=_modulation_wiring, log_sources=_PHASE_SHIFT_LOG_SOURCES,
    default_bridge="full_bridge", controller_factory=GraphController,
    reference_validator=validate_phase_shift_references, modulator="phase_shift",
)
register_control_type(
    "resonant", references=ResonantReferenceParams,
    interface=_converter_interface(
        {"modulation": MODULATION, "frequency": HERTZ, "phase": ANGLE, "power": SI_POWER},
    ),
    wiring=_modulation_wiring, log_sources=_RESONANT_LOG_SOURCES,
    default_bridge="full_bridge", controller_factory=GraphController,
    reference_validator=validate_resonant_references,
)
