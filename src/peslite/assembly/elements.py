"""Common element interfaces, netlist translation and type registration."""

from __future__ import annotations

import inspect
import math
from dataclasses import dataclass, fields, is_dataclass
from types import SimpleNamespace, UnionType
from typing import Any, Callable, Mapping, Optional, Union, get_args, get_origin, get_type_hints

from ..solver.energy import Port, StoragePort
from ..solver.model import (ConfigError, Empty, _complex, _parameter_type, _real,
                            _record_fields)

__all__ = [
    "Port", "ElectricalEndpoint", "Element",
    "element_buses", "resolve_endpoints", "GROUND",
    "ComponentModel", "ComponentDefinition", "ELEMENT_TYPES",
    "register_component", "retune_element",
    "TOPOLOGY_TYPES", "register_topology", "topology_type",
    "MODULATOR_TYPES", "register_modulator_type",
]

GROUND = "ground"


@dataclass(frozen=True)
class ElectricalEndpoint:
    """One resolved electrical connection target used only during assembly."""

    name: str
    target: Any | None
    phases: int

    @property
    def grounded(self) -> bool:
        return self.target is None

    @property
    def electrical_domain(self) -> Optional[str]:
        return None if self.target is None else getattr(self.target, "electrical_domain", None)


def resolve_endpoints(
    connections: Mapping[str, str], endpoints: Mapping[str, Any], where: str, *,
    same_phases: bool = False,
) -> dict[str, ElectricalEndpoint]:
    """Resolve bus and Unit-port names, treating ``ground`` as the shared zero reference.

    Ground has no phase representation of its own. Its representation is inferred from the
    component's non-ground terminals, so a component connected only to ground is invalid and a
    ground terminal beside mixed scalar and space-vector terminals is ambiguous.
    """
    targets: dict[str, Any | None] = {}
    for field_name, endpoint_name in connections.items():
        if endpoint_name == GROUND:
            targets[field_name] = None
            continue
        try:
            targets[field_name] = endpoints[endpoint_name]
        except KeyError:
            raise ConfigError(
                f"{where}.{field_name}: unknown electrical endpoint {endpoint_name!r}; "
                f"known: {sorted(endpoints)}"
            ) from None
    phases = {int(target.phases) for target in targets.values() if target is not None}
    if not phases:
        raise ConfigError(f"{where}: an electrical component cannot connect only to ground")
    if same_phases and len(phases) != 1:
        raise ConfigError(f"{where}: all electrical endpoints must have the same phase count")
    if any(target is None for target in targets.values()) and len(phases) != 1:
        raise ConfigError(
            f"{where}: ground phase representation is ambiguous beside mixed-phase endpoints"
        )
    ground_phases = next(iter(phases)) if len(phases) == 1 else 0
    return {
        field_name: ElectricalEndpoint(
            connections[field_name], target,
            ground_phases if target is None else int(target.phases),
        )
        for field_name, target in targets.items()
    }


class Element:
    """Common assembly and runtime boundary for a PESLite element.

    An element may directly define a physical ``network(builder)`` or expose one or more runtime
    subsystems through ``subsystems()``. The solver continues to recognize physical models by the
    structural ``Subsystem`` protocol rather than by this base class.
    """

    domain_transparent = False
    signal_fields: Mapping[str, str] = {}
    equation_fields: Mapping[str, str] = {}
    infer_netlist_storage = False

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Register concrete element declarations from their local type and Params."""
        super().__init_subclass__(**kwargs)
        if "type" in cls.__dict__ and "Params" in cls.__dict__:
            _register_element_class(cls)

    @classmethod
    def parameter_targets(cls) -> dict[str, Any]:
        """Return runtime-bound fields from this element's sole parameter declaration."""
        params = getattr(cls, "Params", None)
        if params is None:
            return {}
        return {
            item.name: item for item in fields(_parameter_type(params))
            if item.metadata.get("bind") is not None
        }

    def set_parameters(self, **values: Any) -> bool:
        """Update declared netlist coefficients without changing its primitive structure."""
        parameters = self.parameter_targets()
        unknown = set(values) - set(parameters)
        if unknown:
            raise ValueError(f"unknown component parameters: {sorted(unknown)}")
        attributes = {name: parameters[name].metadata["bind"] for name in values}
        old = {name: getattr(self, attribute) for name, attribute in attributes.items()}
        if any((old[name] is None) != (values[name] is None)
               for name in values if parameters[name].metadata.get("presence_structural")):
            raise ValueError("netlist elements cannot be added or removed after assembly")
        for name, attribute in attributes.items():
            setattr(self, attribute, values[name])
        return old != values

    def parameter_bindings(self) -> dict[str, tuple[Any, str]]:
        return {
            name: (self, item.metadata["bind"])
            for name, item in self.parameter_targets().items()
            if getattr(self, item.metadata["bind"]) is not None
        }

    def equation_state_bindings(self) -> dict[str, tuple[Any, str]]:
        return {
            name: (self, attribute)
            for name, attribute in self.equation_fields.items()
        }

    def set_outputs(self, t: float) -> None:
        from ..solver.netlist import device_outputs
        device_outputs(self, t)

    def rhs(self, t: float):
        from ..solver.netlist import device_rhs
        return device_rhs(self, t)

    def dissipated_power(self) -> float:
        if getattr(self, "_network_has_losses", None) is False:
            return 0.0
        from ..solver.netlist import device_dissipated_power
        return device_dissipated_power(self)

    def supplied_power(self) -> float:
        if getattr(self, "_network_has_supplies", None) is False:
            return 0.0
        from ..solver.netlist import device_supplied_power
        return device_supplied_power(self)

    def _bind_netlist_devices(self, netlist, devices) -> None:
        """Retain the netlist device handles installed by the common builder."""
        self._netlist_devices = netlist, tuple(devices)

    def _device_commutation_margin(self) -> float:
        from ..solver.netlist import device_commutation_margin
        return device_commutation_margin(self)

    def _device_commutate(self, t: float) -> None:
        from ..solver.netlist import device_commutate
        device_commutate(self, t)

    @classmethod
    def from_config(cls, name: str, cfg: Any, buses: dict, params: Any) -> "Element":
        """Build an element from its resolved configuration and assembly context."""
        return _construct_element(cls, name, cfg, buses, params)

    def subsystems(self) -> dict[str, Any]:
        """Expose the ordinary one-model element under its configured name."""
        return {self.name: self.model}

    def connections(self) -> dict:
        """Return signal connections declared while this element was constructed."""
        return getattr(self, "assembled_connections", {})

    def port_bindings(self) -> tuple[tuple[str, Port], ...]:
        return getattr(self, "assembled_port_bindings", ())

    def series_connections(self) -> dict[str, str]:
        return getattr(self, "assembled_series_connections", {})

    def output_bindings(self) -> dict[str, tuple[Any, str]]:
        """Expose the primary model's direct outputs under this element's public name."""
        model = getattr(self, "model", None)
        output = getattr(model, "output", None)
        return ({f"{self.name}.{field}": (model, field) for field in _record_fields(output)}
                if output is not None else {})

    def signals(self) -> dict[str, complex | float]:
        output = getattr(getattr(self, "model", self), "output", None)
        return ({f"{self.name}.{name}": getattr(output, field)
                 for name, field in self.signal_fields.items()}
                if output is not None else {})


Element.rhs._peslite_device_adapter = True
Element.set_outputs._peslite_device_adapter = True


def _phase_convention(phases: int, initial: complex | float = 0.0):
    """Power scale, zero and ``initial`` of peak complex space vectors (3) or real scalars (1)."""
    if phases not in (1, 3):
        raise ValueError(f"phases must be 1 or 3, got {phases!r}")
    if phases == 3:
        return 1.5, 0j, _complex(initial)
    return 1.0, 0.0, _real(initial.real if isinstance(initial, complex) else initial)


def element_buses(cfg: Any) -> dict[str, str]:
    """Return electrical connections declared by one parameter schema."""
    buses = {f.name: value for f in fields(cfg)
             if f.init and f.metadata.get("connection")
             if (value := getattr(cfg, f.name)) is not None and value != ""}
    additional = getattr(cfg, "connection_buses", None)
    if additional is not None:
        buses.update(additional())
    return buses


_DEFAULT_STATE = object()


class _ComponentNetwork:
    """Owner-bound façade used while a declarative component becomes a ``NetworkPlan``."""

    ground = None

    def __init__(self, component: "_ConfiguredComponent", builder: Any) -> None:
        self.component, self.builder = component, builder

    def _port(self, value: str | Port) -> Port:
        if isinstance(value, Port):
            return value
        try:
            return self.component.port_by_field[value]
        except KeyError:
            raise ValueError(f"unknown component port {value!r}") from None

    def _kind(self, like: Any = None) -> tuple[int, float]:
        if isinstance(like, str):
            like = self.builder.node(self._port(like))
        if isinstance(like, Port):
            like = self.builder.node(like)
        if like is not None:
            return like.dim, like.scale
        kinds = {
            (2 if isinstance(port.voltage, complex) else 1, port.scale)
            for port in self.component.port_by_field.values()
        }
        if len(kinds) != 1:
            raise ValueError("a mixed-dimension component must specify a reference port")
        return next(iter(kinds))

    def node(self, port: str | Port):
        return self.builder.node(self._port(port))

    def internal(self, like: Any = None):
        return self.builder.internal(*self._kind(like))

    def state(self, name: str, initial: Any = _DEFAULT_STATE, *, like: Any = None):
        if not isinstance(name, str) or not name.isidentifier():
            raise ValueError(f"state name must be an identifier, got {name!r}")
        dimension, _scale = self._kind(like)
        if name not in self.component.state_names:
            value = (0j if dimension == 2 else 0.0) if initial is _DEFAULT_STATE else initial
            if dimension == 2:
                value = complex(value)
            elif isinstance(value, complex) and value.imag:
                raise ValueError(f"scalar state {name!r} cannot have a complex initial value")
            else:
                value = float(value.real if isinstance(value, complex) else value)
            setattr(self.component.state, name, value)
            self.component.state_names += (name,)
            self.component.state_dimensions[name] = dimension
        elif self.component.state_dimensions[name] != dimension:
            raise ValueError(f"state {name!r} was declared with different dimensions")
        return self.builder.state(self.component, name)

    @staticmethod
    def _quantity_zero(quantity: tuple) -> complex | float:
        target = quantity[1]
        nodes = [node for port in getattr(target, "ports", ()) for node in port if node is not None]
        return 0j if nodes and nodes[0].dim == 2 else 0.0

    def _output(self, name: str, initial: complex | float) -> None:
        if not isinstance(name, str) or not name.isidentifier():
            raise ValueError(f"output name must be an identifier, got {name!r}")
        if not hasattr(self.component.output, name):
            setattr(self.component.output, name, initial)

    def output(self, name: str, quantity: tuple) -> None:
        self._output(name, self._quantity_zero(quantity))
        self.builder.output(self.component, name, quantity)

    def linear_output(self, name: str, terms) -> None:
        terms = tuple(terms)
        initial = self._quantity_zero(terms[0][1]) if terms else 0.0
        self._output(name, initial)
        self.builder.linear_output(self.component, name, terms)

    def port_output(self, name: str, port: str | Port, quantity: str,
                    factor: float = 1.0) -> None:
        physical = self._port(port)
        initial = physical.voltage if quantity == "voltage" else physical.current
        self._output(name, initial)
        self.builder.port_output(self.component, name, physical, quantity, factor)

    def node_current_output(self, name: str, node: Any, *, exclude=()) -> None:
        self._output(name, 0j if node is not None and node.dim == 2 else 0.0)
        self.builder.node_current_output(
            self.component, name, node, exclude=exclude
        )

    def value(self, record: Any, field: str, factor: float = 1.0, *, invert: bool = False):
        return self.builder.value(record, field, factor, invert=invert)

    def function(self, callback: Callable, inputs=(), states=()):
        return self.builder.function(callback, inputs, states)

    def add(self, *elements):
        return self.builder.add(*elements)

    def losses(self) -> None:
        self.builder.losses(self.component)

    def supplies(self) -> None:
        self.component.has_source = True
        self.builder.supplies(self.component)

    def bind(self, callback: Callable, *objects: Any) -> None:
        self.builder.bind(callback, *objects)

    def mixture(self, cases: Callable, select: Callable) -> None:
        self.builder.mixture(cases, select)

    def commutation(self, **kwargs: Any) -> None:
        self.builder.commutation(self.component, **kwargs)

    def __getattr__(self, name: str):
        if name in self.component.port_by_field:
            return self.node(name)
        raise AttributeError(name)


class _ConfiguredComponent(Element):
    """Runtime element generated directly from one declarative configuration object."""

    outputs_need_inputs = False
    infer_netlist_storage = True

    def __init__(self, definition: type, name: str, cfg: Any,
                 buses: dict, _params: Any) -> None:
        self.definition = definition
        self.name, self.cfg, self.model = name, cfg, self
        self.domain_transparent = bool(getattr(definition, "domain_transparent", False))
        self.state = SimpleNamespace()
        self.input = Empty()
        self.output = SimpleNamespace()
        self.state_names: tuple[str, ...] = ()
        self.state_dimensions: dict[str, int] = {}
        self.storage: tuple[StoragePort, ...] = ()
        self.has_source = False
        self.port_by_field: dict[str, Port] = {}
        self.endpoint_by_field = resolve_endpoints(
            element_buses(cfg), buses, f"elements.{name}"
        )
        ground = None
        for field_name, endpoint in self.endpoint_by_field.items():
            phases = endpoint.phases
            scale, zero, _initial = _phase_convention(phases)
            port_name = "power" if field_name == "bus" else field_name[3:]
            if endpoint.grounded:
                if ground is None:
                    ground = Port(
                        self, GROUND, voltage=zero, current=zero, scale=scale, grounded=True,
                    )
                port = ground
            else:
                port = Port(
                    self, port_name, voltage=zero, current=zero, scale=scale,
                    electrical_domain=endpoint.electrical_domain,
                    standalone="voltage",
                )
            self.port_by_field[field_name] = port
            setattr(self, f"port_{field_name}", port)
        if not self.port_by_field:
            raise TypeError(f"{type(cfg).__name__} needs a bus or busN parameter")
        self.ports = tuple(dict.fromkeys(self.port_by_field.values()))
        self.assembled_port_bindings = tuple(
            (endpoint.name, self.port_by_field[field])
            for field, endpoint in self.endpoint_by_field.items()
            if not endpoint.grounded
        )

    def network(self, builder):
        network = _ComponentNetwork(self, builder)
        return self.definition.network(self.cfg, network)

    def signals(self) -> dict[str, complex | float]:
        outputs = {
            f"{self.name}.{field}": getattr(self.output, field)
            for field in _record_fields(self.output)
        }
        one = len(self.port_by_field) == 1
        for field, port in self.port_by_field.items():
            prefix = self.name if one else f"{self.name}.{field}"
            outputs[f"{prefix}.voltage"] = port.voltage
            outputs[f"{prefix}.current"] = port.current
        return outputs

    def retune(self, cfg: Any) -> bool:
        changed = self.cfg != cfg
        self.cfg = cfg
        return changed


# ------------------------------------------------------------------ registered element types

@dataclass(frozen=True)
class ComponentModel:
    """One construction and update implementation selected at assembly boundaries."""

    constructor: Callable[[str, Any, dict, Any], Any]
    retuner: Callable[[Any, Any], bool] | None = None


@dataclass(frozen=True)
class ComponentDefinition:
    """One parameter type with either one bound model or selectable model variants."""

    type: str
    params: type
    default: ComponentModel | None
    models: Mapping[str, ComponentModel]
    selector: str | None = None

    def model(self, cfg: Any) -> ComponentModel:
        if self.default is not None:
            return self.default
        name = getattr(cfg, self.selector)
        try:
            return self.models[name]
        except KeyError:
            raise ConfigError(
                f"{self.type}.{self.selector}: unknown model {name!r}; "
                f"known: {sorted(self.models)}"
            ) from None

    def __call__(self, name: str, cfg: Any, buses: dict, params: Any) -> Any:
        return self.model(cfg).constructor(name, cfg, buses, params)

    def retune(self, element: Any, cfg: Any) -> bool:
        model = self.model(cfg)
        if model.retuner is not None:
            return model.retuner(element, cfg)
        retune = getattr(element, "retune", None)
        if callable(retune):
            return retune(cfg)
        raise ConfigError(f"component type {self.type!r} does not support parameter updates")

    def supports_retune(self, element: Any) -> bool:
        return (self.model(element.cfg).retuner is not None
                or callable(getattr(element, "retune", None)))


ELEMENT_TYPES: dict[str, ComponentDefinition] = {}
TOPOLOGY_TYPES: dict[str, type] = {}
MODULATOR_TYPES: dict[str, type] = {}


def _register(registry: dict[str, Any], name: str, value: Any, label: str) -> Any:
    if not isinstance(name, str) or not name:
        raise TypeError(f"a {label} type needs a name")
    if name in registry:
        raise ValueError(f"{label} type {name!r} is already registered")
    registry[name] = value
    return value


def _component_model(name: str, model: Any,
                     retuner: Callable[[Any, Any], bool] | None = None) -> ComponentModel:
    """Normalize one public component implementation at the registration boundary."""
    if isinstance(model, ComponentModel):
        return model
    if isinstance(model, type):
        if retuner is None and (model.parameter_targets()
                                or model.set_parameters is not Element.set_parameters):
            retuner = retune_element
        model = getattr(model, "from_config", None)
        if not callable(model):
            raise TypeError(f"component type {name!r}: model class needs from_config()")
    return ComponentModel(model, retuner)


def _register_component(name: str, params: type,
                        implementation: ComponentModel | Mapping[str, ComponentModel],
                        selector: str | None = None) -> None:
    if not isinstance(name, str) or not name:
        raise TypeError("a component type needs a name")
    if not is_dataclass(params) or "type" not in params.__dataclass_fields__:
        raise TypeError(f"component type {name!r}: parameters need a dataclass type field")
    if params.__dataclass_fields__["type"].default != name:
        raise TypeError(f"component type {name!r}: type must default to {name!r}")
    if isinstance(implementation, ComponentModel):
        if selector is not None:
            raise TypeError(f"component type {name!r}: a single model has no selector")
        default, models = implementation, {}
    else:
        if not implementation:
            raise TypeError(f"component type {name!r}: models cannot be empty")
        models = dict(implementation)
        for model_name in models:
            if not isinstance(model_name, str) or not model_name:
                raise TypeError(f"component type {name!r}: model names must be nonempty strings")
        if selector not in params.__dataclass_fields__:
            raise TypeError(f"component type {name!r}: unknown model selector {selector!r}")
        selected = params.__dataclass_fields__[selector].default
        if selected not in models:
            raise TypeError(
                f"component type {name!r}: default model {selected!r} is not registered"
            )
        default = None
    _register(
        ELEMENT_TYPES, name,
        ComponentDefinition(name, params, default, models, selector),
        "component",
    )


def register_component(params: type,
                       constructor: Callable | Mapping[str, type | ComponentModel],
                       retuner: Callable | None = None, *, selector: str | None = None) -> None:
    """Register one fixed model or a set of assembly-time selectable models."""
    params = _parameter_type(params)
    type_field = params.__dataclass_fields__.get("type")
    name = None if type_field is None else type_field.default
    if isinstance(constructor, Mapping):
        implementation = {
            model_name: _component_model(name, model)
            for model_name, model in constructor.items()
        }
    else:
        implementation = _component_model(name, constructor, retuner)
    _register_component(name, params, implementation, selector)


def _register_element_class(cls: type) -> None:
    """Register one concrete Element from its class-owned parameter declaration."""
    name = cls.__dict__["type"]
    params = _parameter_type(cls.__dict__["Params"], type_name=name)
    cls.Params = params
    if cls.__dict__.get("__init__") is None and "network" in cls.__dict__:
        constructor = lambda element_name, cfg, buses, all_params: _ConfiguredComponent(
            cls, element_name, cfg, buses, all_params,
        )
        register_component(params, constructor)
        return
    register_component(params, cls)


def register_topology(cls: type) -> type:
    """Register one bridge topology under its configuration name."""
    return _register(TOPOLOGY_TYPES, getattr(cls, "type", None), cls, "bridge topology")


def topology_type(name: str, where: str = "bridge.type") -> type:
    """Return a registered bridge topology class by configuration name."""
    try:
        return TOPOLOGY_TYPES[name]
    except KeyError:
        raise ConfigError(
            f"{where}: unknown bridge topology {name!r}; known: {sorted(TOPOLOGY_TYPES)}"
        ) from None


def register_modulator_type(name: str, cls: type) -> type:
    """Register one named converter modulator implementation."""
    return _register(MODULATOR_TYPES, name, cls, "modulator")


# ------------------------------------------------------------------ ordinary configured elements

def _optional(annotation: Any) -> bool:
    return get_origin(annotation) in (Union, UnionType) and type(None) in get_args(annotation)


def _arguments(target: Any, cfg: Any,
               extra: dict[str, Any] | None = None) -> dict[str, Any]:
    """Bind configuration fields to one constructor or explicit parameter method."""
    extra = {} if extra is None else extra
    callable_target = target.__init__ if isinstance(target, type) else target
    signature = inspect.signature(target)
    hints = get_type_hints(callable_target)
    names = tuple(getattr(cfg, "__dataclass_fields__", ()))
    folded = {name.casefold(): name for name in names}
    by_quantity = {
        quantity.casefold(): item.name
        for item in fields(cfg)
        if (quantity := item.metadata.get("quantity")) is not None
    }
    values: dict[str, Any] = {}
    for name, parameter in signature.parameters.items():
        if parameter.kind in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD):
            continue
        field = name if name in names else folded.get(name.casefold())
        if field is None:
            field = by_quantity.get(name.casefold())
        if field is not None:
            values[name] = getattr(cfg, field)
        elif name in extra:
            values[name] = extra[name]
        elif parameter.default is not parameter.empty:
            continue
        elif _optional(hints.get(name, parameter.annotation)):
            values[name] = None
        else:
            raise TypeError(
                f"{getattr(target, '__name__', type(target).__name__)} parameter "
                f"{name!r} has no configuration field"
            )
    return values


def _ordinary_connections(element: Any, name: str, cfg: Any, endpoints: dict) -> None:
    """Bind an element whose own interface has not already declared its connections."""
    if element.port_bindings():
        return
    ports = tuple(getattr(element, "ports", ()))
    if len(endpoints) not in (1, 2) or len(ports) != 2:
        raise TypeError(
            f"{type(element).__name__} must declare port_bindings() or expose two ports"
        )
    by_field = dict(zip(endpoints, ports))
    element.endpoint_by_field = endpoints
    for field, endpoint in endpoints.items():
        port = by_field[field]
        if endpoint.grounded:
            port.grounded = True
        else:
            port.electrical_domain = endpoint.electrical_domain
    element.assembled_series_connections = {}
    element.assembled_port_bindings = tuple(
        (endpoint.name, by_field[field])
        for field, endpoint in endpoints.items() if not endpoint.grounded
    )
    if len(endpoints) == 1:
        ports[1].grounded = True


def _construct_element(model: type, name: str, cfg: Any, buses: dict, params: Any) -> Any:
    """Construct an ordinary registered element through its public model interface."""
    if model.from_config.__func__ is not Element.from_config.__func__:
        return model.from_config(name, cfg, buses, params)
    connections = element_buses(cfg)
    endpoints = (resolve_endpoints(
        connections, buses, f"elements.{name}", same_phases=True,
    ) if connections else {})
    path = f"elements.{name}.connected"
    breakable = bool(getattr(model, "equation_fields", {}).get("breaker_open")) and any(
        path in change.connections for change in getattr(params, "changes", ())
    )
    context = {
        "name": name,
        "cfg": cfg,
        "buses": buses,
        "_buses": buses,
        "params": params,
        "_params": params,
        "p": params,
        "breakable": breakable,
    }
    if (base := getattr(params, "base", None)) is not None:
        context["base"] = base
    if endpoints:
        context["phases"] = next(iter(endpoints.values())).phases
    element = model(**_arguments(
        model, cfg, context,
    ))
    element.name, element.cfg = name, cfg
    if not hasattr(element, "model"):
        element.model = element
    for field, endpoint in endpoints.items():
        setattr(element, field, endpoint.name)
    if hasattr(element, "breakable"):
        element.breakers = [element] if element.breakable else []
    if endpoints:
        _ordinary_connections(element, name, cfg, endpoints)
    return element


def retune_element(element: Any, cfg: Any) -> bool:
    """Apply one element's declared runtime parameters through its ordinary setter."""
    signature = inspect.signature(element.set_parameters)
    if any(parameter.kind is parameter.VAR_KEYWORD
           for parameter in signature.parameters.values()):
        values = {
            parameter: getattr(cfg, parameter)
            for parameter in element.parameter_targets() if hasattr(cfg, parameter)
        }
    else:
        values = _arguments(element.set_parameters, cfg)
    changed = element.set_parameters(**values)
    element.cfg = cfg
    return changed
