"""Generic assembly adapters for registered simulation-file elements."""

from __future__ import annotations

import inspect
from types import UnionType
from typing import Any, Union, get_args, get_origin, get_type_hints

from ..components.cable import CABLE_MODELS
from ..components.network import Element, element_buses, resolve_endpoints
from ..components.onnx import ONNXModel
from ..components.passive import Capacitor, ParallelRLC, Resistor, SeriesRLC
from ..components.registry import register_component
from ..components.source import DCVoltageSource
from .syntax import (
    CableParams,
    CapacitorParams,
    ONNXParams,
    ParallelRLCParams,
    ResistorParams,
    SeriesRLCParams,
    VoltageSourceParams,
)


class ElementAssembly:
    """Construct and update an ordinary registered element through its public interface."""

    def __init__(self, model: type) -> None:
        self.model = model

    def register(self, params: type, *, retunable: bool = True) -> "ElementAssembly":
        register_component(params, self.construct, self.retune if retunable else None)
        return self

    @staticmethod
    def _optional(annotation: Any) -> bool:
        return get_origin(annotation) in (Union, UnionType) and type(None) in get_args(annotation)

    @staticmethod
    def _arguments(target: Any, cfg: Any, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        """Bind configuration fields to one constructor or explicit parameter method."""
        extra = {} if extra is None else extra
        callable_target = target.__init__ if isinstance(target, type) else target
        signature = inspect.signature(target)
        hints = get_type_hints(callable_target)
        names = tuple(getattr(cfg, "__dataclass_fields__", ()))
        folded = {name.casefold(): name for name in names}
        quantities = getattr(type(cfg), "_quantities", {})
        by_quantity = {quantity.casefold(): name for name, quantity in quantities.items()}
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
            elif ElementAssembly._optional(hints.get(name, parameter.annotation)):
                values[name] = None
            else:
                raise TypeError(
                    f"{getattr(target, '__name__', type(target).__name__)} parameter "
                    f"{name!r} has no configuration field"
                )
        return values

    @staticmethod
    def _ordinary_connections(element: Any, name: str, cfg: Any,
                              endpoints: dict) -> None:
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

        bus = getattr(cfg, "bus", None)
        if bus is not None and getattr(cfg, "series", False):
            inlet = f"{name}.bus.in"
            element.assembled_series_connections = {bus: inlet}
            element.assembled_port_bindings = ((inlet, ports[0]), (bus, ports[1]))
            return
        element.assembled_series_connections = {}
        element.assembled_port_bindings = tuple(
            (endpoint.name, by_field[field])
            for field, endpoint in endpoints.items() if not endpoint.grounded
        )
        if len(endpoints) == 1:
            ports[1].grounded = True

    def construct(self, name: str, cfg: Any, buses: dict, params: Any) -> Any:
        if self.model.from_config.__func__ is not Element.from_config.__func__:
            return self.model.from_config(name, cfg, buses, params)
        endpoints = resolve_endpoints(
            element_buses(cfg), buses, f"elements.{name}", same_phases=True,
        )
        phases = next(iter(endpoints.values())).phases
        path = f"elements.{name}.connected"
        breakable = bool(getattr(self.model, "equation_fields", {}).get("breaker_open")) and any(
            path in change.connections for change in getattr(params, "changes", ())
        )
        element = self.model(**self._arguments(
            self.model, cfg, {"phases": phases, "breakable": breakable},
        ))
        element.name, element.cfg = name, cfg
        if not hasattr(element, "model"):
            element.model = element
        for field, endpoint in endpoints.items():
            setattr(element, field, endpoint.name)
        if hasattr(element, "breakable"):
            element.breakers = [element] if element.breakable else []
        self._ordinary_connections(element, name, cfg, endpoints)
        return element

    def retune(self, element: Any, cfg: Any) -> bool:
        signature = inspect.signature(element.set_parameters)
        if any(parameter.kind is parameter.VAR_KEYWORD
               for parameter in signature.parameters.values()):
            values = {
                parameter: getattr(cfg, parameter)
                for parameter in element.parameter_fields if hasattr(cfg, parameter)
            }
        else:
            values = self._arguments(element.set_parameters, cfg)
        changed = element.set_parameters(**values)
        element.cfg = cfg
        return changed


for _params, _model in (
    (SeriesRLCParams, SeriesRLC),
    (CapacitorParams, Capacitor),
    (ResistorParams, Resistor),
    (ParallelRLCParams, ParallelRLC),
    (VoltageSourceParams, DCVoltageSource),
):
    ElementAssembly(_model).register(_params)

ElementAssembly(ONNXModel).register(ONNXParams, retunable=False)
register_component(CableParams, CABLE_MODELS, selector="model")
