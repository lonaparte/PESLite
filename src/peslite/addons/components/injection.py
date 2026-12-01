"""Physical series-voltage and shunt-current perturbations on the native circuit netlist.

Positive series voltage raises the downstream bus relative to its upstream
inlet. Positive shunt current flows *into* the measured bus from ground; its
physical component port current is therefore negative. These source signs are
encoded in their primitive orientations, not corrected after the solve.
"""

from __future__ import annotations

import math
from dataclasses import field
from types import SimpleNamespace
from typing import Any, ClassVar

from ...assembly.elements import Element
from ...solver import ConfigError, Empty, Port
from ...solver import netlist as nl

__all__ = ["PortInjection", "PortInjectionModel"]


def _numbers(values: Any, label: str = "values") -> tuple[float, ...]:
    if isinstance(values, (str, bytes)):
        raise ConfigError(f"{label} must be a sequence of finite numbers")
    try:
        result = tuple(values)
        if any(isinstance(v, bool) or not isinstance(v, (int, float))
               or not math.isfinite(v) for v in result):
            raise ValueError
        return tuple(float(v) for v in result)
    except (TypeError, ValueError):
        raise ConfigError(f"{label} must be a sequence of finite numbers") from None


def _validate_config(cfg: Any) -> None:
    """Validate relationships defined by the injection model."""
    if not cfg.bus:
        raise ConfigError("bus must name an electrical port")
    if cfg.inlet and (cfg.kind != "voltage" or cfg.inlet == cfg.bus):
        raise ConfigError("inlet must name a distinct bus for voltage injection only")
    if len(cfg.tones) != len(cfg.tone_amplitudes) or len(cfg.tones) != len(cfg.tone_phases):
        raise ConfigError("tones, tone_amplitudes and tone_phases must have the same length")
    if any(frequency <= 0.0 for frequency in cfg.tones):
        raise ConfigError("tone frequencies must be positive")
    if cfg.axis in ("positive", "negative") and (cfg.tones or cfg.bias):
        raise ConfigError("sequence injection requires a single tone with zero bias")


class PortInjectionModel(Element):
    """A stateless, restartable electrical source; only the wiring differs by mode."""

    state_names: ClassVar[tuple[str, ...]] = ()
    outputs_need_inputs: ClassVar[bool] = False
    storage: ClassVar[tuple] = ()
    has_source: ClassVar[bool] = True

    def __init__(self, cfg: Any, *, phases: int, domain: str | None) -> None:
        self.cfg = cfg
        self.phases = phases
        zero = 0j if phases == 3 else 0.0
        self.state = Empty()
        self.input = Empty()
        outputs = {"injection": zero, "voltage": zero, "current": zero}
        if cfg.kind == "voltage":
            outputs.update(source_current=zero, upstream_voltage=zero)
        self.output = SimpleNamespace(**outputs)
        scale = 1.5 if phases == 3 else 1.0
        self.port = Port(self, "power", voltage=zero, current=zero,
                         scale=scale, standalone="voltage", electrical_domain=domain)
        self.ports = (self.port,)
        if cfg.kind == "voltage":
            self.inlet = Port(self, "inlet", voltage=zero, current=zero,
                              scale=scale, standalone="voltage", electrical_domain=domain)
            self.ports += (self.inlet,)

    def injection_at(self, t: float) -> complex | float:
        """Return the oriented source quantity in SI; never mutate simulation state."""
        cfg = self.cfg
        envelope = cfg.bias + cfg.amplitude * math.cos(math.tau * cfg.frequency * t + cfg.phase)
        if cfg.tones:
            envelope += sum(amplitude * math.cos(math.tau * f * t + phase)
                            for f, amplitude, phase in zip(cfg.tones, cfg.tone_amplitudes,
                                                           cfg.tone_phases))
        if self.phases == 1:
            return envelope
        frame = math.tau * cfg.frame_frequency * t
        if cfg.axis in ("d", "q"):
            frame += math.pi / 2 if cfg.axis == "q" else 0.0
        elif cfg.axis == "beta":
            frame = math.pi / 2
        elif cfg.axis == "alpha":
            frame = 0.0
        # Positive/negative sequence components are represented directly in
        # the space vector, not by three independent phase sources.
        elif cfg.axis in ("positive", "negative"):
            frame = (math.tau * (cfg.frame_frequency + (
                cfg.frequency if cfg.axis == "positive" else -cfg.frequency)) * t
                     + cfg.phase)
            envelope = cfg.amplitude
        return envelope * complex(math.cos(frame), math.sin(frame))

    def network(self, builder) -> None:
        """Declare exactly one source across the native series/shunt port topology."""
        bus = builder.node(self.port)
        value = builder.function(self.injection_at)
        if self.cfg.kind == "voltage":
            inlet = builder.node(self.inlet)
            # V_bus - V_inlet = +injection; the current is positive bus -> inlet.
            source = nl.VoltageSource(bus, inlet, value)
            builder.add(source)
            builder.output(self, "injection", ("branch_voltage", source))
            builder.output(self, "source_current", ("branch_current", source))
            builder.port_output(self, "upstream_voltage", self.inlet, "voltage")
        else:
            # Source current from ground -> bus is positive INTO the external circuit.
            source = nl.CurrentSource(None, bus, value)
            builder.add(source)
            builder.output(self, "injection", ("branch_current", source))
        builder.port_output(self, "voltage", self.port, "voltage")
        builder.port_output(self, "current", self.port, "current")
        builder.supplies(self)


class PortInjection(Element):
    """An add-on component supporting series-voltage and shunt-current injection."""

    class Params:
        bus: str = field(metadata={"connection": True, "runtime": False})
        kind: str = field(
            default="current", metadata={"runtime": False, "choices": ("voltage", "current")},
        )
        inlet: str = field(default="", metadata={"connection": True, "runtime": False})
        amplitude: float = field(default=0.0, metadata={"finite": True})
        frequency: float = field(default=0.0, metadata={"minimum": 0.0})
        phase: float = field(default=0.0, metadata={"finite": True})
        bias: float = field(default=0.0, metadata={"finite": True})
        axis: str = field(
            default="alpha",
            metadata={"runtime": False,
                      "choices": ("alpha", "beta", "d", "q", "positive", "negative")},
        )
        frame_frequency: float = field(default=0.0, metadata={"minimum": 0.0})
        tones: tuple[float, ...] = field(default=(), metadata={"normalize": _numbers})
        tone_amplitudes: tuple[float, ...] = field(default=(), metadata={"normalize": _numbers})
        tone_phases: tuple[float, ...] = field(default=(), metadata={"normalize": _numbers})

    type = "port_injection"
    domain_transparent = True

    @staticmethod
    def _phases(bus: Any) -> int:
        """A named bus publishes phases; an assembled Unit endpoint is a Port."""
        if isinstance(bus, Port):
            return 3 if isinstance(bus.voltage, complex) else 1
        return bus.phases

    def __init__(self, name: str, cfg: Any, buses: dict, _params: Any) -> None:
        _validate_config(cfg)
        self.name, self.cfg = name, cfg
        bus = buses[cfg.bus]
        phases = self._phases(bus)
        if cfg.inlet:
            if cfg.inlet not in buses:
                raise ConfigError(f"unknown inlet bus {cfg.inlet!r}")
            other = buses[cfg.inlet]
            if self._phases(other) != phases:
                raise ConfigError("voltage injection inlet and bus must have matching phases")
            if (getattr(other, "electrical_domain", None) is not None
                    and getattr(bus, "electrical_domain", None) is not None
                    and other.electrical_domain != bus.electrical_domain):
                raise ConfigError("voltage injection inlet and bus must have matching domains")
        self.model = PortInjectionModel(
            cfg, phases=phases, domain=getattr(bus, "electrical_domain", None)
        )
        if phases == 1 and cfg.axis not in ("alpha", "d"):
            raise ConfigError("a single-phase injection supports only the alpha/d axis")

    def port_bindings(self) -> tuple[tuple[str, Port], ...]:
        if self.cfg.kind == "voltage":
            return ((self.cfg.inlet or f"{self.name}.bus.in", self.model.inlet),
                    (self.cfg.bus, self.model.port))
        return ((self.cfg.bus, self.model.port),)

    def series_connections(self) -> dict[str, str]:
        return ({self.cfg.bus: f"{self.name}.bus.in"}
                if self.cfg.kind == "voltage" and not self.cfg.inlet else {})

    def signals(self) -> dict[str, complex | float]:
        signals = {f"{self.name}.{field}": value for field, value in vars(self.model.output).items()}
        return signals

    def retune(self, cfg: Any) -> bool:
        """Retune only source values; topology fields are structural by construction."""
        changed = (cfg.kind, cfg.bus, cfg.inlet, cfg.axis) != (
            self.cfg.kind, self.cfg.bus, self.cfg.inlet, self.cfg.axis)
        self.cfg, self.model.cfg = cfg, cfg
        return changed
