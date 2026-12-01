"""AC/DC voltage and current sources."""

from __future__ import annotations

import math
from dataclasses import field, replace
from typing import Any, Callable, ClassVar, Optional

from ..solver.energy import Port, StoragePort
from ..solver.model import Empty, record_type
from ..assembly.elements import Element, _phase_convention
from .passive import RLBranch

__all__ = [
    "VoltageSource", "ACVoltageSource", "DCVoltageSource",
    "CurrentSource", "ACCurrentSource", "DCCurrentSource",
]


class VoltageSource(Element):
    """Common ideal voltage source and its existing series R-L branch."""

    state_names: ClassVar[tuple[str, ...]] = ()
    outputs_need_inputs: ClassVar[bool] = False
    storage: ClassVar[tuple[StoragePort, ...]] = ()
    has_source: ClassVar[bool] = True
    def __init__(self, output: Any, *, R: float = 0.0, L: float | None = None,
                 phases: int, electrical_domain: str, breakable: bool) -> None:
        self.power_scale, zero, _ = _phase_convention(phases)
        self.phases = phases
        self.state = Empty()
        self.input = Empty()
        self.output = output
        self.emf_port = Port(
            self, "power", voltage=zero, current=zero,
            scale=self.power_scale, electrical_domain=electrical_domain,
        )
        self.ports = (self.emf_port,)
        self.branch = RLBranch(R=R, L=L, phases=phases, breakable=breakable)
        self.branch.port2.electrical_domain = electrical_domain
        self.port = self.branch.port2

    def set_parameters(self, *, voltage: float,
                       r: float, l: float | None) -> bool:
        """Apply source voltage and impedance through the shared parameter path."""
        self.voltage = float(voltage)
        return self.branch.set_parameters(r=r, l=l)

    def declare(self, nb, node, value=None):
        """Declare the ideal source, using its output unless a bound value is supplied."""
        from ..solver import netlist as nl

        return nb.add(nl.VoltageSource(
            node, None,
            nb.value(self.output, "voltage") if value is None else value,
        ))

    def network(self, nb) -> None:
        self.declare(nb, nb.node(self.emf_port))
        nb.supplies(self)

    def subsystems(self) -> dict[str, Any]:
        return {self.name: self, f"{self.name}.branch": self.branch}

    def port_bindings(self) -> tuple[tuple[str, Port], ...]:
        internal = f"{self.name}.source"
        return ((internal, self.emf_port),
                (internal, self.branch.port1),
                (self.bus, self.port))

    def output_bindings(self) -> dict[str, tuple[Any, str]]:
        return {f"{self.name}.i": (self.branch, "i")}

    def signals(self) -> dict[str, float | complex]:
        return {
            f"{self.name}.i": self.branch.output.i,
            **super().signals(),
        }


class ACVoltageSource(VoltageSource):
    """Single- or three-phase sinusoidal voltage source behind a series R-L branch."""

    class Params:
        bus: str = field(metadata={"connection": True, "runtime": False})
        l: float = field(metadata={"quantity": "inductance", "aliases": ("x_pu",),
                                   "exclusive_minimum": 0.0})
        r: float = field(default=0.0, metadata={"quantity": "resistance", "minimum": 0.0})
        v: float | None = field(default=None, metadata={"quantity": "voltage", "finite": True})
        f: float | None = field(default=None, metadata={"exclusive_minimum": 0.0})
        angle: float = field(default=0.0, metadata={"finite": True})

        def resolved(self, base: Any, *, defaults: set[str] | None = None) -> "ACVoltageSource.Params":
            derived = {name for name in ("v", "f") if getattr(self, name) is None}
            if defaults is not None:
                defaults.update(derived)
            return replace(
                self,
                v=base.v_phase_peak if self.v is None else self.v,
                f=base.f0 if self.f is None else self.f,
            )

    Output = record_type("ACVoltageSourceOutput", ("voltage", "phi", "theta"))
    signal_fields = {"angle": "phi"}

    def __init__(self, w0: float, e_peak: float,
                 phi: Optional[Callable[[float], float]] = None, *,
                 R: float = 0.0, L: float | None = None, phases: int = 3,
                 breakable: bool = True) -> None:
        _scale, zero, _ = _phase_convention(phases)
        self.w0, self.voltage = w0, 0.0
        self.phase = None
        self.waveform = ((lambda angle: complex(math.cos(angle), math.sin(angle)))
                         if phases == 3 else math.cos)
        super().__init__(
            self.Output(voltage=zero, phi=0.0, theta=0.0),
            R=R, L=L, phases=phases, electrical_domain="ac", breakable=breakable,
        )
        self.set_parameters(voltage=e_peak, r=R, l=L, phase=phi)

    def set_parameters(self, *, voltage: float, r: float,
                       l: float | None, phase: Optional[Callable[[float], float]]) -> bool:
        """Apply the AC magnitude, phase law and series impedance."""
        self.phase = phase
        return super().set_parameters(voltage=voltage, r=r, l=l)

    def set_outputs(self, t: float) -> None:
        phi = self.phase(t) if self.phase is not None else 0.0
        theta = self.w0 * t + phi
        self.output.phi = phi
        self.output.theta = theta
        self.output.voltage = self.voltage * self.waveform(theta)

    @classmethod
    def uses_standard_outputs(cls, method: Any) -> bool:
        return getattr(method, "__func__", None) is cls.set_outputs

    def cpp_output_stage(self, generator: Any, method: Any):
        return (generator.source_output_lines(self)
                if self.uses_standard_outputs(method) else None)


class DCVoltageSource(VoltageSource):
    """Constant DC voltage source behind a series resistance."""

    class Params:
        bus: str = field(metadata={"connection": True, "runtime": False})
        v: float = field(metadata={"quantity": "voltage", "finite": True})
        r: float = field(metadata={"quantity": "resistance", "exclusive_minimum": 0.0})

    type = "voltage_source"

    Output = record_type("DCVoltageSourceOutput", ("voltage",))

    def __init__(self, voltage: float, *, R: float = 0.0,
                 breakable: bool = False) -> None:
        super().__init__(
            self.Output(voltage=0.0), R=R, phases=1,
            electrical_domain="dc", breakable=breakable,
        )
        self.set_parameters(voltage=voltage, r=R, l=None)

    @property
    def voltage(self) -> float:
        return self.output.voltage

    @voltage.setter
    def voltage(self, value: float) -> None:
        self.output.voltage = float(value)


class CurrentSource(Element):
    """Common ideal current source connected from ground into its power port."""

    state_names: ClassVar[tuple[str, ...]] = ()
    outputs_need_inputs: ClassVar[bool] = False
    storage: ClassVar[tuple[StoragePort, ...]] = ()
    has_source: ClassVar[bool] = True
    signal_fields = {"i": "current"}

    def __init__(self, output: Any, *, phases: int,
                 electrical_domain: str) -> None:
        self.power_scale, zero, _ = _phase_convention(phases)
        self.phases = phases
        self.state = Empty()
        self.input = Empty()
        self.output = output
        self.port = Port(
            self, "power", voltage=zero, current=zero,
            scale=self.power_scale, electrical_domain=electrical_domain,
        )
        self.ports = (self.port,)

    def set_parameters(self, *, current: float) -> bool:
        """Apply the commanded source current."""
        previous = self.current
        self.current = float(current)
        return previous != self.current

    def declare(self, nb, node, value=None):
        """Declare positive current, using its output unless a bound value is supplied."""
        from ..solver import netlist as nl

        return nb.add(nl.CurrentSource(
            None, node,
            nb.value(self.output, "current") if value is None else value,
        ))

    def network(self, nb) -> None:
        self.declare(nb, nb.node(self.port))
        nb.supplies(self)


class ACCurrentSource(CurrentSource):
    """Single- or three-phase sinusoidal current source."""

    Output = record_type("ACCurrentSourceOutput", ("current", "phi", "theta"))
    signal_fields = {"i": "current", "angle": "phi"}

    def __init__(self, w0: float, i_peak: float,
                 phi: Optional[Callable[[float], float]] = None, *,
                 phases: int = 3) -> None:
        _scale, zero, _ = _phase_convention(phases)
        self.w0, self.current = w0, 0.0
        self.phase = None
        self.waveform = ((lambda angle: complex(math.cos(angle), math.sin(angle)))
                         if phases == 3 else math.cos)
        super().__init__(
            self.Output(current=zero, phi=0.0, theta=0.0),
            phases=phases, electrical_domain="ac",
        )
        self.set_parameters(current=i_peak, phase=phi)

    def set_parameters(self, *, current: float,
                       phase: Optional[Callable[[float], float]]) -> bool:
        """Apply the AC magnitude and optional phase law."""
        self.phase = phase
        return super().set_parameters(current=current)

    def set_outputs(self, t: float) -> None:
        phi = self.phase(t) if self.phase is not None else 0.0
        theta = self.w0 * t + phi
        self.output.phi = phi
        self.output.theta = theta
        self.output.current = self.current * self.waveform(theta)


class DCCurrentSource(CurrentSource):
    """Constant DC current source."""

    Output = record_type("DCCurrentSourceOutput", ("current",))

    def __init__(self, current: float) -> None:
        super().__init__(
            self.Output(current=0.0), phases=1, electrical_domain="dc",
        )
        self.set_parameters(current=current)

    @property
    def current(self) -> float:
        return self.output.current

    @current.setter
    def current(self, value: float) -> None:
        self.output.current = float(value)
