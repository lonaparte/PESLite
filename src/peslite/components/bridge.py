"""Bridge topologies, switching devices and simulation models.

Quantities are SI. Every bridge keeps the same AC/DC and held-modulation connections; a concrete
bridge also owns the timing which turns sampled controller commands into its modulation value.
"""
from __future__ import annotations

import math
from dataclasses import field, replace
from typing import Any, ClassVar, Literal, Mapping, NamedTuple

import numpy as np
from numpy.typing import NDArray

from ..control.blocks import A120, phases
from ..solver.energy import Port, StoragePort
from ..solver.model import (ConfigError, Empty, LocatedZero, OutputMethod, _real,
                            _record_fields, record_type)
from ..solver.timing import TIME_EPS, PeriodicClock
from ..assembly.elements import Element, register_topology, topology_type
from .passive import RLBranch
from .pwm import CarrierComparison, Modulator, PWM, ZOH, make_modulator

__all__ = ["ThreePhaseBridge", "SwitchingModel", "PWMAveragingModel", "AveragingModel",
           "BridgeModel",
           "HalfBridge", "FullBridge", "HalfBridgeDiodeConduction",
           "make_topology", "make_bridge"]

class _SwitchingTransition(NamedTuple):
    time_s: float
    kind: str
    current_A: float
    voltage_V: float
    device: str


class _LegGates:
    """Read complementary leg gates from the held or selected switching state."""

    __slots__ = ("model", "q", "gates", "selected")

    def __init__(self, model) -> None:
        self.model, self.q, self.gates, self.selected = model, None, (), None

    def select(self, pattern) -> None:
        """Select one averaged gate pattern during mixture evaluation."""
        self.selected = None if pattern is None else tuple(pattern)

    def __call__(self, leg: int) -> bool:
        if self.selected is not None:
            return self.selected[leg]
        q = self.model.input.q
        same = (q == self.q if isinstance(q, (int, float, complex, np.number))
                and isinstance(self.q, (int, float, complex, np.number)) else q is self.q)
        if not same:
            self.q = q
            self.gates = tuple(
                gate > 0.5 for gate in self.model.topology.pole_gates(q, True)
            )
        return self.gates[leg]


class _BridgeTopology:
    """Common physical conversion-ratio range of an affine bridge switching law."""

    __slots__ = ()
    input_type = record_type("BridgeInput", ("q", "u_dc", "i_c"))
    output_type = record_type("BridgeOutput", ("u_c", "i_dc"))

    @classmethod
    def from_config(cls, cfg: Any):
        """Construct a topology from the fields it declares as applicable."""
        return cls(**{name: getattr(cfg, name) for name in cls.config_fields})

    def ratio_bounds(self):
        """Return componentwise bounds reached by duty ratios in ``[0, 1]``."""
        values = tuple(
            self.switching_state(state)
            for state in np.ndindex(*(2,) * len(self.duty_names))
        )
        if any(np.iscomplexobj(value) for value in values):
            return (
                complex(min(complex(value).real for value in values),
                        min(complex(value).imag for value in values)),
                complex(max(complex(value).real for value in values),
                        max(complex(value).imag for value in values)),
            )
        array = np.asarray(values, dtype=float)
        return np.min(array, axis=0), np.max(array, axis=0)


@register_topology
class ThreePhaseBridge(_BridgeTopology):
    """Three-leg topology used by the existing AC converter model."""

    type = "three_phase_bridge"
    __slots__ = ()
    duty_names = ("d_a", "d_b", "d_c")
    zero = 0j
    power_scale = 1.5
    neutral_duty = 0.5
    reverse_port = False
    unilateral = False
    controlled = True
    upper_controlled = lower_controlled = True
    config_fields = frozenset()
    voltage_factors = (1.0, A120.conjugate(), A120)
    series_devices = 1

    @staticmethod
    def pole_gates(q, switching):
        values = phases(q)
        lo = np.minimum(np.minimum(values[0], values[1]), values[2]).item()
        hi = np.maximum(np.maximum(values[0], values[1]), values[2]).item()
        offset = -lo if switching else 0.5 * (1.0 - hi - lo)
        return tuple(value + offset for value in values)

    @staticmethod
    def switching_state(states):
        a, b, c = states
        return (2.0 / 3.0) * (a + complex(-0.5, math.sqrt(3.0) / 2.0) * b
                              + complex(-0.5, -math.sqrt(3.0) / 2.0) * c)

    @staticmethod
    def pole_currents(current):
        """Currents leaving the three pole midpoints, in modulation-leg order."""
        return phases(current)

    @staticmethod
    def command_duties(output):
        return tuple(output.commands[name] for name in ThreePhaseBridge.duty_names)

class BridgeModel(Element):
    """One bridge topology composed with one simulation form.

    Topology selection binds its power equation once during construction.  The
    output hot path has no topology or simulation-form conditionals.
    """

    class Params:
        """Simulation form, topology, device properties and port configuration."""

        model: Literal["switching", "pwm_averaging", "averaging"] = field(
            default="pwm_averaging", metadata={"structural": True},
        )
        type: str | None = field(default=None, metadata={"structural": True})
        upper_controlled: bool = field(default=True, metadata={"structural": True})
        lower_controlled: bool = field(default=True, metadata={"structural": True})
        reverse_port: bool = field(default=False, metadata={"structural": True})
        external_port: Literal["midpoint", "lower_rail"] = field(
            default="midpoint", metadata={"structural": True},
        )
        switch_resistance: float = field(default=0.0, metadata={"runtime": False})
        diode_resistance: float = field(default=0.0, metadata={"runtime": False})
        parallel_capacitance: float = field(default=0.0, metadata={"runtime": False})

        @property
        def controlled(self) -> bool:
            return self.upper_controlled or self.lower_controlled

        @property
        def pwm_timed(self) -> bool:
            return self.model != "averaging"

        @property
        def neutral_duty(self) -> float:
            return topology_type(self.type).neutral_duty

    state_prefix = "bridge"
    description = "ideal averaging, continuous control"
    capacitor_state_type = record_type("BridgeCapacitorState", ("u_C",))

    state_names: ClassVar[tuple[str, ...]] = ()
    storage: ClassVar[tuple[StoragePort, ...]] = ()
    has_switching_events: ClassVar[bool] = False
    outputs_need_inputs: ClassVar[bool] = True
    dirac: ClassVar[bool] = True
    models_blocked_diodes: ClassVar[bool] = False
    output_stages: ClassVar[tuple[OutputMethod, ...]] = (
        OutputMethod("set_dc_current", inputs=("q", "i_c"), outputs=("i_dc",)),
        OutputMethod("set_ac_voltage", inputs=("q", "u_dc"), outputs=("u_c",)),
    )
    set_dc_current = set_ac_voltage = Element.set_outputs

    def __init__(self, topology=None, *, control: Any = None,
                 parallel_capacitance: float = 0.0,
                 switch_resistance: float = 0.0,
                 diode_resistance: float = 0.0,
                 switching: bool = False) -> None:
        self.control = control
        self.topology = topology if topology is not None else ThreePhaseBridge()
        self.state = Empty()
        zero = self.topology.zero
        self.input = self.topology.input_type(q=zero, u_dc=0.0, i_c=zero)
        self.output = self.topology.output_type(u_c=zero, i_dc=0.0)
        self.output_stages = getattr(self.topology, "output_stages", type(self).output_stages)
        self.dc_port = Port(
            self, "dc", voltage=0.0, current=0.0,
            electrical_domain="dc", standalone="voltage"
        )
        self.power_port = Port(
            self, "power", voltage=zero, current=zero,
            scale=self.topology.power_scale,
            standalone="current"
        )
        self.ports = (self.dc_port, self.power_port)
        self.lower_port = None
        self.modulator = None
        self.state_owner = self
        self._netlist_devices = None
        self._conduction = None
        self.continuous = True
        self.enabled = False
        self._current_transfer = False
        self.ratio_bounds = None
        values = (parallel_capacitance, switch_resistance, diode_resistance)
        if any(not math.isfinite(value) or value < 0.0 for value in values):
            raise ConfigError("bridge capacitance and device resistance must be finite and >= 0")
        self.parallel_capacitance = _real(parallel_capacitance)
        self.device_switch_resistance = _real(switch_resistance)
        self.device_diode_resistance = _real(diode_resistance)
        initialize = getattr(self.topology, "initialize_model", None)
        if initialize is not None:
            initialize(self, self.parallel_capacitance)
        self._device_resistance_sensitive = (
            self.topology.controlled
            and self.device_switch_resistance != self.device_diode_resistance
        )
        if parallel_capacitance > 0.0:
            if (self.device_diode_resistance <= 0.0
                    or (self.topology.controlled and self.device_switch_resistance <= 0.0)):
                raise ConfigError(
                    "bridge.parallel_capacitance requires positive conducting-device resistance"
                )
            self._switching_poles = switching
            self._leg_gates = _LegGates(self)
            self.state = self.capacitor_state_type(u_C=self.topology.zero)
            self.state_names = ("u_C",)
            self.storage = (
                StoragePort("u_C", self.parallel_capacitance, self.topology.power_scale),
            )
            fields = _record_fields(self.output)
            self.output = record_type(
                type(self.output).__name__, (*fields, "i_device", "power_loss")
            )(**{name: getattr(self.output, name) for name in fields})
            self.output.i_device = self.topology.zero
            inputs = ("q", "u_dc") + (("u_lower",) if self.lower_port else ())
            currents = ("i_dc", "i_device")
            if self.lower_port is not None:
                currents += ("i_lower",)
            self.output_stages = (
                OutputMethod("set_ac_voltage", (), ("u_c",)),
                OutputMethod("set_dc_current", inputs, currents),
                OutputMethod("set_power_loss", (), ("power_loss",), rhs=False),
            )
            self.dirac = False
            self.models_blocked_diodes = True
        elif self._device_resistance_sensitive:
            self.dirac = False
        elif self.device_diode_resistance > 0.0:
            self.resistance = self.topology.series_devices * self.device_diode_resistance
            self.dirac = False
            self.output_stages = tuple(
                replace(stage, inputs=tuple(dict.fromkeys((*stage.inputs, "i_c"))))
                if "u_c" in stage.outputs else stage for stage in self.output_stages)

    @property
    def averaged_natural_conduction(self) -> bool:
        """Whether this bridge form owns the filter's cycle-averaged diode conduction."""
        return (
            self.topology.unilateral
            and not self.state_names
            and not self.has_switching_events
        )

    def filter_branch(self, inductance: float, resistance: float) -> RLBranch:
        """Build the scalar filter selected by this bridge's physical conduction model."""
        branch = (_AveragedHalfBridgeFilter if self.averaged_natural_conduction else RLBranch)
        return branch(L=inductance, R=resistance, phases=1)

    def network(self, nb):
        """Declare the bridge as explicit legs or a lossless conversion ratio."""
        from ..solver import netlist as nl

        topology = self.topology
        nb.port_output(self, "u_c", self.power_port, "voltage")
        nb.port_output(self, "i_dc", self.dc_port, "current")
        if self.lower_port is not None:
            nb.port_output(self, "i_lower", self.lower_port, "current")
        if self._current_transfer:
            lower = None if self.lower_port is None else nb.node(self.lower_port)
            nb.add(nl.Transformer(
                nb.node(self.power_port), lower, nb.node(self.dc_port), lower,
                nb.value(self.input, "upper_current_ratio"),
                bounds=(0.0, 1.0),
            ))
            resistance = getattr(self, "resistance", 0.0)
            if resistance:
                nb.add(nl.Dissipation(nb.function(
                    lambda _t: topology.power_scale * resistance
                    * max(0.0, self.input.loss_factor) * abs(self.input.i_c) ** 2,
                    ("loss_factor", "i_c"),
                )))
            nb.losses(self)
            return None
        if self.parallel_capacitance > 0.0:
            capacitor = nb.add(nl.Capacitor(
                nb.node(self.power_port), None, self.parallel_capacitance,
                nb.state(self, "u_C"),
            ))
            if not self._switching_poles:
                nb.mixture(self._gate_patterns, self._leg_gates.select)
            self._netlist_legs(nb)
            nb.node_current_output(
                self, "i_device", nb.node(self.power_port), exclude=(capacitor,)
            )
            return None
        if (self._device_resistance_sensitive or not topology.controlled
                or not (topology.upper_controlled and topology.lower_controlled)):
            return self._netlist_legs(nb)

        three_phase = isinstance(topology.zero, complex)
        ac = nb.node(self.power_port)
        resistance = getattr(self, "resistance", 0.0)
        pole = nb.internal(*((2, 1.5) if three_phase else (1, 1.0))) if resistance else ac
        if resistance:
            nb.add(nl.Resistor(pole, ac, resistance))
        lower = nb.node(self.lower_port) if self.lower_port is not None else None
        nb.add(nl.Transformer(
            pole, lower, nb.node(self.dc_port), lower, nb.value(self.input, "q"),
            bounds=self.ratio_bounds,
        ))
        nb.losses(self)

    def _netlist_legs(self, nb) -> None:
        """Declare one pair of controlled-device/diode positions per bridge leg."""
        from ..solver import netlist as nl

        topology = self.topology
        diode_resistance = self.device_diode_resistance
        switch_resistance = self.device_switch_resistance
        gate = self._leg_gates if self.state_names else _LegGates(self)
        upper = topology.upper_controlled and topology.controlled
        lower = topology.lower_controlled and topology.controlled
        devices = []

        def leg(midpoint, high, low, index):
            pair = (
                nl.Diode(
                    midpoint,
                    high,
                    diode_resistance,
                    gate=(lambda: self.enabled and gate(index)) if upper else None,
                    gated_R_on=switch_resistance if upper else None,
                ),
                nl.Diode(
                    low,
                    midpoint,
                    diode_resistance,
                    gate=(lambda: self.enabled and not gate(index)) if lower else None,
                    gated_R_on=switch_resistance if lower else None,
                ),
            )
            nb.add(*pair)
            devices.extend(pair)
            return pair

        ac, dc = nb.node(self.power_port), nb.node(self.dc_port)
        if (self.lower_port is None and not isinstance(topology.zero, complex)
                and len(topology.voltage_factors) > 1):
            high, low = nb.internal(), nb.internal()
            nb.add(nl.Transformer(high, low, dc, None, ((1.0,),)))
            devices = (*leg(ac, high, low, 0), *leg(None, high, low, 1))
            if self._conduction is not None:
                nb.commutation(self, after=self._mirror_netlist_conduction, diodes=devices)
        else:
            high = nb.internal()
            nb.add(nl.Resistor(dc, high, 0.0))
            if self.lower_port is not None:
                low = nb.internal()
                lower_node = nb.node(self.lower_port)
                nb.add(nl.Resistor(lower_node, low, 0.0))
                leg(ac, high, low, 0)
            else:
                count = len(topology.voltage_factors)
                chain = [ac, *(nb.internal(2, 1.5) for _ in range(count - 1)), None]
                basis = tuple(tuple(float(row == column) for column in range(count))
                              for row in range(count))
                for index, state in enumerate(basis):
                    factor = topology.switching_state(state)
                    column = (
                        (factor.real, factor.imag)
                        if isinstance(topology.zero, complex) else (float(factor),)
                    )
                    midpoint = nb.internal()
                    leg(midpoint, high, None, index)
                    nb.add(nl.Transformer(
                        chain[index], chain[index + 1], midpoint, None,
                        tuple((value,) for value in column),
                    ))
        nb.bind(self._bind_netlist_devices, tuple(devices))
        nb.losses(self)

    def committed_transition_state(self) -> tuple[tuple[bool | None, ...], tuple[bool | None, ...]]:
        """Return committed gate commands and diode conduction by device position."""
        poles = (
            tuple(bool(value > 0.5) for value in self.topology.pole_gates(self.input.q, True))
            if self.topology.controlled else
            (False,) * len(self.topology.duty_names)
        )
        gates = tuple(
            value
            for pole in poles
            for value in (
                self.enabled and pole
                if self.topology.controlled and self.topology.upper_controlled else None,
                self.enabled and not pole
                if self.topology.controlled and self.topology.lower_controlled else None,
            )
        )
        devices = () if self._netlist_devices is None else self._netlist_devices[1]
        diodes = (
            tuple(bool(device.conducting) for device in devices)
            if len(devices) == len(gates)
            else (None,) * len(gates)
        )
        return gates, diodes

    def has_committed_transitions(self) -> bool:
        """Whether carrier or natural-conduction edges are physically resolved."""
        devices = () if self._netlist_devices is None else self._netlist_devices[1]
        return self.has_switching_events or (
            not self.topology.controlled and bool(devices)
        )

    def committed_transitions(self, t: float, before, after):
        """Describe actual device transitions at one committed circuit boundary."""
        before_gates, before_diodes = before
        after_gates, after_diodes = after
        currents = tuple(abs(float(value)) for value in self.topology.pole_currents(
            self.input.i_c
        ))
        voltage = abs(float(self.input.u_dc - getattr(self.input, "u_lower", 0.0)))
        events = []
        for index, (old_gate, new_gate, old_diode, new_diode) in enumerate(zip(
                before_gates, after_gates, before_diodes, after_diodes)):
            leg = index // 2
            device = f"leg_{leg + 1}.{'upper' if index % 2 == 0 else 'lower'}"
            if old_gate is not None and old_gate != new_gate:
                events.append(_SwitchingTransition(
                    float(t), "turn_on" if new_gate else "turn_off",
                    currents[leg], voltage, device,
                ))
            elif old_diode is True and new_diode is False:
                events.append(_SwitchingTransition(
                    float(t), "reverse_recovery", currents[leg], voltage, device,
                ))
        return tuple(events)

    def set_power_loss(self, _t: float) -> None:
        self.output.power_loss = self.dissipated_power()

    def _gate_patterns(self):
        duties = self.topology.pole_gates(self.input.q, False)
        return CarrierComparison.state_fractions(duties)

    def use_current_transfer_ratios(self) -> None:
        """Drive both half-bridge rail currents from explicit conduction ratios."""
        configure = getattr(self.topology, "use_current_transfer_ratios", None)
        if configure is None:
            raise TypeError("the selected topology has no independent rail-current transfer ratios")
        configure(self)

    def zoh_connections(self, label: str) -> dict:
        """An unclocked model has no held modulation input."""
        return {}

    @property
    def on(self) -> bool:
        return self.enabled

    @property
    def event_periods(self) -> list[float]:
        return []

    @property
    def next_control_time(self) -> float:
        return math.inf

    @property
    def control_index(self) -> int:
        return 0

    def previous_control_time(self) -> float:
        return -math.inf

    def control_count(self, t_a: float, t_b: float) -> int:
        return 0

    def next_time(self) -> float:
        return math.inf

    def control_due(self, t: float) -> bool:
        return False

    def fast_edge(self, t: float) -> bool:
        return False

    def reset(self, duties: NDArray[np.float64], on: bool = False) -> None:
        self.enabled = bool(on)

    def start(self, t: float, sync: tuple[float | None, float | None], continued: bool):
        return self.topology.zero

    def actuate(self, t: float, command: tuple[float, Any, complex | float] | None,
                enabled: bool) -> list[Any]:
        self.enabled = bool(enabled)
        return []

    def describe(self) -> str:
        return self.description

    def get_state(self) -> dict[str, Any]:
        return ({} if self._conduction is None else {
            "direction": _real(self._conduction.sign),
            "i_ref": _real(self._conduction.residual),
        })

    def set_state(self, values: Mapping[str, Any]) -> None:
        if self._conduction is None:
            if values:
                raise KeyError(f"unclocked model has no states, got {sorted(values)}")
            return
        unknown = set(values) - {"direction", "i_ref"}
        if unknown:
            raise KeyError(f"diode bridge: no state(s) {sorted(unknown)}")
        if "direction" in values:
            direction = float(values["direction"])
            if direction not in (-1.0, 0.0, 1.0):
                raise ValueError(f"diode bridge direction must be -1, 0 or 1, got {direction}")
            self._conduction.sign = direction
        if "i_ref" in values:
            self._conduction.residual = float(values["i_ref"])
        if self._netlist_devices is not None:
            netlist, devices = self._netlist_devices
            states, currents = self.topology.restore_conduction(
                self._conduction.sign, self._conduction.residual,
            )
            for device, conducting, value in zip(devices, states, currents):
                netlist.set_conducting(device, conducting, value if conducting else 0.0)

    def equation_state_bindings(self) -> dict[str, tuple[Any, str]]:
        """Mutable rectifier memory retained by generated backends when present."""
        if self._conduction is None:
            return super().equation_state_bindings()
        return {
            "direction": (self._conduction, "sign"),
            "i_ref": (self._conduction, "residual"),
            "commutations": (self, "commutations"),
        }

    def _mirror_netlist_conduction(self, t: float, before: Mapping[str, Any]) -> None:
        """Mirror the rectifier diodes into its public discrete state."""
        sign, residual = self.topology.read_conduction(*self._netlist_devices)
        if sign != self._conduction.sign:
            self.commutations += 1
        self._conduction.locate(residual, sign)


class _SampledModel(PWM, BridgeModel):
    """Shared sampled timing for exact-switching and PWM-averaged forms."""

    state_prefix = "pwm"

    def zoh_connections(self, label: str) -> dict:
        return {(self, "q"): label}

    def __init__(self, period: float, load_period: float, control_offset: float,
                 load_offset: float, computation: float,
                 carrier_period: float, modulator: Modulator, topology=None, *,
                 control: Any = None,
                 pattern_sync: str = "interval",
                 dead_time: float = 0.0,
                 dead_time_compensation: bool = False,
                 parallel_capacitance: float = 0.0,
                 switch_resistance: float = 0.0,
                 diode_resistance: float = 0.0) -> None:
        self.pulse_update = None
        self.has_switching_events = not isinstance(modulator, ZOH)
        BridgeModel.__init__(self, topology, control=control,
                             parallel_capacitance=parallel_capacitance,
                             switch_resistance=switch_resistance,
                             diode_resistance=diode_resistance,
                             switching=self.has_switching_events)
        self.ratio_bounds = self.topology.ratio_bounds()
        registers = getattr(modulator, "registers", None)
        carried = tuple(modulator.carried)
        PWM.__init__(
            self,
            period,
            load_period,
            control_offset,
            load_offset,
            computation,
            carrier_period,
            modulator,
            control=control,
            pattern_sync=pattern_sync,
            dead_time=0.0 if self.topology.unilateral else dead_time,
            dead_time_compensation=dead_time_compensation,
            pole_currents=self.topology.pole_currents,
            duty_names=(self.topology.duty_names + carried if registers is None else tuple(registers)),
            switching_state=self.topology.switching_state,
        )
        self.continuous = False
        self.command_registers = (self.topology.command_duties if registers is None
                                else modulator.command_registers)
        if registers is None and carried:
            self.command_registers = lambda output: (*self.topology.command_duties(output),
                                                       *(output.commands[name] for name in carried))
        self.neutral_registers = (
            tuple(modulator.neutral_registers()) if registers is not None
            else (self.topology.neutral_duty,) * len(self.topology.duty_names) + (0.0,) * len(carried)
        )
        self.reset(self.neutral_registers, on=False)

    def actuate(self, t: float, command: tuple[float, Any, Any] | None,
                enabled: bool) -> list[Any]:
        """Accept one sampled command and return bridge inputs which become active at ``t``.

        The bridge owns the computation/load ordering. The converter unit deliberately does not
        know whether the implementation uses compare registers, a delayed averaged command or no
        carrier.
        """
        changes: list[Any] = []
        if command is not None and self.computation == 0.0:
            at, registers, output = command
            self.write(at, registers, bool(output.gates) and enabled,
                       output.theta, output.omega)
        if abs(self.t_load - t) < TIME_EPS:
            changes.append(self.load(t))
        if command is not None and self.computation > 0.0:
            at, registers, output = command
            self.write(at, registers, bool(output.gates) and enabled,
                       output.theta, output.omega)
        changes.extend(self.switches(t))
        return changes


class SwitchingModel(_SampledModel):
    """A bridge topology evaluated at every exact semiconductor switching edge."""


class PWMAveragingModel(_SampledModel):
    """A bridge topology driven by duty ratios held for one PWM interval."""


class _SampledAveragingModel(_SampledModel):
    """An ideal averaged bridge driven by sampled, zero-order-held commands."""

    state_prefix = "command"

    @property
    def event_periods(self) -> list[float]:
        return [self.period]

    def describe(self) -> str:
        return "ideal averaging, sampled control"


class AveragingModel(BridgeModel):
    """Ideal averaged bridge driven directly by the continuous controller output.

    There is no timer, command history, held modulation input or delay state: the controller and
    power stage are evaluated in the same Model RHS plan. A unilateral half bridge may still use
    the configured physical switching period in its external branch's cycle-averaged DCM law;
    that parameter describes conduction physics and does not create simulation events.
    """


def make_topology(cfg: Any):
    """Build the bridge topology selected by ``cfg.type``."""
    return topology_type(cfg.type).from_config(cfg)


def make_bridge(cfg: Any, modulator: Modulator | None = None, topology=None, *,
                continuous: bool | None = None, control: Any = None) -> BridgeModel:
    """Compose a bridge topology with switching, PWM or averaging behavior."""
    topology = topology if topology is not None else make_topology(cfg.bridge)
    pwm = cfg.pwm
    impedance = {"parallel_capacitance": cfg.bridge.parallel_capacitance,
                 "switch_resistance": cfg.bridge.switch_resistance,
                 "diode_resistance": cfg.bridge.diode_resistance}
    if not topology.controlled:
        if modulator is not None:
            raise ValueError("a diode full-bridge rectifier does not use a PWM modulator")
        if pwm is not None and (pwm.dead_time > 0.0 or pwm.dead_time_compensation):
            raise ValueError("PWM dead time requires a controlled bridge")
        return BridgeModel(topology, control=control, switching=True, **impedance)
    if cfg.bridge.model == "averaging":
        if continuous is not False:
            if modulator is not None:
                raise ValueError("a continuously controlled averaging bridge does not use a modulator")
            return AveragingModel(topology, control=control, **impedance)
    if modulator is None:
        modulator = make_modulator(pwm, cfg.base.f0, cfg.bridge)
    control_offset = cfg.ctrl.offset
    if cfg.bridge.model == "averaging":
        actuation = PeriodicClock(
            cfg.ctrl.period,
            (control_offset + cfg.ctrl.computation) % cfg.ctrl.period,
        )
        return _SampledAveragingModel(
            cfg.ctrl.period, actuation.period, control_offset, actuation.offset,
            cfg.ctrl.computation, cfg.ctrl.period,
            modulator,
            topology,
            control=control,
            pattern_sync="interval",
            **impedance,
        )
    model_type = SwitchingModel if cfg.bridge.model == "switching" else PWMAveragingModel
    return model_type(
        cfg.ctrl.period, pwm.load_period, control_offset, pwm.grid_offset, cfg.ctrl.computation,
        pwm.switching_period,
        modulator,
        topology,
        control=control,
        pattern_sync=pwm.pattern_sync,
        dead_time=pwm.dead_time,
        dead_time_compensation=pwm.dead_time_compensation,
        **impedance,
    )


@register_topology
class HalfBridge(_BridgeTopology):
    """One scalar switching leg between upper and lower DC rails.

    Device placement is fixed once at construction.  Setting ``upper_controlled``
    or ``lower_controlled`` to false leaves only that device's diode available.
    The simulation hot path therefore uses the same two gate flags for
    diode-assisted and fully controlled legs.
    """

    input_type = record_type("HalfBridgeInput", (
        "q", "upper_current_ratio", "lower_current_ratio",
        "u_dc", "u_lower", "i_c", "loss_factor",
    ))
    output_type = record_type("HalfBridgeOutput", ("u_c", "i_dc", "i_lower"))
    output_stages: ClassVar[tuple[OutputMethod, ...]] = (
        OutputMethod(
            "set_dc_current", inputs=("q", "i_c"), outputs=("i_dc", "i_lower")
        ),
        OutputMethod(
            "set_ac_voltage", inputs=("q", "u_dc", "u_lower"), outputs=("u_c",)
        ),
    )

    def initialize_model(self, model, parallel_capacitance: float) -> None:
        model.input.loss_factor = 1.0
        external = self.external_port == "lower_rail"
        model.lower_port = Port(
            model,
            "lower",
            standalone="voltage" if external else None,
            grounded=not external,
        )
        model.ports += (model.lower_port,)

    def use_current_transfer_ratios(self, model) -> None:
        model._current_transfer = True

    type = "half_bridge"
    duty_names = ("d",)
    zero = 0.0
    power_scale = 1.0
    neutral_duty = 0.0
    config_fields = frozenset((
        "upper_controlled", "lower_controlled", "reverse_port", "external_port",
    ))
    voltage_factors = (1.0,)
    series_devices = 1
    controlled = True

    @staticmethod
    def pole_gates(q, switching):
        return (q,)
    __slots__ = ("upper_controlled", "lower_controlled", "reverse_port", "external_port")

    def switching_state(self, states) -> float:
        state = states[0]
        return 1.0 - state if self.reverse_port else state

    def pole_currents(self, current):
        """Pole current expressed in the commanded leg's orientation."""
        current = np.real(current)
        return (-current if self.reverse_port else current,)

    @staticmethod
    def command_duties(output):
        return (output.commands["duty"],)

    def __init__(self, *, upper_controlled: bool = True,
                 lower_controlled: bool = True,
                 reverse_port: bool = False,
                 external_port: str = "midpoint") -> None:
        if any(type(value) is not bool for value in (
                upper_controlled, lower_controlled, reverse_port)):
            raise TypeError("controlled-device and port-orientation flags must be bool")
        if not upper_controlled and not lower_controlled:
            raise ConfigError("a half bridge needs at least one controlled device")
        if reverse_port and not lower_controlled:
            raise ConfigError("a reverse half bridge needs a controlled lower device")
        if not reverse_port and not upper_controlled:
            raise ConfigError("a forward half bridge needs a controlled upper device")
        if external_port not in ("midpoint", "lower_rail"):
            raise ConfigError(
                "a half bridge external_port must be 'midpoint' or 'lower_rail'"
            )
        if external_port == "lower_rail" and reverse_port:
            raise ConfigError(
                "a lower-rail external port uses the forward half-bridge orientation"
            )
        self.upper_controlled, self.lower_controlled = upper_controlled, lower_controlled
        self.reverse_port, self.external_port = reverse_port, external_port

    def state_from_duty(self, duty: float) -> float:
        """Return the bridge output ratio produced by its controlled device's duty."""
        return self.switching_state((min(1.0, max(0.0, duty)),))

    @property
    def unilateral(self) -> bool:
        """Whether one device position is diode-only and therefore blocks reverse current."""
        return self.upper_controlled != self.lower_controlled

    def control_values(self, current, voltage, supply):
        """Return canonical control measurements and the topology's feed-forward duty."""
        current, voltage = np.real(current), np.real(voltage)
        if self.external_port == "lower_rail":
            voltage = -voltage
            denominator = supply + voltage
            feedforward = voltage / denominator if denominator > 0.0 else 0.0
        elif self.reverse_port:
            feedforward = 1.0 - supply / voltage if voltage > 0.0 else 0.0
        else:
            feedforward = voltage / supply if supply > 0.0 else 0.0
        return current, voltage, supply, feedforward

class _AveragedHalfBridgeFilter(RLBranch):
    """Filter current state driven by a unilateral half bridge's averaged conduction law."""

    Input = record_type("AveragedHalfBridgeFilterInput", ("di_dt", "loss_factor"))
    state_bounds = {"i": (0.0, None)}
    energy_audit_note = (
        "cycle-averaged DCM current does not have the branch's linear instantaneous "
        "storage function"
    )

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.input = self.Input(di_dt=self.zero, loss_factor=1.0)

    @staticmethod
    def diode_blocks_reverse_current() -> bool:
        return True

    def network(self, nb):
        from ..solver import netlist as nl

        branch = nb.add(nl.CurrentState(
            nb.node(self.port1), nb.node(self.port2), nb.state(self, "i"),
            nb.function(
                lambda _t: self.zero if self.breaker_open else self.input.di_dt,
                ("di_dt",), states=("i",),
            ),
        ))
        nb.output(self, "i", ("branch_current", branch))
        if self.R:
            nb.add(nl.Dissipation(nb.function(
                lambda _t: self.power_scale * self.R
                * max(0.0, self.input.loss_factor) * abs(self.state.i) ** 2,
                ("loss_factor",),
            )))
        nb.losses(self)


class HalfBridgeDiodeConduction:
    """Stateless cycle-averaged conduction relation for a unilateral half bridge.

    One evaluation supplies the branch derivative, bridge current-transfer ratio, copper-loss
    factor and local resolution request.  It is assembled as an ordinary algebraic subsystem so
    every consumer has an explicit model dependency and generated backends trace the same law.
    """

    state_names: ClassVar[tuple[str, ...]] = ()
    outputs_need_inputs: ClassVar[bool] = True
    observer: ClassVar[bool] = True
    Input = record_type(
        "HalfBridgeDiodeConductionInput", ("current", "q", "upper", "lower", "reference")
    )

    class Result(NamedTuple):
        controlled: Any
        diode: Any
        total: Any
        resistance_factor: Any
        derivative: Any
        in_dcm: Any
        upper_current_ratio: Any
        lower_current_ratio: Any

    Output = record_type(
        "HalfBridgeDiodeConductionOutput", (*Result._fields, "maximum_step")
    )
    output_stages: ClassVar[tuple[OutputMethod, ...]] = (
        OutputMethod("set_outputs", inputs=Input.__slots__, outputs=Output.__slots__),
    )

    def __init__(self, switching_period: float, inductance: float, resistance: float,
                 topology: HalfBridge | None = None) -> None:
        self.period = switching_period
        self.inductance = inductance
        self.resistance = resistance
        self.topology = topology if topology is not None else HalfBridge(lower_controlled=False)
        if not isinstance(self.topology, HalfBridge) or not self.topology.unilateral:
            raise TypeError("diode conduction requires a unilateral half-bridge topology")
        self.state = Empty()
        self.input = self.Input()
        self.output = self.Output(
            total=1.0, resistance_factor=1.0, in_dcm=False, maximum_step=math.inf,
        )

    def equations(self, current: Any, q: Any, upper: Any, lower: Any,
                  reference: Any) -> Result:
        """Evaluate conduction between explicit upper, lower and midpoint-reference rails."""
        current = max(0.0, current)
        reverse = self.topology.reverse_port
        duty = 1.0 - q if reverse else q
        direction = -1.0 if reverse else 1.0
        controlled_rail = lower if reverse else upper
        diode_rail = upper if reverse else lower
        controlled_voltage = direction * (controlled_rail - reference)
        diode_voltage = direction * (diode_rail - reference)
        bias = controlled_voltage
        denominator = 2.0 * self.inductance + self.resistance * duty * self.period
        critical = duty * self.period * bias / denominator
        in_dcm = duty > 0.0 and duty < 1.0 and bias > 0.0 and current < critical
        if in_dcm:
            total = max(duty, current / critical)
            controlled = duty / total
            diode = max(0.0, total - duty) / total
            resistance_factor = 4.0 / (3.0 * total)
        else:
            total = 1.0
            controlled = duty
            diode = 1.0 - duty
            resistance_factor = 1.0
        dcm_derivative = total * (
            controlled * controlled_voltage
            + diode * diode_voltage
            - self.resistance * resistance_factor * current
        ) / self.inductance
        upper_current_ratio = diode if reverse else controlled
        lower_current_ratio = controlled if reverse else diode
        derivative = max(0.0, dcm_derivative) if current == 0.0 else dcm_derivative
        return self.Result(
            controlled, diode, total, resistance_factor, derivative, in_dcm,
            upper_current_ratio, lower_current_ratio,
        )

    def set_outputs(self, _t: float) -> None:
        result = self.equations(
            self.input.current, self.input.q, self.input.upper, self.input.lower,
            self.input.reference,
        )
        out = self.output
        (out.controlled, out.diode, out.total, out.resistance_factor,
         out.derivative, out.in_dcm, out.upper_current_ratio,
         out.lower_current_ratio) = result  # unpacked directly: this runs at every RHS evaluation
        out.maximum_step = self.period / 10.0 if result.in_dcm else math.inf

    def rhs(self, _t: float):
        return ()

    def solver_maximum_step(self) -> float:
        """Return the state-dependent resolution limit produced by the latest evaluation."""
        return self.output.maximum_step


@register_topology
class FullBridge(_BridgeTopology):
    """Two half bridges forming one scalar H-bridge.

    By default all four devices are controlled. With ``upper_controlled`` and ``lower_controlled``
    both false only the anti-parallel diodes remain: the bridge is a diode full-bridge rectifier
    without a controller or PWM, optionally with
    ``parallel_capacitance`` across its AC ports.
    """

    type = "full_bridge"
    duty_names = ("d_left", "d_right")
    zero = 0.0
    power_scale = 1.0
    neutral_duty = 0.5
    config_fields = frozenset(("upper_controlled", "lower_controlled"))
    voltage_factors = (0.5, -0.5)
    series_devices = 2

    @staticmethod
    def pole_gates(q, switching):
        if switching:
            return np.maximum(q, 0.0).item(), np.maximum(-q, 0.0).item()
        return 0.5 * (1.0 + q), 0.5 * (1.0 - q)

    __slots__ = ("controlled", "upper_controlled", "lower_controlled")

    def __init__(self, *, upper_controlled: bool = True, lower_controlled: bool = True) -> None:
        if type(upper_controlled) is not bool or type(lower_controlled) is not bool:
            raise TypeError("controlled-device flags must be bool")
        if upper_controlled != lower_controlled:
            raise ConfigError("a full bridge has either four controlled devices or none "
                              "(upper_controlled and lower_controlled must be equal)")
        self.controlled = self.upper_controlled = self.lower_controlled = upper_controlled

    @staticmethod
    def switching_state(states) -> float:
        return states[0] - states[1]

    @staticmethod
    def pole_currents(current):
        """Currents leaving the left and right pole midpoints."""
        current = np.real(current)
        return current, -current

    @staticmethod
    def command_duties(output):
        duty = output.commands["duty"]
        return duty, 1.0 - duty

    def state_from_duty(self, duty: float) -> float:
        """Return the differential bridge ratio produced by a bipolar duty command."""
        return 2.0 * min(1.0, max(0.0, duty)) - 1.0

    reverse_port = False
    unilateral = False

    @staticmethod
    def control_values(current, voltage, supply):
        """Return canonical control measurements and the bipolar feed-forward duty."""
        current, voltage = np.real(current), np.real(voltage)
        feedforward = 0.5 * (1.0 + voltage / supply) if supply > 0.0 else 0.5
        return current, voltage, supply, feedforward

    @staticmethod
    def restore_conduction(sign: float, residual: float):
        """Return diode states and currents represented by one rectifier direction."""
        return (
            (sign < 0.0, sign > 0.0, sign > 0.0, sign < 0.0),
            (-residual, residual, residual, -residual),
        )

    @staticmethod
    def read_conduction(netlist, devices):
        """Return the rectifier direction and located current from its four diodes."""
        (c1, r1), (c2, r2), (c3, _), (c4, _) = (
            netlist.conduction(device) for device in devices
        )
        positive, negative = c2 and c3, c1 and c4
        sign = 1.0 if positive and not negative else -1.0 if negative and not positive else 0.0
        residual = r2 if sign > 0.0 else -r1 if sign < 0.0 else 0.0
        return sign, residual

    def initialize_model(self, model, parallel_capacitance: float) -> None:
        """Bind the configured full bridge's device equations to its execution model."""
        if self.controlled or parallel_capacitance > 0.0:
            return
        model.enabled = True
        model.dirac = False
        model._conduction = LocatedZero()  # sign: conducting direction, 0 while blocked
        model.commutations = 0
        model.description = (
            "diode full-bridge rectifier, exact commutation with discontinuous conduction"
        )
        model.discrete_state_names = ("direction",)
        model.linearization_state_names = ()
        model.commutation_margin = model._device_commutation_margin
        model.commutate = model._device_commutate
