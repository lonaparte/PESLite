"""The system: named buses, branches, sources, units and circuit elements wired into one model.

It also exposes the component operations used by simulation-file events.
"""

from __future__ import annotations

import math
import warnings
from abc import ABC, abstractmethod
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from functools import partial
from typing import Any, Callable, Iterator, Mapping, Optional, Sequence

from .elements import (ELEMENT_TYPES, GROUND, Element, NetworkView, Port,
                       circuit_linear_blocks, circuit_mode_key, circuit_solver_check,
                       circuit_structure, compile_network, lower, register_unit_type,
                       retune_element, unit_type)
from .adc import ADC, ADCSample, MeasurementPorts, PortMeasurement
from ..components.bridge import HalfBridgeDiodeConduction, make_bridge, make_topology
from ..components.passive import Bus, RLBranch
from ..components.dclink import make_dclink
from ..components.pwm import Modulator
from ..components.converter import Converter as ConverterComponent
from ..components.source import ACVoltageSource
from ..control.blocks import phases
from ..control.controller import Controller
from ..control.protection import Protection, ProtectionSample
from ..solver.energy import spec_of
from ..solver.model import ConfigError, Model, gather, scatter
from ..solver.timing import TIME_EPS, PeriodicClock, resolve_clock_offset
from .events import SWITCHABLE, Scenario, SourceScenario
from .control import (continuous_control, control_profile, make_control_modulator,
                      make_controller)
from .syntax import (Change, Params, SimulationParams, UnitParams, _parameterized,
                     _DCConverterUnitFields, _VSCUnitFields, _dc_converter, _split_path,
                     _unit, _unit_leaves, _unit_path)
from ..components.unit import Unit

__all__ = ["Plant", "ConverterRuntime", "VSC", "DCConverter", "System"]


def _sampling_clock(cfg: UnitParams, sim: SimulationParams, continuous: bool) -> PeriodicClock:
    """Return the control or standalone measurement clock for one assembled converter."""
    if not continuous and cfg.ctrl is not None:
        return PeriodicClock(cfg.ctrl.period, cfg.ctrl.offset)
    meas = cfg.meas
    return PeriodicClock(
        sim.output.period if meas.period is None else meas.period,
        meas.offset if cfg.ctrl is None and meas.offset is not None else 0.0,
    )


def _make_protection(cfg: UnitParams, sim: SimulationParams, continuous: bool,
                     current_base: Callable[[UnitParams], float]) -> Protection:
    """Build protection beside the converter controller from the same timing boundary."""
    return _parameterized(
        lambda values: Protection(
            values[0].protection,
            _sampling_clock(values[0], values[1], continuous).period,
            current_base(values[0]),
            rms_available=bool(values[0].meas.rms),
        ),
        (cfg, sim),
    )


class Plant:
    """Shared state and output synchronization for execution and export initialization.

    Units only call ``outputs``, ``hold`` and ``change``. The host owns integration, supplies
    its current state vector and invalidates outputs whenever that state changes.
    """

    def __init__(self, model: Any, state: Any, *,
                 project: Optional[Callable] = None, settle: Optional[Callable] = None,
                 synchronize: Optional[Callable] = None,
                 reconcile: Optional[Callable[[float], None]] = None) -> None:
        self.model, self.state = model, state
        self.project, self.settle, self.reconcile = project, settle, reconcile
        self.inputs_changed = self.zoh_changed = False
        self._synced_at: Optional[float] = None
        self._sync = synchronize or model.sync
        self._sync_zoh = ((getattr(model, "sync_zoh", None) if synchronize is None else None)
                          or (lambda t: self._sync(t, self.state)))

    def invalidate(self) -> None:
        self._synced_at = None

    def read_state(self) -> None:
        """Repack states after a lifecycle or file event, applying the model's bounds."""
        self.state = self.model.get_initial_values()
        if self.project is not None:
            self.state = self.project(self.state)
        self.invalidate()

    def outputs(self, t: float) -> None:
        if self._synced_at != t:
            self._sync(t, self.state)
            self._synced_at = t
        elif self.zoh_changed:
            self._sync_zoh(t)
        self.zoh_changed = False

    def selected_outputs(self, t: float, evaluate: Callable) -> None:
        """Evaluate selected outputs unless the plant and its held inputs are current."""
        if self._synced_at != t or self.zoh_changed:
            evaluate(t, self.state)

    def hold(self, label: str, value: Any, t: float | None = None) -> None:
        changed = self.model.set_zoh_input(label, value, t)
        if changed:
            self.model.update_state_values(self.state, changed)
            self.invalidate()
        self.zoh_changed = True

    @contextmanager
    def change(self, t: float) -> Iterator[None]:
        if self.settle is not None:
            self.settle()
        yield
        if self.reconcile is not None:
            self.reconcile(t)
        invalidate = getattr(self.model, "invalidate_equations", None)
        if invalidate is not None:
            invalidate()
        self.read_state()
        self.inputs_changed = True


class ConverterRuntime(ConverterComponent, ABC):
    """Common runtime interface and lifecycle mechanics for one converter unit."""

    def __init__(self, name: str, cfg: UnitParams, bus: Any, bridge: Any,
                 dclink: Any, controller: Any, protection: Protection) -> None:
        """Bind assembled hardware, electrical references and runtime state."""
        super().__init__(name, bridge, bridge.dc_port, bridge.power_port)
        self.cfg, self.bus = cfg, bus
        self.dclink, self.ctrl, self.protection = dclink, controller, protection
        if bus is None:
            self._bus_voltage_field, self._bus_voltage = None, None
        else:
            self._bus_voltage_field = bus.voltage_field
            self._bus_voltage = lambda: getattr(bus.output, bus.voltage_field)
        self._current_channel = unit_type(cfg.type).current_channel
        self._bind_control_semantics()
        self.scenario = Scenario(cfg.events, f"units.{name}", initial=cfg.connected)
        self.zoh = f"{name}.q"  # model label of the bridge's held switching state

    def _bind_control_semantics(self) -> None:
        """Resolve profile-defined reference meanings once per parameter configuration."""
        profile = None if self.cfg.ctrl is None else control_profile(self.cfg.ctrl)
        name = None if profile is None else profile.dc_voltage_reference
        self._dc_voltage_reference_pu = (
            1.0 if name is None else float(getattr(self.cfg.ctrl.references, name))
        )

    @property
    def dc_bus(self) -> str:
        """The scoped internal bus between this unit's DC link and bridge."""
        return f"{self.name}.bus.dc"

    @property
    def power_bus(self) -> str:
        """The scoped internal bus on this unit's bridge power side."""
        return f"{self.name}.bus.power"

    def _configure_runtime(
        self,
        sim: SimulationParams,
        channel_zeros: Mapping[str, complex | float],
    ) -> None:
        """Build sensing and lifecycle state around the injected control chain."""
        self.clock = _parameterized(
            lambda values: _sampling_clock(values[0], values[1], self.continuous),
            (self.cfg, sim),
        )
        self._clock_index = 0
        self._trip_due = False
        self._track_due = False
        self._write_due: Optional[tuple[float, Any, Any]] = None
        self._initially_connected = False
        self.breaker = True
        self.gates = False

        meas = self.cfg.meas
        channels = ({name: channel_zeros[name] for name in meas.average}
                    if not self.continuous or self.cfg.ctrl is None else {})
        if self.continuous and not (meas.rms or channels or (
                self.cfg.ctrl is None and meas.period is not None)):
            self.adc = None
            self.windowed = self._oversamples = False
            return
        def make_adc(values):
            cfg = values[0]
            control = _sampling_clock(values[0], values[1], self.continuous)
            period = control.period
            sample_period = cfg.meas.period if cfg.meas.period is not None else period
            window = cfg.meas.window if cfg.meas.window is not None else period
            sample_offset = (control.offset if self.continuous
                             else resolve_clock_offset(sample_period, cfg.meas.offset, control.offset))
            return ADC(self.ports, period, sample_period, window, channels,
                       rms=cfg.meas.rms, clocked=cfg.ctrl is None,
                       control_offset=control.offset, sample_offset=sample_offset)

        self.adc = _parameterized(make_adc, (self.cfg, sim))
        self.windowed = self.adc.accumulating
        self.accumulate, self.restart_windows = self.adc.accumulate_to, self.adc.seed
        self._oversamples = self.adc.samples > 1 and not self.adc.independent

    def _check_parts(self) -> None:
        """Reject a controller timed unlike the bridge, or a part outside its protocol."""
        if self.ctrl is not None and bool(getattr(self.ctrl, "continuous", False)) != self.continuous:
            raise TypeError(
                f"{self.name}: the controller and bridge must both be sampled or both be continuous"
            )
        modulator = self.bridge.modulator
        for obj, proto in ((self.ctrl, Controller), (modulator, Modulator)):
            if obj is not None and not isinstance(obj, proto):
                raise TypeError(
                    f"{self.name}: {type(obj).__name__} does not satisfy the {proto.__name__} protocol"
                )

    @abstractmethod
    def subsystems(self) -> dict[str, Any]: ...

    @abstractmethod
    def connections(self) -> dict: ...

    @abstractmethod
    def zoh_connections(self) -> dict: ...

    @abstractmethod
    def port_bindings(self) -> tuple: ...

    def _measurement_connections(self, sources: Mapping[str, Any]) -> dict:
        """Connect continuous controller channels not explicitly rebound by configuration."""
        if not self.continuous or self.ctrl is None:
            return {}
        return {
            (self.ctrl, channel): source
            for channel, source in sources.items()
            if channel not in self.cfg.meas.sources
        }

    def _power_port_bindings(
        self,
        network: tuple[str, Port, Port] | None = None,
    ) -> tuple[tuple[str, Port], ...]:
        """Bind the DC rail and power ports through the common named-bus contract."""
        bindings = [
            (self.dc_bus, self.bridge.dc_port),
            (self.power_bus, self.bridge.power_port),
        ]
        if network is not None:
            external_bus, bridge_side, network_side = network
            bindings.extend((
                (self.power_bus, bridge_side),
                (external_bus, network_side),
            ))
        return tuple(bindings)

    def aliases(self) -> dict[str, str]:
        """Return the aliases ``<unit>.i_c`` (filter current) and ``<unit>.u_dc`` (dc-link voltage)."""
        out = ({f"{self.name}.i_c": f"{self.name}.branch_f.i"}
               if self.branch_f is not None else {})
        if self.cfg.dclink.capacitor is not None:
            out[f"{self.name}.u_dc"] = f"{self.name}.dclink.u_C"
        return out

    def state_parts(self) -> list[tuple[str, Any]]:
        """Return this unit's fixed state owners and their public prefixes."""
        parts = [(self.name, self)]
        if self.ctrl is not None:
            parts.append((f"{self.name}.ctrl", self.ctrl))
        parts.append((f"{self.name}.{self.bridge.state_prefix}", self.bridge.state_owner))
        adc = self.adc
        if adc is not None and (adc.accumulating or adc.independent):
            parts.append((f"{self.name}.meas", adc))
        return parts

    @property
    def periods(self) -> list[float]:
        periods = ([] if self.continuous else [
            *self.bridge.event_periods,
            *(period for period in getattr(self.ctrl, "periods", {}).values() if period),
        ])
        if self.adc is not None:
            periods.extend(self.adc.periods)
        return periods

    @property
    def tripped(self) -> bool:
        return self.protection.tripped

    @property
    def blocked(self) -> bool:
        return self.breaker and not self.gates and not self.tripped

    def next_time(self) -> float:
        if self.continuous:
            next_ = self.clock.at(self._clock_index)
            return next_ if self.adc is None else min(next_, self.adc.next_time())
        bridge = self.bridge
        next_ = bridge.next_time()
        if self.adc.independent:
            next_ = min(next_, self.adc.next_time())
        if self.windowed:
            next_ = min(next_, self.adc.t_window(bridge.next_control_time))
        if self._oversamples:
            next_ = min(next_, self.adc.t_sample(bridge.previous_control_time()))
        return next_

    def get_state(self) -> dict[str, Any]:
        return {
            "tripped": self.tripped,
            "fault": self.protection.fault,
            **{f"prot.{name}": value
               for name, value in self.protection.get_state().items()},
        }

    @property
    def discrete_state_names(self) -> tuple[str, ...]:
        """Unit-owned state is protection/lifecycle state; electrical state belongs to the model."""
        return tuple(self.get_state())

    def set_state(self, values: Mapping[str, Any]) -> None:
        self.protection.set_state({
            name[5:]: value for name, value in values.items() if name.startswith("prot.")
        })
        tripped = values.get("tripped")
        if tripped is None and values.get("fault"):
            tripped = True
        self.protection.restore_latches(tripped, values.get("fault"))
        if self.tripped:
            self.trip(math.nan, "restored")

    def connect(self, on: bool, t: float, ramp: float = 0.0) -> None:
        """Connect or disconnect this converter through the common unit boundary."""
        was_active = self.breaker and self.gates and not self.tripped
        effective = bool(on) and not self.tripped
        self.breaker = effective
        self._update_terminal()
        self._connection_command(effective, t, ramp)
        if self.continuous:
            self._track_due = effective and not was_active
            self._set_gates(effective)
        elif self.branch_f is None:
            self._set_gates(effective and self.bridge.on)

    def retune(self, cfg: Any, paths: list[str], t: float) -> bool:
        """Apply unit parameters and report whether the electrical network changed."""
        network_changed = False
        if any(path.startswith("protection.") for path in paths):
            self.protection.retune(cfg.protection)
        self.cfg = cfg
        self._bind_control_semantics()
        if any(path.startswith("dclink.source.") for path in paths):
            source = cfg.dclink.source
            network_changed = self.dclink.set_source_parameters(
                source.i, source.k, source.v, source.r
            )
        rest = [path for path in paths
                if not path.startswith(("dclink.", "protection."))]
        if rest:
            if self.ctrl is None:
                raise ValueError(f"{self.name}: no controller to retune")
            self.ctrl.retune(cfg, rest, t)
        return network_changed

    def trip(self, t: float, cause: str, plant: Optional[Plant] = None,
             detail: str = "") -> None:
        if plant is not None:
            with plant.change(t):
                self.trip(t, cause, detail=detail)
            return
        self.protection.latch(t, cause, detail)
        self._track_due = False
        self._trip_due = False
        self._shutdown(t)

    def start(self, t: float) -> None:
        """Initialize the source and controller command before loading named control state."""
        initialize = getattr(self.ctrl, "initialize", None)
        if initialize is not None:
            initialize()
        self._initially_connected, since, ramp = self.scenario.at(t)
        start = since if self._initially_connected and math.isfinite(since) else t
        self._connection_command(self._initially_connected, start,
                                 ramp if self._initially_connected else 0.0,
                                 reset=False, at=t)
        if not self._initially_connected or self.continuous:
            return
        states = getattr(self.ctrl, "get_state", None)
        if math.isfinite(since) and states is not None and "startup.steps" in states():
            self.ctrl.set_state({"startup.steps": self.bridge.control_count(since, t)})

    def states_loaded(self) -> None:
        """Apply restored lifecycle and bridge state to the physical port."""
        self.breaker = self._initially_connected and not self.tripped
        self._restore_bridge_state()

    def begin(self, t: float, plant: Plant, continued: bool, window_given: bool) -> None:
        """Track the initial plant state and restore bridge and ADC timing."""
        if self._initially_connected and not continued:
            self.track(t, plant)
        self.begin_timing(t, plant, continued, window_given)

    def track(self, t: float, plant: Plant) -> None:
        """Track control state from instantaneous physical inputs, without advancing time."""
        track = getattr(self.ctrl, "track", None)
        if track is not None:
            plant.outputs(t)
            with plant.change(t):
                track(self._instantaneous_measurement(t))

    def begin_timing(self, t: float, plant: Plant, continued: bool, window_given: bool) -> None:
        """Restore bridge and ADC timing after initial state has been loaded."""
        self._track_due = False
        if self.continuous:
            self._start_continuous_bridge(t)
            self._clock_index = int(self.clock.start_index(t, continued))
            plant.outputs(t)
            if self.adc is not None:
                if not self.adc.integration_anchor_restored:
                    self.adc.seed(t)
                if self.adc.clocked:
                    self.adc.start(t, held=not window_given)
            return
        initial_sync = getattr(self.ctrl, "initial_sync", None)
        sync = initial_sync() if initial_sync is not None else (None, None)
        self._begin_sampled(t, plant, sync, continued, window_given)

    def protection_due(self, t: float) -> bool:
        """Whether fast protection observes this physical boundary."""
        return not self.tripped and (
            self.clock.due(t, self._clock_index)
            if self.continuous else self.bridge.fast_edge(t)
        )

    def protect(self, t: float, plant: Plant) -> bool:
        """Run the common fast over-current path at a physical bridge edge or a continuous
        unit's own protection clock."""
        if not self.protection_due(t):
            return False
        if not self.protection.check_fast(t, self._protection_currents()):
            return False
        event = self.protection.trip
        assert event is not None
        self.trip(event.t, event.cause, plant, event.detail)
        return True

    def sense(self, t: float, plant: Plant) -> Optional[tuple[int, Any]]:
        """Sample, control and protect one converter through the common runtime path."""
        if self.continuous:
            clock_due = self.clock.due(t, self._clock_index)
            adc_due = (self.adc is not None and self.adc.clocked
                       and abs(t - self.adc.next_time()) < TIME_EPS)
            if not clock_due and not adc_due and not self._track_due:
                return None
            plant.outputs(t)
            if self._track_due:
                self.track(t, plant)
                plant.outputs(t)
                self._track_due = False
            if adc_due:
                self.adc.sample_clock(t)
            if not clock_due:
                return None
            if self.ctrl is not None:
                self.ctrl.startup.at(t)
            self._clock_index += 1
            if self.adc is not None and not self.adc.clocked:
                self.adc.sample_rms()
            self._check_sampled_protection(t, self._instantaneous_measurement(t))
            return None
        measurement = self._sample_control(t, plant)
        if measurement is None:
            return None
        self._before_sampled_control(t, measurement)
        output = self.ctrl(t, measurement)
        self._check_sampled_protection(t, measurement, output)
        registers = self.bridge.command_registers(output)
        if self.bridge.dead_time_compensation:
            registers = self.bridge.compensated(
                registers,
                measurement.values[self._current_channel],
            )
        self._write_due = (t, registers, output)
        return self.bridge.control_index, output

    def actuate(self, t: float, plant: Plant) -> bool:
        """Apply pending protection, bridge, gate and ADC-window transitions."""
        tripped_now = self._actuate_sampled(t, plant, self.branch_f is not None or self.breaker)
        if not self.continuous and self.branch_f is None and not self.gates:
            plant.hold(self.zoh, self.bridge.topology.zero, t)
        return tripped_now

    def summary(self) -> dict[str, Any]:
        seen = dict(self.ctrl.summary()) if hasattr(self.ctrl, "summary") else {}
        protection = self.protection.summary()
        protection["alarms"] = list(dict.fromkeys(
            [*seen.pop("alarms", []), *protection["alarms"]]
        ))
        seen.update(protection)
        return seen

    @abstractmethod
    def signals(self) -> dict[str, float | complex]: ...

    def control_inputs(self) -> dict[str, float | complex]:
        """Return instantaneous values at the controller graph's public input ports."""
        return self.control_inputs_from(self.ports.read())

    def control_inputs_from(
        self, values: Mapping[str, complex | float],
    ) -> dict[str, Any]:
        """Adapt named physical measurements through the controller's declared interface."""
        return {} if self.ctrl is None else self.ctrl.control_inputs(values)

    def enabled_subsystems(self) -> tuple[Any, ...]:
        """Return subsystems whose equations are enabled and disabled with the unit gates."""
        return (self.bridge,)

    @property
    def trip_cause(self) -> Optional[str]:
        trip = self.protection.trip
        return trip.cause if trip is not None else None

    def source_preset(self) -> float | None:
        """Return an internal source voltage for initial-state presets."""
        return None

    def _controller_command(self, run: bool, ramp: float = 0.0,
                            t: float | None = None, *, reset: bool = True) -> None:
        """Dispatch one run command through the controller's common lifecycle interface; a
        continuous controller takes it at absolute time ``t``."""
        command = getattr(self.ctrl, "command", None)
        if command is None:
            return
        if self.continuous:
            command(run, ramp, 0.0 if t is None else t, reset=reset)
        else:
            command(run, ramp)

    def _connection_command(self, run: bool, t: float, ramp: float, *, reset: bool = True,
                            at: float | None = None) -> None:
        """Apply one source/controller command; completed initial ramps need no live callback."""
        source_ramp = ramp if at is None or at < t + ramp else 0.0
        self.dclink.connect(run, t, source_ramp)
        self._controller_command(run, ramp, t, reset=reset)

    def _actuate_bridge(self, t: float, plant: Plant, enabled: bool) -> None:
        """Apply one pending command and every bridge edge at the current instant."""
        bridge = self.bridge
        changes = bridge.actuate(t, self._write_due, enabled)
        active = bridge.on and enabled
        if active != self.gates:
            with plant.change(t):
                self._set_gates(active)
        for value in changes:
            plant.hold(self.zoh, value, t)
        self._write_due = None

    def _update_terminal(self) -> None:
        """Apply breaker and gate state to the optional series branch."""
        if self.branch_f is None:
            return
        method = (
            self.branch_f.close_breaker
            if self.breaker and self.gates and not self.tripped
            else self.branch_f.open_breaker
        )
        method()

    def _set_gates(self, on: bool) -> None:
        """Apply one gate state to a filtered or unfiltered named power bus."""
        self.gates = bool(on) and not self.tripped
        if self.branch_f is None:
            self.gates = self.gates and self.breaker
            if not self.continuous:
                self.bridge.input.q = self._held_bridge_command(self.bridge.input.q)
        else:
            self._update_terminal()
        self.bridge.enabled = self.gates

    def _held_bridge_command(self, value: Any) -> Any:
        """Block a sampled command on a disconnected unfiltered power bus."""
        if self.branch_f is None and not self.gates:
            return self.bridge.topology.zero
        return value

    def _shutdown(self, t: float) -> None:
        """Stop controller and power stage through the common unit boundary."""
        self._controller_command(False, 0.0, t)
        self.breaker = False
        self._set_gates(False)
        self.dclink.open_breaker()

    def _restore_bridge_state(self) -> None:
        """Reconcile restored trip, controller and bridge state through one lifecycle path."""
        if self.tripped:
            self._controller_command(False, 0.0, 0.0, reset=False)
        if self.continuous:
            self.bridge.enabled = (
                (self.ctrl is None or self.ctrl.startup.active) and self.breaker and not self.tripped
            )
        self._set_gates(self.bridge.on)

    def _start_continuous_bridge(self, t: float) -> None:
        """Apply continuous startup state to the common bridge/gate boundary."""
        if self.ctrl is not None:
            self.ctrl.startup.at(t)
        self.bridge.enabled = (self.ctrl is None or self.ctrl.startup.active) and self.breaker and not self.tripped
        self._set_gates(self.bridge.enabled)

    @abstractmethod
    def _protection_currents(self) -> tuple[float, ...]:
        """Return instantaneous physical currents used by fast protection."""

    def protection_dependencies(self) -> tuple[tuple[Port, str], ...]:
        """Physical port quantities required before fast protection reads its currents."""
        return ()

    @abstractmethod
    def _protection_sample(self, measurement: Any, output: Any | None) -> ProtectionSample:
        """Adapt one controller-rate observation to common protection quantities."""

    def _startup_complete(self, output: Any | None) -> bool:
        """Startup completion reported by a sampled output, else by the live controller."""
        return ((self.ctrl is None or self.ctrl.startup.complete) if output is None
                else getattr(output, "startup_complete", True))

    def _frequency_deviation(self, output: Any | None) -> float | None:
        """Read an optional synchronization frequency through the common control boundary."""
        source = self.ctrl if output is None else output
        omega = getattr(source, "omega", None)
        if omega is None and self.protection.needs_frequency:
            raise ValueError(
                f"unit {self.name!r}: frequency protection requires the control graph's omega output"
            )
        return None if omega is None else (omega - self.cfg.base.w0) / (2.0 * math.pi)

    def _instantaneous_measurement(self, t: float) -> Any:
        return ADCSample(t=t, values=self.ports.read())

    def _check_sampled_protection(self, t: float, measurement: Any,
                                  output: Any | None = None) -> None:
        if self.tripped:
            return
        sample = self._protection_sample(measurement, output)
        if self.protection.rms_enabled:
            value = self.adc.rms[self._current_channel].value
            sample = replace(sample, rms_current_pu=(
                None if value is None else value / self.protection.i_base
            ))
        if self.protection.check_sampled(t, sample):
            self._trip_due = True

    def measurement_signals(self) -> dict[str, float]:
        if self.adc is None:
            return {}
        signals = {f"{self.name}.meas.{channel}_mean": value
                   for channel, value in self.adc.means.items()}
        signals.update((f"{self.name}.meas.{channel}", value)
                       for channel, value in self.adc.values.items()
                       if channel not in self.adc.channels)
        for channel, window in self.adc.rms.items():
            value = window.value
            signals[f"{self.name}.meas.{channel}_rms"] = math.nan if value is None else value
        return signals

    def _before_sampled_control(self, t: float, measurement: Any) -> None:
        """Run an optional converter-family check immediately before sampled control."""

    def _begin_sampled(
        self,
        t: float,
        plant: Plant,
        sync: tuple[float | None, float | None],
        continued: bool,
        window_given: bool,
    ) -> None:
        plant.hold(
            self.zoh,
            self._held_bridge_command(self.bridge.start(t, sync, continued)),
        )
        plant.outputs(t)
        if self.windowed and not self.adc.integration_anchor_restored:
            self.adc.seed(t)
        bridge = self.bridge
        self.adc.start(
            t,
            bridge.previous_control_time(),
            bridge.next_control_time,
            held=not window_given,
        )

    def _sample_control(self, t: float, plant: Plant) -> Any | None:
        """Run common oversampling and return one controller sample when its interrupt is due."""
        bridge, adc = self.bridge, self.adc
        control, conversion = bridge.control_due(t), adc.conversion_due(t)
        oversample = (not control and self._oversamples
                      and abs(adc.t_sample(bridge.previous_control_time()) - t) < TIME_EPS)
        if not (control or conversion or oversample):
            return None
        plant.outputs(t)
        if conversion:
            adc.convert(t)
        if oversample:
            adc.peek(t)
        return adc.sample(t, held=adc.independent) if control else None

    def _actuate_sampled(self, t: float, plant: Plant, enabled: bool) -> bool:
        """Apply a pending trip, bridge events and the next ADC window."""
        tripped_now = self._trip_due
        if tripped_now:
            self._trip_due = False
            event = self.protection.trip
            assert event is not None
            self.trip(event.t, event.cause, plant, event.detail)
        if self.continuous:
            return tripped_now
        self._actuate_bridge(t, plant, enabled and not self.tripped)
        bridge = self.bridge
        if self.windowed and abs(self.adc.t_window(bridge.next_control_time) - t) < TIME_EPS:
            self.adc.open()
        return tripped_now


class VSC(ConverterRuntime):
    """One converter unit built from its parameter section, connected to ``bus``.

    ``ctrl`` and ``modulator`` replace the parts built from the section. The unit samples with
    ``adc`` and controls a bridge which owns its model-specific actuation timing.
    Events connect or disconnect its filter and DC source and may retune runtime parameters.
    """

    def __init__(self, name: str, cfg: UnitParams, sim: SimulationParams, bus: Any,
                 dclink: Any, *,
                 ctrl: Optional[Controller] = None, modulator: Optional[Modulator] = None) -> None:
        controller = ctrl if ctrl is not None else _parameterized(make_controller, cfg)
        continuous = continuous_control(cfg)
        protection = _make_protection(cfg, sim, continuous, lambda c: c.base.i_phase_peak)
        try:
            bridge = _parameterized(
                lambda c: make_bridge(
                    c,
                    modulator if modulator is not None else (
                        None if continuous_control(c) else make_control_modulator(c)
                    ),
                    continuous=continuous_control(c),
                    control=controller,
                ),
                cfg,
            )
        except ValueError as exc:
            raise ValueError(f"{name}: {exc}") from None
        super().__init__(name, cfg, bus, bridge, dclink, controller, protection)

        # ------------------------------------------------------------ power
        self.continuous = self.bridge.continuous
        self.branch_f = _parameterized(lambda c: RLBranch(L=c.l_f, R=c.r_f), cfg.ac_filter)
        self._diodes_warned = False

        # ------------------------------------------------------------ ADC
        self.ports = MeasurementPorts(
            {
                "u_g": self._bus_voltage,
                "i_c": lambda: self.branch_f.output.i,
                "u_dc": lambda: self.dclink.output.u,
            }
        )
        self._configure_runtime(sim, {"u_g": 0j, "i_c": 0j, "u_dc": 0.0})

        self._check_parts()

    # ---------------------------------------------------------------- assembly
    def subsystems(self) -> dict[str, Any]:
        """Return this unit's blocks keyed by namespaced name."""
        parts = {f"{self.name}.branch_f": self.branch_f,
                 f"{self.name}.bridge": self.bridge}
        if self.continuous:
            parts[f"{self.name}.ctrl"] = self.ctrl
        return parts

    def connections(self) -> dict:
        """Return this unit's internal and measurement wiring."""
        connections = self._measurement_connections({
            "u_g": (self.bus, self._bus_voltage_field),
            "i_c": (self.branch_f, "i"),
            "u_dc": (self.dclink, "u"),
        })
        if self.continuous and self.ctrl is not None:
            connections[(self.bridge, "q")] = (self.ctrl, "q")
        return connections

    def zoh_connections(self) -> dict:
        return {} if self.continuous else self.bridge.zoh_connections(self.zoh)

    def port_bindings(self) -> tuple[tuple[str, Port], ...]:
        """Bind the DC link, bridge, filter and public port through named buses."""
        return self._power_port_bindings((
            self.cfg.bus,
            self.branch_f.port1,
            self.branch_f.port2,
        ))

    # ---------------------------------------------------------------- run instants
    def _before_sampled_control(self, t: float, measurement: ADCSample) -> None:
        if self.blocked and not self.bridge.models_blocked_diodes and not self._diodes_warned:
            self._warn_diodes(t, measurement)

    def _warn_diodes(self, t: float, measurement: ADCSample) -> None:
        latest = measurement.samples[-1] if measurement.samples else measurement
        u_g, u_dc = latest.values["u_g"], latest.values["u_dc"]
        v_ll_peak = math.sqrt(3.0) * abs(u_g)
        if v_ll_peak > u_dc:
            self._diodes_warned = True
            warnings.warn(
                f"t = {t:.6g} s: unit {self.name!r} has blocked gates with peak line voltage "
                f"({v_ll_peak:.4g} V) above dc voltage ({u_dc:.4g} V); its diodes would conduct, "
                "which the open-circuit model leaves out",
                stacklevel=4,
            )

    def signals(self) -> dict[str, float | complex]:
        """Return this unit's recorded signals (SI); outputs must be synced first."""
        return {
            f"{self.name}.i_c": self.branch_f.output.i,
            f"{self.name}.u_g": self._bus_voltage(),
            f"{self.name}.u_dc": self.dclink.output.u,
            f"{self.name}.i_dc": -self.dclink.port.current,
        }

    def _protection_currents(self) -> tuple[float, ...]:
        return tuple(phases(self.branch_f.state.i))

    def _protection_sample(self, measurement: ADCSample,
                           output: Any | None) -> ProtectionSample:
        values = measurement.values
        return ProtectionSample(
            terminal_voltage_pu=abs(values["u_g"]) / self.cfg.base.v_phase_peak,
            frequency_deviation=self._frequency_deviation(output),
            dc_voltage_error_pu=(
                values["u_dc"] / self.cfg.dc_base.v
                - self._dc_voltage_reference_pu
            ),
            startup_complete=self._startup_complete(output),
        )


class DCConverter(ConverterRuntime):
    """Open DC converter unit with the same network boundary as :class:`VSC`.

    Its selected bridge and optional series filter form the Unit. The ordinary DC-link component
    is injected by system assembly and attached to the same named electrical boundary.
    """

    def __init__(self, name: str, cfg: UnitParams, sim: SimulationParams,
                 bus: Any, dclink: Any, *,
                 ctrl: Optional[Any] = None, modulator: Optional[Modulator] = None) -> None:
        topology = make_topology(cfg.bridge)
        controlled = topology.controlled
        if not controlled and ctrl is not None:
            raise TypeError(f"{name}: a diode full-bridge rectifier takes no controller part")
        controller = None if not controlled else ctrl if ctrl is not None else _parameterized(
            lambda c: make_controller(c, topology=topology), cfg,
        )
        continuous = continuous_control(cfg)
        protection = _make_protection(cfg, sim, continuous, lambda c: c.dc_base.i)
        bridge = _parameterized(
            lambda c: make_bridge(
                c,
                modulator if modulator is not None else (
                    None if continuous_control(c) else make_control_modulator(c)
                ),
                topology=topology,
                continuous=continuous_control(c),
                control=controller,
            ),
            cfg,
        )
        super().__init__(name, cfg, bus, bridge, dclink, controller, protection)
        self.continuous = self.bridge.continuous
        self.branch_f = None if cfg.filter is None else _parameterized(
            lambda c: self.bridge.filter_branch(c.l_f, c.r_f), cfg.filter,
        )
        self._blocked_warned = False
        self._external_lower_rail = getattr(topology, "external_port", None) == "lower_rail"
        if self._external_lower_rail and self.branch_f is not None:
            self.branch_f.port2.grounded = True
        power_voltage_port = ((bus, self._bus_voltage_field)
                              if bus is not None else (self.bridge, "u_c"))
        self._control_voltage_port = (
            power_voltage_port if self._external_lower_rail or not topology.reverse_port
            else (self.dclink, "u")
        )
        self._control_supply_port = (
            power_voltage_port if topology.reverse_port else (self.dclink, "u")
        )
        self.conduction = None
        if self.branch_f is not None and self.bridge.averaged_natural_conduction:
            self.conduction = _parameterized(lambda c: HalfBridgeDiodeConduction(
                c.pwm.switching_period,
                c.filter.l_f,
                c.filter.r_f + c.bridge.diode_resistance,
                topology,
            ), cfg)
            self.conduction.local_step_state = self.branch_f
            self.bridge.use_current_transfer_ratios()
        self._check_parts()
        self.ports = MeasurementPorts({
            "current": self._current,
            "voltage": lambda: self._port_value(self._control_voltage_port),
            "vin": lambda: self._port_value(self._control_supply_port),
        })
        channel_zeros = {"current": 0.0, "voltage": 0.0, "vin": 0.0}
        interface = getattr(self.ctrl, "interface", None)
        needs_power = interface is not None and "meas.power" in interface.inputs
        external_bus = cfg.bus if cfg.bus is not None else self.power_bus
        self._power_port, = (
            port for bus_name, port in self.port_bindings() if bus_name == external_bus
        )
        if (needs_power or "power" in cfg.meas.average or "power" in cfg.meas.rms
                or "power" in cfg.meas.sources):
            self.ports.readers["power"] = lambda: -self._power_port.power()
            channel_zeros["power"] = 0.0
            if needs_power:
                self.ctrl.bind_power_port(self._power_port)
        self.power_measurement = (
            PortMeasurement(self._power_port)
            if self.continuous and (needs_power or self.branch_f is None) else None
        )
        if self.branch_f is None:
            self._current_value = self.bridge.power_port, "current", -1.0
            self._protection_current_value = self._current_value
            self._current_feedback = (
                None if self.power_measurement is None
                else (self.power_measurement, "current", -1.0)
            )
            self._current_dependencies = ((self.bridge.power_port, "current"),)
        else:
            self._current_value = self.branch_f.output, "i", 1.0
            self._protection_current_value = self.branch_f.state, "i", 1.0
            self._current_feedback = (self.branch_f, "i")
            self._current_dependencies = ()
        self._configure_runtime(sim, channel_zeros)

    def _before_sampled_control(self, t: float, measurement: ADCSample) -> None:
        """Report once when gated-off devices would conduct through their diodes.

        A sampled bridge without gates applies its zero state; on a port without a series filter
        a nonzero port current then flows through that zero state rather than through the
        anti-parallel diodes, which a diode full-bridge rectifier models.
        """
        if (self.branch_f is None and not self.bridge.models_blocked_diodes
                and not self.gates and not self._blocked_warned
                and abs(measurement.values["current"]) > 1e-6 * max(1.0, self.cfg.dc_base.i)):
            self._blocked_warned = True
            current = measurement.values["current"]
            warnings.warn(
                f"t = {t:.6g} s: unit {self.name!r} has blocked gates while its port carries "
                f"{current:.4g} A; the blocked bridge applies its zero state, not "
                "diode conduction, which requires the bridge's natural-conduction equations",
                stacklevel=4,
            )

    def subsystems(self) -> dict[str, Any]:
        parts = {
            f"{self.name}.bridge": self.bridge,
        }
        if self.branch_f is not None:
            parts[f"{self.name}.branch_f"] = self.branch_f
        if self.conduction is not None:
            parts[f"{self.name}.conduction"] = self.conduction
        if self.continuous and self.ctrl is not None:
            parts[f"{self.name}.ctrl"] = self.ctrl
        if self.power_measurement is not None:
            parts[f"{self.name}.power"] = self.power_measurement
        return parts

    def connections(self) -> dict:
        connections = {}
        if self.conduction is not None:
            assert self.branch_f is not None
            connections.update({
                (self.conduction, "current"): (self.branch_f, "i"),
                (self.conduction, "upper"): (self.dclink, "u"),
                (self.branch_f, "di_dt"): (self.conduction, "derivative"),
                (self.branch_f, "loss_factor"): (
                    self.conduction, "resistance_factor",
                ),
                (self.bridge, "upper_current_ratio"): (
                    self.conduction, "upper_current_ratio",
                ),
                (self.bridge, "loss_factor"): (self.conduction, "resistance_factor"),
                (self.bridge, "i_c"): (self.branch_f, "i"),
            })
            if self._external_lower_rail:
                connections[(self.conduction, "lower")] = self._control_voltage_port
            else:
                connections[(self.conduction, "reference")] = (
                    self._control_supply_port
                    if self.bridge.topology.reverse_port
                    else self._control_voltage_port
                )
        if self.continuous and self.ctrl is not None:
            measurements = {
                "current": self._current_connection(),
                "voltage": self._control_voltage_port,
                "vin": self._control_supply_port,
            }
            if "meas.power" in self.ctrl.interface.inputs:
                measurements["power"] = (self.power_measurement, "power")
            connections.update(self._measurement_connections(measurements))
            connections[(self.bridge, "q")] = (self.ctrl, "q")
            if self.conduction is not None:
                connections[(self.conduction, "q")] = (self.ctrl, "q")
        return connections

    def zoh_connections(self) -> dict:
        if self.continuous:
            return {}
        connections = self.bridge.zoh_connections(self.zoh)
        if self.conduction is not None:
            connections[(self.conduction, "q")] = self.zoh
        return connections

    def port_bindings(self) -> tuple:
        if self.branch_f is None:
            return self._power_port_bindings()
        if self._external_lower_rail:
            assert self.bridge.lower_port is not None
            return (
                *self._power_port_bindings(),
                (self.power_bus, self.branch_f.port1),
                (self.cfg.bus, self.bridge.lower_port),
            )
        if self.bridge.topology.reverse_port:
            bridge_side, network_side = self.branch_f.port2, self.branch_f.port1
        else:
            bridge_side, network_side = self.branch_f.port1, self.branch_f.port2
        return self._power_port_bindings((self.cfg.bus, bridge_side, network_side))

    def signals(self) -> dict[str, float]:
        return {
            f"{self.name}.i_c": self._current(),
            f"{self.name}.u_g": (
                self._bus_voltage()
                if self.bus is not None else self.bridge.output.u_c
            ),
            f"{self.name}.u_dc": self.dclink.output.u,
            f"{self.name}.i_dc": self.bridge.output.i_dc,
        }

    def source_preset(self) -> float:
        source = self.cfg.dclink.source
        return source.v if source.type == "voltage" else self.cfg.dclink.vdc_ref

    def _current(self) -> float:
        record, field, factor = self._current_value
        return factor * getattr(record, field)

    def _current_connection(self) -> Any:
        if self._current_feedback is None:
            raise RuntimeError(f"{self.name}: continuous current feedback needs a port measurement")
        return self._current_feedback

    def _protection_currents(self) -> tuple[float, ...]:
        record, field, factor = self._protection_current_value
        return (factor * getattr(record, field),)

    def protection_dependencies(self) -> tuple[tuple[Port, str], ...]:
        return self._current_dependencies

    def _protection_sample(self, measurement: ADCSample,
                           output: Any | None) -> ProtectionSample:
        values = measurement.values
        return ProtectionSample(
            terminal_voltage_pu=abs(values["voltage"]) / self.cfg.dc_base.v,
            frequency_deviation=self._frequency_deviation(output),
            dc_voltage_error_pu=(
                float(self.dclink.output.u) / self.cfg.dc_base.v - 1.0
            ),
            startup_complete=self._startup_complete(output),
        )

    @staticmethod
    def _port_value(port: tuple[Any, str]) -> float:
        subsystem, field = port
        return getattr(subsystem.output, field)


def _start_connections(system, p: Params, t: float) -> None:
    """Initialize each connection through its owner, once, before restoring control state."""
    for section in SWITCHABLE:
        owners = getattr(system, "named_elements" if section == "elements" else section, {})
        for name, owner in owners.items():
            start = getattr(owner, "start", None)
            if start is not None:
                start(t)
            else:
                target = f"{section}.{name}"
                if not Scenario(p.changes, target).connected(t):
                    system.switch(target, False, t)


def _names(values) -> list[str]:
    """Return sortable labels for configuration keys which may contain runtime objects."""
    return sorted(repr(value) for value in values)


def _check_unique(target: Mapping, values: Mapping, what: str) -> None:
    """Reject keys already owned by an assembly mapping."""
    overlap = set(target) & set(values)
    if overlap:
        raise ConfigError(f"{what} collision: {_names(overlap)}")


def _merge_unique(target: dict, values: Mapping, what: str) -> None:
    """Merge a named assembly mapping after checking ownership."""
    _check_unique(target, values, what)
    target.update(values)


def _merge_matching(target: dict, values: Mapping, what: str) -> None:
    """Merge keys whose repeated values agree, rejecting only conflicting definitions."""
    conflicts = {key for key in set(target) & set(values) if target[key] != values[key]}
    if conflicts:
        raise ConfigError(f"{what} collision: {_names(conflicts)}")
    target.update(values)


@dataclass(frozen=True)
class _UnitPort:
    """One named Unit boundary, preserving its rating owner through composition."""

    bus: str
    owner: str
    phases: int = 1
    electrical_domain: Optional[str] = None

    def __post_init__(self) -> None:
        if self.electrical_domain not in (None, "ac", "dc"):
            raise ValueError(
                "unit-port electrical_domain must be 'ac', 'dc' or None, got "
                f"{self.electrical_domain!r}"
            )


@dataclass
class _UnitAssembly:
    """One configuration node expanded into runtime leaf units and shared subsystems."""

    units: dict[str, Unit] = field(default_factory=dict)
    components: tuple[Element, ...] = ()
    subsystems: dict[str, Any] = field(default_factory=dict)
    signal_sources: tuple[Any, ...] = ()
    attached_ports: tuple[tuple[str, Port], ...] = ()
    ports: dict[str, _UnitPort] = field(default_factory=dict)
    default_port: Optional[str] = None
    unit_port_bindings: dict[str, tuple[_UnitPort, ...]] = field(default_factory=dict)
    endpoints: dict[str, _UnitPort] = field(default_factory=dict)

    def port(self, name: Optional[str] = None) -> _UnitPort:
        """Return a named port, or this Unit's explicitly selected default port."""
        if name is None:
            if len(self.ports) == 1:
                return next(iter(self.ports.values()))
            name = self.default_port
        if name is None or name not in self.ports:
            raise ConfigError(
                f"unit port {name!r} is unavailable; known ports: {sorted(self.ports)}"
            )
        return self.ports[name]

    def attach(self, physical_port: Port, where: str, port: Optional[str] = None) -> None:
        """Attach one physical port to a named Unit port or its default port."""
        try:
            selected = self.port(port)
        except ConfigError as exc:
            raise ConfigError(f"{where}: {exc}") from None
        self.attached_ports += ((selected.bus, physical_port),)

    def include(self, other: "_UnitAssembly") -> None:
        """Merge one child assembly while preserving its single public unit mapping."""
        _check_unique(self.units, other.units, "assembled unit name")
        _check_unique(self.subsystems, other.subsystems, "assembled subsystem name")
        self.units.update(other.units)
        self.components += other.components
        self.subsystems.update(other.subsystems)
        self.signal_sources += other.signal_sources
        self.attached_ports += other.attached_ports
        _merge_unique(self.endpoints, other.endpoints, "unit endpoint")
        for target, ports in other.unit_port_bindings.items():
            existing = self.unit_port_bindings.setdefault(target, ())
            self.unit_port_bindings[target] = existing + tuple(
                port for port in ports if port not in existing
            )


def _validate_electrical_domains(
    endpoints: Mapping[str, _UnitPort],
    passive_groups: tuple[tuple[tuple[str, Port], ...], ...],
    physical_bindings: tuple[tuple[str, Port], ...],
    resolve_bus: Callable[[str], str],
) -> None:
    """Reject only explicit AC/DC constraints joined by domain-neutral circuitry."""
    adjacent: dict[str, set[str]] = {}

    def node(name: str) -> str:
        resolved = resolve_bus(name)
        adjacent.setdefault(resolved, set())
        return resolved

    for group in passive_groups:
        buses = tuple(dict.fromkeys(
            node(name) for name, _terminal in group if name != GROUND
        ))
        if buses:
            first = buses[0]
            for other in buses[1:]:
                adjacent[first].add(other)
                adjacent[other].add(first)

    constraints: list[tuple[str, str, str]] = []
    seen_ports: set[int] = set()
    for name, port in endpoints.items():
        if id(port) in seen_ports or port.electrical_domain is None:
            continue
        seen_ports.add(id(port))
        constraints.append((node(port.bus), port.electrical_domain, f"unit port {name}"))
    for bus, port in physical_bindings:
        if bus != GROUND and port.electrical_domain is not None:
            label = f"{type(port.component).__name__}.{port.name}"
            constraints.append((node(bus), port.electrical_domain, label))

    by_bus: dict[str, list[tuple[str, str]]] = {}
    for bus, domain, label in constraints:
        by_bus.setdefault(bus, []).append((domain, label))
    visited: set[str] = set()
    for start in adjacent:
        if start in visited:
            continue
        pending = [start]
        domains: dict[str, str] = {}
        while pending:
            bus = pending.pop()
            if bus in visited:
                continue
            visited.add(bus)
            pending.extend(adjacent[bus] - visited)
            for domain, label in by_bus.get(bus, ()):
                domains.setdefault(domain, label)
        if len(domains) > 1:
            raise ConfigError(
                "electrical-domain conflict: connected network contains "
                f"AC constraint {domains['ac']!r} and DC constraint {domains['dc']!r}"
            )


def _source_scenario(p: Params, path: str, select: Callable[[Params], Any]) -> SourceScenario:
    """Construct a source timeline using one parameter path and selector."""
    paths = {f"{path}.{field}" for field in ("v", "f", "angle")}
    steps = [(change.t, select(change.params)) for change in p.changes
             if paths.intersection(change.values)]
    return SourceScenario(select(p), p.base.f0, steps)


def assemble_source(name: str, p: Params, t0: float, phases: int) -> ACVoltageSource:
    """Construct one configured AC source without a separate assembly wrapper."""
    cfg, base = p.sources[name], p.base
    scenario = _source_scenario(p, f"sources.{name}", lambda q: q.sources[name])
    source = _parameterized(
        lambda values: ACVoltageSource(
            values[0].w0, *scenario.law(t0), R=values[1].r, L=values[1].l,
            phases=values[2],
        ), (base, cfg, phases),
    )
    source.name, source.bus, source.cfg = name, cfg.bus, cfg
    source.scenario = scenario
    return source


def set_source_parameters(source: ACVoltageSource, cfg: Any,
                          paths: list[str], t: float) -> bool:
    """Resolve the source timeline and apply it through the common parameter path."""
    voltage, phase = source.voltage, source.phase
    if "v" in paths or "f" in paths or "angle" in paths:
        resolved_voltage, resolved_phase = source.scenario.law(t)
        if "v" in paths:
            voltage = resolved_voltage
        if "f" in paths or "angle" in paths:
            phase = resolved_phase
    source.cfg = cfg
    return source.set_parameters(
        voltage=voltage, r=cfg.r, l=cfg.l, phase=phase,
    )


def _part(parts: Mapping[str, Any], name: str, suffix: str = "") -> Any:
    key = f"{name}.{suffix}" if suffix else name
    return parts.get(key)


def _assemble_dclink(name: str, cfg: Any, parts: Mapping[str, Any]) -> Any:
    """Construct the ordinary DC-link component attached to a Unit's DC port."""
    link = _part(parts, name, "dclink") or _parameterized(
        lambda c: make_dclink(c.dclink), cfg,
    )
    link.name, link.cfg, link.model = f"{name}.dclink", cfg.dclink, link
    link.assembled_port_bindings = ((f"{name}.bus.dc", link.port),)
    link.assembled_series_connections = {}
    return link


def _converter_assembly(name: str, cfg: Any, unit: Unit, dclink: Any,
                        power_components: tuple[str, ...]) -> _UnitAssembly:
    """Finish the common public-port assembly around one physical converter."""
    spec = unit_type(cfg.type)
    power_bus = cfg.bus or unit.power_bus
    ports = {
        "dc": _UnitPort(unit.dc_bus, name, electrical_domain="dc"),
        "power": _UnitPort(
            power_bus,
            name,
            phases=spec.phases,
            electrical_domain=spec.power_domain,
        ),
    }
    bindings = {
        unit.dc_bus: (ports["dc"],),
        power_bus: (ports["power"],),
        f"{name}.dclink": (ports["dc"],),
        **{f"{name}.{part}": (ports["power"],) for part in power_components},
    }
    return _UnitAssembly(
        units={name: unit},
        components=(dclink,),
        ports=ports,
        default_port=spec.default_port,
        unit_port_bindings=bindings,
    )


def _assemble_vsc(name: str, cfg: Any, system: "System",
                  parts: Mapping[str, Any]) -> _UnitAssembly:
    dclink = _assemble_dclink(name, cfg, parts)
    unit = _part(parts, name) or VSC(
        name,
        cfg,
        system.p.simulation,
        system.buses[cfg.bus],
        dclink,
        ctrl=_part(parts, name, "ctrl"),
        modulator=_part(parts, name, "modulator"),
    )
    return _converter_assembly(name, cfg, unit, dclink, ("branch_f",))


def _assemble_dc_converter(name: str, cfg: Any, system: "System",
                           parts: Mapping[str, Any]) -> _UnitAssembly:
    dclink = _assemble_dclink(name, cfg, parts)
    unit = _part(parts, name) or DCConverter(
        name,
        cfg,
        system.p.simulation,
        system.buses[cfg.bus] if cfg.bus is not None else None,
        dclink,
        ctrl=_part(parts, name, "ctrl"),
        modulator=_part(parts, name, "modulator"),
    )
    power_components = []
    if unit.branch_f is not None:
        power_components.append("branch_f")
    if unit.conduction is not None:
        power_components.append("conduction")
    return _converter_assembly(name, cfg, unit, dclink, tuple(power_components))

def _assemble_unit(name: str, cfg: Any, system: "System",
                   parts: Mapping[str, Any]) -> _UnitAssembly:
    assembly = unit_type(cfg.type, f"units.{name}.type").assembler(name, cfg, system, parts)
    try:
        assembly.port()
    except ConfigError as exc:
        raise ConfigError(f"units.{name}: {exc}") from None
    assembly.endpoints[name] = assembly.port()
    assembly.endpoints.update({f"{name}.{port}": value
                               for port, value in assembly.ports.items()})
    return assembly


class System:
    """Buses, branches, sources, units and elements wired into one model."""

    def __init__(self, p: Params, parts: Optional[Mapping[str, Any]] = None) -> None:
        """Build the system described by ``p``, including registered ``elements`` entries.

        parts: replacement units or unit parts keyed ``"<unit>"``, ``"<unit>.ctrl"`` or
        ``"<unit>.modulator"``.
        """
        self.p = p
        parts = dict(parts or {})
        base = p.base
        # ---------------------------------------------------------- construct parts
        # A capacitor gives the bus a physical state; otherwise it remains a connection point.
        def make_bus(values):
            cfg, system_base = values
            return Bus(
                cfg.c,
                cfg.r_d,
                u0=(system_base.v_phase_peak
                    if cfg.c is not None and cfg.phases == 3 else 0.0),
                phases=cfg.phases,
            )

        self.buses = {
            name: _parameterized(make_bus, (cfg, base))
            for name, cfg in p.buses.items()
        }
        assembled = _UnitAssembly()
        for name, cfg in p.units.items():
            assembled.include(_assemble_unit(name, cfg, self, parts))
        self.units = assembled.units
        self.composite_signal_sources = assembled.signal_sources
        self._unit_port_bindings = assembled.unit_port_bindings

        # ---------------------------------------------------------- collect interfaces
        subsystems: dict[str, Any] = dict(self.buses)
        _merge_unique(subsystems, assembled.subsystems, "subsystem name")
        connections: dict = {}
        configured_connections: list[tuple[tuple[Any, str], str, str]] = []
        connection_targets: set[tuple[Any, str]] = set()

        def claim_connections(targets, where: str) -> None:
            """Assign each model input to one connection mechanism during assembly."""
            targets = set(targets)
            unknown = [
                (type(subsystem).__name__, field)
                for subsystem, field in targets
                if not hasattr(getattr(subsystem, "input", None), field)
            ]
            if unknown:
                raise ConfigError(f"{where}: unknown input target: {_names(unknown)}")
            overlap = connection_targets & targets
            if overlap:
                raise ConfigError(f"{where}: input target is already driven: {_names(overlap)}")
            connection_targets.update(targets)

        bus_ports: dict[str, list[Port]] = {
            name: ([] if node.port is None else [node.port])
            for name, node in self.buses.items()
        }
        continuous_bus_signals = {
            id(unit.bus) for unit in self.units.values()
            if unit.continuous and unit.ctrl is not None
        }
        network_buses = {**assembled.endpoints, **self.buses}

        def resolve_bus(name: str) -> str:
            port = assembled.endpoints.get(name) if name not in self.buses else None
            return port.bus if port is not None else name

        self.sources = {
            name: assemble_source(
                name, p, p.simulation.initial.t, network_buses[cfg.bus].phases
            )
            for name, cfg in p.sources.items()
        }
        self.branches = {
            name: _parameterized(
                lambda values, name=name: RLBranch.from_config(
                    name, values[0], network_buses, values[1],
                    section="branches", breakable=True,
                ),
                (cfg, p),
            )
            for name, cfg in p.branches.items()
        }
        self.named_elements = {name: _parameterized(
                                  lambda values, name=name: ELEMENT_TYPES[values[0].type](
                                      name, values[0], network_buses, values[1]), (cfg, p))
                               for name, cfg in p.elements.items()}

        scoped_elements = (
            *(("branches", element) for element in self.branches.values()),
            *(("sources", element) for element in self.sources.values()),
            *(("units", element) for element in self.units.values()),
            *(("units", element) for element in assembled.components),
            *(("elements", element) for element in self.named_elements.values()),
        )
        elements = tuple(element for _section, element in scoped_elements)
        element_ports = tuple(
            (element, tuple(element.port_bindings()),
             dict(element.series_connections()))
            for element in elements
        )
        # ---------------------------------------------------------- attach physical ports
        for section, element in scoped_elements:
            declared = element.subsystems()
            scoped = {
                (f"{section}.{name}"
                 if name == element.name and name in subsystems else name): subsystem
                for name, subsystem in declared.items()
            }
            _merge_unique(subsystems, scoped, "subsystem name")
        transition_bindings = []
        for element in elements:
            declare = getattr(element, "transition_bindings", None)
            if not callable(declare):
                continue
            for source_name, consumer in declare():
                source = subsystems.get(source_name)
                if source is None:
                    raise ConfigError(
                        f"{type(element).__name__}.transition_bindings(): "
                        f"unknown subsystem {source_name!r}"
                    )
                transition_bindings.append((source, consumer))
        physical_bindings = assembled.attached_ports + tuple(
            binding for _element, bindings, _series in element_ports for binding in bindings
        )
        passive_groups = tuple(
            bindings for element, bindings, _series in element_ports
            if getattr(element, "domain_transparent", False)
        )
        _validate_electrical_domains(
            assembled.endpoints, passive_groups, physical_bindings, resolve_bus
        )

        bound_endpoints: dict[int, str] = {}

        def attach_bindings(element: Any, bindings: tuple[tuple[str, Port], ...]) -> None:
            for bus_name, port in bindings:
                if not isinstance(port, Port):
                    raise TypeError(
                        f"{type(element).__name__}.port_bindings() returned "
                        f"{type(port).__name__}, not Port"
                    )
                endpoint = GROUND if bus_name == GROUND else resolve_bus(bus_name)
                previous = bound_endpoints.setdefault(id(port), endpoint)
                if previous != endpoint:
                    raise ConfigError(
                        f"{type(element).__name__}.{port.name} is connected to both "
                        f"{previous!r} and {endpoint!r}"
                    )
                if endpoint == GROUND:
                    port.standalone = None
                    port.grounded = True
                else:
                    if port.grounded:
                        raise ConfigError(
                            f"{type(element).__name__}.{port.name} is internally grounded and "
                            f"cannot also connect to {endpoint!r}"
                        )
                    bus_ports.setdefault(endpoint, []).append(port)

        attach_bindings(assembled, assembled.attached_ports)
        configured_elements = {id(element) for element in self.named_elements.values()}

        def attach_order(entry: tuple) -> int:
            """Plain elements attach first, so a series inlet finds the two ports it joins, then
            series elements, then configured elements."""
            element, _bindings, series_connections = entry
            return 1 if series_connections else 2 if id(element) in configured_elements else 0

        for element, element_bindings, series_connections in sorted(element_ports, key=attach_order):
            for bus, inlet in series_connections.items():
                attached = bus_ports.setdefault(resolve_bus(bus), [])
                if len(attached) != 2:
                    raise ConfigError(
                        f"series inlet {bus!r} needs a node joining exactly two ports, "
                        f"got {len(attached)}"
                    )
                bus_ports.setdefault(resolve_bus(inlet), []).append(attached.pop())
            attach_bindings(element, element_bindings)
        for name, bus in self.buses.items():
            attached = bus_ports[name]
            if (len(attached) == 1 and attached[0] is bus.port
                    and not bus.state_names and id(bus) not in continuous_bus_signals):
                subsystems.pop(name)
                attached.clear()
                bus.port = None
        # ---------------------------------------------------------- bind signal inputs
        circuit_model = p.simulation.solver.circuit_model
        for element in elements:
            own_connections = element.connections()
            claim_connections(own_connections, f"{type(element).__name__}.connections()")
            for target, source in own_connections.items():
                if isinstance(source, str):
                    configured_connections.append(
                        (target, source, f"{type(element).__name__}.connections()")
                    )
                else:
                    connections[target] = source
        physical_outputs: dict[str, tuple[Any, str]] = {}
        for element in elements:
            _merge_unique(
                physical_outputs, element.output_bindings(), "physical output name"
            )
        zoh: dict = {}
        for unit in self.units.values():
            own_zoh = unit.zoh_connections()
            claim_connections(own_zoh, f"unit {unit.name!r} zero-order hold")
            _merge_unique(zoh, own_zoh, "zero-order-hold connection target")
        # Resolve configured physical outputs once, before Model schedules its dependencies.
        port_measurements = {}

        def physical_output(source: str, where: str, target_value: Any):
            binding = physical_outputs.get(source)
            if binding is not None:
                subsystem, output = binding
            else:
                owner, separator, output = source.rpartition(".")
                subsystem = subsystems.get(owner) if separator else None
                if subsystem is None and owner in network_buses and output in (
                        "voltage", "current", "power"):
                    bus = resolve_bus(owner)
                    if bus not in port_measurements:
                        ports = bus_ports.get(bus, ())
                        if not ports:
                            raise ConfigError(
                                f"{where}: bus {owner!r} has no connected electrical port"
                            )
                        port = ports[0]
                        observer = PortMeasurement(port)
                        _merge_unique(subsystems, {f"measurements.{owner}": observer},
                                      "subsystem name")
                        port_measurements[bus] = observer
                    subsystem = port_measurements[bus]
                if subsystem is None or not hasattr(subsystem.output, output):
                    raise ConfigError(f"{where}: unknown physical output {source!r}")
            if (isinstance(getattr(subsystem.output, output), complex)
                    and not isinstance(target_value, complex)):
                raise ConfigError(f"{where}: a complex output cannot drive a scalar input")
            return subsystem, output

        def connect_source(target: tuple[Any, str], source: str, where: str) -> None:
            target_subsystem, target_input = target
            connections[target] = physical_output(
                source, where, getattr(target_subsystem.input, target_input)
            )

        for target, source, where in configured_connections:
            connect_source(target, source, where)

        for unit in self.units.values():
            for channel, source in unit.cfg.meas.sources.items():
                where = f"units.{unit.name}.meas.sources.{channel}"
                subsystem, output = physical_output(source, where, unit.ports.value(channel))
                unit.ports.readers[channel] = (
                    lambda sub=subsystem, field=output: getattr(sub.output, field)
                )
                if unit.continuous and unit.ctrl is not None:
                    if not hasattr(unit.ctrl.input, channel):
                        raise ConfigError(f"units.{unit.name}.meas.sources.{channel}: "
                                          "controller has no matching continuous input")
                    target = (unit.ctrl, channel)
                    claim_connections((target,), where)
                    connections[target] = (subsystem, output)
        # ---------------------------------------------------------- lower physical circuits
        declarations = {id(subsystem): compile_network(subsystem)
                        for subsystem in subsystems.values()}
        subsystems, connections, zoh, circuit = lower(
            circuit_model, subsystems, connections, zoh, bus_ports, declarations
        )
        self.circuits = () if circuit is None else (circuit,)
        protection_outputs = []
        for unit in self.units.values():
            for port, quantity in unit.protection_dependencies():
                matches = tuple(
                    dependency
                    for owner in self.circuits
                    if (dependency := owner.port_output_dependency(port, quantity)) is not None
                )
                if len(matches) != 1:
                    raise ConfigError(
                        f"unit {unit.name!r}: fast-protection {quantity} must belong to "
                        "exactly one assembled circuit"
                    )
                protection_outputs.extend(matches)
        self.protection_outputs = tuple(dict.fromkeys(protection_outputs))
        active_transitions = []
        for source, consumer in transition_bindings:
            owners = [candidate for candidate in self.circuits
                      if any(source is component for component in candidate.components)]
            if len(owners) != 1:
                raise ConfigError(
                    "a committed transition source must belong to exactly one electrical circuit"
                )
            if owners[0].bind_transitions(source, consumer):
                active_transitions.append((source, consumer))
        self.transition_bindings = tuple(active_transitions)
        # ---------------------------------------------------------- build the runtime model
        self.model = Model(
            subsystems, connections, zoh,
            linear_structure=partial(circuit_structure, circuits=self.circuits),
            linear_mode_key=partial(circuit_mode_key, circuits=self.circuits),
            linear_blocks=partial(circuit_linear_blocks, circuits=self.circuits),
            solver_check=partial(circuit_solver_check, circuits=self.circuits),
        )
        self.event_subsystems = tuple(
            (name, subsystem)
            for name, subsystem in zip(self.model.names, self.model.subsystems)
            if getattr(subsystem, "clock", None) is not None
        )
        event_methods = ("begin", "next_time", "sense", "actuate")
        for name, subsystem in self.event_subsystems:
            missing = [method for method in event_methods
                       if not callable(getattr(subsystem, method, None))]
            if missing:
                raise TypeError(f"{name}: clocked subsystem event interface is missing {missing}")

        self.state_aliases: dict[str, str] = {}
        for unit in self.units.values():
            _merge_matching(self.state_aliases, unit.aliases(), "state alias")
        self._signal_names_checked = False

    # ---------------------------------------------------------------- states
    def state_parts(self) -> list[tuple[str, Any]]:
        """Return the power model and unit state owners in state-table order."""
        parts: list[tuple[str, Any]] = [("", self.model)]
        for unit in self.units.values():
            parts.extend(unit.state_parts())
        registered = {id(part) for _name, part in parts}
        if not self.circuits:
            subsystems = iter(self.model.subsystems)
        else:
            subsystems = (
                subsystem.component if isinstance(subsystem, NetworkView) else subsystem
                for subsystem in self.model.subsystems
            )
        parts.extend((name, sub) for name, sub in zip(self.model.names, subsystems)
                     if id(sub) not in registered and callable(getattr(sub, "get_state", None)))
        return parts

    def get_state(self) -> dict[str, Any]:
        """Return every plant state (model and units) by name; model outputs must be synced first."""
        return gather(dict(self.state_parts()))

    def set_state(self, values: Mapping[str, Any]) -> None:
        """Load named states; repack the solver vector with ``model.get_initial_values()``."""
        parts = dict(self.state_parts())
        unknown = set(values) - set(gather(parts))
        if unknown:
            raise KeyError(f"unknown system states: {sorted(unknown)}")
        scatter(parts, values)

    def state_presets(self, t: float):
        """Return a resolver for the ``initial.states`` keywords at time ``t`` (s).

        ``rated``: the unit's rated dc voltage (V); ``source``: the emf at the state's bus (V).
        """
        for src in self.sources.values():
            src.set_outputs(t)

        def preset(key: str, word: str):
            head = _unit_path(self.p.units, key) or key.partition(".")[0]
            if word == "rated":
                if head not in self.units:
                    raise ValueError(f"{key}: 'rated' is a converter's rated dc voltage, and "
                                     f"{head!r} is not a unit ({sorted(self.units)})")
                cfg = self.units[head].cfg
                return cfg.dclink.vdc_ref
            if word == "source":
                internal = self.units[head].source_preset() if head in self.units else None
                if internal is not None:
                    return internal
                bus = self.units[head].cfg.bus if head in self.units else head
                at_bus = [s.output.voltage for s in self.sources.values() if s.cfg.bus == bus]
                if at_bus:
                    return at_bus[0]
                if len(self.sources) == 1:
                    return next(iter(self.sources.values())).output.voltage
                raise ValueError(f"{key}: 'source' needs a source at bus {bus!r}, or exactly one "
                                 f"source in the system (there are {len(self.sources)})")
            raise ValueError(f"{key}: unknown keyword {word!r} (keywords here: rated, source)")

        return preset

    # ---------------------------------------------------------------- events
    def switch(self, name: str, on: bool, t: float, ramp: float = 0.0) -> None:
        """Connect or disconnect a named unit, source, branch or registered element."""
        section, _, target = name.partition(".")
        if section in SWITCHABLE and section in self.p.sections_of(target):
            sections, name = (section,), target
        else:
            sections = tuple(section for section in self.p.sections_of(name) if section in SWITCHABLE)
        if len(sections) != 1:
            detail = "unknown" if not sections else f"ambiguous across {list(sections)}"
            raise ValueError(f"cannot switch {name!r}: {detail}")
        section = sections[0]
        if section == "units":
            for leaf in _unit_leaves(self.p.units, name):
                if on and self.units[leaf].tripped:
                    warnings.warn(f"t = {t:.6g} s: unit {leaf!r} has tripped, so its connect command "
                                  "leaves it disconnected", stacklevel=3)
                self.units[leaf].connect(on, t, ramp)
            return
        if section == "sources":
            breakers = [self.sources[name].branch]
        elif section == "branches":
            breakers = [self.branches[name]]
        else:
            element = self.named_elements[name]
            if hasattr(element, "connect"):
                element.connect(on, t, ramp)
                return
            breakers = element.breakers
        for breaker in breakers:
            (breaker.close_breaker if on else breaker.open_breaker)()

    def apply(self, change: Change) -> None:
        """Apply one checked event through the common boundary transaction."""
        self.apply_changes((change,), change.t)

    def apply_changes(self, changes: Sequence[Change], boundary: float) -> None:
        """Apply ordered declarative changes and publish their shared physical boundary once."""
        touched = connections_changed = network_changed = False
        for change in changes:
            p, done = change.params, set()
            for path in change.paths:
                if path in change.connections:
                    self.switch(
                        path.removesuffix(".connected"), change.values[path],
                        change.t, change.ramp,
                    )
                    connections_changed = True
                    continue
                section, name, _ = _split_path(self.p, path)
                if (section, name) in done:
                    continue
                done.add((section, name))
                if section in ("buses", "branches"):
                    network_changed |= retune_element(
                        getattr(self, section)[name], getattr(p, section)[name],
                    )
                elif section == "sources":
                    network_changed |= set_source_parameters(
                        self.sources[name], p.sources[name],
                        change.touches(f"sources.{name}."), change.t,
                    )
                elif section == "units":
                    network_changed |= self.units[name].retune(
                        p.unit(name), change.touches(f"units.{name}."), change.t)
                elif section == "elements":
                    cfg = p.elements[name]
                    result = ELEMENT_TYPES[cfg.type].retune(self.named_elements[name], cfg)
                    if not isinstance(result, bool):
                        raise TypeError(
                            f"element {name!r} retune() must return whether the network changed"
                        )
                    network_changed |= result
            touched |= bool(done)
        if network_changed:
            for circuit in self.circuits:
                circuit.build()
            model = self.model
            model.energy_specs = {name: spec_of(subsystem)
                                  for name, subsystem in zip(model.names, model.subsystems)}
        if touched or connections_changed:
            self.reconcile_circuits(boundary)

    def reconcile_circuits(self, t: float) -> None:
        """Commit all electrical command changes at one physical event boundary."""
        for circuit in self.circuits:
            circuit.reconcile(t)
        self.refresh_circuit_plan()

    def refresh_circuit_plan(self) -> None:
        """Refresh model scheduling after circuit equations changed at a boundary."""
        changed = [circuit for circuit in self.circuits if circuit.plan_changed]
        if not changed:
            return
        self.model.rebuild_evaluation_plan()
        for circuit in changed:
            circuit.plan_changed = False

    def plan_export(self) -> None:
        """Build a fixed model schedule that covers all compiled circuit modes."""
        for circuit in self.circuits:
            circuit.plan_export()
        self.refresh_circuit_plan()

    def check_events(self, p: Params) -> None:
        """Check that custom elements and replacement controllers support their requested events."""
        for change in p.changes:
            for path in change.paths:
                if path in change.connections:
                    if path.startswith("elements."):
                        element = self.named_elements[path[len("elements."):-len(".connected")]]
                        if not (hasattr(element, "breakers") or hasattr(element, "connect")):
                            raise ConfigError(f"{path}: its type has no breakers and no connect()")
                    continue
                section, name, rest = _split_path(p, path)
                if section == "elements" and not ELEMENT_TYPES[
                    p.elements[name].type
                ].supports_retune(self.named_elements[name]):
                    raise ConfigError(
                        f"events.{change.event}: elements.{name} has no retune(parameters), so a "
                        "set event cannot change it")
                if (section == "units"
                        and not rest.startswith(("dclink.", "protection."))
                        and not hasattr(self.units[name].ctrl, "retune")):
                    raise ConfigError(
                        f"events.{change.event}: the controller of unit {name!r} has no "
                        f"retune(cfg, paths, t), so a set event cannot change {path}")

    # ---------------------------------------------------------------- the run
    def signals(self, t: float) -> dict[str, float | complex]:
        """Return the plant signals (SI) for the recorder; outputs must be synced to ``t``."""
        out: dict[str, float | complex] = {}
        checked = self._signal_names_checked
        owners: dict[str, Any] = {}

        def add(owner: Any, values: Mapping[str, float | complex]) -> None:
            if checked:
                out.update(values)
            else:
                conflicts = {
                    name for name in set(out) & set(values)
                    if owners[name] is not owner
                }
                if conflicts:
                    raise ConfigError(f"signal name collision: {_names(conflicts)}")
                owners.update({name: owner for name in values})
                out.update(values)

        for element in (*self.sources.values(), *self.units.values(),
                        *self.composite_signal_sources, *self.named_elements.values()):
            add(element, element.signals())
        for unit in self.units.values():
            if unit.adc is not None and (unit.adc.clocked or unit.adc.rms):
                add(unit, unit.measurement_signals())
        for branch in self.branches.values():
            add(branch, branch.signals())
        for name, node in self.buses.items():
            if node.port is not None:
                add(node, {f"{name}.u": getattr(node.output, node.voltage_field)})
        self._signal_names_checked = True
        return out


register_unit_type(
    "vsc",
    params=_VSCUnitFields,
    default_bridge="three_phase_bridge",
    default_port="dc",
    ports=("dc", "power"),
    phases=3,
    power_domain="ac",
    bridge_types=frozenset(("three_phase_bridge",)),
    measurement_channels=frozenset(("u_g", "i_c", "u_dc")),
    current_channel="i_c",
    validator=_unit,
    assembler=_assemble_vsc,
)
register_unit_type(
    "dc_converter",
    params=_DCConverterUnitFields,
    default_bridge=lambda control: control_profile(control).default_bridge,
    default_port="dc",
    ports=("dc", "power"),
    phases=1,
    power_domain="dc",
    bridge_types=frozenset(("half_bridge", "full_bridge")),
    measurement_channels=frozenset(("current", "voltage", "vin", "power")),
    current_channel="current",
    validator=_dc_converter,
    assembler=_assemble_dc_converter,
)
