"""Assembly-owned runtime coordination for converter Units.

Switching and PWM-period averaging use an ADC and a closed sampled controller. Ideal averaging
runs loops with continuous equations in the plant ODE and sampled-only loops through the same ADC,
interrupt and held-command path. Assembly coordinates these parts without making sensing,
control, PWM or the DC-link network part of the physical Unit definition.
"""

from __future__ import annotations

import math
import warnings
from abc import ABC, abstractmethod
from contextlib import contextmanager
from dataclasses import replace
from typing import Any, Callable, Iterator, Mapping, Optional

import numpy as np

from .adc import ADC, ADCSample, MeasurementPorts, PortMeasurement
from ..components.bridge import HalfBridgeDiodeConduction, make_bridge, make_topology
from .elements import Element, Port
from ..components.passive import RLBranch
from ..components.pwm import Modulator
from ..components.converter import (Converter as ConverterComponent,
                                    DCConverter as DCConverterComponent,
                                    VSC as VSCComponent)
from ..control.blocks import phases
from ..control.controller import (Controller, ConverterMeasurement,
                                  Measurement, continuous_control)
from ..solver.timing import TIME_EPS, PeriodicClock, resolve_clock_offset
from .events import Scenario
from .control import control_profile, make_control_modulator, make_controller
from .syntax import SimulationParams, UnitParams, _parameterized, unit_type
from ..control.protection import Protection, ProtectionSample

__all__ = ["Plant", "ConverterRuntime", "VSC", "DCConverter"]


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
                getattr(measurement, self._current_channel),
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

    @abstractmethod
    def control_inputs_from(
        self, values: Mapping[str, complex | float],
    ) -> dict[str, Any]:
        """Adapt named physical measurements to the controller's public input ports."""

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
    def _control_measurement(self, sample: ADCSample) -> Any:
        """Adapt a generic ADC sample to this controller family's input object."""

    @abstractmethod
    def _protection_sample(self, measurement: Any, output: Any | None) -> ProtectionSample:
        """Adapt one controller-rate observation to common protection quantities."""

    def _startup_complete(self, output: Any | None) -> bool:
        """Startup completion reported by a sampled output, else by the live controller."""
        return ((self.ctrl is None or self.ctrl.startup.complete) if output is None
                else getattr(output, "startup_complete", True))

    def _instantaneous_measurement(self, t: float) -> Any:
        return self._control_measurement(ADCSample(t=t, values=self.ports.read()))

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
        return self._control_measurement(adc.sample(t, held=adc.independent)) if control else None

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


class VSC(VSCComponent, ConverterRuntime):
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
    def _before_sampled_control(self, t: float, measurement: Measurement) -> None:
        if self.blocked and not self.bridge.models_blocked_diodes and not self._diodes_warned:
            self._warn_diodes(t, measurement)

    def _warn_diodes(self, t: float, measurement: Measurement) -> None:
        latest = measurement.samples[-1] if measurement.samples else measurement
        u_g, u_dc = latest.u_g, latest.u_dc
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

    def control_inputs_from(
        self, values: Mapping[str, complex | float],
    ) -> dict[str, Any]:
        return {
            "meas.u_g": values["u_g"] / self.cfg.base.v_phase_peak,
            "meas.i_c": values["i_c"] / self.cfg.base.i_phase_peak,
            "meas.u_dc": values["u_dc"] / self.cfg.dclink.vdc_ref,
        }

    def _protection_currents(self) -> tuple[float, ...]:
        return tuple(phases(self.branch_f.state.i))

    def _control_measurement(self, sample: ADCSample) -> Measurement:
        values = sample.values
        latest = sample.samples[-1] if sample.samples else sample
        raw_current = complex(latest.values["i_c"])
        return Measurement(
            t=sample.t,
            u_g=complex(values["u_g"]),
            i_c=complex(values["i_c"]),
            u_dc=float(values["u_dc"]),
            i_abc=np.asarray(phases(raw_current)),
            samples=tuple(self._control_measurement(item) for item in sample.samples),
        )

    def _protection_sample(self, measurement: Measurement,
                           output: Any | None) -> ProtectionSample:
        omega = self.ctrl.omega if output is None else output.omega
        if omega is None and self.protection.needs_frequency:
            raise ValueError(
                f"unit {self.name!r}: frequency or ROCOF protection needs "
                "the controller's omega output"
            )
        return ProtectionSample(
            terminal_voltage_pu=abs(measurement.u_g) / self.cfg.base.v_phase_peak,
            frequency_deviation=(
                None if omega is None
                else (omega - self.cfg.base.w0) / (2.0 * math.pi)
            ),
            dc_voltage_error_pu=(
                measurement.u_dc / self.cfg.dc_base.v
                - self._dc_voltage_reference_pu
            ),
            startup_complete=self._startup_complete(output),
        )


class DCConverter(DCConverterComponent, ConverterRuntime):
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

    def _before_sampled_control(self, t: float, measurement: ConverterMeasurement) -> None:
        """Report once when gated-off devices would conduct through their diodes.

        A sampled bridge without gates applies its zero state; on a port without a series filter
        a nonzero port current then flows through that zero state rather than through the
        anti-parallel diodes, which a diode full-bridge rectifier models.
        """
        if (self.branch_f is None and not self.bridge.models_blocked_diodes
                and not self.gates and not self._blocked_warned
                and abs(measurement.current) > 1e-6 * max(1.0, self.cfg.dc_base.i)):
            self._blocked_warned = True
            warnings.warn(
                f"t = {t:.6g} s: unit {self.name!r} has blocked gates while its port carries "
                f"{measurement.current:.4g} A; the blocked bridge applies its zero state, not "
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

    def control_inputs_from(
        self, values: Mapping[str, complex | float],
    ) -> dict[str, Any]:
        if self.ctrl is None:
            return {}
        return self.ctrl.control_inputs(
            values["current"], values["voltage"], values["vin"],
            values.get("power"),
        )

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

    def _control_measurement(self, sample: ADCSample) -> ConverterMeasurement:
        values = sample.values
        return ConverterMeasurement(
            t=sample.t,
            current=float(values["current"]),
            voltage=float(values["voltage"]),
            vin=float(values["vin"]),
            power=values.get("power"),
            samples=tuple(self._control_measurement(item) for item in sample.samples),
        )

    def _protection_sample(self, measurement: ConverterMeasurement,
                           output: Any | None) -> ProtectionSample:
        return ProtectionSample(
            terminal_voltage_pu=abs(measurement.voltage) / self.cfg.dc_base.v,
            dc_voltage_error_pu=(
                float(self.dclink.output.u) / self.cfg.dc_base.v - 1.0
            ),
            startup_complete=self._startup_complete(output),
        )

    @staticmethod
    def _port_value(port: tuple[Any, str]) -> float:
        subsystem, field = port
        return getattr(subsystem.output, field)

