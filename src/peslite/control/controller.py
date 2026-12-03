"""Runtime controller objects assembled from typed control-loop graphs.

A controller receives physical measurements, runs an already assembled graph, and exposes bridge
commands and controller state. Loop registration, wiring and graph construction belong to
:mod:`peslite.assembly.control`.
"""

from __future__ import annotations

import cmath
import math
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping, Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from ..solver.model import Bag, ConfigError, _complex, _real
from ..solver.energy import Port
from .blocks import abc2complex, phases, smoothstep
from .modulation import CONFIGURED, OutputStage

__all__ = ["Measurement", "ConverterMeasurement", "ControlMeasurement", "ControlOutput",
           "BridgeControlOutput", "Controller", "Startup", "ContinuousStartup",
           "VSCController", "GraphController"]


# ------------------------------------------------------------------ the interface

@dataclass
class Measurement:
    """SI sample at ``t``: peak-scaled alpha-beta AC vectors (V, A) and DC voltage (V).

    Windowed channels hold means over ``(t - T_avg, t]``. ``samples`` holds the instantaneous
    ADC conversions in chronological order, including the conversion at ``t``; an instantaneous
    entry has no nested samples. ``i_abc`` is always derived from the final conversion.
    """

    t: float
    u_g: complex  # PCC voltage (V)
    i_c: complex  # converter current (A), positive out of the bridge
    u_dc: float  # dc-link voltage (V)
    i_abc: NDArray[np.float64]  # instantaneous phase currents (A)
    extras: dict[str, float] = field(default_factory=dict)
    samples: tuple["Measurement", ...] = ()


@dataclass
class ControlMeasurement:
    """Controller-side sample in pu: alpha-beta AC vectors on peak phase bases, DC voltage on ``vdc_ref``.

    ``t`` is in s.
    """

    t: float
    u_g: complex
    i_c: complex
    u_dc: float
    i_abc: NDArray[np.float64]


def _command_value(output, name):
    commands = output.__dict__.get("commands") or ()
    if name in commands:
        return commands[name]
    raise AttributeError(f"{type(output).__name__!r} has no command {name!r}")


@dataclass
class ControlOutput:
    """Result of one controller call.

    ``d_abc`` and ``gates`` go through the PWM registers. ``startup_complete`` reports that the
    controller's start-up ramp has finished; the owning unit decides how to use it.
    ``theta`` (rad) and ``omega`` (rad/s): the controller's synchronization angle and frequency,
    required by synchronous modulators; ``None`` allows only asynchronous modulation.
    """

    d_abc: NDArray[np.float64]  # duty ratios of phases a, b, c in [0, 1]
    log: dict[str, float] | None = None
    theta: float | None = None  # synchronization angle (rad)
    omega: float | None = None  # synchronization frequency (rad/s)
    gates: bool = True
    startup_complete: bool = True
    commands: dict[str, float] | None = None

    __getattr__ = _command_value


@dataclass(init=False)
class BridgeControlOutput:
    """One canonical command mapping and the common sampled-control lifecycle outputs.

    ``duty`` remains a constructor argument and property for existing scalar controllers; it
    reads and writes the same mapping used by every other modulation command.
    """

    commands: dict[str, float]
    log: dict[str, float] | None
    theta: float | None
    omega: float | None
    gates: bool
    startup_complete: bool

    def __init__(self, duty: float | None = None, log=None, theta=None, omega=None,
                 gates: bool = True, startup_complete: bool = True,
                 commands: Mapping[str, float] | None = None):
        self.commands = commands if isinstance(commands, dict) else dict(commands or {})
        if duty is not None:
            if "duty" in self.commands and self.commands["duty"] != duty:
                raise ValueError("conflicting duty commands")
            self.commands["duty"] = duty
        self.log, self.theta, self.omega = log, theta, omega
        self.gates, self.startup_complete = gates, startup_complete

    @property
    def duty(self):
        return self.commands.get("duty")

    @duty.setter
    def duty(self, value):
        self.commands["duty"] = value

    __getattr__ = _command_value


@runtime_checkable
class Controller(Protocol):
    """Sampled controller ``(t, Measurement) -> ControlOutput``.

    Optional host-facing methods are ``initialize``, ``command``, ``track``, ``retune``, state access and
    ``summary``; the required target interface is only the sampled call. Protection is deliberately
    outside this interface.
    """

    def __call__(self, t: float, meas: Any) -> Any: ...




# ------------------------------------------------------------------ the start-up sequence

class Startup:
    """Minimal run/ramp state advanced only by this controller's interrupts.

    Only the command, ramp duration and interrupt count are persistent. ``value`` and ``complete``
    describe the current controller call; applying the value to a reference belongs to the loop
    which owns that reference.
    """

    continuous = False

    def __init__(self, T: float, run: bool = True, ramp: float = 0.0) -> None:
        self.T = _real(T)
        self.run = bool(run)
        self.ramp = float(ramp)
        self.steps = 0
        self.value = 0.0
        self.complete = False

    def command(self, run: bool, ramp: float = 0.0) -> None:
        """Take a host run/stop command; every new run has its own ramp."""
        self.run = bool(run)
        if self.run:
            self.ramp = float(ramp)
        self.steps, self.value, self.complete = 0, 0.0, False

    @property
    def active(self) -> bool:
        return self.run

    @property
    def in_progress(self) -> bool:
        return self.run and not self.complete

    def advance(self) -> None:
        """Advance one controller interrupt and expose its start-up multiplier."""
        if not self.in_progress:
            return
        progress = 1.0 if self.ramp <= 0.0 else min(1.0, self.steps * self.T / self.ramp)
        self.value = smoothstep(progress)
        self.complete = progress >= 1.0
        if not self.complete:
            self.steps += 1

    def get_state(self) -> dict[str, Any]:
        return {"run": self.run, "ramp": self.ramp, "steps": self.steps}

    def set_state(self, values: Mapping[str, Any]) -> None:
        unknown = set(values) - {"run", "ramp", "steps"}
        if unknown:
            raise KeyError(f"the start-up sequence has no state(s) {sorted(unknown)}")
        if "run" in values:
            self.run = bool(values["run"])
        if "ramp" in values:
            self.ramp = float(values["ramp"])
        if "steps" in values:
            steps = float(values["steps"])
            if steps < 0.0 or steps != int(steps):
                raise ValueError(f"the start-up sequence: steps must be a whole number >= 0, got {values['steps']}")
            self.steps = min(int(steps), self._end())

    def _end(self) -> int:
        if self.ramp <= 0.0:
            return 0
        n = max(0, math.ceil(self.ramp / self.T) - 2)
        while n * self.T / self.ramp < 1.0:
            n += 1
        return n


class ContinuousStartup:
    """Run/ramp command for a continuous controller, evaluated from absolute time."""

    continuous = True

    def __init__(self, run: bool = True, ramp: float = 0.0) -> None:
        self.run = bool(run)
        self.ramp = float(ramp)
        self.start = 0.0
        self.value = 0.0
        self.complete = False

    @property
    def active(self) -> bool:
        return self.run

    @property
    def in_progress(self) -> bool:
        return self.run and not self.complete

    def command(self, run: bool, ramp: float = 0.0, t: float = 0.0) -> None:
        self.run, self.ramp, self.start = bool(run), float(ramp), float(t)
        self.value = 0.0
        self.complete = False

    def at(self, t: float) -> None:
        if not self.run:
            self.value, self.complete = 0.0, False
            return
        progress = 1.0 if self.ramp <= 0.0 else min(1.0, max(0.0, (t - self.start) / self.ramp))
        self.value = smoothstep(progress)
        self.complete = progress >= 1.0

    def get_state(self) -> dict[str, Any]:
        return {"run": self.run, "ramp": self.ramp, "start": self.start}

    def set_state(self, values: Mapping[str, Any]) -> None:
        unknown = set(values) - {"run", "ramp", "start"}
        if unknown:
            raise KeyError(f"the continuous start-up sequence has no state(s) {sorted(unknown)}")
        if "run" in values:
            self.run = bool(values["run"])
        if "ramp" in values:
            self.ramp = float(values["ramp"])
        if "start" in values:
            self.start = float(values["start"])


# ------------------------------------------------------------------ the controller

class _ContinuousControlState:
    """Dynamic attributes named ``<loop>.<state>`` for Model's packed ODE state."""


class _ContinuousControlInput(Bag):
    __slots__ = ("u_g", "i_c", "u_dc")


class _ContinuousControlOutput(Bag):
    __slots__ = ("q",)


class _GraphRuntime:
    """Lifecycle and continuous-state mechanics shared by control-graph hosts."""

    outputs_need_inputs = True
    observer = True

    @property
    def discrete_state_names(self) -> tuple[str, ...]:
        """Run/ramp bookkeeping is restored, not differentiated as controller memory."""
        startup = tuple(f"startup.{name}" for name in self.startup.get_state())
        return startup if self.continuous else (*self.graph.discrete_state_names, *startup)

    @property
    def linearization_state_names(self) -> tuple[str, ...]:
        if self.continuous:
            return tuple(self.get_state())
        startup = tuple(f"startup.{name}" for name in self.startup.get_state())
        return (*self.graph.linearization_state_names, *startup)

    def periodic_state(self, values):
        if self.continuous:
            return dict(values)
        startup = {name: value for name, value in values.items()
                   if name.startswith("startup.")}
        graph = self.graph.periodic_state({
            name: value for name, value in values.items()
            if not name.startswith("startup.")
        })
        return {**graph, **startup}

    @property
    def angle_state_names(self) -> tuple[str, ...]:
        """Controller-owned state coordinates whose values are angles in radians."""
        known = set(self.state_names) if self.continuous else set(self.get_state())
        names = [name for name in self.graph.angle_state_names if name in known]
        names.extend(
            f"command.{port}"
            for port, spec in self.interface.outputs.items()
            if spec.unit == "rad" and f"command.{port}" in known
        )
        return tuple(names)

    @property
    def interface(self):
        """The effective typed boundary of the active control graph."""
        return self.graph.interface

    def _install_flow_state(self, input: Any, out: Any) -> None:
        """Check each loop's continuous implementation, then create one fixed ODE layout from
        the graph's declared loop states."""
        state = _ContinuousControlState()
        names = []
        for name in self.graph.order:
            node = self.graph.nodes[name]
            if not type(node).supports_continuous():
                raise ConfigError(f"ctrl.loops.{name}: loop type {node.type!r} "
                                  "has no continuous-time implementation")
            for local, value in node.flow_state().items():
                if isinstance(value, bool):
                    raise ConfigError(
                        f"ctrl.loops.{name}: boolean state {local!r} "
                        "cannot be a continuous ODE state"
                    )
                key = f"{name}.{local}"
                names.append(key)
                setattr(state, key, _complex(value) if isinstance(value, complex) else _real(value))
        self.state, self.state_names = state, tuple(names)
        if self.state_names != self.graph.flow_state_names:
            raise RuntimeError("continuous controller state and derivative layouts differ")
        self.input, self.output = input, out
        self._derivatives = [
            0j if isinstance(getattr(state, name), complex) else 0.0
            for name in self.state_names
        ]
        self._bind_flow_state()

    def _bind_flow_state(self) -> None:
        direct = []
        indirect = []
        known = set(self.state_names)
        for name in self.graph.order:
            node = self.graph.nodes[name]
            values = node.flow_state()
            bindings = node.flow_state_bindings()
            if bindings is None or set(bindings) != set(values):
                indirect.append((node, tuple(
                    (local, f"{name}.{local}") for local in values
                )))
                continue
            for local, (owner, attribute) in bindings.items():
                key = f"{name}.{local}"
                if key not in known:
                    raise ConfigError(
                        f"ctrl.loops.{name}: unknown continuous state binding {local!r}"
                    )
                direct.append((owner, attribute, key))
        self._continuous_direct = tuple(direct)
        self._continuous_indirect = tuple(indirect)

    def _sync_continuous_nodes(self) -> None:
        state = self.state
        for owner, attribute, key in self._continuous_direct:
            setattr(owner, attribute, getattr(state, key))
        for node, bindings in self._continuous_indirect:
            node.set_state({local: getattr(state, key) for local, key in bindings})

    def _store_continuous_nodes(self) -> None:
        for name in self.graph.order:
            for local, value in self.graph.nodes[name].flow_state().items():
                setattr(self.state, f"{name}.{local}", value)

    def _loop_retuned(self, name=None) -> None:
        """Rebind continuous state after a set event rebuilt loop ``name``."""
        if not self.continuous:
            return
        if self.graph.flow_state_names != self.state_names:
            raise ConfigError("a set event cannot reorder continuous controller states")
        self._bind_flow_state()

    def get_state(self) -> dict[str, Any]:
        startup = {f"startup.{name}": value for name, value in self.startup.get_state().items()}
        return startup if self.continuous else {**self.graph.get_state(), **startup}

    def set_state(self, values: Mapping[str, Any]) -> None:
        """Restore the start-up and, when sampled, the graph states; unknown names raise."""
        startup = {name[8:]: value for name, value in values.items() if name.startswith("startup.")}
        self.startup.set_state(startup)
        if not self.continuous:
            self.graph.set_state({name: value for name, value in values.items()
                                  if not name.startswith("startup.")})

    def retune(self, cfg, paths, t: float) -> None:
        """Queue new controller parameters for the next graph update."""
        if any(path.startswith("ctrl.") for path in paths):
            self.graph.schedule(cfg)
        self.p = cfg

    def initialize(self) -> None:
        """Apply initial parameter events before startup and named-state restoration."""
        self.graph._apply_pending()

    def command(self, run: bool, ramp: float = 0.0, t: float = 0.0, *, reset: bool = True) -> None:
        """Take the host's run or stop command; a continuous controller takes it at absolute
        time ``t`` and clears its integrators on a new run only with ``reset``."""
        starting = bool(run) and not self.startup.active
        if not self.continuous:
            if starting:
                self.graph.reset_integrators()
            self.startup.command(run, ramp)
            return
        if starting and reset:
            self._sync_continuous_nodes()
            self.graph.reset_integrators()
            self._store_continuous_nodes()
        self.startup.command(run, ramp, t)

    def rhs(self, t):
        return self._derivatives

    def set_logging(self, enabled: bool) -> None:
        """Enable per-interrupt log dictionaries when a run records or watches them."""
        self.logging = bool(enabled)


class VSCController(_GraphRuntime):
    """Configurable closed controller block with loops, start-up and output stage.

    The host gives it only run/stop commands and parameter updates. A sampled graph is called at
    each interrupt; a continuous graph joins its loop states to the plant ODE and supplies the
    bridge's modulation space vector directly.
    """

    starts_active = True
    iterated_inputs = ("meas.u_dc",)

    def __init__(self, cfg, graph, startup, pwm_method=None, *, limiter=CONFIGURED):
        self.p = cfg
        self.graph = graph
        self.startup = startup
        self.continuous = graph.continuous
        profile = cfg.ctrl._profile
        interface = graph.interface
        self._carried_outputs = tuple(
            port for port in interface.auxiliary_outputs(graph.outputs) if port != "enable"
        )
        self.periods = graph.periods
        self.v_base, self.i_base, self.w0 = cfg.base.v_phase_peak, cfg.base.i_phase_peak, cfg.base.w0
        self.v_dc_base = cfg.dc_base.v
        # Sampled VSC modulation is an ordinary terminal graph node. Ideal averaging instead
        # terminates at the continuous dq-voltage command.
        terminal_port = "u_dq" if self.continuous else "d_a"
        self._terminal = graph.outputs[terminal_port].partition(".")[0]
        terminal = graph.nodes.get(self._terminal)
        self._terminal_node = terminal
        self.stage = None if terminal is None else getattr(terminal, "stage", None)
        if not self.continuous and (pwm_method is not None or limiter is not CONFIGURED):
            if self.stage is None:
                raise TypeError("a custom PWM method or limiter requires a modulation loop with an output stage")
            terminal.stage = self.stage = OutputStage(
                cfg, pwm_method=pwm_method, limiter=limiter,
            )
        self.theta, self.omega = self.initial_sync()
        if self.continuous:
            self.u_cmd = 1.0 + 0j
            self.command_theta = self.theta
        self.v_dq = self.i_dq = 0j
        self.last_log = {}
        self.logging = True
        self._in_algebraic_solve = False
        self._algebraic_first = False
        # the loops the controller itself reads, by role
        role = {name: node.role for name, node in graph.nodes.items()}
        def first(r, port=None):
            return next((name for name, value in role.items()
                         if value == r and (port is None or port in graph.nodes[name].inputs)), None)

        self._duty_sources = (() if self.continuous else
                              tuple(graph.outputs[name] for name in ("d_a", "d_b", "d_c")))
        graph.on_retune = self._loop_retuned
        self._frame_key = f"{graph.outputs['theta'].partition('.')[0]}.frame"
        # The DC-voltage loop is observed (ID_REF_LIMIT, summary) only through its limit observer.
        dc = first("dc_voltage")
        self._dc = dc if hasattr(graph.nodes.get(dc), "observe_limit") else None
        self._sync = first("sync")
        self._frame_cc, self._log_cc = first("current", "frame"), first("current", "id_ref")
        # dq frame of the logged signals, as a graph path that C++ export lowers unchanged: the
        # current loop's frame input, else the angle the theta loop used for its latest update.
        # It is resolved at each read, so a references set event moves it like the loops' inputs.
        self._frame_path = (graph.connections[f"{self._frame_cc}.frame"] if self._frame_cc is not None
                            else self._frame_key if self._frame_key in graph.values
                            else graph.outputs["theta"])
        self._is_gfl = profile.grid_following
        if self._is_gfl is True:
            mode_log_sources = {"id_ref_pu": (
                graph.connections[f"{self._log_cc}.id_ref"]
                if self._log_cc is not None else "references.id_ref_pu"
            )}
        elif self._is_gfl is False:
            mode_log_sources = (
                {"p_pu": f"{self._sync}.p", "q_pu": f"{self._sync}.q",
                 "p_ref_pu": "references.p_ref_pu",
                 "v_ref_pu": f"{self._sync}.v_ref"}
                if self._sync is not None else
                {"p_ref_pu": "references.p_ref_pu",
                 "v_ref_pu": "references.v_ref_pu"}
            )
        else:
            mode_log_sources = {}
        self._mode_log_sources = MappingProxyType(mode_log_sources)
        self._terminal_limit = None
        self._terminal_limit_scale = None
        self._command_output = None
        if self.stage is not None:
            source = graph.connections.get(f"{self._terminal}.u_dq")
            if source is not None:
                owner, _, port = source.partition(".")
                if owner in graph.nodes:
                    self._command_output = owner, port
        self._flow_limits = {}
        self.alarms: list[str] = []
        self._configure_limit(self._dc)
        if self._command_output is not None:
            self._configure_limit(self._command_output[0])
        if self.continuous:
            self._build_flow_state()

    def _configure_limit(self, name):
        """Build a sampled output limit or a continuous observation-only limit."""
        if name is None:
            return
        graph = self.graph
        graph.clear_limit(name)
        self._flow_limits.pop(name, None)
        node = graph.nodes.get(name)
        if self.continuous and name == self._dc:
            self._flow_limits[name] = (f"{name}.current_reference", "ID_REF_LIMIT", node)
        if (not self.continuous and self._command_output is not None
                and name == self._command_output[0] and self.stage is not None):
            limit = self.stage.command_limit(1.0)
            if limit is not None:
                port = self._command_output[1]
                output_limit = node.output_limit(
                    port, limit, active=lambda: self.startup.active,
                )
                if self._terminal_limit is not None:
                    # A loop rebuilt by a set event keeps the limit __call__ scaled to u_dc.
                    output_limit.limit = self._terminal_limit.limit
                graph.limit_output(name, port, output_limit)
                self._terminal_limit = output_limit
                self._terminal_limit_scale = limit

    def observe_limits(self, t: float) -> None:
        """Check ideal-model commands at a recorded snapshot without altering their values."""
        for output_path, alarm, node in self._flow_limits.values():
            output = self.graph.values[output_path]
            node.n_updates += 1
            node.observe_limit(t, node.raw, output, count=True)
            if not node.limit_exceeded:
                continue
            if alarm not in self.alarms:
                self.alarms.append(alarm)

    def _build_flow_state(self):
        """Create the fixed ODE state layout and the reused continuous measurement."""
        self._install_flow_state(
            _ContinuousControlInput(u_g=0j, i_c=0j, u_dc=self.p.dclink.vdc_ref),
            _ContinuousControlOutput(q=0j),
        )
        self._continuous_meas = ControlMeasurement(0.0, 0j, 0j, 1.0, np.zeros(3))
        self._last_control_meas = self._continuous_meas

    def _loop_retuned(self, name=None):
        """Rebuild the loop's limit and continuous state bindings after a set event."""
        self._configure_limit(name)
        if name == self._terminal and self._command_output is not None:
            terminal = self.graph.nodes[name]
            self._terminal_node = terminal
            self.stage = getattr(terminal, "stage", None)
            self._configure_limit(self._command_output[0])
        super()._loop_retuned(name)

    def describe(self):
        return self.graph.describe()

    def initial_sync(self):
        graph = self.graph
        return _real(graph.output("theta", None)), _real(graph.output("omega", None))

    def track(self, meas):
        """Pre-synchronise grid-forming laws to an SI terminal sample."""
        if self.continuous:
            self._sync_continuous_nodes()
        if self.graph.track(self._pu(meas)):
            self.theta, self.omega = self.initial_sync()
            self.command_theta = self.theta
        if self.startup.active:
            # A fresh run is tracked after its host command.  Preserve the aligned angle and
            # magnitude, but do not let tracking seed an error integrator before PWM starts.
            self.graph.reset_integrators()
        if self.continuous:
            self._store_continuous_nodes()

    # ------------------------------------------------------------ one sample
    def _pu(self, meas: Measurement) -> ControlMeasurement:
        """The SI sample in the unit's pu bases."""
        if not isinstance(meas, Measurement):
            raise TypeError("the controller takes an SI Measurement, not an already normalized sample")
        return ControlMeasurement(meas.t, meas.u_g / self.v_base, meas.i_c / self.i_base,
                                  meas.u_dc / self.v_dc_base, meas.i_abc / self.i_base)

    def _raw_log(self, meas: Measurement, theta: float) -> dict[str, float]:
        """The pre-average sample in the ``theta`` frame as ``*_raw_pu`` log entries (empty if not averaged)."""
        out: dict[str, float] = {}
        reading = meas.samples[-1] if meas.samples else meas
        if reading.u_g != meas.u_g or reading.i_c != meas.i_c:
            rot = cmath.exp(-1j * theta)
            v, i = reading.u_g * rot, reading.i_c * rot
            out.update({"vd_raw_pu": v.real / self.v_base, "vq_raw_pu": v.imag / self.v_base,
                        "id_raw_pu": i.real / self.i_base, "iq_raw_pu": i.imag / self.i_base})
        if reading.u_dc != meas.u_dc:
            out["vdc_raw_pu"] = reading.u_dc / self.v_dc_base
        return out

    def log_names(self) -> tuple[str, ...]:
        """Return the fixed controller-log schema before the first interrupt."""
        names = ["id_pu", "iq_pu", "vd_pu", "vq_pu", "vac_pu", "vdc_pu"]
        if not self.continuous:
            names.append("m_max")
        names.append("in_service")
        if not self.continuous and {"u_g", "i_c"} & set(self.p.meas.average):
            names += ["vd_raw_pu", "vq_raw_pu", "id_raw_pu", "iq_raw_pu"]
        if not self.continuous and "u_dc" in self.p.meas.average:
            names.append("vdc_raw_pu")
        if self._is_gfl is True:
            names += ["id_ref_pu", "freq_dev", "angle_rel"]
        elif self._is_gfl is False:
            names += ["p_pu", "q_pu", "p_ref_pu", "v_ref_pu", "freq_dev", "angle_rel"]
        names += self.graph.observation_names
        names += self.graph.probe_names
        return tuple(names)

    def mode_log_sources(self) -> Mapping[str, str]:
        """Return graph sources for control-family-specific log fields."""
        return self._mode_log_sources

    def _mode_log(self, t: float, meas: ControlMeasurement) -> dict[str, float]:
        """Evaluate the control-family-specific part of one controller log."""
        graph = self.graph
        values = {
            name: graph._read(*graph._resolve(source), meas)
            for name, source in self._mode_log_sources.items()
        }
        if self._is_gfl is None:
            return values
        if self._is_gfl is True:
            values.setdefault("id_ref_pu", 0.0)
        elif self._is_gfl is False:
            values.setdefault("p_pu", 0.0)
            values.setdefault("q_pu", 0.0)
            values.setdefault("v_ref_pu", graph.references["v_ref_pu"])
            values["p_ref_pu"] *= self.startup.value
        values["freq_dev"] = (self.omega - self.w0) / (2 * math.pi)
        values["angle_rel"] = (
            self.theta - self.w0 * t + math.pi
        ) % (2 * math.pi) - math.pi
        return values

    def _accept_command(self, t, meas, updated):
        """Update the held synchronization outputs after a sampled graph pass."""
        graph = self.graph
        self.theta = float(graph.output("theta", meas))
        self.omega = float(graph.output("omega", meas))

    def __call__(self, t, meas):
        if self.continuous:
            raise RuntimeError("an ideal averaged controller is evaluated by the ODE solver, not sampled")
        control_meas = self._pu(meas)
        startup = self.startup
        if startup.in_progress:
            startup.advance()
        if self._terminal_limit is not None:
            self._terminal_limit.limit = (
                self._terminal_limit_scale * max(0.0, control_meas.u_dc)
            )
        graph = self.graph
        graph.sample(t, control_meas, finalize=self._accept_command)
        frame = graph._read(*graph._resolve(self._frame_path), control_meas)
        rot = cmath.exp(-1j * frame)
        self.v_dq, self.i_dq = control_meas.u_g * rot, control_meas.i_c * rot
        gates = startup.active and (
            "enable" not in graph.outputs or bool(graph.output("enable", control_meas))
        )
        duty = np.asarray([graph.values[source] for source in self._duty_sources], dtype=float)
        terminal = self._terminal_node
        m_max, terminal_saturated = terminal.terminal_diagnostics(duty)
        if self.stage is not None:
            if self._terminal in graph.updated and gates:
                self.stage.n_updates += 1
                saturated = terminal_saturated or (
                    self._terminal_limit is not None and self._terminal_limit.saturated
                )
                if saturated:
                    self.stage.n_saturated += 1
                    if self.stage.first_saturation_t is None:
                        self.stage.first_saturation_t = t
        log = None
        if self.logging:
            log = {"id_pu": self.i_dq.real, "iq_pu": self.i_dq.imag,
                   "vd_pu": self.v_dq.real, "vq_pu": self.v_dq.imag,
                   "vac_pu": abs(self.v_dq), "vdc_pu": control_meas.u_dc,
                   "m_max": m_max,
                   "in_service": 1.0 if gates else 0.0,
                   **self._raw_log(meas, frame)}
            log.update(self._mode_log(t, control_meas))
            log.update(graph.observations())
            if graph.probe_names:
                log.update(graph.probe_values(control_meas))
            self.last_log = log
        commands = ({port: self.graph.output(port, control_meas) for port in self._carried_outputs}
                    if self._carried_outputs else None)
        return ControlOutput(duty, log=log, theta=self.theta, omega=self.omega,
                             gates=gates, startup_complete=startup.complete, commands=commands)

    # ------------------------------------------------------------ continuous ODE
    def begin_algebraic(self):
        """Prepare loop states once before repeated algebraic output evaluations."""
        if self.continuous:
            self._sync_continuous_nodes()
            self._in_algebraic_solve = True
            self._algebraic_first = True

    def end_algebraic(self):
        self._in_algebraic_solve = False

    def set_outputs(self, t):
        """Evaluate continuous measurements, loop outputs and bridge modulation at one ODE stage."""
        if not self.continuous:
            return
        if not self._in_algebraic_solve:
            self._sync_continuous_nodes()
        self.startup.at(t)
        meas = self._continuous_meas
        meas.t = t
        meas.u_g = self.input.u_g / self.v_base
        meas.i_c = self.input.i_c / self.i_base
        meas.u_dc = self.input.u_dc / self.v_dc_base
        only = None
        if self._in_algebraic_solve and not self._algebraic_first:
            only = self.graph.partial_nodes
        derivatives = self._derivatives
        self.graph.flow(t, meas, only=only, derivatives=derivatives)
        self._algebraic_first = False
        graph = self.graph
        read, source = graph._read, graph._output_source  # graph.output, inlined: every ODE stage
        self.theta = float(read(*source["theta"], meas))
        self.omega = float(read(*source["omega"], meas))
        self.u_cmd = complex(read(*source["u_dq"], meas))
        self.command_theta = self.theta
        frame = read(*graph._resolve(self._frame_path), meas)
        command_rot = complex(math.cos(self.command_theta), math.sin(self.command_theta))
        into_frame = (command_rot.conjugate() if frame == self.command_theta
                      else cmath.exp(-1j * frame))
        self.v_dq, self.i_dq = meas.u_g * into_frame, meas.i_c * into_frame
        u_dc = meas.u_dc * self.v_dc_base
        if self.startup.active and u_dc != 0.0:
            u_ab = self.u_cmd * command_rot * self.v_base
            a, b, c = phases(u_ab)
            gain = 2.0 / u_dc
            # Express the ideal three-leg average on the common bridge-ratio port. The common
            # 0.5 term cancels from the space vector; retaining this operation order also keeps
            # saved-state continuation bit-level stable across solver restarts.
            self.output.q = abc2complex((0.5 * (1.0 + gain * a),
                                      0.5 * (1.0 + gain * b),
                                      0.5 * (1.0 + gain * c)))
        else:
            self.output.q = 0j
        self._last_control_meas = meas

    def continuous_log(self, t):
        """Controller observation at an output snapshot of the continuous model."""
        if not self.logging:
            return None
        meas = self._last_control_meas
        log = {"id_pu": self.i_dq.real, "iq_pu": self.i_dq.imag,
               "vd_pu": self.v_dq.real, "vq_pu": self.v_dq.imag,
               "vac_pu": abs(self.v_dq), "vdc_pu": meas.u_dc,
               "in_service": 1.0 if self.startup.active else 0.0}
        log.update(self._mode_log(t, meas))
        log.update(self.graph.observations())
        if self.graph.probe_names:
            log.update(self.graph.probe_values(meas))
        self.last_log = log
        return log

    # ------------------------------------------------------------ states and summary
    def overwritten_state_names(self, period):
        graph = self.graph
        # The frame and terminal commands are consumed after each sampled graph pass.
        reads = [(self._frame_path, 1)]
        reads.extend((graph.outputs[port], 1) for port in ("d_a", "d_b", "d_c"))
        if "enable" in graph.outputs:
            reads.append((graph.outputs["enable"], 1))
        # initial_sync() also supplies the bridge before the first graph update.
        reads.extend((graph.outputs[port], None) for port in ("theta", "omega"))
        return graph.overwritten_state_names(period, reads=reads)

    def set_state(self, values):
        super().set_state(values)
        if not self.continuous:
            self.theta, self.omega = self.initial_sync()

    def summary(self):
        """Return controller and modulation observations."""
        stage = self.stage
        summary = ({
            "modulation_saturation_fraction": None,
            "modulation_saturation_first_t": None,
        } if stage is None else {
            "modulation_saturation_fraction": stage.n_saturated / max(1, stage.n_updates),
            "modulation_saturation_first_t": stage.first_saturation_t,
        })
        if self._dc is not None:
            dc = self.graph.nodes[self._dc]
            summary["id_ref_limit_fraction"] = dc.n_limit_exceeded / max(1, dc.n_updates)
            summary["id_ref_limit_first_t"] = (
                dc.first_limit_t if math.isfinite(dc.first_limit_t) else None
            )
        if self._sync is not None:
            summary["law"] = self.p.ctrl.loops[self._sync].type
        summary.update(self.graph.summary())
        summary["alarms"] = list(self.alarms)
        return summary


@dataclass
class ConverterMeasurement:
    """SI sample at a scalar converter's public control boundary."""

    t: float = 0.0
    current: float = 0.0
    voltage: float = 0.0
    vin: float = 0.0
    duty_feedforward: float = 0.0
    power: float | None = None
    samples: tuple["ConverterMeasurement", ...] = ()


class _ConverterControlInput(Bag):
    __slots__ = ("current", "voltage", "vin", "power")


class GraphController(_GraphRuntime):
    """Run a DC converter's registered loops through the shared control graph.

    This class supplies only the plant boundary and lifecycle. Feedback and open-loop laws are both
    ordinary graph loops; no application-specific controller bypasses the graph.
    """

    def __init__(self, cfg, topology, graph, startup) -> None:
        self.p = cfg
        self.topology = topology
        self.graph = graph
        self.startup = startup
        self.continuous = graph.continuous
        profile = cfg.ctrl._profile
        connections = graph.default_connections
        self.outputs_need_inputs = any(
            isinstance(source, str) and source.startswith("meas.")
            for source in (*self.graph.connections.values(), *self.graph.outputs.values())
        )
        self.graph.on_retune = self._loop_retuned
        self.periods = self.graph.periods
        self.logging = True
        self.last_log: dict[str, float] = {}
        self._input_values = topology.control_values
        self._needs_power = "meas.power" in self.graph.interface.inputs
        self._bound_power = "power" in cfg.meas.sources
        # Follow overridden default wires when observing a commanded quantity. Observations
        # belong to port wiring and loop declarations, not to application or signal types.
        observed = {source: self.graph.connections[target]
                    for target, source in connections.items()
                    if target in self.graph.connections}
        used = set(self.graph.connections.values()) | set(self.graph.outputs.values())
        self._log_sources = MappingProxyType({
            **{name: observed.get(source, source)
               for name, source in profile.log_sources.items()
               if (not source.startswith("meas.") or source in self.graph.interface.inputs)
               and (not source.startswith("references.") or source in observed or source in used)},
            **{f"{name}.{port}": f"{name}.{port}"
               for name, node in self.graph.nodes.items() for port in node.log_outputs},
            **{name: name for name in self.graph.observation_names},
            **{name: name for name in self.graph.probe_names},
        })
        self._logs_loop_outputs = any(
            source in self.graph.values for source in self._log_sources.values()
        )
        self._last_measurement = ConverterMeasurement(vin=cfg.dclink.vdc_ref)
        self._command_ports = tuple(port for port in self.graph.interface.outputs
                                    if port != "enable" and port in self.graph.outputs)
        self._last_outputs = {port: (topology.neutral_duty if port == "duty" else 0.0)
                              for port in self._command_ports}
        if self.continuous:
            self._install_flow_state(
                _ConverterControlInput(current=0.0, voltage=0.0, vin=cfg.dclink.vdc_ref,
                                       power=0.0),
                _ContinuousControlOutput(q=topology.zero),
            )

    def control_inputs(self, current, voltage, vin, power=None) -> dict[str, Any]:
        """Return canonical measurements and converter feedforward at the control boundary."""
        measurement = self._measurement(current, voltage, vin, power=power)
        return {name: getattr(measurement, name.partition(".")[2])
                for name in self.graph.interface.inputs
                if name.startswith("meas.")}

    def _measurement(self, current: float, voltage: float, vin: float,
                     target: ConverterMeasurement | None = None,
                     power: float | None = None) -> ConverterMeasurement:
        if self._needs_power and power is None:
            raise ValueError("meas.power requires a measured electrical-port power in watts")
        current, voltage, vin, feedforward = self._input_values(current, voltage, vin)
        measurement = target if target is not None else ConverterMeasurement()
        measurement.current = current
        measurement.voltage = voltage
        measurement.vin = vin
        measurement.duty_feedforward = feedforward
        if self._needs_power:
            measurement.power = power
        return measurement

    def bind_power_port(self, port: Port) -> None:
        """Receive the power measured at the converter's external electrical port."""
        self._bound_power = True

    def _flow_measurement(self) -> ConverterMeasurement:
        power = self.input.power if self._needs_power else None
        return self._measurement(
            self.input.current, self.input.voltage, self.input.vin, self._last_measurement,
            power=power,
        )

    def sample(self, t: float, current: float, voltage: float, vin: float,
               power: float | None = None) -> BridgeControlOutput:
        """Evaluate one sampled control interrupt from physical plant values."""
        if self.continuous:
            raise RuntimeError("an ideal averaged converter controller is evaluated by the ODE solver")
        measurement = self._measurement(current, voltage, vin, self._last_measurement, power=power)
        if self.startup.in_progress:
            self.startup.advance()
        self.graph.sample(t, measurement)
        outputs = {port: float(self.graph.output(port, measurement))
                   for port in self._command_ports}
        self._last_measurement, self._last_outputs = measurement, outputs
        gates = self.startup.active and (
            "enable" not in self.graph.outputs
            or bool(self.graph.output("enable", measurement))
        )
        log = self._log(outputs, gates) if self.logging else None
        return BridgeControlOutput(
            log=log,
            gates=gates,
            startup_complete=self.startup.complete,
            commands=outputs,
        )

    def __call__(self, t: float, meas) -> BridgeControlOutput:
        return self.sample(t, meas.current, meas.voltage, meas.vin, getattr(meas, "power", None))

    def set_outputs(self, t: float) -> None:
        self._sync_continuous_nodes()
        self.startup.at(t)
        measurement = self._flow_measurement()
        self.graph.flow(t, measurement, derivatives=self._derivatives)
        duty = float(self.graph.output("duty", measurement))
        self.output.q = self.topology.state_from_duty(duty) if self.startup.active else self.topology.zero
        self._last_measurement = measurement
        self._last_outputs["duty"] = duty

    def _log(self, outputs: Mapping[str, float], active: bool) -> dict[str, float]:
        measurement = self._last_measurement
        values = {
            "meas.current": measurement.current,
            "meas.voltage": measurement.voltage,
            "meas.vin": measurement.vin,
            **outputs,
            "startup.active": 1.0 if active else 0.0,
        }
        if self._needs_power:
            values["meas.power"] = measurement.power
        values.update({f"references.{name}": value
                       for name, value in self.graph.references.items()})
        if self._logs_loop_outputs:
            values.update(self.graph.values)
        values.update(self.graph.observations())
        if self.graph.probe_names:
            values.update(self.graph.probe_values(measurement))
        self.last_log = {name: values[source] for name, source in self._log_sources.items()}
        return self.last_log

    def continuous_log(self, t: float) -> dict[str, float] | None:
        # Non-loading/open-loop outputs may be evaluated before unused inputs are wired. The
        # model has synchronized every input by the time it asks for a snapshot observation.
        if self.logging:
            self._flow_measurement()
        return self._log(self._last_outputs, self.startup.active) if self.logging else None

    def log_names(self) -> tuple[str, ...]:
        return tuple(self._log_sources)

    def log_sources(self) -> Mapping[str, str]:
        """Map log columns to public control ports or controller lifecycle values."""
        return self._log_sources

    def overwritten_state_names(self, period):
        # sample() consumes every boundary output after graph.sample() on each interrupt.
        return self.graph.overwritten_state_names(
            period, reads=((source, 1) for source in self.graph.outputs.values()),
        )

    def summary(self) -> dict[str, Any]:
        return {
            **self.graph.summary(),
            "alarms": [],
        }
