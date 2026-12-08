"""Control-loop contracts and built-in implementations.

A loop type is one class: its parameters (``Params``, the schema of its class-named
``ctrl.loops`` entry), its typed input and output ports, its role in the default wiring, and its
sampled/continuous law.
Graph assembly and type registration live in :mod:`peslite.assembly.control`. Built-in loops
expose their continuous-time outputs and state derivatives for the ideal averaged converter model.
Grid-control signals use pu and scalar converter signals use SI. Unit-system-independent loops
declare generic scalar voltage/current ports that bind to either control-graph boundary.
Time is in s, angles in rad, grid angular frequencies in rad/s and modulation frequencies in Hz.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, ClassVar, Literal, Mapping, Optional

import numpy as np

from ..solver.model import ConfigError, _complex, _real, assign, gather, join, scatter
from .blocks import Filter, OutputLimit, PI, complex_power, peak_abs
from .modulation import OutputStage

__all__ = ["SignalType", "I_AB", "V_AB", "I_DQ", "V_DQ", "I", "V",
           "ANGLE", "FREQUENCY", "POWER", "GENERIC_CURRENT", "GENERIC_VOLTAGE",
           "SI_CURRENT", "SI_VOLTAGE", "SI_POWER", "DUTY_RATIO", "MODULATION",
           "HERTZ", "MODE", "ENABLE", "ExperimentChannel", "LoopExperiment", "Loop",
           "MeasurementFilterParams", "CurrentLimitParams",
           "SRFPLL", "CurrentLoop", "ThreePhaseModulation", "DCVoltageControl", "SyncLawParams", "SyncLaw",
           "PSC", "Droop", "VSG", "DVOC",
           "Matching", "VirtualImpedance", "VirtualAdmittance", "ActiveDamping",
           "InductorCurrentControl", "PowerControl", "PhasePowerControl", "FrequencyPowerControl",
           "VoltageControl", "PhaseVoltageControl", "FrequencyVoltageControl", "CurrentControl",
           "PhaseCurrentControl", "FrequencyCurrentControl", "ResonantModulation",
           "PhaseShiftModulation", "DutyModulation"]


@dataclass(frozen=True)
class SignalType:
    """The physical quantity and representation carried by one directed control port."""

    unit: str
    frame: str = "scalar"
    complex_value: bool = False
    nominal: float | None = None

    def compatible(self, other: "SignalType") -> bool:
        """Return whether two ports carry the same signal in a compatible representation."""
        if (self.unit, self.frame, self.complex_value) == \
                (other.unit, other.frame, other.complex_value):
            return True
        if self.frame != other.frame or self.complex_value != other.complex_value:
            return False
        families = {
            "current": frozenset(("current", "pu_current", "A")),
            "voltage": frozenset(("voltage", "pu_voltage", "V")),
        }
        return any(
            self.unit in family and other.unit in family
            and (self.unit == quantity or other.unit == quantity)
            for quantity, family in families.items()
        )


I_AB = SignalType("pu_current", "alpha_beta", True, 1.0)
V_AB = SignalType("pu_voltage", "alpha_beta", True, 1.0)
I_DQ = SignalType("pu_current", "dq", True, 1.0)
V_DQ = SignalType("pu_voltage", "dq", True, 1.0)
I = SignalType("pu_current", nominal=1.0)
V = SignalType("pu_voltage", nominal=1.0)
ANGLE = SignalType("rad")
FREQUENCY = SignalType("rad/s")
POWER = SignalType("pu_power", nominal=1.0)
GENERIC_CURRENT = SignalType("current")
GENERIC_VOLTAGE = SignalType("voltage")
SI_CURRENT = SignalType("A")
SI_VOLTAGE = SignalType("V")
SI_POWER = SignalType("W")
DUTY_RATIO = SignalType("1", "duty_ratio")
MODULATION = SignalType("1", "modulation")
HERTZ = SignalType("Hz")
MODE = SignalType("1", "mode")
ENABLE = SignalType("1", "enable")


@dataclass(frozen=True)
class ExperimentChannel:
    """One local reference/response coordinate exposed to generic loop experiments."""

    name: str
    reference: str
    response: str
    coordinate: Literal["scalar", "d", "q", "phase"] = "scalar"
    frame: Optional[str] = None
    behavior: Literal["tracking", "incremental"] = "tracking"


@dataclass(frozen=True)
class LoopExperiment:
    """All independently testable channels of one control loop."""

    channels: tuple[ExperimentChannel, ...]


class Loop:
    """Common runtime contract for one typed control loop."""

    type: ClassVar[str]
    Params: ClassVar[type]
    inputs: ClassVar[Mapping[str, SignalType]] = {}
    outputs: ClassVar[Mapping[str, SignalType]] = {}
    role: ClassVar[Optional[str]] = None
    outputs_from_state: ClassVar[bool] = False
    flow_inputs: ClassVar[tuple[str, ...] | None] = None
    state_names: tuple[str, ...] | Mapping[str, str] = ()
    carried: ClassVar[tuple[str, ...]] = ()
    log_outputs: ClassVar[tuple[str, ...]] = ()
    observations: ClassVar[tuple[str, ...]] = ()
    cpp_export: ClassVar[bool] = True
    native_generator: ClassVar[object | None] = None
    sample_evaluator: ClassVar[Any] = None
    terminal_diagnostic_fields: ClassVar[tuple[str, str] | None] = None
    experiment: ClassVar[LoopExperiment | None] = None

    @classmethod
    def supports_continuous(cls) -> bool:
        if cls.flow is not Loop.flow:
            return True
        return cls.flow_inputs is not None and (
            cls.flow_path is not Loop.flow_path or cls.equation is not Loop.equation
        )

    def __init__(self, cfg: Any, unit: Any, startup: Any) -> None:
        self.cfg, self.unit, self.startup = cfg, unit, startup
        continuous = getattr(startup, "continuous", unit.bridge.model == "averaging")
        self.block_period = None if continuous else cfg.period
        self._state_blocks: dict[str, Any] = {}

    def state_block(self, name: str, block):
        """Register a standard dynamic block and return it for use in one equation."""
        if not isinstance(name, str) or not name or name in self._state_blocks:
            raise ValueError(f"loop state block needs a unique non-empty name, got {name!r}")
        required = ("get_state", "set_state", "state_derivatives", "state_bindings")
        if any(not callable(getattr(block, method, None)) for method in required):
            raise TypeError(f"{type(block).__name__} is not a dynamic control block")
        names = self.state_names
        existing = set(names) | set(gather(self._state_blocks))
        proposed = {join(name, local) for local in block.get_state()}
        overlap = existing & proposed
        if overlap:
            raise ValueError(f"loop state block {name!r} duplicates states {sorted(overlap)}")
        self._state_blocks[name] = block
        return block

    def _block_state_derivatives(self) -> tuple[Any, ...]:
        return tuple(value for block in self._state_blocks.values()
                     for value in block.state_derivatives().values())

    def equation(self, *inputs):
        raise NotImplementedError

    def initial_outputs(self) -> dict[str, Any]:
        raise NotImplementedError

    def sample(self, t: float, inputs: Mapping[str, Any]) -> dict[str, Any]:
        if type(self).sample_into is not Loop.sample_into:
            outputs = self.initial_outputs()
            self.sample_into(t, inputs, outputs)
            return outputs
        if self.flow_inputs is None:
            raise NotImplementedError
        result = self.equation(*(inputs[port] for port in self.flow_inputs))
        return dict(zip(self.outputs, result))

    def sample_into(self, t: float, inputs: Mapping[str, Any], outputs: dict[str, Any]) -> None:
        type(self).sample_evaluator(self, t, inputs, outputs)

    def flow(self, t: float, inputs: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        if self.flow_inputs is None:
            raise NotImplementedError(
                f"loop type {self.type!r} has no continuous-time implementation"
            )
        result = self.flow_path(*(inputs[port] for port in self.flow_inputs))
        n = len(self.outputs)
        return dict(zip(self.outputs, result[:n])), dict(zip(self.flow_state(), result[n:]))

    def flow_into(self, t: float, inputs: Mapping[str, Any],
                  outputs: dict[str, Any], derivatives: dict[str, Any]) -> None:
        if self.flow_inputs is None:
            fresh_outputs, fresh_derivatives = self.flow(t, inputs)
            outputs.update(fresh_outputs)
            derivatives.update(fresh_derivatives)
            return
        result = self.flow_path(*(inputs[port] for port in self.flow_inputs))
        n = len(self.outputs)
        for name, value in zip(self.outputs, result[:n]):
            outputs[name] = value
        for name, value in zip(self.flow_state(), result[n:]):
            derivatives[name] = value

    def flow_path(self, *inputs):
        if type(self).equation is Loop.equation:
            raise NotImplementedError(
                f"loop type {self.type!r} has no continuous-time implementation"
            )
        if self.state_names:
            raise NotImplementedError(
                f"loop type {self.type!r}: equation-based loops must register every dynamic "
                "state with state_block()"
            )
        return tuple(self.equation(*inputs)) + self._block_state_derivatives()

    def flow_state(self) -> dict[str, Any]:
        return self.get_state()

    def flow_state_bindings(self):
        names = self.state_names
        attrs = names if isinstance(names, Mapping) else {name: name for name in names}
        bindings = {name: (self, attr) for name, attr in attrs.items()}
        for prefix, block in self._state_blocks.items():
            own = block.state_bindings()
            if own is None:
                return None
            bindings.update({join(prefix, name): binding for name, binding in own.items()})
        return bindings if set(self.flow_state()) == set(bindings) else None

    def get_state(self) -> dict[str, Any]:
        names = self.state_names
        attrs = names if isinstance(names, Mapping) else {name: name for name in names}
        state = {name: getattr(self, attr) for name, attr in attrs.items()}
        state.update(gather(self._state_blocks))
        return state

    def set_state(self, values: Mapping[str, Any]) -> None:
        unknown = set(values) - set(self.get_state())
        if unknown:
            raise KeyError(f"{type(self).__name__} has no state(s) {sorted(unknown)}")
        block_states = set(gather(self._state_blocks))
        scatter(self._state_blocks, {name: value for name, value in values.items()
                                     if name in block_states})
        assign(self, {name: value for name, value in values.items()
                      if name not in block_states}, self.state_names)

    def reset_integrator(self) -> None:
        for block in self._state_blocks.values():
            if isinstance(block, PI):
                block.reset()

    def output_limit(self, port: str, limit: float, *, active=None) -> OutputLimit:
        return OutputLimit(limit, active=active)

    def terminal_diagnostics(self, duty: Any) -> tuple[float, bool]:
        fields = self.terminal_diagnostic_fields
        if fields is not None:
            return float(getattr(self, fields[0])), bool(getattr(self, fields[1]))
        return peak_abs(2.0 * np.asarray(duty, dtype=float) - 1.0), False

    def retuned(self, old: "Loop") -> None:
        for name in self.carried:
            setattr(self, name, getattr(old, name))

    def summary(self) -> dict[str, Any]:
        return {}

    def observe(self) -> dict[str, float]:
        return {}


def _into(frame: float):
    """The rotation from alpha-beta into the dq frame of angle ``frame`` (rad)."""
    return np.exp(-1j * frame)


class MeasurementFilterParams:
    """Optional first-order low-pass filter on a measured control signal."""

    enable: bool = field(default=False, metadata={"runtime": False})  # switches filter states
    bandwidth: Optional[float] = field(default=None, metadata={"exclusive_minimum": 0.0})  # Hz


def _validate_filter(cfg: MeasurementFilterParams) -> None:
    if cfg.enable and cfg.bandwidth is None:
        raise ConfigError("enabled measurement filter needs a bandwidth")


def _optional_filter(loop: Loop, name: str, cfg: MeasurementFilterParams, *, initial=0.0):
    """Build and register one configured first-order measurement filter."""
    _validate_filter(cfg)
    if not cfg.enable:
        return None
    pole = 2.0 * math.pi * cfg.bandwidth
    return loop.state_block(name, Filter((pole,), (1.0, pole), loop.block_period,
                                         initial=initial))


class CurrentLimitParams:
    """Optional current-reference magnitude limit."""

    enable: bool = False
    limit_pu: Optional[float] = field(default=None, metadata={"quantity": "current"})


# ------------------------------------------------------------------ grid following

class SRFPLL(Loop):
    """SRF-PLL: ``omega = w0 + kp*eps + ki*integral``, ``theta += T*omega``.

    Input: the voltage, rotated into the frame of the previous angle. ``normalisation``:
    ``"rated"`` (eps = v_q) or ``"amplitude"`` (eps = v_q / u_g, u_g a filtered v_d estimate).
    Named states: ``theta`` (rad, unwrapped), ``integral`` (pu*s), ``u_g`` (pu, amplitude only).
    """

    class Params:
        kp_pu: Optional[float] = field(
            default=None, metadata={"quantity": "1/voltage", "exclusive_minimum": 0.0},
        )
        ki_pu: Optional[float] = field(
            default=None, metadata={"quantity": "1/voltage", "exclusive_minimum": 0.0},
        )
        bandwidth: Optional[float] = field(default=None, metadata={"exclusive_minimum": 0.0})
        normalisation: Literal["rated", "amplitude"] = field(
            default="rated", metadata={"runtime": False},
        )

    type = "srf_pll"
    role = "pll"
    outputs_from_state = True
    inputs = {"v": V_AB}
    outputs = {"theta": ANGLE, "frame": ANGLE, "omega": FREQUENCY}
    flow_inputs = ("v",)
    experiment = LoopExperiment((ExperimentChannel("phase", "v", "theta", "phase"),))

    def __init__(self, cfg, unit, startup):
        super().__init__(cfg, unit, startup)
        gains = cfg.kp_pu is not None or cfg.ki_pu is not None
        if (cfg.kp_pu is None) != (cfg.ki_pu is None):
            raise ConfigError("SRFPLL requires both kp_pu and ki_pu")
        if gains == (cfg.bandwidth is not None):
            raise ConfigError("SRFPLL requires either bandwidth or kp_pu and ki_pu")
        if cfg.bandwidth is None:
            self.kp, self.ki = cfg.kp_pu, cfg.ki_pu
        else:
            alpha = 2.0 * math.pi * cfg.bandwidth
            self.kp, self.ki = 2.0 * alpha, alpha * alpha
        self.w0, self.T = unit.base.w0, cfg.period
        self.pi = self.state_block("integral_pu", PI(self.kp, self.ki, self.block_period))
        self.theta, self.omega = 0.0, self.w0
        self.u_g = 1.0 if cfg.normalisation == "amplitude" else None
        self.state_names = {"theta": "theta",
                            **({} if self.u_g is None else {"u_g_pu": "u_g"})}

    def initial_outputs(self):
        return {"theta": self.theta, "frame": self.theta, "omega": self.omega}

    def _frequency(self, voltage):
        """Set ``omega`` from the error in the present frame; return the rotated voltage."""
        v = voltage * _into(self.theta)
        u_g = self.u_g                                     # None: rated normalisation
        eps = v.imag if u_g is None else v.imag / u_g if u_g > 0.0 else 0.0
        self.omega = self.pi(eps, 0.0, self.w0)
        return v

    def sample(self, t, inputs):
        frame, u_g = self.theta, self.u_g
        v = self._frequency(inputs["v"])
        self.theta += self.T * self.omega
        if u_g is not None:
            self.u_g = u_g + self.T * self.kp * (v.real - u_g)
        return {"theta": self.theta, "frame": frame, "omega": self.omega}

    def flow_path(self, voltage):
        """Positional form used by the construction-time compiled continuous graph."""
        v = self._frequency(voltage)
        d_integral = self.pi.derivative
        if self.u_g is not None:
            return (self.theta, self.theta, self.omega, self.omega, d_integral,
                    self.kp * (v.real - self.u_g))
        return self.theta, self.theta, self.omega, self.omega, d_integral

class CurrentLoop(Loop):
    """dq PI current loop: ``u = u_ff + (r_pu + j*omega/w0*x_pu)*i + kp*e + ki*integral`` (+ ``extra``).

    Gains default from ``bandwidth`` (Hz) and the unit's filter. The controller may constrain
    ``u_dq`` and feed the applied output back to this PI's tracking anti-windup. Named state:
    ``integral_pu`` (complex dq, pu*s).
    """

    class Params:
        bandwidth: float  # Hz
        kp_pu: Optional[float] = field(
            default=None, metadata={"quantity": "resistance"},
        )  # pu voltage / pu current
        ki_pu: Optional[float] = field(
            default=None, metadata={"quantity": "resistance"},
        )  # pu voltage / (pu current * s)
        decoupling: bool = True
        feedforward: bool = True
        antiwindup: bool = True

    type = "dq_current_pi"
    role = "current"
    inputs = {"id_ref": I, "iq_ref": I,
              "v": V_AB,
              "i": I_AB,
              "frame": ANGLE, "omega": FREQUENCY,
              "extra": V_DQ}
    outputs = {"u_dq": V_DQ, "extra": V_DQ}
    flow_inputs = ("id_ref", "iq_ref", "v", "i", "frame", "omega", "extra")
    experiment = LoopExperiment((
        ExperimentChannel("d", "id_ref", "i", "d", "frame"),
        ExperimentChannel("q", "iq_ref", "i", "q", "frame"),
    ))

    def __init__(self, cfg, unit, startup):
        super().__init__(cfg, unit, startup)
        x = unit.ac_filter.l_f * unit.base.w0 / unit.base.z_base
        r = unit.ac_filter.r_f / unit.base.z_base
        self.kp = cfg.kp_pu if cfg.kp_pu is not None else x / unit.base.w0 * 2 * math.pi * cfg.bandwidth
        self.ki = cfg.ki_pu if cfg.ki_pu is not None else r * 2 * math.pi * cfg.bandwidth
        self.x_pu, self.r_pu, self.w0 = x, r, unit.base.w0
        self.decoupling, self.feedforward = cfg.decoupling, cfg.feedforward
        self.antiwindup = cfg.antiwindup
        self.pi = self.state_block(
            "integral_pu",
            PI(self.kp, self.ki, self.block_period,
               antiwindup=cfg.antiwindup, initial=0j),
        )
        self.extra = 0j

    def initial_outputs(self):
        return {"u_dq": 0j, "extra": 0j}

    def equation(self, id_ref, iq_ref, voltage, current, frame, omega, extra):
        """One law for both PI realizations; the flow path binds directly to this call."""
        rot = _into(frame)
        self.extra = extra
        i, u_ff = current * rot, voltage * rot
        reference = i if not self.startup.active else id_ref + 1j * iq_ref
        ff = self.feedforward_voltage(i, u_ff, omega, self.extra)
        output = self.pi(reference, i, ff)
        return output, self.extra

    def feedforward_voltage(self, i: complex, u_ff: complex, omega: float,
                            extra: complex = 0j) -> complex:
        """Feed-forward and decoupling part of the voltage command."""
        u = extra
        if self.feedforward:
            u += u_ff
        if self.decoupling:
            u += (self.r_pu + 1j * omega / self.w0 * self.x_pu) * i
        return u

    def output_limit(self, port: str, limit: float, *, active=None) -> OutputLimit:
        if port != "u_dq":
            return super().output_limit(port, limit, active=active)
        return OutputLimit(limit, pi=self.pi, active=active)


class _ScalarPIParams:
    kp: float
    ki: float
    minimum: float
    maximum: float


class _LimitedPI(Loop):
    """Shared state and output constraint of scalar PI control loops."""

    def __init__(self, cfg, unit, startup):
        super().__init__(cfg, unit, startup)
        self.kp, self.ki = self._pi_gains(cfg)
        self.minimum, self.maximum = cfg.minimum, cfg.maximum
        self.antiwindup = getattr(cfg, "antiwindup", True)
        self.pi = self.state_block(
            "integral",
            PI(self.kp, self.ki, self.block_period, antiwindup=self.antiwindup),
        )
        lower, upper = self._limit_bounds(cfg)
        self.limit = OutputLimit(upper, lower=lower, pi=self.pi)

    @staticmethod
    def _pi_gains(cfg):
        return cfg.kp, cfg.ki

    @staticmethod
    def _limit_bounds(cfg):
        return cfg.minimum, cfg.maximum

    def constrain(self, requested):
        return self.limit.sample(0.0, requested)

    def initial_outputs(self):
        return {port: self.cfg.minimum for port in self.outputs}


class DCVoltageControl(_LimitedPI):
    """Unit-system-independent voltage PI producing a bounded current reference.

    The error is always ``reference - voltage``. ``output_polarity`` is ``+1`` when positive
    commanded current raises the controlled voltage and ``-1`` when it lowers the voltage, as for
    a VSC whose positive d-axis current exports power from its DC side. The feed-forward follows
    the common converter start-up ramp.
    """

    class Params(_ScalarPIParams):
        feedforward: float = 0.0
        output_polarity: Literal[-1.0, 1.0] = 1.0
        antiwindup: bool = True

    type = "dc_voltage_control"
    role = "dc_voltage"
    inputs = {"reference": GENERIC_VOLTAGE, "voltage": GENERIC_VOLTAGE}
    outputs = {"current_reference": GENERIC_CURRENT}
    flow_inputs = ("reference", "voltage")
    experiment = LoopExperiment((ExperimentChannel("voltage", "reference", "voltage"),))
    carried = ("n_updates", "n_limit_exceeded", "n_reverse", "first_limit_t", "limit_exceeded")

    @staticmethod
    def _pi_gains(cfg):
        return cfg.output_polarity * cfg.kp, cfg.output_polarity * cfg.ki

    def __init__(self, cfg, unit, startup):
        super().__init__(cfg, unit, startup)
        self.error = self.raw = 0.0
        self.limit_exceeded = False
        self.n_updates = self.n_limit_exceeded = 0
        self.n_reverse = 0
        self.first_limit_t = math.inf

    def initial_outputs(self):
        return {"current_reference": 0.0}

    def _requested(self, reference, voltage):
        self.error = reference - voltage
        if self.startup is not None and not self.startup.active:
            self.pi.derivative = 0.0
            return 0.0
        ramp = 1.0 if self.startup is None else self.startup.value
        return self.pi(reference, voltage, ramp * self.cfg.feedforward)

    def equation(self, reference, voltage):
        self.raw = self._requested(reference, voltage)
        return (self.limit.sample(0.0, self.raw),)

    def sample(self, t, inputs):
        current, = self.equation(inputs["reference"], inputs["voltage"])
        self.n_updates += 1
        self.observe_limit(t, self.raw, current, count=True)
        if self.raw < 0.0:
            self.n_reverse += 1
        return {"current_reference": current}

    def observe_limit(self, t, intended, output, *, count):
        """Record whether the requested current lies outside the configured range."""
        self.limit_exceeded = output != intended
        if count and self.limit_exceeded:
            self.n_limit_exceeded += 1
            self.first_limit_t = min(self.first_limit_t, t)

    def reset_integrator(self):
        super().reset_integrator()
        self.limit_exceeded = False


# ------------------------------------------------------------------ grid forming


class SyncLawParams:
    """Parameters shared by grid-forming synchronization laws."""

    power_filter: MeasurementFilterParams = field(default_factory=MeasurementFilterParams)


class SyncLaw(Loop):
    """Base of the grid-forming synchronization laws: angle (rad), frequency (rad/s) and voltage
    magnitude reference (pu) from the power feedback, the setpoints and the measured voltage.

    A law implements ``_flow(p, q, v_mag, v_dc, p_ref, q_ref, v_ref, i_dq)``, which sets ``omega``
    and ``v_mag`` and returns the derivatives of its named states (``theta`` first); its sampled
    form is one forward-Euler step of that law unless it overrides ``_sample(T, ...)``. The inputs
    are in pu (the voltage magnitude on the ac base, ``v_dc`` on the dc base) and ``i_dq`` is the
    current in the law's frame.
    The active-power setpoint follows the controller's start-up ramp. Before it runs, a grid-forming
    law follows the measured terminal voltage so that it starts in phase with the grid.
    """

    role = "sync"
    outputs_from_state = True
    inputs = {"v": V_AB, "i": I_AB, "u_dc": V,
              "p_ref": POWER, "q_ref": POWER, "v_ref": V}
    outputs = {"theta": ANGLE, "frame": ANGLE, "omega": FREQUENCY, "v_ref": V,
               "p": POWER, "q": POWER}
    state_names = ("theta",)
    flow_inputs = ("v", "i", "u_dc", "p_ref", "q_ref", "v_ref")
    experiment = LoopExperiment((
        ExperimentChannel("active_power", "p_ref", "p", behavior="incremental"),
        ExperimentChannel("reactive_power", "q_ref", "q", behavior="incremental"),
    ))

    @classmethod
    def supports_continuous(cls) -> bool:
        return cls._flow is not SyncLaw._flow

    def __init__(self, cfg, unit, startup):
        super().__init__(cfg, unit, startup)
        self.w0, self.T = unit.base.w0, cfg.period
        self.theta, self.omega = 0.0, self.w0
        self.v_mag = unit.ctrl.references.v_ref_pu
        power_filter = getattr(cfg, "power_filter", None)
        self.lpf_p = (None if power_filter is None
                      else _optional_filter(self, "p_pu", power_filter))
        self.lpf_q = (None if power_filter is None
                      else _optional_filter(self, "q_pu", power_filter))
        if self.lpf_p is not None:
            self._measure_power = self._filtered_power
        else:
            self._measure_power = self._instantaneous_power

    @staticmethod
    def _instantaneous_power(voltage, current):
        power = complex_power(voltage, current)
        return power.real, power.imag

    def _filtered_power(self, voltage, current):
        power = complex_power(voltage, current)
        return self.lpf_p(power.real), self.lpf_q(power.imag)

    def initial_outputs(self):
        return {"theta": self.theta, "frame": self.theta, "omega": self.omega,
                "v_ref": self.unit.ctrl.references.v_ref_pu, "p": 0.0, "q": 0.0}

    def sample(self, t, inputs):
        if not self.startup.active:
            out = self.track(inputs)
            if out is not None:
                return out
            p, q = self._measure_power(inputs["v"], inputs["i"])
            return {"theta": self.theta, "frame": self.theta, "omega": self.omega,
                    "v_ref": self.v_mag, "p": p, "q": q}
        p, q = self._measure_power(inputs["v"], inputs["i"])
        frame = self.theta
        rot = _into(frame)
        v, i = inputs["v"] * rot, inputs["i"] * rot
        p_ref = self.startup.value * inputs["p_ref"]
        q_ref, v_ref = inputs["q_ref"], inputs["v_ref"]
        self._sample(
            self.T, p, q, abs(v), inputs["u_dc"],
            p_ref, q_ref, v_ref, i,
        )
        return {"theta": self.theta, "frame": frame, "omega": self.omega,
                "v_ref": self.v_mag, "p": p, "q": q}

    def _sample(self, T, *inputs) -> None:
        """Advance the named states by one forward-Euler step of :meth:`_flow`."""
        names = self.state_names
        attributes = names if isinstance(names, tuple) else names.values()
        values = [getattr(self, name) for name in attributes]  # before _flow sets omega, v_mag
        for name, value, derivative in zip(attributes, values, self._flow(*inputs)):
            setattr(self, name, value + T * derivative)

    def flow_path(self, voltage, current, u_dc, p_ref, q_ref, v_ref):
        """Shared continuous evaluation for all synchronization laws."""
        p, q = self._measure_power(voltage, current)
        block_derivatives = self._block_state_derivatives()
        frame = self.theta
        rot = _into(frame)
        v, i = voltage * rot, current * rot
        if not self.startup.active:
            self.omega = self.w0
            magnitude = abs(v)
            if magnitude > 0.1:
                self.v_mag = magnitude
            derivatives = getattr(self, "_inactive_flow", None)
            if derivatives is None:
                derivatives = (self.w0,) + (0.0,) * (len(self.state_names) - 1)
                self._inactive_flow = derivatives
            return (self.theta, frame, self.omega, self.v_mag, p, q,
                    *derivatives, *block_derivatives)
        derivatives = self._flow(
            p, q, abs(v), u_dc, self.startup.value * p_ref, q_ref, v_ref, i
        )
        return (self.theta, frame, self.omega, self.v_mag, p, q,
                *derivatives, *block_derivatives)

    def _flow(self, p_pu, q_pu, v_mag_pu, v_dc_pu, p_ref_pu,
              q_ref_pu, v_ref_pu, i_dq) -> tuple[Any, ...]:
        raise NotImplementedError

    def track(self, inputs):
        """Hold the law on a usable measured voltage before start-up."""
        voltage = inputs["v"]
        if abs(voltage) <= 0.1:
            return None
        p, q = self._measure_power(voltage, inputs["i"])
        theta = self.theta
        rotated = voltage * np.exp(-1j * theta)
        delta = np.arctan2(rotated.imag, rotated.real)
        theta += delta
        self.follow(theta, abs(voltage), inputs["v_ref"])
        return {"theta": theta, "frame": theta, "omega": self.omega,
                "v_ref": self.v_mag, "p": p, "q": q}

    def follow(self, theta: float, v_mag_pu: float, v_ref_pu: float) -> None:
        self.theta, self.omega, self.v_mag = theta, self.w0, v_mag_pu


class PSC(SyncLaw):
    """Power-synchronization control ``w = w0 + k_p (P* - P)`` with a PI voltage-magnitude loop.

    Named states: ``theta`` (rad), ``v_int`` (pu*s).
    """

    class Params(SyncLawParams):
        k_p_pu: float = field(metadata={"quantity": "1/power"})  # rad/s per pu
        k_v: float = 0.0  # AVR proportional gain, pu/pu (0: open-loop magnitude)
        k_vi: float = 0.0  # AVR integral gain, 1/s

    type = "psc"
    experiment = LoopExperiment((
        ExperimentChannel("active_power", "p_ref", "p", behavior="incremental"),
    ))
    state_names = ("theta",)

    def __init__(self, cfg, unit, startup):
        super().__init__(cfg, unit, startup)
        self.k_p, self.k_v, self.k_vi = cfg.k_p_pu, cfg.k_v, cfg.k_vi
        self.voltage_pi = self.state_block(
            "v_int_pu", PI(self.k_v, self.k_vi, self.block_period)
        )

    def _sample(self, T, p_pu, q_pu, v_mag_pu, v_dc_pu,
                p_ref_pu, q_ref_pu, v_ref_pu, i_dq):
        self.omega = self.w0 + self.k_p * (p_ref_pu - p_pu)
        self.theta += T * self.omega
        self.v_mag = self.voltage_pi(v_ref_pu, v_mag_pu, v_ref_pu)

    def _flow(self, p_pu, q_pu, v_mag_pu, v_dc_pu, p_ref_pu,
              q_ref_pu, v_ref_pu, i_dq):
        self.omega = self.w0 + self.k_p * (p_ref_pu - p_pu)
        self.v_mag = self.voltage_pi(v_ref_pu, v_mag_pu, v_ref_pu)
        return self.omega, self.voltage_pi.derivative

    def follow(self, theta, v_mag_pu, v_ref_pu):
        super().follow(theta, v_mag_pu, v_ref_pu)
        error = v_ref_pu - v_mag_pu
        self.voltage_pi.integral = (
            (v_mag_pu - v_ref_pu - self.k_v * error) / self.k_vi
            if self.k_vi > 0.0 else 0.0
        )


class Droop(SyncLaw):
    """P-f / Q-V droop control. Named state: ``theta`` (rad)."""

    class Params(SyncLawParams):
        m_p_pu: float = field(metadata={"quantity": "1/power"})  # rad/s per pu (P-f droop)
        n_q_pu: float = field(metadata={"quantity": "voltage/power"})  # pu/pu (Q-V droop)

    type = "droop"

    def __init__(self, cfg, unit, startup):
        super().__init__(cfg, unit, startup)
        self.m_p, self.n_q = cfg.m_p_pu, cfg.n_q_pu

    def _flow(self, p_pu, q_pu, v_mag_pu, v_dc_pu, p_ref_pu,
              q_ref_pu, v_ref_pu, i_dq):
        self.omega = self.w0 + self.m_p * (p_ref_pu - p_pu)
        self.v_mag = v_ref_pu + self.n_q * (q_ref_pu - q_pu)
        return (self.omega,)


class VSG(SyncLaw):
    """Virtual synchronous generator: ``2H dw/dt = p* - p - d_p (w - w0)/w0`` and a Q-V droop.

    Named states: ``theta`` (rad), ``dw_pu`` and, if ``t_q > 0``, ``v_mag`` (pu).
    """

    class Params(SyncLawParams):
        h: float  # inertia constant, s
        d_p_pu: float = field(metadata={"quantity": "power/frequency"})
        k_q_pu: float = field(metadata={"quantity": "voltage/power"})
        t_q: float = 0.0  # voltage-magnitude lag time constant, s (0: none)

    type = "vsg"

    def __init__(self, cfg, unit, startup):
        super().__init__(cfg, unit, startup)
        self.h, self.d_p, self.k_q, self.t_q = cfg.h, cfg.d_p_pu, cfg.k_q_pu, cfg.t_q
        self.dw_pu = 0.0
        self.state_names = {"theta": "theta", "dw_pu": "dw_pu",
                            **({"v_mag_pu": "v_mag"} if self.t_q > 0.0 else {})}

    def _sample(self, T, p_pu, q_pu, v_mag_pu, v_dc_pu,
                p_ref_pu, q_ref_pu, v_ref_pu, i_dq):
        self.dw_pu += T / (2.0 * self.h) * (p_ref_pu - p_pu - self.d_p * self.dw_pu)
        self.omega = self.w0 * (1.0 + self.dw_pu)
        self.theta += T * self.omega
        v_cmd = v_ref_pu + self.k_q * (q_ref_pu - q_pu)
        if self.t_q > 0.0:
            self.v_mag += T / self.t_q * (v_cmd - self.v_mag)
        else:
            self.v_mag = v_cmd

    def _flow(self, p_pu, q_pu, v_mag_pu, v_dc_pu, p_ref_pu,
              q_ref_pu, v_ref_pu, i_dq):
        d_dw = (p_ref_pu - p_pu - self.d_p * self.dw_pu) / (2.0 * self.h)
        self.omega = self.w0 * (1.0 + self.dw_pu)
        v_cmd = v_ref_pu + self.k_q * (q_ref_pu - q_pu)
        if self.t_q > 0.0:
            return self.omega, d_dw, (v_cmd - self.v_mag) / self.t_q
        self.v_mag = v_cmd
        return self.omega, d_dw

    def follow(self, theta, v_mag_pu, v_ref_pu):
        super().follow(theta, v_mag_pu, v_ref_pu)
        self.dw_pu = 0.0


class DVOC(SyncLaw):
    """Dispatchable virtual oscillator control, integrated in polar form.

    ``dv/dt = j w0 v + eta e^{j kappa} ((p* - j q*) v / V*^2 - i) + eta alpha (1 - |v|^2 / V*^2) v``
    with oscillator voltage ``v`` and current ``i`` in pu. Named states: ``theta`` (rad), ``v_mag`` (pu).
    """

    class Params(SyncLawParams):
        eta_pu: float = field(metadata={"quantity": "resistance"})  # rad/s
        alpha_pu: float = field(metadata={"quantity": "1/resistance"})
        kappa: float  # rotation of the current error, rad

    type = "dvoc"
    state_names = {"theta": "theta", "v_mag_pu": "v_mag"}

    def __init__(self, cfg, unit, startup):
        super().__init__(cfg, unit, startup)
        self.eta, self.alpha = cfg.eta_pu, cfg.alpha_pu
        self.rot = _complex(np.exp(1j * cfg.kappa))

    def _flow(self, p_pu, q_pu, v_mag_pu, v_dc_pu, p_ref_pu,
              q_ref_pu, v_ref_pu, i_dq):
        V = max(self.v_mag, 1e-12)
        i_star = (p_ref_pu - 1j * q_ref_pu) * V / (v_ref_pu * v_ref_pu)
        w = (self.eta * self.rot * (i_star - i_dq)
             + self.eta * self.alpha * (1.0 - V * V / (v_ref_pu * v_ref_pu)) * V)
        self.omega = self.w0 + w.imag / V
        return self.omega, w.real


class Matching(SyncLaw):
    """Matching control ``w = k_theta * v_dc``; ``k_theta_pu`` defaults to ``w0 / vdc_ref_pu``.

    Named state: ``theta`` (rad).
    """

    class Params(SyncLawParams):
        k_theta_pu: Optional[float] = field(
            default=None, metadata={"quantity": "1/dc_voltage"},
        )  # rad/s per pu dc voltage (dc base)
        k_q_pu: float = field(default=0.0, metadata={"quantity": "voltage/power"})

    type = "matching"

    def __init__(self, cfg, unit, startup):
        super().__init__(cfg, unit, startup)
        if unit.dclink is None or unit.dclink.capacitor is None:
            raise ConfigError("Matching control needs dclink.capacitor")
        vdc_ref_pu = unit.ctrl.references.vdc_ref_pu
        if cfg.k_theta_pu is None and not vdc_ref_pu > 0.0:
            raise ConfigError("Matching: ctrl.references.vdc_ref_pu must be positive for the "
                              "automatic gain k_theta_pu")
        self.k_theta = cfg.k_theta_pu if cfg.k_theta_pu is not None else self.w0 / vdc_ref_pu
        self.k_q = cfg.k_q_pu
        self.experiment = (LoopExperiment((ExperimentChannel(
            "reactive_power", "q_ref", "q", behavior="incremental",
        ),)) if self.k_q else None)

    def _flow(self, p_pu, q_pu, v_mag_pu, v_dc_pu, p_ref_pu,
              q_ref_pu, v_ref_pu, i_dq):
        self.omega = self.k_theta * v_dc_pu
        self.v_mag = v_ref_pu + self.k_q * (q_ref_pu - q_pu)
        return (self.omega,)


# ------------------------------------------------------------------ voltage-reference shaping

class VirtualImpedance(Loop):
    """Voltage command ``v_ref - (r_pu + j omega/w0 x_pu) i`` (+ ``extra``) behind a virtual impedance.

    Without a ``period`` it runs whenever the loops before it update.
    """

    class Params:
        r_v_pu: float = field(default=0.0, metadata={"quantity": "resistance"})
        x_v_pu: float = field(default=0.0, metadata={"quantity": "resistance"})
        # period None: runs on upstream updates

    type = "virtual_impedance"
    role = "impedance"
    inputs = {"v_ref": V, "i": I_AB, "frame": ANGLE, "omega": FREQUENCY,
              "extra": V_DQ}
    outputs = {"u_dq": V_DQ}
    flow_inputs = ("v_ref", "i", "frame", "omega", "extra")

    def __init__(self, cfg, unit, startup):
        super().__init__(cfg, unit, startup)
        self.r_pu, self.x_pu, self.w0 = cfg.r_v_pu, cfg.x_v_pu, unit.base.w0

    def initial_outputs(self):
        return {"u_dq": 0j}

    def equation(self, v_ref, current, frame, omega, extra):
        i = current * _into(frame)
        drop = (self.r_pu + 1j * omega / self.w0 * self.x_pu) * i
        return (v_ref - drop + extra,)

    flow_path = equation


class VirtualAdmittance(Loop):
    """Current reference from ``x_pu/w0 di/dt = v_ref - v - (r_pu + j omega/w0 x_pu) i``,
    optionally magnitude-limited. Named state: ``i_ref_pu`` (dq, pu)."""

    class Params:
        x_v_pu: float = field(metadata={"quantity": "resistance", "exclusive_minimum": 0.0})
        r_v_pu: float = field(default=0.0, metadata={"quantity": "resistance", "minimum": 0.0})
        current_limit: CurrentLimitParams = field(default_factory=CurrentLimitParams)

    type = "virtual_admittance"
    role = "admittance"
    inputs = {"v_ref": V, "v": V_AB, "frame": ANGLE, "omega": FREQUENCY}
    outputs = {"id_ref": I, "iq_ref": I}
    flow_inputs = ("v_ref", "v", "frame", "omega")
    state_names = {"i_ref_pu": "i_ref"}

    def __init__(self, cfg, unit, startup):
        super().__init__(cfg, unit, startup)
        self.r_pu, self.x_pu, self.w0, self.T = cfg.r_v_pu, cfg.x_v_pu, unit.base.w0, cfg.period
        self.i_limit = cfg.current_limit.limit_pu if cfg.current_limit.enable else math.inf
        self.i_ref = 0j

    def initial_outputs(self):
        return {"id_ref": 0.0, "iq_ref": 0.0}

    def sample(self, t, inputs):
        v_ref_dq, v_dq, omega = inputs["v_ref"], inputs["v"] * _into(inputs["frame"]), inputs["omega"]
        i_ref = self.i_ref + self.T * self.w0 / self.x_pu * (
            v_ref_dq - v_dq - (self.r_pu + 1j * omega / self.w0 * self.x_pu) * self.i_ref)
        mag = abs(i_ref)
        if mag > self.i_limit:
            i_ref *= self.i_limit / mag
        self.i_ref = i_ref
        return {"id_ref": i_ref.real, "iq_ref": i_ref.imag}

    def flow_path(self, v_ref, voltage, frame, omega):
        """Positional form used by the construction-time compiled continuous graph."""
        v_ref_dq = v_ref
        v_dq = voltage * _into(frame)
        i_ref = self.i_ref
        mag = abs(i_ref)
        i_out = i_ref if mag <= self.i_limit else i_ref * (self.i_limit / mag)
        derivative = self.w0 / self.x_pu * (
            v_ref_dq - v_dq
            - (self.r_pu + 1j * omega / self.w0 * self.x_pu) * i_out
        )
        if mag >= self.i_limit:
            radial = (derivative * i_out.conjugate()).real
            if radial > 0.0:
                derivative -= radial / (self.i_limit * self.i_limit) * i_out
        return i_out.real, i_out.imag, derivative

class ActiveDamping(Loop):
    """Damping voltage ``-r_a`` times the current high-pass filtered at ``alpha_d`` (rad/s).

    Named state: ``hpf_pu`` (the low-passed current, pu; starts at zero).
    """

    class Params:
        r_a_pu: float = field(metadata={"quantity": "resistance"})
        alpha_d: float

    type = "active_damping"
    role = "damping"
    inputs = {"i": I_AB, "frame": ANGLE}
    outputs = {"extra": V_DQ}
    flow_inputs = ("i", "frame")

    def __init__(self, cfg, unit, startup):
        super().__init__(cfg, unit, startup)
        self.r_a = cfg.r_a_pu
        self.alpha_d = cfg.alpha_d
        self.lpf = self.state_block("hpf_pu", Filter((cfg.alpha_d,), (1.0, cfg.alpha_d),
                                                     self.block_period, initial=0j))

    def initial_outputs(self):
        return {"extra": 0j}

    def equation(self, current, frame):
        current = current * _into(frame)
        return (-self.r_a * (current - self.lpf(current)),)


# ------------------------------------------------------------------ scalar SI converter loops


class InductorCurrentControl(_LimitedPI):
    """Topology-independent inductor-current PI with an external duty feedforward."""

    class Params(_ScalarPIParams):
        pass

    type = "inductor_current_control"
    role = "current"
    inputs = {"reference": SI_CURRENT, "current": SI_CURRENT,
              "feedforward": DUTY_RATIO}
    outputs = {"duty": DUTY_RATIO, "requested_duty": DUTY_RATIO}
    flow_inputs = ("reference", "current", "feedforward")
    experiment = LoopExperiment((ExperimentChannel("current", "reference", "current"),))

    def equation(self, reference, current, feedforward):
        requested = self.pi(reference, current, feedforward)
        return self.constrain(requested), requested


class _FeedbackControl(_LimitedPI):
    """PI feedback of one measured scalar onto one converter command.

    ``command = feedforward + PI(startup * reference - measured)``, limited to
    ``[minimum, maximum]`` with the shared anti-windup tracking. The measured input and its
    optional first-order filter (``<measured>_filter``) are named after the measured quantity;
    the filtered value is echoed as an output for observation. A phase command limits a
    translated coordinate (``phase - minimum`` in ``[0, maximum - minimum]``), so an
    all-negative phase range is valid; a crossing of a whole turn remains a saturation.
    """

    measured: ClassVar[str]
    command: ClassVar[str]

    def __init__(self, cfg, unit, startup):
        super().__init__(cfg, unit, startup)
        name = f"{self.measured}_filter"
        settings = getattr(cfg, name)
        filtered = _optional_filter(self, self.measured, settings)
        setattr(self, name, filtered)
        self._filter = filtered

    def _limit_bounds(self, cfg):
        if self.command == "phase":
            return 0.0, cfg.maximum - cfg.minimum
        if self.command == "frequency" and not cfg.minimum > 0.0:
            raise ConfigError(f"{type(self).__name__}.minimum must be > 0: it is the lowest "
                              "frequency command and the initial output")
        return cfg.minimum, cfg.maximum

    def constrain(self, requested):
        if self.command != "phase":
            return _LimitedPI.constrain(self, requested)
        minimum = self.cfg.minimum
        return minimum + _LimitedPI.constrain(self, requested - minimum)

    def initial_outputs(self):
        return {self.command: self.cfg.minimum, self.measured: 0.0}

    def equation(self, reference, measured, feedforward):
        if self._filter is not None:
            measured = self._filter(measured)
        requested = self.pi(self.startup.value * reference, measured, feedforward)
        return self.constrain(requested), measured


_MEASURED = {"power": ("W", SI_POWER), "voltage": ("V", SI_VOLTAGE),
             "current": ("A", SI_CURRENT)}
_COMMANDS = {"modulation": ("1", MODULATION), "phase": ("rad", ANGLE),
             "frequency": ("Hz", HERTZ)}


def _feedback_loop(name: str, measured: str, command: str, summary: str) -> type:
    """Build one member of the scalar feedback family (one class per measured/command pair,
    all sharing :class:`_FeedbackControl`)."""
    type_name = "".join(f"_{c.lower()}" if c.isupper() else c for c in name).lstrip("_")
    unit, measured_type = _MEASURED[measured]
    command_unit, command_type = _COMMANDS[command]
    filter_name = f"{measured}_filter"
    params = type("Params", (_ScalarPIParams,), {
        "__module__": __name__, "__qualname__": f"{name}.Params",
        "__annotations__": {filter_name: MeasurementFilterParams},
        filter_name: field(default_factory=MeasurementFilterParams),
    })
    doc = (f"{summary}\n\n    Measured {measured} ({unit}); command and feedforward: {command} "
           f"({command_unit}). Gains are {command_unit}/{unit} and {command_unit}/({unit}*s).\n"
           f"    The law is :class:`_FeedbackControl`'s.\n    ")
    cls = type(name, (_FeedbackControl,), {
        "__doc__": doc, "__module__": __name__, "__qualname__": name,
        "Params": params, "type": type_name, "measured": measured, "command": command,
        "inputs": {"reference": measured_type, measured: measured_type,
                   "feedforward": command_type},
        "outputs": {command: command_type, measured: measured_type},
        "flow_inputs": ("reference", measured, "feedforward"),
        "log_outputs": (measured,),
        "experiment": LoopExperiment((ExperimentChannel(measured, "reference", measured),)),
    })
    return cls


PowerControl = _feedback_loop(
    "PowerControl", "power", "modulation",
    "Signed power feedback; output is modulation amplitude (or a phase-shift width).\n\n"
    "    Positive power leaves the measured port. Under PWM, use the ADC's mean of instantaneous\n"
    "    voltage times current, not their separately averaged waveforms or a carrier-boundary\n"
    "    product.")
PhasePowerControl = _feedback_loop(
    "PhasePowerControl", "power", "phase",
    "The same local power-feedback law with a phase command in radians.\n\n"
    "    Choose the gain sign and phase limits for a monotonic operating branch of the connected\n"
    "    circuit; phase-to-power polarity is not a converter-type property.")
FrequencyPowerControl = _feedback_loop(
    "FrequencyPowerControl", "power", "frequency",
    "Power feedback onto a frequency command in Hz.")
VoltageControl = _feedback_loop(
    "VoltageControl", "voltage", "modulation",
    "Output-voltage feedback onto modulation amplitude or phase-shift width.")
PhaseVoltageControl = _feedback_loop(
    "PhaseVoltageControl", "voltage", "phase", "Output-voltage feedback onto a phase command.")
FrequencyVoltageControl = _feedback_loop(
    "FrequencyVoltageControl", "voltage", "frequency",
    "Output-voltage feedback onto the switching frequency.")
CurrentControl = _feedback_loop(
    "CurrentControl", "current", "modulation",
    "Port-current feedback onto modulation amplitude or phase-shift width.")
PhaseCurrentControl = _feedback_loop(
    "PhaseCurrentControl", "current", "phase", "Port-current feedback onto a phase command.")
FrequencyCurrentControl = _feedback_loop(
    "FrequencyCurrentControl", "current", "frequency",
    "Port-current feedback onto the switching frequency.")


class _ModulationLoop(Loop):
    """Common declaration of built-in converter modulation loops."""

    class Params:
        pass

    role = "modulation"


class _PeriodicModulation(_ModulationLoop):
    """A modulation law with one explicit forcing period."""

    def forcing_periods(self, inputs):
        frequency = abs(inputs["frequency"])
        return () if frequency == 0.0 else (1.0 / frequency,)


class ThreePhaseModulation(_ModulationLoop):
    """Convert a dq voltage command into the three bridge duty-cycle commands.

    This is the ordinary sampled VSC actuator stage. A different terminal loop may replace it
    and drive the same ``d_a``, ``d_b`` and ``d_c`` controller outputs directly.
    """

    type = "three_phase_modulation"
    carried = ("m_peak", "saturated")
    terminal_diagnostic_fields = ("m_peak", "saturated")
    inputs = {"u_dq": V_DQ, "theta": ANGLE, "u_dc": V}
    outputs = {
        "d_a": DUTY_RATIO,
        "d_b": DUTY_RATIO,
        "d_c": DUTY_RATIO,
    }

    def __init__(self, cfg, unit, startup):
        super().__init__(cfg, unit, startup)
        self.stage = OutputStage(unit)
        self.m_peak = 0.0
        self.saturated = False

    def initial_outputs(self):
        return {"d_a": 0.5, "d_b": 0.5, "d_c": 0.5}

    def sample_into(self, t, inputs, outputs):
        values, saturated = self.stage.equation(
            inputs["u_dq"], np.exp(1j * inputs["theta"]),
            inputs["u_dc"] * self.stage.v_dc_base,
        )
        m_peak = np.maximum(abs(values[0]), np.maximum(abs(values[1]), abs(values[2])))
        outputs["d_a"] = 0.5 * (1.0 + values[0])
        outputs["d_b"] = 0.5 * (1.0 + values[1])
        outputs["d_c"] = 0.5 * (1.0 + values[2])
        self.m_peak, self.saturated = m_peak, saturated

    def command_limit(self, u_dc_pu):
        """Return the upstream dq-command limit imposed by this modulation stage."""
        return self.stage.command_limit(u_dc_pu)

    def retuned(self, old):
        """Keep the output stage and its runtime counters across a parameter rebuild."""
        super().retuned(old)
        self.stage = old.stage


class ResonantModulation(_PeriodicModulation):
    """Sinusoidal modulation from amplitude, frequency and phase graph inputs.

    References provide open-loop operation; feedback loops may drive amplitude or phase through
    the same typed inputs without changing the converter or its modulation implementation.
    """

    type = "resonant_modulation"
    inputs = {"modulation": MODULATION, "frequency": HERTZ, "phase": ANGLE}
    outputs = {"duty": DUTY_RATIO}

    def initial_outputs(self):
        return {"duty": 0.5}

    def _duty(self, t, inputs):
        q = self.startup.value * inputs["modulation"] * np.sin(
            2.0 * math.pi * inputs["frequency"] * t + inputs["phase"]
        )
        return 0.5 * (1.0 + q)

    def sample(self, t, inputs):
        return {"duty": self._duty(t, inputs)}

    def flow(self, t, inputs):
        return {"duty": self._duty(t, inputs)}, {}


class PhaseShiftModulation(_PeriodicModulation):
    """Square-wave phase-shift commands from width, phase, frequency and mode graph inputs.

    The outputs are the compare registers of the phase-shift modulator
    (:class:`~peslite.components.pwm.PhaseShiftModulator`): ``width`` (pulse width in half
    periods, scaled by the start-up ramp and clipped to [0, 1]), ``phase`` (rad, centre of the
    positive pulse), ``frequency`` (Hz) and ``mode`` (0 full bridge, 1 half bridge, 3 short,
    4 reverse half bridge). References give open-loop operation; feedback loops (for example
    :class:`PowerControl` onto ``width`` or :class:`PhasePowerControl` onto ``phase``) drive
    the same typed inputs.
    """

    type = "phase_shift_modulation"
    inputs = {"width": MODULATION, "phase": ANGLE, "frequency": HERTZ, "mode": MODE}
    outputs = {"width": MODULATION, "phase": ANGLE, "frequency": HERTZ, "mode": MODE}
    flow_inputs = ("width", "phase", "frequency", "mode")

    def initial_outputs(self):
        references = self.unit.ctrl.references
        return {"width": 0.0, "phase": references.phase, "frequency": references.frequency,
                "mode": _real(references.mode)}

    def equation(self, width, phase, frequency, mode):
        width = min(1.0, max(0.0, self.startup.value * width))
        return width, phase, frequency, mode


class DutyModulation(_ModulationLoop):
    """Apply the common start-up ramp and [0, 1] limit to an open-loop duty command."""

    type = "duty_modulation"
    inputs = {"duty": DUTY_RATIO}
    outputs = {"duty": DUTY_RATIO}
    flow_inputs = ("duty",)

    def __init__(self, cfg, unit, startup):
        super().__init__(cfg, unit, startup)
        # Duty is a topology coordinate: zero bridge voltage is not necessarily duty zero.
        self.neutral_duty = unit.bridge.neutral_duty

    def initial_outputs(self):
        return {"duty": self.unit.ctrl.references.duty}

    def equation(self, duty):
        duty = self.neutral_duty + self.startup.value * (duty - self.neutral_duty)
        return (min(1.0, max(0.0, duty)),)
