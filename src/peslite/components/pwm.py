"""The PWM peripheral of a converter: timer, duty registers, carrier and modulators.

A modulator is called at every load of the compare registers for the interval until the next load.
"""

from __future__ import annotations

import math
import numbers
import warnings
from dataclasses import dataclass, field, fields
from typing import (Any, Callable, Iterator, Literal, Mapping, NamedTuple, Protocol,
                    runtime_checkable)

import numpy as np
from numpy.typing import NDArray

from ..defaults import (DEFAULT_PWM_ALIGNMENT, DEFAULT_PWM_CARRIER_PHASE,
                        DEFAULT_PWM_MIN_INTERVAL)
from ..solver.model import ConfigError, _integer, _real
from ..solver.timing import TIME_EPS, PeriodicClock
from ..assembly.elements import MODULATOR_TYPES, register_modulator_type

PWM_ALIGNMENTS = ("center", "trailing", "leading")

# Each phase-shift mode defines its pulses as (centre offset in rad, signed bridge level).
PHASE_SHIFT_MODES = {
    0: ((0.0, 1), (math.pi, -1)),
    1: ((0.0, 1),),
    3: (),
    4: ((math.pi, -1),),
}

__all__ = ["PWM", "PhaseClock", "PulseSequence", "SwitchingSequence",
           "Modulator", "CarrierComparison",
           "SynchronousCarrier", "ZOH", "PhaseShiftModulator",
           "phase_shift_level", "carrier", "carrier_position",
           "make_modulator"]


class PhaseClock(NamedTuple):
    """An affine view of an existing clock, with a stable epoch between clock updates."""
    time: float
    angle: float
    rate: float

    def at(self, t):
        return self.angle + self.rate * (t - self.time)


@dataclass
class SwitchingSequence:
    """Piecewise-constant switching pattern from one compare-register load to the next.

    ``dt``: interval lengths (s) summing to the interval between compare-register loads.
    ``q_abc[i]``: phase states in interval ``i`` (0/1 when switching, fractional when averaged).
    """

    dt: NDArray[np.float64]
    q_abc: NDArray[np.float64]


def _dead_time_shifted_duties(duties, currents, fraction):
    """Shift each commutating leg by ``fraction * sign(pole current)``.

    Positive ``fraction`` compensates the physical dead time; negative ``fraction`` gives its
    cycle average. Clamped legs do not commutate. Scalar NumPy operations preserve the expression
    objects used by native-code exporters.
    """
    duties, currents = tuple(duties), tuple(currents)
    if len(duties) != len(currents):
        raise ValueError(
            f"dead time expected {len(duties)} pole currents, got {len(currents)}"
        )
    corrected = []
    for duty, current in zip(duties, currents):
        if all(isinstance(value, numbers.Real) for value in (duty, current, fraction)):
            value = duty
            if 0.0 < duty < 1.0:
                value += fraction * (int(current > 0.0) - int(current < 0.0))
            corrected.append(min(1.0, max(0.0, value)))
            continue
        polarity = np.where(current > 0.0, 1.0, np.where(current < 0.0, -1.0, 0.0))
        correction = np.where(
            duty > 0.0,
            np.where(duty < 1.0, fraction * polarity, 0.0),
            0.0,
        )
        corrected.append(np.minimum(1.0, np.maximum(0.0, duty + correction)).item())
    return tuple(corrected)


def _switching_sequence(span, min_interval, word, changes) -> SwitchingSequence:
    """Apply time-ordered ``(time, positions, values)`` changes to ``word`` over ``span``.

    An interval not longer than ``min_interval`` is absorbed into the next one; a vanishing last
    interval into the previous one.
    """
    durations, states, previous = [], [], 0.0
    for at, positions, values in changes:
        if at - previous > min_interval:
            durations.append(at - previous)
            states.append(word.copy())
            previous = at
        for k, value in zip(positions, values):
            word[k] = value
    if span - previous > min_interval or not durations:
        durations.append(span - previous)
        states.append(word.copy())
    else:
        durations[-1] += span - previous
    return SwitchingSequence(np.asarray(durations), np.asarray(states))


@runtime_checkable
class Modulator(Protocol):
    """Convert loaded commands into a SwitchingSequence spanning ``T`` seconds.

    Optional ``theta`` (rad) and ``omega`` (rad/s) set synchronous carrier timing;
    asynchronous modulators ignore them.
    Complete-pulse updates also require a periodic ``phase_clock`` view accepting prospective
    ``registers``; the ordinary interval path needs no additional interface.
    """

    carried: tuple[str, ...] = ()  # controller outputs passed after the modulated registers
    config_fields = frozenset(("carrier_phase", "sync"))  # the pwm options the modulator reads
    duty_ratio_commands = True

    def __call__(self, t: float, T: float, d_abc: NDArray[np.float64],
                 theta: float | None = None, omega: float | None = None) -> SwitchingSequence: ...


class PulseSequence:
    """Preserve complete pulses in a periodic switching sequence.

    Groups identify atomic output pulses: one pole per group for carrier comparison,
    both poles together for a phase-shift bridge. Only the accepted pulse value and its
    remaining phase are retained. Register values and waveform equations stay with the modulator.
    """

    def __init__(self, modulator, width: int):
        if not callable(getattr(modulator, "phase_clock", None)):
            raise TypeError("complete-pulse updates require a periodic modulator phase clock")
        self.modulator = modulator
        self.groups = getattr(modulator, "pulse_groups", tuple((k,) for k in range(width)))
        self.entry = self.next = (0.0,) * width
        self.remaining = self.next_remaining = (0.0,) * len(self.groups)
        self.time = None
        self.restored = False

    @property
    def discrete_state_names(self):
        return (*getattr(self.modulator, "discrete_state_names", ()),
                *(f"pulse.q_{k}" for k in range(len(self.entry))))

    @property
    def angle_state_names(self):
        return getattr(self.modulator, "angle_state_names", ())

    def get_state(self):
        read = getattr(self.modulator, "get_state", None)
        state = dict(read()) if read is not None else {}
        state.update((f"pulse.q_{k}", _real(value)) for k, value in enumerate(self.entry))
        state.update((f"pulse.remaining_{k}", _real(value))
                     for k, value in enumerate(self.remaining))
        return state

    def set_state(self, values):
        unknown = set(values) - self.get_state().keys()
        if unknown:
            raise KeyError(f"pulse update: unknown state(s) {sorted(unknown)}")
        self.entry = tuple(float(values.get(f"pulse.q_{k}", value))
                           for k, value in enumerate(self.entry))
        self.remaining = tuple(float(values.get(f"pulse.remaining_{k}", value))
                               for k, value in enumerate(self.remaining))
        other = {key: value for key, value in values.items() if not key.startswith("pulse.")}
        if other:
            self.modulator.set_state(other)
        self.time, self.restored = None, True

    @staticmethod
    def _at(parts, time):
        value = parts[0][1]
        for at, after in parts[1:]:
            if at > time:
                break
            value = after
        return value

    def __call__(self, t, span, values, theta=None, omega=None, *, enabled=True):
        clock = self.modulator.phase_clock(t, theta, omega, registers=values)
        period = 2.0 * math.pi / clock.rate
        raw = self.modulator(t, span + period, values, theta, omega)
        if self.time != t:
            if not self.restored:
                self.entry, self.remaining = self.next, self.next_remaining
            self.time, self.restored = t, False
        if not enabled:
            self.next = (0.0,) * len(self.entry)
            self.next_remaining = (0.0,) * len(self.groups)
            return SwitchingSequence(np.asarray([span]), np.asarray([self.next]))
        times = np.r_[0.0, np.cumsum(raw.dt)[:-1]]
        snap = _SNAP * period
        initial = [0.0] * len(self.entry)
        next_word, remaining, changes = initial.copy(), [], []
        for index, group in enumerate(self.groups):
            zero = (0.0,) * len(group)
            old = tuple(self.entry[k] for k in group)
            free = max(0.0, self.remaining[index]) * period if any(old) else 0.0
            level = old if free > snap else zero
            for k, value in zip(group, level):
                initial[k] = value
            if free >= span - snap:
                after = old if free > span + snap else zero
                left = max(0.0, (free - span) / period)
            else:
                if free > snap:
                    changes.append((free, index, zero))
                parts = []
                for at, word in zip(times, raw.q_abc):
                    value = tuple(float(word[k]) for k in group)
                    if not parts or parts[-1][1] != value:
                        parts.append((float(at), value))
                if len(parts) == 1:
                    begin, value = free, parts[0][1]
                else:
                    starts = [(at, value) for at, value in parts[1:]
                              if any(value) and at >= free - snap]
                    if (free <= snap and any(parts[0][1])
                            and parts[0][1] != self._at(parts, period - snap)):
                        starts.insert(0, (0.0, parts[0][1]))
                    begin, value = starts[0] if starts else (math.inf, zero)
                    begin = max(free, begin)
                after, left = zero, 0.0
                if begin < span - snap:
                    if begin <= snap:
                        for k, value_k in zip(group, value):
                            initial[k] = value_k
                    else:
                        changes.append((begin, index, value))
                    changes.extend((at, index, value) for at, value in parts[1:]
                                   if begin + snap < at < span - snap)
                    after = self._at(parts, span + snap)
                    if any(after):
                        end = next((at for at, _ in parts[1:] if at > span + snap), None)
                        left = (end - span) / period if end is not None else 0.0
            for k, value in zip(group, after):
                next_word[k] = value
            remaining.append(left)
        self.next, self.next_remaining = tuple(next_word), tuple(remaining)
        return _switching_sequence(span, self.modulator.min_interval, initial, (
            (at, self.groups[index], value) for at, index, value in sorted(changes)))


class _DeadTimeSequence:
    """Apply current-directed dead time to an arbitrary leg switching sequence.

    Positive pole current is clamped to the lower rail while both gates are off; negative pole
    current is clamped to the upper rail. Delayed turn-ons crossing a register-load boundary are
    retained as PWM state, so continuation does not depend on the output interval.
    """

    def __init__(self, delay: float, width: int, min_interval: float = 0.0) -> None:
        self.delay = _real(delay)
        self.min_interval = _real(min_interval)
        self.entry = self.next = (0.0,) * width
        # -1 distinguishes both gates blocked from the lower-device command 0.
        self.command = self.next_command = (-1.0,) * width
        self.remaining = self.next_remaining = (0.0,) * width
        self.direction = (0.0,) * width
        self.time = None
        self.restored = False

    @property
    def discrete_state_names(self) -> tuple[str, ...]:
        width = len(self.entry)
        return (*(f"dead_time.output_{k}" for k in range(width)),
                *(f"dead_time.command_{k}" for k in range(width)),
                *(f"dead_time.remaining_{k}" for k in range(width)),
                *(f"dead_time.direction_{k}" for k in range(width)))

    def get_state(self) -> dict[str, float]:
        return {
            **{f"dead_time.output_{k}": _real(value) for k, value in enumerate(self.entry)},
            **{f"dead_time.command_{k}": _real(value) for k, value in enumerate(self.command)},
            **{f"dead_time.remaining_{k}": _real(value)
               for k, value in enumerate(self.remaining)},
            **{f"dead_time.direction_{k}": _real(value)
               for k, value in enumerate(self.direction)},
        }

    def set_state(self, values: Mapping[str, Any]) -> None:
        unknown = set(values) - set(self.get_state())
        if unknown:
            raise KeyError(f"dead time: unknown state(s) {sorted(unknown)}")

        def restored(field, current):
            return tuple(float(values.get(f"dead_time.{field}_{k}", value))
                         for k, value in enumerate(current))

        self.entry = restored("output", self.entry)
        self.command = restored("command", self.command)
        self.remaining = restored("remaining", self.remaining)
        self.direction = restored("direction", self.direction)
        self.time, self.restored = None, True

    @staticmethod
    def _sign(value: Any) -> int:
        value = float(np.real(value))
        return int(value > 0.0) - int(value < 0.0)

    def __call__(self, t: float, span: float, sequence: SwitchingSequence,
                 currents, *, enabled: bool) -> SwitchingSequence:
        """Return the electrically effective leg states for one register interval."""
        currents = tuple(currents)
        width = len(self.entry)
        if len(currents) != width:
            raise ValueError(f"dead time expected {width} pole currents, got {len(currents)}")
        restoring = self.restored
        if self.time != t:
            if not restoring:
                self.entry, self.command, self.remaining = (
                    self.next, self.next_command, self.next_remaining)
            self.time, self.restored = t, False
        if not enabled:
            zero = (0.0,) * width
            self.next = zero
            self.next_command = (-1.0,) * width
            self.next_remaining = zero
            return SwitchingSequence(np.asarray([span]), np.asarray([zero]))

        raw = np.asarray(sequence.q_abc, dtype=float)
        starts = np.r_[0.0, np.cumsum(np.asarray(sequence.dt, dtype=float))[:-1]]
        directions = self.direction if restoring else tuple(self._sign(value) for value in currents)
        self.direction = directions
        changes: list[tuple[float, tuple[int], tuple[float]]] = []
        next_output, next_command, next_remaining = [], [], []
        for leg in range(width):
            actual, command = self.entry[leg], self.command[leg]
            remaining = max(0.0, self.remaining[leg])
            sign = int(directions[leg])
            clamp = 0.0 if sign > 0 else 1.0 if sign < 0 else command
            due = remaining if remaining > TIME_EPS else math.inf
            if due < math.inf and command == clamp:
                if actual != command:
                    changes.append((0.0, (leg,), (command,)))
                actual, due = command, math.inf

            commands = []
            previous = command
            for at, word in zip(starts, raw):
                target = float(word[leg])
                if target != previous:
                    commands.append((float(at), target))
                    previous = target
            index = 0
            while index < len(commands) or due <= span + TIME_EPS:
                command_at = commands[index][0] if index < len(commands) else math.inf
                if command_at <= due + TIME_EPS:
                    at, command = commands[index]
                    index += 1
                    due = math.inf
                    clamp = 0.0 if sign > 0 else 1.0 if sign < 0 else command
                    next_actual = clamp
                    if command != clamp:
                        due = at + self.delay
                    if next_actual != actual:
                        changes.append((at, (leg,), (next_actual,)))
                        actual = next_actual
                else:
                    at = due
                    due = math.inf
                    if actual != command:
                        changes.append((at, (leg,), (command,)))
                        actual = command
            next_output.append(actual)
            next_command.append(command)
            next_remaining.append(max(0.0, due - span) if due < math.inf else 0.0)

        self.next = tuple(next_output)
        self.next_command = tuple(next_command)
        self.next_remaining = tuple(next_remaining)
        return _switching_sequence(
            span, self.min_interval, list(self.entry), sorted(changes, key=lambda item: item[0]))


class PWM:
    """Carrier timer, compare registers and switching schedule.

    Interrupts occur every ``period`` from ``offset``. Compare registers load every
    ``load_period``. An interrupt writes commands and the PWM enable to the shadow registers;
    a load copies them to the active registers only after ``computation`` seconds. Until then
    the shadow still holds the replaced word, which a load takes instead. The enable is
    carried through exactly the same register path as the commands.
    """

    class Params:
        f_sw: float = field(metadata={"runtime": False})
        modulation_limit: float = field(default=1.0, metadata={"runtime": False})
        update: Literal["single", "double"] = field(
            default="single", metadata={"runtime": False},
        )
        carrier_phase: float = field(
            default=DEFAULT_PWM_CARRIER_PHASE,
            metadata={"modulator": True, "runtime": False},
        )
        alignment: str = field(
            default=DEFAULT_PWM_ALIGNMENT,
            metadata={"modulator": True, "choices": PWM_ALIGNMENTS, "runtime": False},
        )
        method: Literal["spwm", "svpwm"] = field(
            default="spwm", metadata={"runtime": False},
        )
        sync: Literal["asynchronous", "synchronous"] = field(
            default="asynchronous", metadata={"modulator": True, "runtime": False},
        )
        pattern_sync: Literal["interval", "pulse"] = field(
            default="interval", metadata={"runtime": False},
        )
        dead_time: float = field(
            default=0.0, metadata={"structural": True, "runtime": False},
        )
        dead_time_compensation: bool = field(default=False, metadata={"runtime": False})

        @property
        def switching_period(self) -> float:
            return 1.0 / self.f_sw

        @property
        def load_period(self) -> float:
            return self.switching_period / 2.0 if self.update == "double" else self.switching_period

        @property
        def grid_offset(self) -> float:
            if self.sync == "synchronous":
                return 0.0
            return ((-self.carrier_phase) % 1.0) * self.switching_period

    def __init__(self, period: float, load_period: float, control_offset: float,
                 load_offset: float, computation: float,
                 carrier_period: float, modulator: Modulator, *,
                 control: Any = None,
                 pattern_sync: str = "interval",
                 dead_time: float = 0.0,
                 dead_time_compensation: bool = False,
                 pole_currents: Callable[[Any], Any] | None = None,
                 duty_names: tuple[str, ...],
                 switching_state: Callable[[Any], Any]) -> None:
        if not math.isfinite(computation) or computation < 0.0:
            raise ValueError(f"the computation time must be finite and >= 0, got {computation}")
        self.control = control
        self.control_clock = PeriodicClock(_real(period), _real(control_offset))
        self.load_clock = PeriodicClock(_real(load_period), _real(load_offset))
        self.period, self.load_period = self.control_clock.period, self.load_clock.period
        self.computation, self.carrier_period = _real(computation), _real(carrier_period)
        self._names = (*duty_names, "on")
        if any(not name or "." in name for name in self._names):
            raise ValueError("PWM register names must be nonempty path segments")
        if len(set(self._names)) != len(self._names):
            raise ValueError("PWM register names must be unique")
        self._width = len(self._names) - 1
        self.modulation_width = self._width - len(modulator.carried)
        switching_width = getattr(modulator, "switching_legs", self.modulation_width)
        if not math.isfinite(dead_time) or dead_time < 0.0:
            raise ValueError(f"dead time must be finite and nonnegative, got {dead_time}")
        if dead_time >= 0.5 * self.carrier_period:
            raise ValueError("dead time must be shorter than half a switching period")
        if type(dead_time_compensation) is not bool:
            raise TypeError("dead_time_compensation must be bool")
        if dead_time > 0.0 and pole_currents is None:
            raise TypeError("dead time requires the topology's pole-current mapping")
        if dead_time_compensation and not getattr(modulator, "duty_ratio_commands", False):
            raise TypeError(
                f"{type(modulator).__name__} does not accept duty-ratio dead-time compensation"
            )
        self.dead_time = _real(dead_time)
        self.dead_time_compensation = dead_time_compensation and dead_time > 0.0
        self._pole_currents = pole_currents
        self._dead_time_sequence = (_DeadTimeSequence(
            dead_time, switching_width, getattr(modulator, "min_interval", 0.0),
        ) if dead_time > 0.0 and not isinstance(modulator, ZOH) else None)
        self._switching_state = switching_state
        if pattern_sync not in ("interval", "pulse"):
            raise ValueError(f"pattern_sync must be 'interval' or 'pulse', got {pattern_sync!r}")
        self.pulse_update = (PulseSequence(modulator, switching_width)
                             if pattern_sync == "pulse" and not isinstance(modulator, ZOH) else None)
        self.modulator = modulator
        registers = {*self._names, *(f"shadow.{name}" for name in self._names)}
        if overlap := registers & self._timing_state().keys():
            raise ValueError(f"PWM registers conflict with timing states: {sorted(overlap)}")
        self.k = self.j = 0
        self.t_interrupt, self.t_load = self.interrupt(0), self.load_time(0)
        self.active = self.shadow = (0.0,) * (self._width + 1)
        self.completed = self.shadow
        self.sync: tuple[float | None, float | None] = (None, None)
        self.t_sync = 0.0
        self.schedule: list[tuple[float, Any]] = []
        self.next_switch = math.inf
        self.load_end = math.inf
        self._phase_clock = PhaseClock(0.0, 0.0, 2.0 * math.pi / self.carrier_period)

    @property
    def register_names(self) -> tuple[str, ...]:
        return self._names[:-1]

    def phase_clock(self) -> PhaseClock:
        return self._phase_clock

    def phase_reference(self) -> float:
        name = getattr(self.modulator, "phase_register", None)
        return self.register(name) if name is not None else 0.0

    @property
    def modulator(self) -> Modulator:
        return self._modulator

    @modulator.setter
    def modulator(self, value: Modulator) -> None:
        self._modulator = value
        if self.pulse_update is not None:
            self.pulse_update.modulator = value
        self._sequence = self._pulse_sequence if self.pulse_update is not None else value
        self._switching = (
            self._pwm_interval if isinstance(value, ZOH) else self._switching_interval
        )

    def interrupt(self, k: int) -> float:
        return self.control_clock.at(k)

    def load_time(self, j: int) -> float:
        return self.load_clock.at(j)

    def after(self, t: float) -> int:
        """Index of the first control interrupt after ``t``."""
        return int(self.control_clock.index_after(t))

    def control_count(self, t_a: float, t_b: float) -> int:
        """Number of control interrupts in ``[t_a, t_b]``, including both ends."""
        return max(0, self.after(t_b) - int(self.control_clock.index_at_or_after(t_a)))

    @property
    def event_periods(self) -> list[float]:
        """Periods which can change the sampled-data map."""
        periods = [self.period, self.load_period]
        if not isinstance(self.modulator, ZOH):
            periods.append(self.carrier_period)
        return periods

    def next_time(self) -> float:
        """Next controller, register-load or internal switching event."""
        return min(self.t_interrupt, self.t_load, self.next_switch)

    @property
    def next_control_time(self) -> float:
        return self.t_interrupt

    @property
    def control_index(self) -> int:
        return self.k

    def previous_control_time(self) -> float:
        return self.interrupt(self.k - 1)

    def control_due(self, t: float) -> bool:
        return abs(self.t_interrupt - t) < TIME_EPS

    def describe(self) -> str:
        double = self.load_period < 0.75 * self.carrier_period
        dead_time = (f", dead time {self.dead_time * 1e9:g} ns"
                     + (" compensated" if self.dead_time_compensation else "")
                     if self.dead_time else "")
        return (f"control {1e-3 / self.period:g} kHz, computation {self.computation * 1e6:g} us, "
                f"{'double' if double else 'single'} update{dead_time}")

    def _word(self, registers, on: bool) -> tuple[float, ...]:
        # Registers are scalar values, not a numerical vector operation. Preserve each
        # scalar's arithmetic semantics so ordinary construction also binds export parameters.
        values = registers.tolist() if isinstance(registers, np.ndarray) else list(registers)
        if len(values) != self._width:
            raise ValueError(f"expected {self._width} command registers, got {len(values)}")
        values.append(1.0 if on else 0.0)
        return tuple(values)

    def reset(self, d_abc: NDArray[np.float64], on: bool = False) -> None:
        """Put commands and enable in both register banks; the default is blocked."""
        word = self._word(d_abc, on)
        self.active = self.shadow = self.completed = word

    def tick(self, t: float, theta: float | None = None, omega: float | None = None) -> None:
        """Advance the control-interrupt timer and its synchronous-carrier reference."""
        self.sync, self.t_sync = (theta, omega), t
        self.k += 1
        self.t_interrupt = self.interrupt(self.k)

    def write(self, t: float, d_abc: NDArray[np.float64], on: bool = True,
              theta: float | None = None,
              omega: float | None = None) -> None:
        """Advance an interrupt and write its computed commands and enable to shadow."""
        self.tick(t, theta, omega)
        # computation < period: the replaced word's computation has completed.
        self.completed, self.shadow = self.shadow, self._word(d_abc, on)

    @property
    def duty(self) -> NDArray[np.float64]:
        """Duty ratios in the active compare registers."""
        return np.asarray(self.active[:-1], dtype=float)

    @property
    def on(self) -> bool:
        """PWM enable in the active compare registers."""
        return bool(self.active[-1])

    def start(self, t: float, sync: tuple[float | None, float | None], continued: bool):
        """Place the timer at ``t`` and restore the switching sequence.

        A fresh run includes a timer event coincident with its start. A continued run has already
        processed that event and therefore resumes at the next one.
        """
        control_index = self.control_clock.start_index(t, continued)
        load_index = self.load_clock.start_index(t, continued)
        self.k, self.j = int(control_index), int(load_index)
        self.t_interrupt, self.t_load = self.interrupt(self.k), self.load_time(self.j)
        # The word the latest interrupt replaced, once a load has followed its completion.
        self.completed = self.active
        last = self.interrupt(self.k - 1)
        self.sync, self.t_sync = sync, min(last, t)
        q = self._switching(self.load_time(self.j - 1), self.active[:-1], t)
        if not continued:
            self.t_sync = t
        return q

    def load(self, t: float):
        """Load shadow into active registers and schedule switching until the next load."""
        completed = self.interrupt(self.k - 1) + self.computation
        # A load within the latest computation takes the completed word it replaces.
        self.active = self.shadow if completed <= t + TIME_EPS else self.completed
        q = self._switching(t, self.active[:-1], t)
        self.j += 1
        self.t_load = self.load_time(self.j)
        return q

    def _pwm_interval(self, t_l: float, d: NDArray[np.float64], _t_now: float):
        self.load_end = t_l + self.load_period
        self.schedule.clear()
        self.next_switch = math.inf
        values = np.asarray(d[:self.modulation_width], dtype=float)
        if self.dead_time > 0.0:
            values = self._dead_time_average(values, self._pole_currents(self.input.i_c))
        # Python floats keep the switching law on scalar arithmetic with equal results.
        return self._held_state(np.asarray(values, dtype=float).tolist())

    def _dead_time_average(self, duties, currents):
        """Apply the cycle-averaged loss of physical dead time."""
        return _dead_time_shifted_duties(
            duties, currents, -self.dead_time / self.carrier_period,
        )

    def compensated(self, registers, current):
        """Apply duty-ratio dead-time feedforward from one sampled bridge current."""
        if not self.dead_time_compensation:
            return registers
        width = self.modulation_width
        duties = _dead_time_shifted_duties(
            registers[:width], self._pole_currents(current),
            self.dead_time / self.carrier_period,
        )
        return (*duties, *registers[width:])

    def _held_state(self, duties):
        """Map duty ratios limited to [0, 1] through the topology switching law."""
        return self._switching_state(tuple(min(1.0, max(0.0, duty)) for duty in duties))

    def _switching_interval(self, t_l: float, d: NDArray[np.float64], t_now: float):
        theta, omega = self.sync
        if theta is not None and omega is not None and t_l != self.t_sync:
            theta = theta + omega * (t_l - self.t_sync)
        values = np.asarray(d[:self.modulation_width], dtype=float)
        phase_clock = getattr(self.modulator, "phase_clock", None)
        if phase_clock is not None:
            self._phase_clock = phase_clock(t_l, theta, omega, registers=values)
        seq = self._sequence(t_l, self.load_period, values, theta, omega)
        if self._dead_time_sequence is not None:
            seq = self._dead_time_sequence(
                t_l, self.load_period, seq, self._pole_currents(self.input.i_c),
                enabled=self.on,
            )
        dt = np.asarray(seq.dt, dtype=float).tolist()
        states = np.asarray(seq.q_abc, dtype=float).tolist()
        self.load_end = t_l + self.load_period
        schedule: list[tuple[float, Any]] = []
        encode = self._switching_state
        q_now, t_i = encode(states[0]), t_l
        for i in range(len(dt) - 1):
            t_i += dt[i]
            q = encode(states[i + 1])
            if t_i <= t_now + TIME_EPS:
                q_now = q
            else:
                schedule.append((t_i, q))
        self.schedule = schedule
        self.next_switch = schedule[0][0] if schedule else math.inf
        return q_now

    def _pulse_sequence(self, t, span, values, theta, omega):
        return self.pulse_update(t, span, values, theta, omega, enabled=self.on)

    def fast_edge(self, t: float) -> bool:
        """Whether the old switching or held-input interval ends at ``t``."""
        return abs(self.next_switch - t) < TIME_EPS or abs(self.load_end - t) < TIME_EPS

    def switches(self, t: float) -> list[Any]:
        """Return switching states due at ``t`` in order."""
        due = []
        while self.schedule and abs(self.schedule[0][0] - t) < TIME_EPS:
            due.append(self.schedule.pop(0)[1])
        self.next_switch = self.schedule[0][0] if self.schedule else math.inf
        return due

    def register(self, name: str) -> float:
        """Active value of one compare register."""
        return float(self.active[self._names.index(name)])

    def _timing_state_owners(self) -> tuple[Any, ...]:
        owners = [self.pulse_update or self._modulator]
        if self._dead_time_sequence is not None:
            owners.append(self._dead_time_sequence)
        return tuple(owners)

    def _timing_state(self) -> dict[str, Any]:
        state: dict[str, Any] = {}
        for owner in self._timing_state_owners():
            read = getattr(owner, "get_state", None)
            values = dict(read()) if read is not None else {}
            if overlap := state.keys() & values.keys():
                raise ValueError(f"PWM timing states conflict: {sorted(overlap)}")
            state.update(values)
        return state

    def _declared_registers(self, kind: str) -> tuple[str, ...]:
        """Register and modulator states a modulator declares as ``kind`` (discrete, angle)."""
        registers = getattr(self._modulator, f"{kind}_registers", ())
        own = tuple(name for owner in self._timing_state_owners()
                    for name in getattr(owner, f"{kind}_state_names", ()))
        return (*registers, *(f"shadow.{name}" for name in registers), *own)

    @property
    def discrete_state_names(self) -> tuple[str, ...]:
        return self._declared_registers("discrete")

    @property
    def angle_state_names(self) -> tuple[str, ...]:
        return self._declared_registers("angle")

    def get_state(self) -> dict[str, Any]:
        state = {f"{head}{name}": (bool(word[k]) if name == "on" else _real(word[k]))
                 for head, word in (("", self.active), ("shadow.", self.shadow))
                 for k, name in enumerate(self._names)}
        state.update(self._timing_state())
        return state

    def set_state(self, values: Mapping[str, Any]) -> None:
        timing = self._timing_state()
        names = set(timing)
        names.update(f"{head}{name}" for head in ("", "shadow.") for name in self._names)
        unknown = set(values) - names
        if unknown:
            raise KeyError(f"PWM registers: no state(s) {sorted(unknown)}; known: {sorted(names)}")
        for owner in self._timing_state_owners():
            read = getattr(owner, "get_state", None)
            owned = set(read()) if read is not None else set()
            selected = {key: value for key, value in values.items() if key in owned}
            if selected:
                owner.set_state(selected)
        active, shadow = list(self.active), list(self.shadow)
        for key, value in values.items():
            if key in timing:
                continue
            head, _, name = key.rpartition(".")
            k = self._names.index(name)
            target = {"": active, "shadow": shadow}[head]
            target[k] = (1.0 if value else 0.0) if name == "on" else float(value)
        self.active, self.shadow = tuple(active), tuple(shadow)


# ------------------------------------------------------------------ the triangular carrier

_SNAP = 1e-9  # vertex snapping tolerance (carrier periods)


def carrier_position(t: float, f_sw: float, phase: float) -> float:
    """Return the carrier position in [0, 1) periods; ``f_sw`` in Hz, ``phase`` in periods."""
    u = math.fmod(t * f_sw + phase, 1.0)
    if u < 0.0:
        u += 1.0
    if u > 1.0 - _SNAP or u < _SNAP:
        return 0.0
    if abs(u - 0.5) < _SNAP:
        return 0.5
    return u


def _value(u: float) -> float:
    """The carrier value in [-1, 1] at position ``u`` (periods): rising from -1 at 0, falling from 1 at 1/2."""
    return -1.0 + 4.0 * u if u < 0.5 else 3.0 - 4.0 * u


def carrier(t: float, f_sw: float, phase: float = DEFAULT_PWM_CARRIER_PHASE) -> float:
    """Return the triangular carrier value in [-1, 1]; ``phase`` in carrier periods.

    With ``phase = 0`` the carrier is at -1 and rising at ``t = 0``.
    """
    return _value(carrier_position(t, f_sw, phase))


def _pieces(t0: float, span: float, f_sw: float, phase: float,
            tol: float) -> Iterator[tuple[float, float, bool, float, float]]:
    """The monotonic pieces of the carrier over ``[t0, t0 + span]``: ``(offset, length, rising,
    value at the start, slope)``, all of them however many carrier periods the span holds. Each
    piece moves time on: ``carrier_position`` puts a position within ``_SNAP`` of a turn on it."""
    covered = 0.0
    while covered < span - tol:
        u = carrier_position(t0 + covered, f_sw, phase)
        rising = u < 0.5
        seg = min(((0.5 if rising else 1.0) - u) / f_sw, span - covered)
        yield covered, seg, rising, _value(u), 4.0 * f_sw if rising else -4.0 * f_sw
        covered += seg


# ------------------------------------------------------------------ modulators

_EPS = 1e-13


class CarrierComparison(Modulator):
    """Triangular-carrier comparison with exact switching instants.

    ``f_sw`` in Hz, ``phase`` in carrier periods, ``min_interval`` in s.
    """

    supported_models = frozenset(("switching",))
    config_fields = frozenset(("carrier_phase", "sync", "alignment"))

    @classmethod
    def from_config(cls, pwm, f0, references, carried):
        result = cls(pwm.f_sw, pwm.carrier_phase, alignment=pwm.alignment)
        result.carried = carried
        return result

    def phase_clock(self, t, theta=None, omega=None, *, registers=None):
        return PhaseClock(0.0, 2.0 * math.pi * self.phase, 2.0 * math.pi * self.f_sw)


    def __init__(self, f_sw: float, phase: float = DEFAULT_PWM_CARRIER_PHASE,
                 min_interval: float = DEFAULT_PWM_MIN_INTERVAL,
                 *, alignment: str = DEFAULT_PWM_ALIGNMENT) -> None:
        if alignment not in PWM_ALIGNMENTS:
            raise ValueError("carrier alignment must be center, trailing or leading")
        self.f_sw = _real(f_sw)
        self.phase = _real(phase)
        self.min_interval = min_interval
        self.alignment = alignment

    @staticmethod
    def state_fractions(duties):
        """Integrate the at-most ``n + 1`` states of one complete common-carrier cycle."""
        duties = tuple(duties)
        ordered = sorted(range(len(duties)), key=duties.__getitem__)
        bounds = (0.0, *(duties[index] for index in ordered), 1.0)
        return tuple(
            (upper - lower, tuple(index not in ordered[:position]
                                  for index in range(len(duties))))
            for position, (lower, upper) in enumerate(zip(bounds[:-1], bounds[1:]))
        )

    def __call__(self, t: float, T_s: float, d_abc: NDArray[np.float64],
                 theta: float | None = None, omega: float | None = None) -> SwitchingSequence:
        if self.alignment != "center":
            duties = np.clip(np.asarray(d_abc, dtype=float), 0.0, 1.0).tolist()
            return self._edge_sequence(t, T_s, duties)
        m = np.clip(2.0 * np.asarray(d_abc, dtype=float) - 1.0, -1.0, 1.0).tolist()
        width = len(m)
        # initial switching state at t
        u_t = carrier_position(t, self.f_sw, self.phase)
        c_t = _value(u_t)
        if u_t < 0.5:
            q = [1.0 if m[k] > c_t else 0.0 for k in range(width)]
        else:
            q = [1.0 if m[k] >= c_t else 0.0 for k in range(width)]
        events: list[tuple[float, tuple[int], tuple[float]]] = []
        for start, seg, rising, c0, slope in _pieces(t, T_s, self.f_sw, self.phase, _EPS):
            for k in range(width):
                x = (m[k] - c0) / slope
                if 0.0 < x < seg:
                    # rising carrier crosses m from below -> switch off; falling -> on
                    events.append((start + x, (k,), (0.0 if rising else 1.0,)))
        events.sort(key=lambda e: e[0])
        return _switching_sequence(T_s, self.min_interval, q, events)

    def _edge_sequence(self, t: float, span: float, duties) -> SwitchingSequence:
        """Locate sawtooth PWM edges over one register interval."""
        frequency, phase = self.f_sw, self.phase
        position = carrier_position(t, frequency, phase)
        trailing = self.alignment == "trailing"
        word = [
            1.0 if duty > 0.0 and (
                position < duty if trailing else position >= 1.0 - duty
            ) else 0.0
            for duty in duties
        ]
        first = math.floor(t * frequency + phase)
        last = math.ceil((t + span) * frequency + phase)
        changes = []
        for cycle in range(first, last + 1):
            for index, duty in enumerate(duties):
                if not 0.0 < duty < 1.0:
                    continue
                transitions = (
                    ((cycle, 1.0), (cycle + duty, 0.0)) if trailing else
                    ((cycle + 1.0 - duty, 1.0), (cycle + 1.0, 0.0))
                )
                for edge, value in transitions:
                    offset = (edge - phase) / frequency - t
                    if 0.0 < offset < span:
                        changes.append((offset, (index,), (value,)))
        changes.sort(key=lambda event: event[0])
        return _switching_sequence(span, self.min_interval, word, changes)


class SynchronousCarrier(Modulator):
    """Carrier comparison with the carrier locked to the controller angle.

    Carrier position is ``pulse_ratio * theta / (2 pi) + phase`` (periods);
    requires ``theta`` (rad) and ``omega`` (rad/s).
    """

    supported_models = frozenset(("switching",))
    config_fields = frozenset(("carrier_phase", "sync", "alignment"))

    @classmethod
    def from_config(cls, pwm, f0, references, carried):
        result = cls(round(pwm.f_sw / f0), pwm.carrier_phase, alignment=pwm.alignment)
        result.carried = carried
        return result

    angle_state_names = ("angle",)

    def phase_clock(self, t, theta=None, omega=None, *, registers=None):
        if self._time is not None and (registers is None or self._time == t):
            return PhaseClock(self._time, self._angle, 2.0 * math.pi * self._frequency)
        if ((theta is None and "angle" not in self._restored)
                or (omega is None and "frequency" not in self._restored)):
            raise ValueError("the synchronous carrier needs an angle and angular rate")
        angle = (self._angle if "angle" in self._restored else
                 self.pulse_ratio * theta + 2.0 * math.pi * self.phase)
        rate = (2.0 * math.pi * self._frequency if "frequency" in self._restored else
                self.pulse_ratio * omega)
        return PhaseClock(t, angle, rate)

    def __init__(self, pulse_ratio: int, phase: float = DEFAULT_PWM_CARRIER_PHASE,
                 min_interval: float = DEFAULT_PWM_MIN_INTERVAL,
                 *, alignment: str = DEFAULT_PWM_ALIGNMENT) -> None:
        if alignment not in PWM_ALIGNMENTS:
            raise ValueError("carrier alignment must be center, trailing or leading")
        self.pulse_ratio = _integer(pulse_ratio)
        self.phase = _real(phase)
        self.min_interval = min_interval
        self.alignment = alignment
        self.comparison = CarrierComparison(
            1.0, 0.0, min_interval, alignment=alignment,
        )
        self._angle = self._frequency = 0.0
        self._time = None
        self._restored = set()

    def __call__(self, t: float, T_s: float, d_abc: NDArray[np.float64],
                 theta: float | None = None, omega: float | None = None) -> SwitchingSequence:
        clock = self.phase_clock(t, theta, omega, registers=d_abc)
        frequency = clock.rate / (2.0 * math.pi)
        if frequency <= 0.0:
            raise ValueError(f"synchronous modulation needs omega > 0, got {omega}")
        self._angle = clock.angle % (2.0 * math.pi)
        self._frequency, self._time = frequency, t
        self._restored.clear()
        position = self._angle / (2.0 * math.pi)
        self.comparison.f_sw = frequency
        self.comparison.phase = position - t * frequency
        return self.comparison(t, T_s, d_abc)

    def get_state(self):
        return {"angle": float(self._angle), "frequency": float(self._frequency)}

    def set_state(self, values):
        if unknown := set(values) - {"angle", "frequency"}:
            raise KeyError(f"synchronous carrier: unknown state(s) {sorted(unknown)}")
        if "angle" in values:
            self._angle = float(values["angle"]) % (2.0 * math.pi)
        if "frequency" in values:
            self._frequency = float(values["frequency"])
        self._restored.update(values)
        self._time = None


class ZOH(Modulator):
    """PWM-period averaging: hold the duty ratios as the switching state for the period."""

    supported_models = frozenset(("pwm_averaging", "averaging"))

    @classmethod
    def from_config(cls, pwm, f0, references, carried):
        result = cls()
        result.carried = carried
        return result

    def __call__(self, t: float, T_s: float, d_abc: NDArray[np.float64],
                 theta: float | None = None, omega: float | None = None) -> SwitchingSequence:
        d = np.clip(np.asarray(d_abc, dtype=float), 0.0, 1.0)
        return SwitchingSequence(np.array([T_s]), d[None, :])



# ------------------------------------------------------------------ square-wave phase-shift modulation

_LEGS = {1: (1.0, 0.0), 0: (0.0, 0.0), -1: (0.0, 1.0)}


def pulse_active(angle: float, centre: float, half_width: float) -> bool:
    """Half-open cyclic pulse, shared by bridge modulation and gate-pattern control."""
    offset = math.remainder(angle - centre, 2.0 * math.pi)
    if offset == math.pi:
        offset = -math.pi
    return -half_width <= offset < half_width


def _phase_shift_boundaries(width: float, mode: int) -> tuple[float, ...]:
    """Angles (from the phase register) at which a pattern may change its level."""
    h = 0.5 * math.pi * width
    return tuple(edge for centre, _level in PHASE_SHIFT_MODES[mode]
                 for edge in (centre - h, centre + h)) if h > 0.0 else ()


def phase_shift_level(width: float, mode: int, y: float) -> int:
    """Signed bridge level at angle ``y`` from the phase register.

    Each pulse covers ``[-width pi/2, width pi/2)`` relative to its mode's centre.
    """
    h = 0.5 * math.pi * width
    if h <= 0.0:
        return 0
    for centre, level in PHASE_SHIFT_MODES[mode]:
        if pulse_active(y, centre, h):
            return level
    return 0


class PhaseShiftModulator:
    """Square-wave phase-shift modulation of a full bridge with exact edges.

    The compare registers are ``width`` (pulse width in half periods, clipped to [0, 1]),
    ``phase`` (rad; centre of the positive pulse on the angle axis), ``frequency`` (Hz) and
    ``mode`` (:data:`PHASE_SHIFT_MODES`: 0 bipolar pulses, 1 positive pulse only,
    3 zero level, 4 negative pulse only). They pass the
    same shadow/active register path, computation delay and enable as the duty ratios of a
    carrier modulator.

    The angle axis is ``theta(t) = 2 pi f t`` for the frequency active in each register interval.
    Converters sharing a time base therefore share the axis and their ``phase`` registers set
    their relative phase directly. Changing frequency may change the phase at the load boundary.

    Edges within ``1e-9`` of a period after a load are applied at the load; edges within the same
    distance before the end of an interval belong to the next interval (the load that coincides
    with a switching edge is neither lost nor applied twice).

    ``carried`` names further controller outputs (for example ``scc_angle``) that pass the same
    register path without shaping the pattern; other subsystems read their active values.

    Complete-pulse updates are handled by the shared PWM sequence policy.
    """

    pattern_registers = ("width", "phase", "frequency", "mode")
    discrete_registers = ("mode",)
    angle_registers = ("phase",)
    config_fields = frozenset()
    pulse_groups = ((0, 1),)
    supported_models = frozenset(("switching",))
    duty_ratio_commands = False
    switching_legs = 2
    phase_register = "phase"

    @classmethod
    def from_config(cls, pwm, f0, references, carried):
        return cls(references.frequency, carried=carried)

    def phase_clock(self, t, theta=None, omega=None, *, registers=None):
        frequency = (self.nominal_frequency if registers is None
                     else self._registers(registers)[2])
        return PhaseClock(0.0, 0.0, 2.0 * math.pi * frequency)

    def __init__(self, frequency: float, min_interval: float = DEFAULT_PWM_MIN_INTERVAL,
                 carried: tuple[str, ...] = ()) -> None:
        frequency = _real(frequency)
        if not math.isfinite(frequency) or frequency <= 0.0:
            raise ValueError(f"the phase-shift frequency must be finite and positive, got {frequency}")
        self.nominal_frequency = frequency
        self.min_interval = min_interval
        self.carried = tuple(carried)
        self.registers = self.pattern_registers + self.carried

    # -- registers -------------------------------------------------------------------------------
    def command_registers(self, output: Any) -> tuple[float, ...]:
        """The register word written by one controller output."""
        return tuple(output.commands[name] for name in self.registers)

    def neutral_registers(self) -> tuple[float, ...]:
        """Registers before the first controller write: zero width at the nominal frequency."""
        return (0.0, 0.0, self.nominal_frequency, 0.0) + (0.0,) * len(self.carried)

    def _registers(self, values: NDArray[np.float64]) -> tuple[float, float, float, int]:
        for name, value in zip(self.registers, values):
            if not math.isfinite(value):
                raise ValueError(f"phase-shift {name} register must be finite, got {value}")
        width, phase, frequency, mode = (float(value) for value in values[:4])
        if frequency <= 0.0:
            raise ValueError(f"phase-shift frequency register must be positive, got {frequency}")
        if mode not in PHASE_SHIFT_MODES:
            raise ValueError(f"phase-shift mode register must be one of "
                             f"{sorted(PHASE_SHIFT_MODES)}, got {mode}")
        return min(1.0, max(0.0, width)), phase, frequency, int(mode)

    # -- edges -----------------------------------------------------------------------------------
    @staticmethod
    def _edges(pattern, theta0: float, omega: float, x0: float, x1: float, snap: float):
        """Level just after ``x0`` and the level changes in ``(x0 + snap, x1 - snap]``, times
        from the interval start with ``theta(x) = theta0 + omega x``. An edge within ``snap``
        after ``x0`` is part of the initial level."""
        width, phase, mode = pattern
        start = theta0 + omega * x0 - phase
        first = phase_shift_level(width, mode, start + omega * snap)
        bounds = _phase_shift_boundaries(width, mode)
        if not bounds or x1 - snap <= x0 + snap:
            return first, []
        period = 2.0 * math.pi / omega
        times = []
        for bound in bounds:
            x = math.fmod(bound - start, 2.0 * math.pi)
            if x < 0.0:
                x += 2.0 * math.pi
            x /= omega
            if x <= snap:
                x += period
            while x0 + x <= x1 - snap:
                times.append(x0 + x)
                x += period
        times.sort()
        changes, level = [], first
        for x in times:
            after = phase_shift_level(width, mode, theta0 + omega * x - phase + omega * snap)
            if after != level:
                changes.append((x, after))
                level = after
        return first, changes

    # -- one register interval -------------------------------------------------------------------
    def __call__(self, t: float, T_s: float, values: NDArray[np.float64],
                 theta: float | None = None, omega: float | None = None) -> SwitchingSequence:
        width, phase, frequency, mode = self._registers(values)
        theta0 = (2.0 * math.pi * frequency * t) % (2.0 * math.pi)
        level, changes = self._edges(
            (width, phase, mode), theta0, 2.0 * math.pi * frequency, 0.0, T_s, _SNAP / frequency)
        return _switching_sequence(T_s, self.min_interval, list(_LEGS[level]),
                                   ((x, self.pulse_groups[0], _LEGS[after]) for x, after in changes))


register_modulator_type("phase_shift", PhaseShiftModulator)


def modulator_type(pwm, model, kind=None):
    """Select the same implementation for validation, construction and export metadata."""
    if kind is not None:
        return MODULATOR_TYPES[kind]
    if model != "switching":
        return ZOH
    return SynchronousCarrier if pwm.sync == "synchronous" else CarrierComparison


def validate_modulator(unit, topology, where, *, kind=None, dead_time_active=True):
    if unit.pwm is None:
        return
    cls = modulator_type(unit.pwm, unit.bridge.model, kind)
    if unit.bridge.model not in cls.supported_models:
        raise ConfigError(f"{where}.bridge.model: {cls.__name__} requires resolved switching edges")
    legs = getattr(cls, "switching_legs", None)
    if legs is not None and len(topology.voltage_factors) != legs:
        raise ConfigError(f"{where}.bridge: {cls.__name__} requires {legs} switching legs")
    if (dead_time_active and unit.pwm.dead_time_compensation
            and not getattr(cls, "duty_ratio_commands", False)):
        raise ConfigError(
            f"{where}.pwm.dead_time_compensation: {cls.__name__} does not use duty-ratio commands"
        )
    for item in fields(unit.pwm):
        if (item.metadata.get("modulator") and item.name not in cls.config_fields
                and getattr(unit.pwm, item.name) != item.default):
            warnings.warn(
                f"{where}.pwm.{item.name} is ignored by {cls.__name__}",
                stacklevel=4,
            )


def make_modulator(pwm: Any, f0: float, bridge: Any, kind: str | None = None,
                   references: Any = None, carried: tuple[str, ...] = ()) -> Modulator:
    cls = modulator_type(pwm, bridge.model, kind)
    return cls.from_config(pwm, f0, references, tuple(carried))
