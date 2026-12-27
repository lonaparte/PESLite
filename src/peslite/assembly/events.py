"""The registered event types of a simulation file and their time-dependent scenarios.

An event is one entry of the top-level ``events`` mapping: ``{type, t, ...}``. Events which act
on one named object use ``target``. The built-in types are ``connect``, ``disconnect`` and ``set``;
custom types are classes registered with :func:`register_event_type`.
"""

from __future__ import annotations

import math
from bisect import bisect_right
from dataclasses import field
from typing import Any, Callable, ClassVar, Iterable, Mapping, Optional

from ..components.source import PhaseLaw
from ..solver.model import _parameter_type

__all__ = [
    "NAMED", "SWITCHABLE", "SWITCHING", "Event", "EVENT_TYPES", "register_event_type",
    "Connect", "Disconnect", "Set", "events_for", "switching_schedule",
    "Scenario", "SourceScenario",
]

NAMED = ("buses", "branches", "sources", "units", "elements")
SWITCHABLE = ("branches", "sources", "units", "elements")
SWITCHING = ("connect", "disconnect")


class Event:
    """Base class of a registered event type.

    A type supplies ``type`` and a ``Params`` declaration containing at least ``t``;
    registration adds the matching immutable ``type`` field. Its
    ``variables(event, params)`` method returns the parameter or connection-command paths to write.
    Bindings are resolved and checked during assembly, not by arbitrary runtime callbacks.
    """

    type: ClassVar[str]
    Params: ClassVar[type]

    @staticmethod
    def variables(event: Any, params: Any) -> Mapping[str, Any]:
        raise NotImplementedError


EVENT_TYPES: dict[str, type] = {}


def register_event_type(cls: type) -> type:
    """Register an :class:`Event` class under ``cls.type`` and return the class."""
    name = getattr(cls, "type", None)
    if not isinstance(name, str) or not name:
        raise TypeError("an event type needs a name: the class attribute 'type'")
    if name in EVENT_TYPES:
        raise ValueError(f"event type {name!r} is already registered")
    params = _parameter_type(getattr(cls, "Params", None), type_name=name)
    cls.Params = params
    if not {"type", "t"} <= set(params.__dataclass_fields__):
        raise TypeError(f"event type {name!r}: Params must define type and t fields")
    if params.__dataclass_fields__["type"].default != name:
        raise TypeError(f"event type {name!r}: Params.type must default to {name!r}")
    variables = getattr(cls, "variables", None)
    if not callable(variables) or variables is Event.variables:
        raise TypeError(f"event type {name!r}: it needs variables(event, params), declaring its writes")
    if hasattr(cls, "apply"):
        raise TypeError(f"event type {name!r}: use variable bindings, not an apply() callback")
    EVENT_TYPES[name] = cls
    return cls


@register_event_type
class Connect(Event):
    """Connect ``target`` at ``t``; ``ramp`` is the optional ramp duration in seconds."""

    class Params:
        target: str
        t: float
        ramp: float = 0.0

    type = "connect"

    @staticmethod
    def variables(event: Any, params: Any) -> Mapping[str, Any]:
        section, = (section for section in params.sections_of(event.target) if section in SWITCHABLE)
        return {f"{section}.{event.target}.connected": True}


@register_event_type
class Disconnect(Event):
    """Disconnect ``target`` at ``t``."""

    class Params:
        target: str
        t: float

    type = "disconnect"

    @staticmethod
    def variables(event: Any, params: Any) -> Mapping[str, Any]:
        return {path: False for path in Connect.variables(event, params)}


@register_event_type
class Set(Event):
    """Write checked parameter and connection-command variables at ``t``."""

    class Params:
        t: float
        set: dict = field(default_factory=dict)
        ramp: float = 0.0

    type = "set"

    @staticmethod
    def variables(event: Any, params: Any) -> Mapping[str, Any]:
        return event.set


def events_for(events: Iterable[Any], target: str) -> list:
    """Return checked events writing to a fully scoped target or one of its children."""
    found = [event for event in events if any(path.startswith(target + ".") for path in event.values)]
    return sorted(found, key=lambda event: event.t)


def switching_schedule(events: Iterable[Any]) -> dict[str, list[tuple[float, bool]]]:
    """Return each target's time-ordered ``(time, connected)`` steps."""
    out: dict[str, list[tuple[float, bool]]] = {}
    for event in events:
        for path in event.connections:
            out.setdefault(path.removesuffix(".connected"), []).append((event.t, event.values[path]))
    return {target: sorted(steps) for target, steps in out.items()}


def _initial_connection(steps, initial=None):
    return initial if initial is not None else not steps[0][1] if steps else True


class Scenario:
    """Read-only connection commands for one target over absolute simulation time.

    It does not advance ramps or own component state; the converter unit turns the selected
    command into physical connection and controller start-up actions.
    """

    def __init__(self, events: Iterable[Any] = (), target: Optional[str] = None,
                 *, initial: Optional[bool] = None) -> None:
        events = sorted(events, key=lambda event: event.t)
        paths = {path for event in events for path in event.connections
                 if target is None or path == target + ".connected"}
        if len(paths) > 1:
            raise ValueError("a connection scenario needs one fully scoped target")
        self._commands = tuple((event.t, event.values[path], event.ramp)
                               for event in events for path in event.connections if path in paths)
        self._initial = _initial_connection(self._commands, initial)

    def at(self, t: float) -> tuple[bool, float, float]:
        """Return ``(connected, last_connect_time, ramp)`` in force at ``t``."""
        connected = self._initial
        since, ramp = -math.inf, 0.0
        for event_t, on, requested_ramp in self._commands:
            if event_t > t + 1e-10:
                break
            connected = on
            if on:
                since, ramp = event_t, requested_ramp
        return connected, since, ramp

    def connected(self, t: float) -> bool:
        return self.at(t)[0]

    def since(self, t: float) -> tuple[float, float]:
        """Return the time and ramp of the connection in force at ``t``."""
        return self.at(t)[1:]

class SourceScenario:
    """A source's magnitude, frequency and angle between successive parameter changes."""

    def __init__(self, cfg: Any, f0: float, steps: Iterable[tuple[float, Any]] = ()) -> None:
        changes = [(-math.inf, cfg), *sorted(steps, key=lambda step: step[0])]
        self.starts = [start for start, _ in changes]
        self.pieces = []
        phase = 0.0
        for start, value in changes:
            if self.pieces:
                previous = self.pieces[-1][1]
                phase += previous.slope * (start - previous.start)
            frequency = f0 if value.f is None else value.f
            law = PhaseLaw(phase, 2.0 * math.pi * (frequency - f0), max(start, 0.0), value.angle)
            self.pieces.append((value.v, law))

    def law(self, t: float) -> tuple[float, Optional[PhaseLaw]]:
        """Return the magnitude and relative-angle law in force at t."""
        voltage, law = self.pieces[bisect_right(self.starts, t) - 1]
        return voltage, None if law.slope == 0.0 and law.phase + law.angle == 0.0 else law

    def magnitude(self, t: float) -> float:
        """Return the magnitude in force at ``t`` for the current source component."""
        return self.law(t)[0]

    def angle(self, t: float) -> float:
        """Return the relative source angle at ``t``."""
        _voltage, law = self.law(t)
        return 0.0 if law is None else law(t)
