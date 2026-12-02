"""Common two-port electrical Unit boundary."""

from __future__ import annotations

from abc import ABC
from typing import Any

from ..assembly.elements import Element
from ..solver.energy import Port

__all__ = ["Unit"]


class Unit(Element, ABC):
    """One named two-port electrical element composed around an injected bridge.

    A Unit owns no control, sampling or modulation implementation.  Assembly supplies those
    objects through the bridge chain and connects measurements separately.  Both electrical
    sides use the same :class:`Port` contract.
    """

    def __init__(self, name: str, bridge: Any, port1: Port, port2: Port) -> None:
        if not isinstance(port1, Port) or not isinstance(port2, Port):
            raise TypeError("a Unit requires two electrical Port objects")
        self.name = name
        self.bridge = bridge
        self.port1, self.port2 = port1, port2
        self.electrical_ports = (port1, port2)

