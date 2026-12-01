# PESLite 0.6.0
"""Series R-L component template; resistance is in ohm and inductance is in H."""

from dataclasses import field
from typing import ClassVar

from peslite.components import Element
from peslite.solver import netlist as nl


class TemplateComponent(Element):
    class Params:
        bus: str = field(metadata={"connection": True, "runtime": False})
        r: float = field(default=1.0, metadata={"quantity": "resistance"})
        l: float = field(default=2e-3, metadata={"quantity": "inductance"})

    type = "template_component"
    domain_transparent: ClassVar[bool] = True

    def network(self, n):
        middle = n.internal()
        n.add(
            nl.Resistor(n.bus, middle, self.r),
            nl.Inductor(middle, n.ground, self.l, n.state("i")),
        )
        n.port_output("i", "bus", "current")
        n.losses()
