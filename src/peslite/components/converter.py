"""Physical two-port converter interfaces."""

from __future__ import annotations

from .unit import Unit

__all__ = ["Converter", "VSC", "DCConverter"]


class Converter(Unit):
    """A two-port Unit whose injected bridge transfers electrical power."""


class VSC(Converter):
    """Three-phase AC/DC converter interface."""


class DCConverter(Converter):
    """Scalar DC/DC converter interface."""
