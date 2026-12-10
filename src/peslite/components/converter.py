"""Physical two-port converter interfaces."""

from __future__ import annotations

from .unit import Unit

__all__ = ["Converter"]


class Converter(Unit):
    """A two-port Unit whose injected bridge transfers electrical power."""
