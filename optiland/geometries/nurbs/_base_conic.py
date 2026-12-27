"""The radius and the conic constant that a NURBS surface is fitted to."""

from __future__ import annotations

from typing import Any


class BaseConicParameter:
    """A radius or conic constant of a NURBS geometry.

    A new value fits the control net again, so that rays see the same surface as
    the paraxial equations. A net that was given, or changed by a variable, is not
    the result of a fit and stays as it is.

    The value is stored in the attribute with a leading underscore. ``flip`` and
    ``scale`` write that one, because they transform the net themselves.
    """

    def __set_name__(self, owner: type, name: str) -> None:
        self._name = f"_{name}"

    def __get__(self, geometry: Any, owner: type | None = None) -> Any:
        return self if geometry is None else getattr(geometry, self._name)

    def __set__(self, geometry: Any, value: Any) -> None:
        old = getattr(geometry, self._name, value)
        setattr(geometry, self._name, value)
        # The constructor sets the value before the geometry has a net.
        has_fit = getattr(geometry, "is_fitted", False) and geometry.P is not None
        # A fit takes 10 to 100 ms, and pickups write the same value again.
        if has_fit and bool(value != old):
            geometry.fit_surface()
