"""Surface Tolerance Types Module

This module contains the tolerance types that act on a single surface: radius,
power in fringes, conic constant, thickness, and surface decenter and tilt.

Kramer Harrison, 2026
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

import optiland.backend as be
from optiland.optimization.scaling.identity import IdentityScaler
from optiland.optimization.variable import Variable
from optiland.tolerancing.base import Phase
from optiland.tolerancing.ray_path import base_conic
from optiland.tolerancing.registry import ToleranceType

if TYPE_CHECKING:
    from optiland._types import BEArray
    from optiland.optic import Optic
    from optiland.tolerancing.ray_path import RayPath


def _scalar(value) -> float:
    """Convert a backend scalar (or one-element array) to a Python float."""
    return float(np.ravel(be.to_numpy(value))[0])


def default_semi_aperture(optic: Optic, surface_number: int) -> float:
    """Return the clear semi-aperture of a surface for a form tolerance.

    Args:
        optic: The optic.
        surface_number: The surface index.

    Returns:
        The surface's semi-aperture, or the paraxial marginal plus chief ray
        heights when none is set.
    """
    surface = optic.surfaces[surface_number]
    if surface.semi_aperture is not None:
        return _scalar(surface.semi_aperture)
    ya, _ = optic.paraxial.marginal_ray()
    yb, _ = optic.paraxial.chief_ray()
    k = surface_number
    return abs(_scalar(be.ravel(ya)[k])) + abs(_scalar(be.ravel(yb)[k]))


class _DeviatedVariable:
    """An optimization variable that several tolerances may deviate at once.

    Args:
        optic: The optic the variable belongs to.
        variable_type: The optimization variable type.
        surface_number: The surface index.
        **kwargs: Extra arguments for the variable, such as ``axis``.

    Attributes:
        variable: The optimization variable, without scaling.
        nominal: The value at creation, restored by ``reset``.
    """

    def __init__(
        self, optic: Optic, variable_type: str, surface_number: int, **kwargs
    ) -> None:
        self.variable = Variable(
            optic,
            variable_type,
            scaler=IdentityScaler(),
            surface_number=surface_number,
            **kwargs,
        )
        self.nominal = _scalar(self.variable.value)
        self._start: float | None = None

    def start(self) -> float:
        """Return the value found by the first call since the last ``reset``.

        It differs from ``nominal`` when another tolerance has already changed
        the variable in this trial; adding to it keeps that change.
        """
        if self._start is None:
            self._start = _scalar(self.variable.value)
        return self._start

    def reset(self) -> None:
        """Restore the nominal value."""
        self.variable.update(self.nominal)
        self._start = None


class VariableTolerance(ToleranceType):
    """Tolerance that adds a scaled deviation to an optimization variable.

    Args:
        optic: The optic the tolerance applies to.
        surface_number: The surface index.
        **kwargs: Extra arguments for the variable, such as ``axis``.

    Attributes:
        variable_type: The optimization variable type that is perturbed.
        scale: Factor from deviation units to variable units.
        pickup_attr: The pickup ``attr_type`` that can drive the variable, or
            None if no pickup can.
    """

    variable_type: str = ""
    scale: float = 1.0
    name: str = ""
    pickup_attr: str | None = None

    def __init__(self, optic: Optic, surface_number: int, **kwargs) -> None:
        super().__init__(optic)
        self.surface_number = surface_number
        self._deviated = _DeviatedVariable(
            optic, self.variable_type, surface_number, **kwargs
        )
        self.variable = self._deviated.variable
        self.nominal = self._deviated.nominal

    @property
    def label(self) -> str:
        """Return a short, human-readable name."""
        return f"{self.name} S{self.surface_number}"

    def pickup_targets(self) -> list[tuple[int, str]]:
        """Return the pickup-linkable attribute, if any."""
        if self.pickup_attr is None:
            return []
        return [(self.surface_number, self.pickup_attr)]

    def apply(self, delta: float) -> None:
        """Add the scaled deviation to the value from before this tolerance."""
        self.variable.update(self._deviated.start() + self.scale * delta)

    def reset(self) -> None:
        """Restore the nominal value."""
        self._deviated.reset()


class RadiusTolerance(VariableTolerance):
    """Deviation of the radius of curvature, in lens units.

    Raises:
        ValueError: If the surface is flat. Use ``"fringes"`` instead.
    """

    variable_type = "radius"
    units = "lens units"
    name = "Radius"
    pickup_attr = "radius"

    def __init__(self, optic: Optic, surface_number: int) -> None:
        super().__init__(optic, surface_number)
        if not math.isfinite(self.nominal):
            raise ValueError(
                f"Surface {surface_number} is flat; a radius tolerance is "
                'undefined. Use the "fringes" tolerance type instead.'
            )

    def path_change(self, path: RayPath) -> BEArray:
        """Return the path change of the radius."""
        curvature, _ = base_conic(self.optic.surfaces[self.surface_number].geometry)
        return -(curvature**2) * path.change_curvature(self.surface_number)


class ConicTolerance(VariableTolerance):
    """Deviation of the conic constant."""

    variable_type = "conic"
    name = "Conic"
    pickup_attr = "conic"

    def path_change(self, path: RayPath) -> BEArray:
        """Return the path change of the conic constant."""
        return path.change_conic(self.surface_number)


class SurfaceDecenterTolerance(VariableTolerance):
    """Decenter of one surface along ``axis`` ("x" or "y"), in lens units."""

    variable_type = "decenter"
    units = "lens units"
    phase = Phase.RIGID_BODY

    def __init__(self, optic: Optic, surface_number: int, axis: str) -> None:
        if axis not in ("x", "y"):
            raise ValueError(f'axis must be "x" or "y", got {axis!r}.')
        self.name = f"Decenter {axis.upper()}"
        super().__init__(optic, surface_number, axis=axis)
        self.axis = axis

    def path_change(self, path: RayPath) -> BEArray:
        """Return the path change of the decenter, along the global axis."""
        direction = [float(name == self.axis) for name in "xyz"]
        return path.translate(self.surface_number, self.surface_number, direction)


class SurfaceTiltTolerance(VariableTolerance):
    """Tilt of one surface about its own vertex, around ``axis`` ("x" or
    "y"), in degrees."""

    variable_type = "tilt"
    units = "degrees"
    scale = math.pi / 180.0
    phase = Phase.RIGID_BODY

    def __init__(self, optic: Optic, surface_number: int, axis: str) -> None:
        if axis not in ("x", "y"):
            raise ValueError(f'axis must be "x" or "y", got {axis!r}.')
        self.name = f"Tilt {axis.upper()}"
        super().__init__(optic, surface_number, axis=axis)
        self.axis = axis

    def path_change(self, path: RayPath) -> BEArray:
        """Return the path change of the tilt about the vertex."""
        k = self.surface_number
        axis = path.axis(k, self.axis, tilt_order=True)
        return self.scale * path.rotate(k, k, axis, path.vertex(k))


class ThicknessTolerance(ToleranceType):
    """Deviation of the thickness after a surface, in lens units.

    Args:
        optic: The optic the tolerance applies to.
        surface_number: The surface whose following thickness changes.
        adjust: Optional surface whose following thickness absorbs the
            opposite deviation, so that surfaces after it do not move.
    """

    units = "lens units"

    def __init__(
        self, optic: Optic, surface_number: int, adjust: int | None = None
    ) -> None:
        super().__init__(optic)
        if adjust is not None and adjust == surface_number:
            raise ValueError("adjust must differ from surface_number.")
        self.surface_number = surface_number
        self.adjust = adjust
        self._thickness = _DeviatedVariable(optic, "thickness", surface_number)
        self._adjust = (
            None if adjust is None else _DeviatedVariable(optic, "thickness", adjust)
        )

    @property
    def label(self) -> str:
        """Return a short, human-readable name."""
        return f"Thickness S{self.surface_number}"

    def pickup_targets(self) -> list[tuple[int, str]]:
        """Return the thickness and, if set, the adjust thickness."""
        targets = [(self.surface_number, "thickness")]
        if self.adjust is not None:
            targets.append((self.adjust, "thickness"))
        return targets

    def apply(self, delta: float) -> None:
        """Change the thickness, and the adjust thickness by the opposite
        amount."""
        self._thickness.variable.update(self._thickness.start() + delta)
        if self._adjust is not None:
            self._adjust.variable.update(self._adjust.start() - delta)

    def reset(self) -> None:
        """Restore both thicknesses."""
        self._thickness.reset()
        if self._adjust is not None:
            self._adjust.reset()

    def path_change(self, path: RayPath) -> BEArray:
        """Return the path change of the shift of the later surfaces."""
        change = self._shift(path, self.surface_number)
        if self.adjust is not None:
            change = change - self._shift(path, self.adjust)
        return change

    @staticmethod
    def _shift(path: RayPath, surface_number: int) -> BEArray:
        """Path change per unit thickness after one surface."""
        if surface_number == 0:
            # the object moves away; the lens stays in place
            return path.translate(0, 0, (0.0, 0.0, -1.0))
        return path.translate(surface_number + 1, path.last_surface, (0.0, 0.0, 1.0))


class FringesTolerance(ToleranceType):
    """Power deviation in fringes, applied as a change of radius.

    One fringe is half a test wavelength of sag difference at the edge of the
    clear aperture. A positive deviation increases the magnitude of the sag (a
    more strongly curved surface); on a flat surface it gives a positive
    radius. The conversion is exact for conic surfaces:
    ``c = 2 s / (h**2 + (1 + k) s**2)`` for sag ``s`` at height ``h``.

    Args:
        optic: The optic the tolerance applies to.
        surface_number: The surface index.
        test_wavelength: The test wavelength in µm. Defaults to 0.6328.
        semi_aperture: The clear semi-aperture in lens units. Defaults to the
            surface's semi-aperture, or the paraxial marginal plus chief ray
            heights when none is set.
    """

    units = "fringes"

    def __init__(
        self,
        optic: Optic,
        surface_number: int,
        test_wavelength: float = 0.6328,
        semi_aperture: float | None = None,
    ) -> None:
        super().__init__(optic)
        self.surface_number = surface_number
        self.test_wavelength = test_wavelength
        self._deviated = _DeviatedVariable(optic, "radius", surface_number)
        self.variable = self._deviated.variable
        self.nominal = self._deviated.nominal
        self.semi_aperture = (
            self._default_semi_aperture() if semi_aperture is None else semi_aperture
        )
        if not self.semi_aperture > 0:
            raise ValueError("semi_aperture must be positive.")
        geometry = optic.surfaces[surface_number].geometry
        self.conic = _scalar(getattr(geometry, "k", 0.0))

    def _default_semi_aperture(self) -> float:
        return default_semi_aperture(self.optic, self.surface_number)

    def radius_for(self, fringes: float) -> float:
        """Return the radius that corresponds to a power deviation from nominal.

        Args:
            fringes: The signed deviation in fringes.

        Returns:
            The perturbed radius, ``inf`` for a flat surface.
        """
        return self._deviated_radius(self.nominal, fringes)

    def _deviated_radius(self, radius: float, fringes: float) -> float:
        """Return ``radius`` after a power deviation in fringes."""
        h = self.semi_aperture
        k = self.conic
        c = 0.0 if math.isinf(radius) else 1.0 / radius
        arg = 1.0 - (1.0 + k) * c**2 * h**2
        if arg < 0:
            raise ValueError(
                f"Semi-aperture {h} exceeds the sag domain of surface "
                f"{self.surface_number}."
            )
        sag = c * h**2 / (1.0 + math.sqrt(arg))
        sign = 1.0 if sag >= 0 else -1.0
        # one fringe = lambda / 2 of sag; wavelength converted from um to mm
        new_sag = sag + sign * fringes * self.test_wavelength * 1e-3 / 2.0
        new_c = 2.0 * new_sag / (h**2 + (1.0 + k) * new_sag**2)
        return math.inf if new_c == 0 else 1.0 / new_c

    @property
    def label(self) -> str:
        """Return a short, human-readable name."""
        return f"Fringes S{self.surface_number}"

    def pickup_targets(self) -> list[tuple[int, str]]:
        """Return the radius, which carries the power deviation."""
        return [(self.surface_number, "radius")]

    def apply(self, delta: float) -> None:
        """Change the radius by a power deviation of ``delta`` fringes."""
        self.variable.update(self._deviated_radius(self._deviated.start(), delta))

    def reset(self) -> None:
        """Restore the nominal radius."""
        self._deviated.reset()

    def path_change(self, path: RayPath) -> BEArray:
        """Return the path change of the power deviation."""
        c, k = base_conic(self.optic.surfaces[self.surface_number].geometry)
        h2 = self.semi_aperture**2
        sag = c * h2 / (1 + be.sqrt(1 - (1 + k) * c**2 * h2))
        # d(radius_for)/d(fringes): the curvature change per unit of edge sag
        slope = 2 * (h2 - (1 + k) * sag**2) / (h2 + (1 + k) * sag**2) ** 2
        sign = 1.0 if _scalar(sag) >= 0 else -1.0
        fringe = self.test_wavelength * 1e-3 / 2.0
        return sign * fringe * slope * path.change_curvature(self.surface_number)
