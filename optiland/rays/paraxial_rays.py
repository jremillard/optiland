"""Paraxial Rays

This module contains the ParaxialRays class, which represents paraxial rays in
an optical system.

Kramer Harrison, 2024
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import optiland.backend as be
from optiland.rays.base import BaseRays

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

    from optiland._types import ScalarOrArray
    from optiland.surfaces.standard_surface import Surface


class ParaxialRays(BaseRays):
    """Class representing paraxial rays in an optical system.

    Attributes:
        y: The y-coordinate of the rays.
        u: The slope of the rays.
        z: The z-coordinate of the rays.
        w: The wavelength of the rays.
        direction: The direction of travel, +1 along +z and -1 along -z.

    Methods:
        propagate(t): Propagates the rays by a given distance.

    """

    def __init__(
        self,
        y: ArrayLike,
        u: ArrayLike,
        z: ArrayLike,
        wavelength: ArrayLike,
    ):
        self.y = be.as_array_1d(y)
        self.z = be.as_array_1d(z)
        self.u = be.as_array_1d(u)
        self.x = be.zeros_like(self.y)
        self.i = be.ones_like(self.y)
        self.w = be.as_array_1d(wavelength)
        # The slope u = dy/dz does not tell which way the light travels.
        self.direction = 1.0

    def trace_on_surface(self, surface: Surface) -> ParaxialRays:
        """Dispatch to the surface's paraxial trace kernel.

        Args:
            surface (Surface): The surface to trace through.

        Returns:
            ParaxialRays: The traced paraxial rays.

        """
        rays = surface._trace_paraxial(self)
        if surface.interaction_model.is_reflective:
            rays.direction = -rays.direction
        return rays

    def record_on_surface(self, surface: Surface) -> None:
        """Dispatch to the surface's paraxial record method.

        Args:
            surface (Surface): The surface to record onto.

        """
        surface._record_paraxial(self)

    def propagate(self, t: ScalarOrArray):
        """Propagates the rays by a given distance.

        Args:
            t: The distance to propagate the rays.

        """
        self.y = self.y + t * self.u
        self.z = self.z + t

    def rotate_x(self, rx: ScalarOrArray):
        """Rotate the rays about the x-axis."""
        # pragma: no cover

    def rotate_y(self, ry: ScalarOrArray):
        """Rotate the rays about the y-axis."""
        # pragma: no cover

    def rotate_z(self, rz: ScalarOrArray):
        """Rotate the rays about the z-axis."""
        # pragma: no cover
