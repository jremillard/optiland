"""Superconic Geometry

The superconic geometry represents a rotationally symmetric surface that extends
a conic with power series in s^2, the squared distance from the vertex. The
surface is the solution z(x, y) of the implicit equation

    k z^2 / R - 2 B(s^2) z + C(s^2) s^2 = 0

where
- s^2 = x^2 + y^2 + z^2
- B(s^2) = 1 + b1 s^2 + b2 s^4 + ...
- C(s^2) = 1 / R + c1 s^2 + c2 s^4 + ...
- R is the radius of curvature at the vertex
- k is the conic constant

Without coefficients, the surface is the conic with radius R and conic constant
k. With b1 and c1 only, and a suitable R and k, it is a Cartesian oval, the
surface that images one point perfectly onto another by refraction. Because the
series are in s^2 and not in r^2, a surface that is steep at its edge needs few
terms.

Reference: A. W. Greynolds, "Superconic and subconic surface descriptions in
optical design," Proc. SPIE 4832, International Optical Design Conference (2002).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

import optiland.backend as be
from optiland.backend._torch import loaded_torch
from optiland.coordinate_system import CoordinateSystem
from optiland.geometries.newton_raphson import NewtonRaphsonGeometry
from optiland.geometries.standard import _is_radius_infinite
from optiland.utils import machine_eps

if TYPE_CHECKING:
    from optiland._types import BEArray, ScalarOrArray


class SuperconicGeometry(NewtonRaphsonGeometry):
    """Represents a superconic geometry defined implicitly as:

    k z^2 / R - 2 (1 + b1 s^2 + b2 s^4 + ...) z
    + (1 / R + c1 s^2 + c2 s^4 + ...) s^2 = 0, with s^2 = x^2 + y^2 + z^2

    The sag is the branch that contains the vertex. It is NaN where this branch
    does not exist, for example outside a sphere, and past the point where the
    surface becomes vertical.

    Args:
        coordinate_system (CoordinateSystem): The coordinate system of the geometry.
        radius (float): The radius of curvature at the vertex.
        conic (float, optional): The conic constant. Defaults to 0.0.
        tol (float, optional): Tolerance for the iterations, for the sag and for
            the intersection with a ray. Defaults to 1e-10.
        max_iter (int, optional): Maximum number of iterations. Defaults to 100.
        coefficients (list[float], optional): The coefficients of both series,
            in the order b1, c1, b2, c2, ... The coefficient at index n has the
            unit 1 / length^(n + 2). Defaults to an empty list (a conic).

    Attributes:
        coefficients (list[float]): The coefficients b1, c1, b2, c2, ...
        order (int): The step of the power of length from one coefficient to
            the next, used for optimization scaling.
    """

    def __init__(
        self,
        coordinate_system: CoordinateSystem,
        radius: float,
        conic: float = 0.0,
        tol: float = 1e-10,
        max_iter: int = 100,
        coefficients: list[float] | None = None,
    ):
        super().__init__(coordinate_system, radius, conic, tol, max_iter)
        self.coefficients = [] if coefficients is None else coefficients
        self.order = 1

    def __str__(self) -> str:
        return "Superconic"

    def _curvature(self) -> Any:
        """Return 1 / R, without an infinite radius in the autograd graph."""
        if _is_radius_infinite(self.radius):
            return be.zeros_like(self.radius)
        return 1 / self.radius

    def _implicit(self, r2: BEArray, z: BEArray) -> tuple[BEArray, BEArray, BEArray]:
        """Evaluate the implicit function G(r^2, z) and its derivatives.

        Args:
            r2: The squared distance from the axis.
            z: The height above the vertex plane.

        Returns:
            G, dG/d(r^2) at constant z, and dG/dz at constant r^2.
        """
        curvature = self._curvature()
        q = r2 + z**2
        # Horner's method for the series and their derivatives in q.
        n_terms = (len(self.coefficients) + 1) // 2
        b_sum = db_sum = c_sum = dc_sum = be.zeros_like(q)
        for i in range(n_terms - 1, -1, -1):
            db_sum = b_sum + q * db_sum
            b_sum = self.coefficients[2 * i] + q * b_sum
            if 2 * i + 1 < len(self.coefficients):
                dc_sum = c_sum + q * dc_sum
                c_sum = self.coefficients[2 * i + 1] + q * c_sum
        b, db = 1 + q * b_sum, b_sum + q * db_sum
        c, dc = curvature + q * c_sum, c_sum + q * dc_sum

        value = self.k * curvature * z**2 - 2 * b * z + c * q
        d_r2 = -2 * db * z + dc * q + c
        d_z = 2 * self.k * curvature * z - 2 * b + 2 * z * d_r2
        return value, d_r2, d_z

    def _solve_sag(self, r2: BEArray) -> BEArray:
        """Solve G(r^2, z) = 0 for z with Newton's method.

        Args:
            r2: The squared distance from the axis, detached.

        Returns:
            The sag, NaN where the vertex branch has no solution.
        """
        curvature = self._curvature()
        radicand = 1 - (1 + self.k) * curvature**2 * r2
        # Start on the conic. Past its edge, start at the height of the edge.
        z = curvature * r2 / (1 + be.sqrt(be.where(radicand > 0, radicand, 0.0)))
        converged = be.zeros_like(r2) > 0
        # Newton's method squares the error, so a step below this value leaves
        # an error at round-off.
        scale = max(1.0, float(be.to_numpy(be.max(be.abs(z)))))
        tol = max(1e-2 * float(self.tol), 8 * machine_eps(z) * scale)
        for _ in range(self.max_iter):
            value, _, d_z = self._implicit(r2, z)
            step = value / be.where(d_z == 0, be.ones_like(d_z), d_z)
            z = be.where(converged, z, z - step)
            # dG/dz is -2 at the vertex and reaches 0 where the surface is
            # vertical. A root with another sign is on another branch.
            converged = converged | ((be.abs(step) < tol) & (d_z < 0))
            if be.all(converged | ~be.isfinite(z)):
                break
        return be.where(converged, z, be.nan)

    def sag(self, x: ScalarOrArray = 0, y: ScalarOrArray = 0) -> BEArray:
        """Calculate the surface sag at the given coordinates.

        Args:
            x: The x-coordinate(s). Defaults to 0.
            y: The y-coordinate(s). Defaults to 0.

        Returns:
            The sag, NaN where the vertex branch has no solution.
        """
        r2 = be.array(x) ** 2 + be.array(y) ** 2
        if be.get_backend() != "torch":
            with np.errstate(over="ignore", invalid="ignore"):
                return self._solve_sag(r2)
        with loaded_torch().no_grad():
            root = self._solve_sag(r2)
            valid = be.isfinite(root)
            # A finite point for the other rays: a NaN that only the mask below
            # removes would still give NaN gradients.
            anchor = be.where(valid, root, be.zeros_like(root))
            _, _, d_z = self._implicit(r2, anchor)
        # The implicit function theorem gives dz/dp = -(dG/dp) / (dG/dz). One
        # Newton step from the root with a fixed dG/dz has this derivative, and
        # changes the value only at round-off.
        value, _, _ = self._implicit(r2, anchor)
        return be.where(valid, anchor - value / d_z, be.nan)

    def _surface_normal(
        self, x: BEArray, y: BEArray
    ) -> tuple[BEArray, BEArray, BEArray]:
        """Calculate the unit surface normal at the given coordinates.

        Args:
            x: The x-coordinate(s).
            y: The y-coordinate(s).

        Returns:
            The surface normal components (nx, ny, nz).
        """
        z = self.sag(x, y)
        _, d_r2, d_z = self._implicit(x**2 + y**2, z)
        slope = -2 * d_r2 / d_z
        return self._normal_from_slopes(x * slope, y * slope)

    def quartic_departure(self) -> Any:
        """Return the r^4 coefficient of the sag beyond that of the base conic.

        The series of the sag starts with r^2 / (2 R)
        + [(1 + k) / (8 R^3) + (c1 - b1 / R) / 2] r^4. The third-order
        aberrations use the part that the conic does not give.

        Returns:
            The coefficient (c1 - b1 / R) / 2.
        """
        b1 = self.coefficients[0] if len(self.coefficients) > 0 else 0.0
        c1 = self.coefficients[1] if len(self.coefficients) > 1 else 0.0
        return (c1 - b1 * self._curvature()) / 2

    def flip(self) -> None:
        """Flip the geometry.

        Changes the sign of the radius of curvature and of the c coefficients,
        so that the sag changes sign. The conic constant and the b coefficients
        remain unchanged.
        """
        super().flip()
        self.coefficients = [
            -value if i % 2 else value for i, value in enumerate(self.coefficients)
        ]

    def scale(self, scale_factor: float) -> None:
        """Scale the geometry parameters.

        Args:
            scale_factor (float): The factor by which to scale the geometry.
        """
        super().scale(scale_factor)
        self.coefficients = [
            value * scale_factor ** -(i + 2)
            for i, value in enumerate(self.coefficients)
        ]

    def to_dict(self) -> dict[str, Any]:
        """Convert the geometry to a dictionary.

        Returns:
            dict: The dictionary representation of the geometry.
        """
        data = super().to_dict()
        data["coefficients"] = [float(value) for value in self.coefficients]
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SuperconicGeometry:
        """Create a superconic geometry from a dictionary.

        Args:
            data (dict): The dictionary representation of the geometry.

        Returns:
            SuperconicGeometry: The geometry.

        Raises:
            ValueError: If the coordinate system or the radius is missing.
        """
        missing = {"cs", "radius"} - data.keys()
        if missing:
            raise ValueError(f"Missing required keys: {missing}")
        return cls(
            CoordinateSystem.from_dict(data["cs"]),
            data["radius"],
            data.get("conic", 0.0),
            data.get("tol", 1e-10),
            data.get("max_iter", 100),
            data.get("coefficients", []),
        )
