"""The shape of one optical face, sampled over its aperture."""

from __future__ import annotations

from functools import cached_property
from typing import TYPE_CHECKING

import numpy as np
from scipy.optimize import least_squares

import optiland.backend as be

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from optiland.geometries.base import BaseGeometry

_NUM_RADII = 129
_NUM_ANGLES = 24
#: Curvature below this fraction of the largest one counts as zero. It keeps the
#: rounding noise of a second difference from looking like an inflection.
_CURVATURE_NOISE = 0.01
#: A smaller departure from a sphere, in µm, is within what polishing leaves.
_SPHERE_DEPARTURE_UM = 0.1


def sag(geometry: BaseGeometry, x: NDArray, y: NDArray) -> NDArray:
    """Return the sag of a geometry as NumPy values; NaN where it has none."""
    with np.errstate(invalid="ignore", divide="ignore"):
        z = geometry.sag(x=be.array(x.ravel()), y=be.array(y.ravel()))
    z = np.asarray(be.to_numpy(z), dtype=float)
    return np.broadcast_to(z, x.size).reshape(x.shape)


class Shape:
    """Slopes, curvatures and departure from a sphere of one face.

    Args:
        geometry: The geometry of the surface.
        semi_diameter: Radius of the sampled circle.
    """

    def __init__(self, geometry: BaseGeometry, semi_diameter: float) -> None:
        self.semi_diameter = semi_diameter
        self.r = np.linspace(0.0, semi_diameter, _NUM_RADII)
        num_angles = 1 if geometry.is_symmetric else _NUM_ANGLES
        # start at +y, the meridian of the fields
        self.angles = np.pi / 2 + 2 * np.pi * np.arange(num_angles) / num_angles
        self.x = np.outer(np.cos(self.angles), self.r)
        self.y = np.outer(np.sin(self.angles), self.r)
        self.z = sag(geometry, self.x, self.y)

    @property
    def is_defined(self) -> bool:
        """Whether the face reaches the edge of the circle everywhere."""
        return bool(np.isfinite(self.z).all())

    def _gradient(self, z: NDArray) -> tuple[NDArray, NDArray]:
        """Return the slopes along and across the radius."""
        radial = np.gradient(z, self.r, axis=1, edge_order=2)
        across = np.zeros_like(z)
        if len(self.angles) > 1:
            step = 2 * (self.angles[1] - self.angles[0])
            around = np.roll(z, -1, axis=0) - np.roll(z, 1, axis=0)
            across[:, 1:] = around[:, 1:] / (step * self.r[1:])
        return radial, across

    @cached_property
    def max_slope(self) -> float:
        """Steepest slope of the face, in degrees."""
        return float(np.degrees(np.arctan(np.hypot(*self._gradient(self.z)).max())))

    @cached_property
    def curvatures(self) -> tuple[NDArray, NDArray]:
        """Curvatures along and across the radius, between center and edge."""
        step = self.r[1]
        slope = (self.z[:, 2:] - self.z[:, :-2]) / (2 * step)
        second = (self.z[:, 2:] - 2 * self.z[:, 1:-1] + self.z[:, :-2]) / step**2
        along = second / (1 + slope**2) ** 1.5
        across = slope / (self.r[1:-1] * np.sqrt(1 + slope**2))
        return along, across

    @property
    def _noise(self) -> float:
        """Curvature that cannot be told from zero."""
        return _CURVATURE_NOISE * max(np.abs(c).max() for c in self.curvatures)

    def smallest_radius(self, sign: int) -> float | None:
        """Return the smallest local radius on the faces that curve one way.

        Args:
            sign: +1 for the parts that curve towards +z, -1 for -z.

        Returns:
            The radius, or None if no part of the face curves that way.
        """
        largest = max((sign * c).max() for c in self.curvatures)
        return float(1 / largest) if largest > max(self._noise, 1e-9) else None

    @property
    def inflections(self) -> int:
        """Most changes between convex and concave along one radius."""
        along, _ = self.curvatures
        most = 0
        for line in along:
            signs = np.sign(line[np.abs(line) > max(self._noise, 1e-9)])
            most = max(most, int(np.count_nonzero(np.diff(signs))))
        return most

    @cached_property
    def _departure(self) -> NDArray:
        """Departure from the best-fit sphere in µm, measured along the axis.

        The sphere is centered on the axis. Its radius and position minimize the
        squared departure over the area of the face.
        """
        edge = float(np.mean(self.z[:, -1]) - self.z[0, 0])
        start = 2 * edge / (self.semi_diameter**2 + edge**2)
        limit = 0.999999 / self.semi_diameter
        # each ring counts by its area; the outer one is only half inside the face
        weight = np.sqrt(self.r / self.semi_diameter)
        weight[-1] /= np.sqrt(2)
        r2 = self.r**2

        def departure(parameters: NDArray) -> NDArray:
            curvature = parameters[0] / self.semi_diameter
            root = np.sqrt(1 - curvature**2 * r2)
            return self.z - parameters[1] - curvature * r2 / (1 + root)

        fit = least_squares(
            lambda p: (departure(p) * weight).ravel(),
            [
                np.clip(start, -limit, limit) * self.semi_diameter,
                float(self.z[0, 0]),
            ],
            bounds=([-1.0, -np.inf], [1.0, np.inf]),
            x_scale=[1.0, max(self.semi_diameter, abs(edge))],
            xtol=1e-15,
            ftol=1e-15,
            gtol=1e-15,
        )
        return 1000 * departure(fit.x)

    @property
    def departure(self) -> float:
        """Peak-to-valley departure from the best-fit sphere, in µm."""
        return float(np.ptp(self._departure))

    @property
    def departure_slope(self) -> float:
        """Steepest slope of the departure, in µm per mm."""
        return float(np.hypot(*self._gradient(self._departure)).max())

    @property
    def is_aspheric(self) -> bool:
        """Whether the face differs from every sphere centered on the axis."""
        return self.is_defined and self.departure > _SPHERE_DEPARTURE_UM
