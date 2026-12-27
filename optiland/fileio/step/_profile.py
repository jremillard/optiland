"""Meridian profiles of rotationally symmetric optical surfaces.

A profile is the curve that generates a surface when it turns about the optical
axis. Planes, spheres and conics have an exact CAD form. Every other symmetric
shape becomes a cubic spline that follows the sag to 1 nm. The
choice is made from the sag itself, so a new geometry type needs no entry here.
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from scipy.interpolate import make_interp_spline

import optiland.backend as be

if TYPE_CHECKING:
    from collections.abc import Iterator

    from numpy.typing import NDArray

    from optiland.geometries.base import BaseGeometry

# Sag differences below this (mm) are rounding noise, far under any optical effect.
_EXACT = 1e-9
# Largest deviation of a fitted spline from the sag (mm).
_TOLERANCE = 1e-6
_SAMPLES = 65
_MAX_INTERVALS = 4096
# Irregular azimuths, so that no low-order angular term vanishes on all of them.
_AZIMUTHS = np.array([0.0, 0.37, 1.21, 1.93, 2.71, 3.58, 4.44, 5.29, 5.87])


@dataclass(frozen=True)
class PlaneProfile:
    """A flat surface."""


@dataclass(frozen=True)
class SphereProfile:
    """A sphere with signed radius *radius*, positive if its centre is at +z."""

    radius: float


@dataclass(frozen=True)
class SplineProfile:
    """A B-spline curve in the (r, z) half plane, from the axis to the rim.

    Attributes:
        degree: Polynomial degree.
        points: Control points, as rows of ``(r, z)``.
        knots: Distinct knot values.
        multiplicities: Multiplicity of each knot.
        weights: Control point weights, or None for a non-rational curve.
    """

    degree: int
    points: NDArray[np.floating]
    knots: NDArray[np.floating]
    multiplicities: list[int]
    weights: NDArray[np.floating] | None = None


Profile = PlaneProfile | SphereProfile | SplineProfile


@contextmanager
def _double_precision() -> Iterator[None]:
    """Compute in float64. The limits here are far below what float32 resolves."""
    if be.get_backend() != "torch" or be.get_precision() == 64:
        yield
        return
    be.set_precision("float64")
    try:
        yield
    finally:
        be.set_precision("float32")


def sag_at(
    geometry: BaseGeometry, r: NDArray[np.floating], azimuth: float = 0.0
) -> NDArray[np.floating]:
    """Return the sag at radial heights *r*, NaN where the surface is undefined."""
    with np.errstate(invalid="ignore", divide="ignore"), _double_precision():
        x = be.array(r * math.cos(azimuth))
        y = be.array(r * math.sin(azimuth))
        sag = be.to_numpy(geometry.sag(x, y))
    return np.broadcast_to(np.asarray(sag, dtype=float), r.shape).copy()


def is_rotationally_symmetric(geometry: BaseGeometry, semi_diameter: float) -> bool:
    """Whether the sag depends only on the radial height within *semi_diameter*."""
    # Stay just inside: at the full radius of a sphere, rounding can miss it.
    r = np.linspace(0.0, semi_diameter * (1.0 - 1e-9), _SAMPLES)
    sags = np.array([sag_at(geometry, r, azimuth) for azimuth in _AZIMUTHS])
    return bool(np.all(np.ptp(sags, axis=0) <= _EXACT))


def _parameter(geometry: BaseGeometry, name: str, default: float) -> float:
    value = getattr(geometry, name, None)
    if value is None:
        return default
    return float(np.ravel(be.to_numpy(be.array(value)))[0])


def _conic_profile(radius: float, conic: float, edge: float) -> SplineProfile:
    """Return the conic arc from the vertex to height *edge*, without any fit.

    A conic arc is a rational quadratic Bezier curve. Its middle control point is
    where the end tangents meet, and its weight follows from putting the curve on
    ``r**2 - 2 R z + (1 + k) z**2 = 0``.
    """
    root = math.sqrt(1.0 - (1.0 + conic) * (edge / radius) ** 2)
    sag = edge**2 / (radius * (1.0 + root))
    middle = edge - sag * root * radius / edge
    weight = math.sqrt(radius * sag / 2.0) / middle
    return SplineProfile(
        degree=2,
        points=np.array([[0.0, 0.0], [middle, 0.0], [edge, sag]]),
        knots=np.array([0.0, 1.0]),
        multiplicities=[3, 3],
        weights=np.array([1.0, weight, 1.0]),
    )


def _end_slope(geometry: BaseGeometry, start: float, step: float) -> float:
    """One-sided fourth-order derivative of the sag, looking from *start* by *step*."""
    sag = sag_at(geometry, start + step * np.arange(5))
    return float(np.dot([-25.0, 48.0, -36.0, 16.0, -3.0], sag) / (12.0 * step))


def _fitted_profile(geometry: BaseGeometry, edge: float) -> SplineProfile:
    """Return a cubic spline that stays within 1 nm of the sag."""
    slopes = (
        _end_slope(geometry, 0.0, edge / 1e3),
        _end_slope(geometry, edge, -edge / 1e3),
    )
    if abs(slopes[0]) < _EXACT:
        slopes = (0.0, slopes[1])  # no cusp from rounding at the vertex

    intervals = 8
    while intervals <= _MAX_INTERVALS:
        nodes = np.linspace(0.0, edge, intervals + 1)
        spline = make_interp_spline(
            nodes,
            sag_at(geometry, nodes),
            k=3,
            bc_type=([(1, slopes[0])], [(1, slopes[1])]),
        )
        check = np.linspace(0.0, edge, 8 * intervals + 1)
        if np.max(np.abs(spline(check) - sag_at(geometry, check))) <= _TOLERANCE:
            # A spline in z(r) is a curve whose r coordinates are the knot averages.
            heights = [np.mean(spline.t[i + 1 : i + 4]) for i in range(len(spline.c))]
            return SplineProfile(
                degree=3,
                points=np.column_stack([heights, spline.c]),
                knots=nodes,
                multiplicities=[4, *[1] * (intervals - 1), 4],
            )
        intervals *= 2
    raise ValueError(
        f"The surface cannot be fitted to {_TOLERANCE:g} mm out to a semi-diameter "
        f"of {edge:g} mm. Use a smaller diameter."
    )


def build_profile(geometry: BaseGeometry, edge: float) -> Profile:
    """Return the CAD form of a rotationally symmetric surface.

    Args:
        geometry: The surface shape. Its sag must be finite out to *edge*.
        edge: Semi-diameter of the surface, in mm.

    Returns:
        The exact form where there is one, otherwise a fitted spline.
    """
    r = np.linspace(0.0, edge, _SAMPLES)
    sag = sag_at(geometry, r)
    if np.max(np.abs(sag)) <= _EXACT:
        return PlaneProfile()

    radius = _parameter(geometry, "radius", math.inf)
    conic = _parameter(geometry, "k", 0.0)
    if math.isfinite(radius) and radius != 0.0:
        discriminant = 1.0 - (1.0 + conic) * (r / radius) ** 2
        if np.all(discriminant >= 0.0):
            base = r**2 / (radius * (1.0 + np.sqrt(discriminant)))
            if np.max(np.abs(sag - base)) <= _EXACT:
                if conic == 0.0:
                    return SphereProfile(radius)
                return _conic_profile(radius, conic, edge)
    return _fitted_profile(geometry, edge)
