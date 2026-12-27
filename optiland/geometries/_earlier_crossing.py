"""The crossing where a ray went into a surface, from the one where it came out.

A ray that travels toward +z starts where the sag is above it, and its first
crossing leaves it below the surface: the residual F(t) = sag - z falls through
zero. A steep asphere can bend back into the ray, and the Newton-Raphson
iteration can end there, where F rises. An earlier crossing then exists, unless
the ray also started on the far side of the surface.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, NamedTuple

import optiland.backend as be

if TYPE_CHECKING:
    from collections.abc import Callable

    from optiland.physical_apertures.base import BaseAperture

# Where the search looks for the near side of the surface, as fractions of the
# distance: close to the crossing first, because the ray can leave the near side
# just before it comes back.
_SAMPLES = (
    *(1 - 2.0**-k for k in range(20, 5, -1)),
    *(k / 32 for k in range(31, 0, -1)),
    0.0,
)
# Enough steps for a bisection to the last bit of a double.
_MAX_STEPS = 60


class Residual(NamedTuple):
    """The residual F(t) = sag - z along rays.

    Attributes:
        value: ``value(t, rays)`` returns F.
        slope: ``slope(t, rays)`` returns a tuple that starts with dF/dt.
        tol: The largest abs(F) at a crossing.
    """

    value: Callable[[Any, Any], Any]
    slope: Callable[[Any, Any], tuple]
    tol: float


def leaves_conic(t: Any, rays: Any, radius: Any, conic: Any) -> Any:
    """Return the mask of the rays that come out of a conic at t.

    If the aperture put the seed there, that side is the used one, for example
    of an off-axis mirror. The mask is False for a flat base and for a NaN distance.

    Args:
        t: The distances to the conic.
        rays: The rays, with the attributes x, y, z, L, M and N.
        radius: The radius of curvature.
        conic: The conic constant.
    """
    x, y, z = rays.x + t * rays.L, rays.y + t * rays.M, rays.z + t * rays.N
    along = x * rays.L + y * rays.M + ((1 + conic) * z - radius) * rays.N
    return along * radius * rays.N > 0


def _bracket(near: Callable[[Any], Any], t: Any) -> tuple[Any, Any, Any]:
    """Go back from t until each ray is on the near side of the surface.

    Args:
        near: Returns the mask of the rays on the near side at given distances.
        t: Crossings where the rays come out of the surface.

    Returns:
        tuple: Distances on the near and on the far side, and the mask of the
        rays that have both.
    """
    low, high = be.zeros_like(t), t
    searching = be.ones_like(t) > 0
    for fraction in _SAMPLES:
        sample = fraction * t
        is_near = near(sample)
        low = be.where(be.logical_and(searching, is_near), sample, low)
        searching = be.logical_and(searching, be.logical_not(is_near))
        high = be.where(searching, sample, high)
        if not bool(be.any(searching)):
            break
    return low, high, be.logical_not(searching)


def earlier_crossing(
    residual: Residual, t: Any, rays: Any, aperture: BaseAperture | None
) -> Any:
    """Find the last crossing before t where each ray goes into the surface.

    Of several, the nearest one is the crossing of a real lens: far from the
    axis, the polynomial of an asphere makes crossings that no lens has.

    Args:
        residual: F and dF/dt of the surface.
        t: Crossings where the rays come out of the surface.
        rays: The rays, with the attributes x, y, z, L, M and N.
        aperture: The physical aperture of the surface, or None.

    Returns:
        be.ndarray: The distances. A ray keeps t if it has no such crossing in
        front of its origin, or if only its crossing at t is in the aperture.
    """
    side = be.sign(rays.N)  # makes F positive where the rays come from
    try:
        root, found = _solve(
            lambda s: side * residual.value(s, rays),
            lambda s: side * residual.slope(s, rays)[0],
            t,
            residual.tol,
        )
    except ValueError:
        # The sag of some geometries raises off its domain, and the search can
        # leave the domain on the way to the ray origin.
        return t
    if aperture is not None:
        now, then = (
            aperture.contains(rays.x + s * rays.L, rays.y + s * rays.M)
            for s in (t, root)
        )
        found = be.logical_and(found, be.logical_or(then, be.logical_not(now)))
    return be.where(found, root, t)


def _solve(
    value_at: Callable[[Any], Any], slope_at: Callable[[Any], Any], t: Any, tol: float
) -> tuple[Any, Any]:
    """Find the roots with Newton steps, and a bisection where one leaves the bracket.

    Args:
        value_at: Returns F at given distances, positive on the near side.
        slope_at: Returns dF/dt at given distances.
        t: Crossings where the rays come out of the surface.
        tol: The largest abs(F) at a root.

    Returns:
        tuple: The roots, and the mask of the rays that have one.
    """
    low, high, found = _bracket(lambda s: value_at(s) > 0, t)
    root = 0.5 * (low + high)
    value = value_at(root)
    for _ in range(_MAX_STEPS):
        open_ = be.logical_and(found, be.logical_not(be.abs(value) < tol))
        if not bool(be.any(open_)):
            break
        low = be.where(value > 0, root, low)
        high = be.where(value > 0, high, root)
        slope = slope_at(root)
        flat = be.logical_not(be.abs(slope) > 0)
        step = root - value / be.where(flat, be.ones_like(slope), slope)
        inside = be.logical_and(step > low, step < high)
        step = be.where(inside, step, 0.5 * (low + high))
        root = be.where(open_, step, root)
        value = value_at(root)
    return root, be.logical_and(found, be.abs(value) < tol)
