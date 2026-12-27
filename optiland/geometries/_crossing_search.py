"""The crossing of a ray with a surface that a lens has, when Newton missed it.

A Newton-Raphson iteration ends at some crossing of the ray with the surface, or
at none. Which one depends on its start value, the base conic, and a steep
asphere can be far from its base conic. The right crossing follows from where
the ray starts. Let the residual be F(t) = sag - z, with its sign turned for a
ray that travels toward -z, so that F is positive on the side of the surface
that the ray comes from. The ray goes into the surface where F falls through
zero with growing t.

- A ray normally starts before the surface. Its crossing is the first one ahead
  where it goes in.
- A ray can start past the surface, F < 0, with the vertex plane behind it too.
  An example is a ray from a stop that sits inside the sag of the next lens
  surface. Its crossing is the nearest one behind, at t < 0, where it went in.
  A crossing ahead belongs to the far part of the surface. It is right only for
  a deep mirror around its source, and is kept if the aperture has it.
- A ray that starts at the vertex has its crossing there, at t = 0.

Only crossings near the vertex plane count: within the height at which the ray
meets that plane. No lens surface is that deep, and far from the axis the
polynomial of an asphere makes crossings that no lens has. A ray that comes out
of the surface there, and did not go in before, goes on to where it goes in.

A ray keeps the crossing of the iteration unless it is suspect
(:func:`suspects`). The compiled trace repeats :func:`suspects` and the first
pass of :func:`right_crossing`
(``optiland.backend.numpy_backend._crossing_check``). Change both.
"""

from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING, Any, NamedTuple

import optiland.backend as be

if TYPE_CHECKING:
    from collections.abc import Callable

    from optiland.physical_apertures.base import BaseAperture

# Where the search evaluates F, as fractions of its range. A crossing that the
# iteration found ends the range: the ray can leave the near side just before
# it comes back, so the samples get closer to that end.
SAMPLES = (*(k / 32 for k in range(1, 32)), *(1 - 2.0**-k for k in range(6, 21)))
# Enough steps for a bisection to the last bit of a double. A geometry with a
# lower max_iter asks for less, so its rays without a crossing stay lost.
MAX_STEPS = 60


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


def _vertex_plane(rays: Any) -> tuple[Any, Any]:
    """Return the distance of each ray to the vertex plane, and its height there.

    Both are NaN for a ray that runs along the plane.
    """
    plane = -rays.z / be.where(be.abs(rays.N) > 0, rays.N, be.nan)
    x, y = rays.x + plane * rays.L, rays.y + plane * rays.M
    return plane, be.sqrt(x * x + y * y)


def suspects(residual: Residual, t: Any, slope: Any, rays: Any, max_iter: int) -> Any:
    """Return the mask of the rays whose crossing can be a wrong one.

    A ray is suspect if it has no crossing, if it comes out of the surface at t,
    or if it is on the wrong side of the surface halfway to t: it then skipped a
    crossing. The way of a ray from afar begins a third of its height before the
    vertex plane, if t is not before that. Halfway is then past the surface for
    the folded aspheres of real lenses. A ray that was lost before the surface is
    not suspect.

    Args:
        residual: F of the surface.
        t: The distances of the iteration, NaN for a ray without a crossing.
        slope: dF/dt at t.
        rays: The rays, with the attributes x, y, z, L, M and N.
        max_iter: The largest number of steps of the iteration.
    """
    suspect = slope * rays.N > 0
    # The sag of some geometries raises off its domain.
    with contextlib.suppress(ValueError):
        plane, height = _vertex_plane(rays)
        begin = plane - height / 3
        begin = be.where((begin > 0) & (begin < t), begin, be.zeros_like(t))
        halfway = residual.value(0.5 * (begin + t), rays) * rays.N * t
        suspect = suspect | (halfway < -residual.tol * be.abs(rays.N * t))
    if max_iter >= MAX_STEPS:
        alive = be.isfinite(rays.x + rays.y + rays.z + rays.L + rays.M + rays.N)
        suspect = suspect | (be.isnan(t) & alive)
    return suspect


def right_crossing(
    residual: Residual, t: Any, rays: Any, aperture: BaseAperture | None
) -> tuple[Any, Any]:
    """Find the crossing that the module docstring defines.

    Args:
        residual: F and dF/dt of the surface.
        t: The distances of the iteration. NaN for a ray without a crossing.
        rays: The suspect rays, with the attributes x, y, z, L, M and N.
        aperture: The physical aperture of the surface, or None. A crossing
            inside it is not given up for one outside it, as on an off-axis
            mirror.

    Returns:
        tuple: The distances, and the mask of the rays that got a new one. The
        others keep t.
    """
    try:
        root, found, behind = _search(residual, t, rays)
    except ValueError:
        # The sag of some geometries raises off its domain, and the search can
        # leave the domain.
        return t, be.zeros_like(t) > 0
    if aperture is not None:
        lost = be.isnan(t)
        now, then = (
            aperture.contains(rays.x + s * rays.L, rays.y + s * rays.M)
            for s in (be.where(lost, root, t), root)
        )
        found = found & (lost | ~now | (then & ~behind))
    return be.where(found, root, t), found


def _search(residual: Residual, t: Any, rays: Any) -> tuple[Any, Any, Any]:
    """Search the range of each ray for its first sign change, and solve there.

    Returns:
        tuple: The roots, the mask of the rays that have one, and the mask of
        the rays whose root is not ahead of them.
    """
    side = be.sign(rays.N)  # makes F positive where the rays come from
    tol = residual.tol
    f_start = side * residual.value(be.zeros_like(t), rays)
    behind = (side * rays.z > 0) & (f_start < -tol)
    at_vertex = (be.abs(rays.z) <= tol) & (be.abs(f_start) <= tol)

    plane, height = _vertex_plane(rays)
    near, far = plane - height, plane + height
    start = be.where(behind | (near < 0), be.zeros_like(t), near)
    end = be.where(behind, near, far)
    ahead = ~behind & (t > 0) & (t < end)

    # Going out from the start, g is positive until the crossing.
    sign = be.where(behind, -side, side)

    def g(s: Any) -> Any:
        return sign * residual.value(s, rays)

    def slope(s: Any) -> Any:
        return sign * residual.slope(s, rays)[0]

    first_end = be.where(ahead, t, end)
    low, high, found = _bracket(g, start, first_end, tol)
    found = found & (behind | (first_end > start))
    later = ahead & (t > start) & ~found & (slope(t) > 0)
    if bool(be.any(later)):
        low_later, high_later, found_later = _bracket(g, t, end, tol)
        later = later & found_later
        low = be.where(later, low_later, low)
        high = be.where(later, high_later, high)
        found = found | later
    root, found = _solve(g, slope, (low, high, found), tol)
    root = be.where(at_vertex, be.zeros_like(root), root)
    return root, found | at_vertex, behind | at_vertex


def _bracket(
    g: Callable[[Any], Any], start: Any, end: Any, tol: float
) -> tuple[Any, Any, Any]:
    """Go from start to end until g falls to zero or below.

    Args:
        g: Returns the values at given distances.
        start: Where each ray starts its search.
        end: Where each ray ends it.
        tol: g is positive above this value.

    Returns:
        tuple: Distances before and after the crossing, and the mask of the
        rays that have both.
    """
    low, high = start, end
    before = g(start) > tol
    found = be.zeros_like(start) > 0
    for fraction in SAMPLES:
        sample = start + fraction * (end - start)
        value = g(sample)
        hit = before & (value <= tol) & ~found
        high = be.where(hit, sample, high)
        found = found | hit
        before = value > tol
        low = be.where(before & ~found, sample, low)
        if bool(be.all(found)):
            break
    return low, high, found


def _solve(
    g: Callable[[Any], Any],
    slope_at: Callable[[Any], Any],
    bracket: tuple[Any, Any, Any],
    tol: float,
) -> tuple[Any, Any]:
    """Find the roots with Newton steps, and a bisection where one leaves the bracket.

    Args:
        g: Returns the values at given distances.
        slope_at: Returns the slope of g at given distances.
        bracket: The result of ``_bracket``.
        tol: The largest abs(g) at a root.

    Returns:
        tuple: The roots, and the mask of the rays that have one.
    """
    low, high, found = bracket
    root = 0.5 * (low + high)
    value = g(root)
    for _ in range(MAX_STEPS):
        open_ = found & ~(be.abs(value) < tol)
        if not bool(be.any(open_)):
            break
        low = be.where(value > 0, root, low)
        high = be.where(value > 0, high, root)
        slope = slope_at(root)
        flat = ~(be.abs(slope) > 0)
        step = root - value / be.where(flat, be.ones_like(slope), slope)
        inside = (step - low) * (step - high) < 0
        step = be.where(inside, step, 0.5 * (low + high))
        root = be.where(open_, step, root)
        value = g(root)
    return root, found & (be.abs(value) < tol)
