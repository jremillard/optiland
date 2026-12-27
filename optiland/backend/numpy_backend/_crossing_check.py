"""Compiled test for the rays whose crossing the generic trace corrects.

The trace kernel solves for one crossing of each ray with an even asphere. The
generic trace replaces some of them (``optiland.geometries._crossing_search``,
which states the rule). This module repeats its decisions up to the bracket of a
new crossing, so the kernel can leave such a trace to the generic code. It may
report a ray that the generic code then leaves alone. That costs time, not
accuracy. It must not miss a ray that the generic code moves.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from numba import njit

from optiland.backend.numpy_backend._compiled_math import _sqrt

if TYPE_CHECKING:
    import numpy as np

# SAMPLES and MAX_STEPS of optiland.geometries._crossing_search. Numba compiles a
# global as a constant, and its cache does not see a change in another module, so
# the values are repeated here. A test checks that both are equal.
_SAMPLES = (*(k / 32 for k in range(1, 32)), *(1 - 2.0**-k for k in range(6, 21)))
_MAX_STEPS = 60


@njit(inline="always", error_model="numpy", cache=True)
def _vertex_plane(ray: tuple) -> tuple[float, float]:
    """``_vertex_plane`` of ``_crossing_search`` for one ray."""
    x, y, z, L, M, N = ray
    plane = -z / (N if abs(N) > 0 else math.nan)
    px, py = x + plane * L, y + plane * M
    return plane, _sqrt(px * px + py * py)


@njit(inline="always", error_model="numpy", cache=True)
def halfway_distance(t: float, ray: tuple) -> float:
    """The distance where ``suspects`` of ``_crossing_search`` tests a ray."""
    plane, height = _vertex_plane(ray)
    begin = plane - height / 3
    return 0.5 * ((begin if (begin > 0) & (begin < t) else 0.0) + t)


@njit(error_model="numpy", cache=True)
def _residual(t: float, ray: tuple, conic: tuple, coef: np.ndarray) -> float:
    """F(t) = sag - z of ``NewtonRaphsonGeometry._surface_residual`` for one ray.

    Args:
        t: The distance.
        ray: x, y, z, L, M and N.
        conic: R, 1 + k and R**2 of the base conic.
        coef: The coefficients C_1 to C_n of the asphere.
    """
    x, y, z, L, M, N = ray
    radius, one_plus_k, radius_squared = conic
    px, py = x + t * L, y + t * M
    r2 = px * px + py * py
    sag = r2 / (radius * (1.0 + _sqrt(1.0 - one_plus_k * r2 / radius_squared)))
    if len(coef) > 0:
        total = coef[-1]
        for i in range(len(coef) - 2, -1, -1):
            total = coef[i] + r2 * total
        sag = sag + r2 * total
    return sag - (z + t * N)


@njit(error_model="numpy", cache=True)
def _reaches_aperture(low: float, high: float, ray: tuple, clip: np.ndarray) -> bool:
    """True if a ray can be inside a radial aperture between two distances.

    Args:
        low: One distance.
        high: The other distance. The same as ``low`` tests one point.
        ray: x, y, z, L, M and N.
        clip: r_max**2, r_min**2, and the offset of the aperture in x and y.
    """
    x, y, _, L, M, _ = ray
    r_max_squared, r_min_squared, offset_x, offset_y = clip
    largest, smallest = 0.0, math.inf
    across = L * L + M * M
    # The nearest point to the center of the aperture, if it is in between.
    nearest = -((x - offset_x) * L + (y - offset_y) * M) / across if across > 0 else low
    nearest = min(max(nearest, min(low, high)), max(low, high))
    for t in (low, high, nearest):
        dx, dy = x + t * L - offset_x, y + t * M - offset_y
        r2 = dx * dx + dy * dy
        largest, smallest = max(largest, r2), min(smallest, r2)
    return smallest <= r_max_squared and largest >= r_min_squared


@njit(error_model="numpy", cache=True)
def _bracket(
    start: float, end: float, sign: float, ray: tuple, shape: tuple
) -> tuple[bool, float, float]:
    """``_bracket`` of ``_crossing_search`` for one ray: found, low and high."""
    conic, coef, tol, _ = shape
    low = start
    before = sign * _residual(start, ray, conic, coef) > tol
    for fraction in _SAMPLES:
        high = start + fraction * (end - start)
        value = sign * _residual(high, ray, conic, coef)
        if before and value <= tol:
            return True, low, high
        before = value > tol
        low = high
    return False, low, low


@njit(error_model="numpy", cache=True)
def _has_other_crossing(t: float, ray: tuple, shape: tuple, clip: tuple) -> bool:
    """``right_crossing`` of ``_crossing_search`` for one ray, up to the bracket.

    The arguments are those of ``any_wrong_crossing``, for one ray.
    """
    x, y, z, L, M, N = ray
    conic, coef, tol, _ = shape
    if N == 0:
        return False
    # The aperture can hold on to the crossing at t.
    kept = clip[0] and t == t and _reaches_aperture(t, t, ray, clip[1])
    side = 1.0 if N > 0 else -1.0
    f_start = side * _residual(0.0, ray, conic, coef)
    at_vertex = abs(z) <= tol and abs(f_start) <= tol
    behind = side * z > 0 and f_start < -tol
    if at_vertex or (behind and kept):
        return not kept
    plane, height = _vertex_plane(ray)
    near, far = plane - height, plane + height
    if behind:
        return _bracket(0.0, near, -side, ray, shape)[0]
    start = 0.0 if near < 0 else near
    end = t if 0 < t < far else far
    if not end > start:
        return False
    found, low, high = _bracket(start, end, side, ray, shape)
    if not found and end == t:
        found, low, high = _bracket(t, far, side, ray, shape)
    return found and (not kept or _reaches_aperture(low, high, ray, clip[1]))


@njit(inline="always", error_model="numpy", cache=True)
def _is_suspect(t: float, slope: float, halfway: float, N: float, shape: tuple) -> bool:
    """``suspects`` of ``_crossing_search`` for one ray that reached the surface."""
    skipped = halfway * N * t < -shape[2] * abs(N * t)
    return (slope * N > 0) | skipped | ((t != t) & (shape[3] >= _MAX_STEPS))


@njit(error_model="numpy", cache=True)
def any_wrong_crossing(rays: tuple, shape: tuple, clip: tuple, m: int) -> bool:
    """True if the generic trace can have another crossing for a ray of a block.

    Args:
        rays: The buffers of x, y and z where the rays start, in the frame of
            the surface, and of F halfway to each crossing; the buffers of L, M
            and N before the surface; the distances of the iteration; and the
            buffers of the surface normal there.
        shape: The base conic (R, 1 + k and R**2), the coefficients C_1 to C_n
            of the asphere, and the tolerance and max_iter of the iteration.
        clip: Whether the surface has an aperture, and its values (see
            ``_reaches_aperture``).
        m: The number of rays in the block.
    """
    (x, y, z, halfway), (L, M, N), distance, (nx, ny, nz) = rays
    count = 0
    for j in range(m):
        slope = nx[j] * L[j] + ny[j] * M[j] + nz[j] * N[j]
        count += _is_suspect(distance[j], slope, halfway[j], N[j], shape)
    if count == 0:
        return False
    for j in range(m):
        slope = nx[j] * L[j] + ny[j] * M[j] + nz[j] * N[j]
        if _is_suspect(distance[j], slope, halfway[j], N[j], shape):
            ray = (x[j], y[j], z[j], L[j], M[j], N[j])
            alive = math.isfinite(x[j] + y[j] + z[j] + L[j] + M[j] + N[j])
            if alive and _has_other_crossing(distance[j], ray, shape, clip):
                return True
    return False
