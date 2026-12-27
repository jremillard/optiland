"""Where the blur of a lens comes from, measured with real rays.

Two exact splits of the transverse ray errors at the image:

**By aberration.** The errors of one field, all wavelengths together, are
projected on orthonormal pupil functions: the gradients of the usual wavefront
terms. The parts are orthogonal, so their mean squares add up to the mean
square of the whole blur.

**By surface.** Between two surfaces, the quantity
``Q = n (h (D - N s) - u N (P - b))`` of a real ray does not change, where
``(P, D)`` are its height and direction cosine along x or y, ``N`` its axial
direction cosine, ``h, u`` the paraxial marginal ray and ``b, s`` the paraxial
chief ray at the same z. ``Q`` is zero in object space, and in image space it is
``-n u N`` times the distance of the ray from the paraxial image point. The
jumps of ``Q`` at the surfaces are thus the shares of the surfaces in that
distance (Aldis' theorem). Unlike Seidel sums, they hold for steep aspheres and
at every wavelength, to all orders. The share of a surface includes what the
errors of the surfaces before it do there.

Neither split uses anything but the traced rays and two paraxial rays.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from optiland.design._mtf import _array
from optiland.distribution import create_distribution

if TYPE_CHECKING:
    from optiland.optic import Optic

LATERAL_COLOR = "lateral color"
DEFOCUS = "defocus and field curvature"
AXIAL_COLOR = "axial color"
ASTIGMATISM = "astigmatism"
COMA = "coma"
SPHERICAL = "spherical aberration"
COLOR_VARIATION = "color variation of astigmatism, coma and spherical"
HIGHER = "higher orders"

# Largest error of the sum over the surfaces, relative to the largest ray error,
# at which the split is still shown.
_CLOSURE = 1e-3
_RINGS = 8


@dataclass(frozen=True)
class Bundle:
    """Traced rays of one field: one row per surface, one column per ray."""

    points: np.ndarray  # (2, surfaces, rays): x and y
    z: np.ndarray
    cosines: np.ndarray  # (3, surfaces, rays): L, M and N
    lit: np.ndarray  # (rays,)


@dataclass(frozen=True)
class RayErrors:
    """Ray errors at the image for one field.

    Attributes:
        field: Normalized field coordinates.
        weights: Weight of each wavelength; they add up to 1.
        pupil: Normalized pupil coordinates, shape ``(2, rays)``.
        shares: Distance from the paraxial image point, in mm, that each surface
            adds, shape ``(surfaces, wavelengths, 2, rays)``. Row 0 is surface
            1, and the last row is the image plane, for its distance from the
            paraxial focus and its curvature. None if the split does not hold.
        total: Position in the image, in mm, shape ``(wavelengths, 2, rays)``.
    """

    field: tuple[float, float]
    weights: np.ndarray
    pupil: np.ndarray
    shares: np.ndarray | None
    total: np.ndarray


def _bundle(optic: Optic) -> Bundle:
    s = optic.surfaces
    points = np.stack([_array(s.x), _array(s.y)])
    cosines = np.stack([_array(s.L), _array(s.M), _array(s.N)])
    z = _array(s.z)
    finite = np.isfinite(points).all((0, 1)) & np.isfinite(cosines).all((0, 1))
    lit = finite & np.isfinite(z).all(0) & (_array(s.intensity)[-1] > 0)
    return Bundle(points, z, cosines, lit)


def _paraxial(optic: Optic) -> tuple[np.ndarray, ...]:
    """Heights and slopes of the marginal and the chief ray."""
    marginal, chief = optic.paraxial.marginal_ray(), optic.paraxial.chief_ray()
    rows = [_array(v).ravel() for v in (*marginal, *chief)]
    return tuple(np.nan_to_num(v, posinf=0.0, neginf=0.0) for v in rows)


def _chief_scale(
    optic: Optic, rays: Bundle, height: np.ndarray, slope: np.ndarray, axis: int
) -> float:
    """The field of the bundle along one axis, over that of the paraxial chief ray."""
    if optic.object_surface.is_infinite:
        full, value = slope[0], rays.cosines[axis, 0, 0] / rays.cosines[2, 0, 0]
    else:
        full, value = height[0], rays.points[axis, 0, 0]
    return float(value / full) if full else 0.0


def surface_shares(optic: Optic, wavelength: float, rays: Bundle) -> np.ndarray | None:
    """Split the ray errors at the image over the surfaces.

    Args:
        optic: The lens, on one axis and without gradient-index media.
        wavelength: Wavelength of the rays in um.
        rays: The traced rays.

    Returns:
        Shares in mm, shape ``(surfaces, 2, rays)``, or None if they do not add
        up to the ray errors. See :class:`RayErrors`.
    """
    n = _array(optic.surfaces.n(wavelength)).ravel()
    vertex = _array(optic.surfaces.positions).ravel()
    try:
        h, u, chief_h, chief_u = _paraxial(optic)
    except (ValueError, NotImplementedError):
        return None  # a surface or a medium without paraxial rays
    last = n.size - 1
    if u[last] == 0:
        return None  # no paraxial image
    shares = np.empty((last, 2, rays.z.shape[1]))
    error = np.empty((2, rays.z.shape[1]))
    for axis in (0, 1):
        scale = _chief_scale(optic, rays, chief_h, chief_u, axis)
        height, chief = rays.points[axis], scale * chief_h
        direction, slope = rays.cosines[axis], scale * chief_u
        axial, depth = rays.cosines[2], rays.z - vertex[:, None]
        # Q where the ray meets surface 1, 2, ..., before and after the surface.
        inner = slice(1, last)
        q = [
            n[space, None]
            * (
                (h[inner, None] + u[space, None] * depth[inner])
                * (direction[space] - axial[space] * slope[space, None])
                - u[space, None]
                * axial[space]
                * (
                    height[inner]
                    - chief[inner, None]
                    - slope[space, None] * depth[inner]
                )
            )
            for space in (slice(0, last - 1), inner)
        ]
        shares[:-1, axis] = (q[0] - q[1]) / (n[last] * u[last] * axial[last])
        # The image surface is off the paraxial focus, and it can be curved.
        off = direction[last] / axial[last] - slope[last]
        shares[-1, axis] = (h[last] / u[last] + depth[last]) * off
        shares[-1, axis] += slope[last] * depth[last]
        error[axis] = height[last] - chief[last]
    lit = rays.lit
    size = np.abs(error[:, lit]).max(initial=0.0)
    miss = np.abs(shares.sum(0) - error)[:, lit].max(initial=0.0)
    return shares if miss <= _CLOSURE * size + 1e-9 else None


def is_on_axis(optic: Optic) -> bool:
    """Whether no surface is tilted or decentered."""
    return all(
        float(_array(value).ravel()[0]) == 0.0
        for surface in list(optic.surfaces)[1:]
        for value in (
            surface.geometry.cs.x,
            surface.geometry.cs.y,
            surface.geometry.cs.rx,
            surface.geometry.cs.ry,
        )
    )


def wavelength_weights(optic: Optic) -> tuple[list[float], np.ndarray]:
    """The wavelengths of the lens in um, and their weights, which add up to 1."""
    waves = [float(w) for w in optic.wavelengths.get_wavelengths()]
    weights = np.array([float(w.weight) for w in optic.wavelengths], dtype=float)
    if not weights.sum() > 0:
        weights = np.ones(len(waves))
    return waves, weights / weights.sum()


def trace_errors(
    optic: Optic, field: tuple[float, float], wavelengths: list[float] | None = None
) -> RayErrors | None:
    """Trace one field at several wavelengths.

    Args:
        optic: The lens. Its recorded ray data change.
        field: Normalized field coordinates.
        wavelengths: Wavelengths in um. Default: those of the lens, weighted.

    Returns:
        The errors of the rays that reach the image at every wavelength, or None
        if there are fewer than ten.
    """
    waves, weights = wavelength_weights(optic)
    if wavelengths is not None:
        waves, weights = wavelengths, np.full(len(wavelengths), 1 / len(wavelengths))
    pupil = create_distribution("hexapolar")
    pupil.generate_points(_RINGS)
    on_axis = is_on_axis(optic)
    total, shares, lit = [], [], None
    for wave in waves:
        optic.trace(*field, wave, _RINGS, "hexapolar")
        rays = _bundle(optic)
        lit = rays.lit if lit is None else lit & rays.lit
        total.append(rays.points[:, -1])
        shares.append(surface_shares(optic, wave, rays) if on_axis else None)
    if np.count_nonzero(lit) < 10:
        return None
    split = None
    if all(s is not None for s in shares):
        split = np.stack(shares, axis=1)[..., lit]
    points = np.stack([_array(pupil.x), _array(pupil.y)])[:, lit]
    return RayErrors(field, weights, points, split, np.stack(total)[..., lit])


def chief_shares(
    optic: Optic, field: tuple[float, float], wavelength: float
) -> np.ndarray | None:
    """Shares of the surfaces in the image height error of the chief ray.

    Args:
        optic: The lens. Its recorded ray data change.
        field: Normalized field coordinates.
        wavelength: Wavelength in um.

    Returns:
        Shares in mm along the direction of the field, one per surface and one
        for the image plane, or None as for :func:`surface_shares`.
    """
    size = math.hypot(*field)
    if size == 0 or not is_on_axis(optic):
        return None
    optic.trace_generic(*field, 0.0, 0.0, wavelength)
    rays = _bundle(optic)
    if not rays.lit.all():
        return None
    shares = surface_shares(optic, wavelength, rays)
    return None if shares is None else shares[..., 0] @ np.array(field) / size


def _pupil_functions(pupil: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Orthonormal ray error patterns over the pupil points, and their names.

    The patterns are gradients of wavefront terms, made orthogonal in this order.
    A later one therefore holds the best amount of the earlier ones: spherical
    aberration, for example, is meant at its best focus.
    """
    x, y = pupil
    r2, one, zero = x**2 + y**2, np.ones_like(x), np.zeros_like(x)
    patterns = [
        ("position", one, zero),
        ("position", zero, one),
        (DEFOCUS, x, y),
        (ASTIGMATISM, x, -y),
        (ASTIGMATISM, y, x),
        (COMA, r2 + 2 * x**2, 2 * x * y),
        (COMA, 2 * x * y, r2 + 2 * y**2),
        (SPHERICAL, r2 * x, r2 * y),
    ]
    matrix = np.stack([np.concatenate([a, b]) for _, a, b in patterns], axis=1)
    return np.linalg.qr(matrix)[0], [name for name, *_ in patterns]


def split_blur(errors: RayErrors) -> dict[str, np.ndarray]:
    """Split the ray errors around their common centroid by aberration.

    Args:
        errors: The ray errors.

    Returns:
        Name to ray errors in mm, shape ``(wavelengths, 2 * rays)``. The parts
        are orthogonal under the wavelength weights and add up to the whole.
    """
    patterns, names = _pupil_functions(errors.pupil)
    flat = errors.total.reshape(errors.weights.size, -1)
    parts = {}

    def add(name: str, value: np.ndarray) -> None:
        parts[name] = parts.get(name, 0.0) + value

    rest = flat.copy()
    variation = {"position": LATERAL_COLOR, DEFOCUS: AXIAL_COLOR}
    for name in dict.fromkeys(names):
        q = patterns[:, [i for i, other in enumerate(names) if other == name]]
        amounts = flat @ q
        mean = errors.weights @ amounts
        rest -= amounts @ q.T
        if name != "position":  # the common position is no blur
            add(name, np.tile(mean @ q.T, (flat.shape[0], 1)))
        add(variation.get(name, COLOR_VARIATION), (amounts - mean) @ q.T)
    add(HIGHER, rest)
    return parts


def mean_product(errors: RayErrors, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Weighted mean over rays and wavelengths of the product of two ray errors.

    Args:
        errors: Gives the weights and the number of rays.
        a: Ray errors, shape ``(..., wavelengths, 2 * rays)``.
        b: Ray errors, shape ``(wavelengths, 2 * rays)``.

    Returns:
        The means, in mm^2.
    """
    return (a * b).sum(-1) @ errors.weights / errors.pupil.shape[1]


def rms(errors: RayErrors, part: np.ndarray) -> float:
    """RMS radius of a part of the blur, in mm."""
    return math.sqrt(float(mean_product(errors, part, part)))


def part_by_surface(errors: RayErrors, part: np.ndarray) -> np.ndarray | None:
    """What each surface adds to one part of the blur.

    Args:
        errors: The ray errors.
        part: One of the parts of :func:`split_blur`.

    Returns:
        Signed amounts in mm that add up to the RMS radius of the part: positive
        if the surface makes it, negative if it corrects it. None if there is no
        split by surface.
    """
    size = rms(errors, part)
    if errors.shares is None or size == 0:
        return None
    shares = errors.shares.reshape(*errors.shares.shape[:2], -1)
    return mean_product(errors, shares, part) / size


@dataclass(frozen=True)
class SurfaceAngles:
    """The steepest ray and slope at one surface, in degrees."""

    surface: int
    incidence: float
    slope: float
    field: tuple[float, float]


def steepest_angles(
    optic: Optic, fields: list[tuple[float, float]], wavelength: float
) -> list[SurfaceAngles]:
    """The largest angle of incidence and surface slope that rays meet.

    The normal comes from the bend of the ray, so a surface that bends no ray is
    left out.

    Args:
        optic: The lens. Its recorded ray data change.
        fields: Normalized field coordinates to look at.
        wavelength: Wavelength in um.

    Returns:
        One entry per surface, in the order of the surfaces.
    """
    n = _array(optic.surfaces.n(wavelength)).ravel()
    found: dict[int, SurfaceAngles] = {}
    for field in fields:
        optic.trace(*field, wavelength, _RINGS, "hexapolar")
        rays = _bundle(optic)
        for s in range(1, n.size - 1):
            before, after = rays.cosines[:, s - 1], rays.cosines[:, s]
            normal = n[s] * after - n[s - 1] * before
            size = np.sqrt((normal**2).sum(0))
            use = rays.lit & (size > 1e-6)
            if not use.any():
                continue
            normal = normal[:, use] / size[use]
            cosine = np.abs((normal * before[:, use]).sum(0)).clip(max=1.0)
            incidence = math.degrees(math.acos(cosine.min()))
            slope = math.degrees(math.acos(np.abs(normal[2]).clip(max=1.0).min()))
            old = found.get(s)
            if old is None or incidence > old.incidence:
                slope = max(slope, old.slope if old else 0.0)
                found[s] = SurfaceAngles(s, incidence, slope, field)
            elif slope > old.slope:
                found[s] = SurfaceAngles(s, old.incidence, slope, old.field)
    return [found[s] for s in sorted(found)]
