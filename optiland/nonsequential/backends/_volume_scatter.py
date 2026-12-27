"""Scattering events inside a medium, shared by the NumPy and Torch loops.

Kramer Harrison, 2026
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

import optiland.backend as be
from optiland.backend.utils import to_numpy
from optiland.nonsequential._utils import is_tensor
from optiland.nonsequential.materials.volume_scatter import scatter_parameters
from optiland.nonsequential.polarization import depolarize
from optiland.nonsequential.rng import EventSlot

if TYPE_CHECKING:
    from optiland.nonsequential.backends._trace_phases import BounceHits, TraceContext
    from optiland.nonsequential.ray_bundle import NSQRayBundle
    from optiland.nonsequential.scene import NSQScene

# Label of these events in recorded ray paths.
EVENT_NAME = "volume_scatter"

# Below this anisotropy the closed-form inverse divides by almost zero, and
# isotropic scattering is the same to within this number.
_ISOTROPIC = 1e-6


def scene_scatters(scene: NSQScene) -> bool:
    """Whether any medium of a scene scatters in its bulk.

    Args:
        scene: The scene.

    Returns:
        True if a surface borders such a medium or a source is inside one.
    """
    materials = [getattr(source, "medium", None) for source in scene.sources]
    for surface in scene.surfaces:
        materials.append(getattr(surface, "material_front", None))
        materials.append(getattr(surface, "material_back", None))
    return any(getattr(m, "volume_scatter", None) is not None for m in materials)


def start_in_medium(rays: NSQRayBundle, source: object) -> None:
    """Give new rays the scattering of the medium their source is in.

    Args:
        rays: Freshly generated rays, changed in place.
        source: Their source.
    """
    coefficient, anisotropy = scatter_parameters(getattr(source, "medium", None))
    rays.scatter_coefficient = coefficient * be.ones(rays.num_rays)
    rays.scatter_anisotropy = anisotropy * be.ones(rays.num_rays)


def _detach(value: Any) -> Any:
    return value.detach() if is_tensor(value) else value


def _phase_function(cosine: Any, g: Any) -> Any:
    """Henyey-Greenstein phase function, up to a constant factor."""
    return (1.0 - g**2) / (1.0 + g**2 - 2.0 * g * cosine) ** 1.5


def _sample_cosine(u: np.ndarray, g: np.ndarray) -> np.ndarray:
    """Cosine of the scattering angle, from the inverse of its distribution."""
    isotropic = np.abs(g) < _ISOTROPIC
    g_safe = np.where(isotropic, 0.5, g)
    s = (1.0 - g_safe**2) / (1.0 - g_safe + 2.0 * g_safe * u)
    cosine = (1.0 + g_safe**2 - s**2) / (2.0 * g_safe)
    return np.clip(np.where(isotropic, 2.0 * u - 1.0, cosine), -1.0, 1.0)


def _turn(rays: NSQRayBundle, cosine: np.ndarray, azimuth: np.ndarray) -> tuple:
    """Directions turned by a polar and an azimuth angle about the old ones.

    The two directions across the ray come from a formula with no singular
    direction (Duff et al., "Building an Orthonormal Basis, Revisited", 2017).
    """
    L, M, N = rays.L, rays.M, rays.N
    sign = be.array(np.where(to_numpy(N) < 0.0, -1.0, 1.0))
    a = -1.0 / (sign + N)
    b = L * M * a
    sine = np.sqrt(1.0 - cosine**2)
    c = be.array(cosine)
    p = be.array(sine * np.cos(azimuth))
    q = be.array(sine * np.sin(azimuth))
    new_l = c * L + p * (1.0 + sign * L**2 * a) + q * b
    new_m = c * M + p * sign * b + q * (sign + M**2 * a)
    new_n = c * N - p * sign * L - q * M
    norm = (new_l**2 + new_m**2 + new_n**2) ** 0.5
    return new_l / norm, new_m / norm, new_n / norm


def scatter_in_volume(rays: NSQRayBundle, hits: BounceHits, ctx: TraceContext) -> None:
    """Scatter the rays that do not reach their next hit unscattered.

    Those rays move to the scattering point, lose what the medium absorbs on
    the way, turn, and are taken out of ``hits``: they meet no component or
    detector in this bounce. Each event counts as one bounce.

    Whether a ray scatters is drawn from detached values. The flux then
    carries factors that are exactly 1 but have the right derivatives with
    respect to the coefficient, the anisotropy and the distance to the hit.

    Args:
        rays: Current rays, changed in place.
        hits: Nearest hits of this bounce, changed in place.
        ctx: Trace context.
    """
    if rays.scatter_coefficient is None:
        return
    in_scatterer = to_numpy(rays.scatter_coefficient) > 0.0
    active_np = to_numpy(rays.alive).astype(bool) & in_scatterer
    if not active_np.any():
        return

    comp_first, det_first = np.asarray(hits.comp_first), np.asarray(hits.det_first)
    active, zeros = be.array(active_np), be.zeros_like(rays.flux)
    reaches = be.array(comp_first | det_first)
    distance = be.where(be.array(comp_first), hits.t_min, zeros)
    distance = be.where(be.array(det_first), hits.det_t_safe, distance)
    mu = be.where(active, rays.scatter_coefficient, zeros + 1.0)
    mu_det = _detach(mu)

    probability = be.where(
        reaches, 1.0 - be.exp(-mu_det * distance), be.ones_like(distance)
    )
    probability_det = _detach(probability)
    ray_id, bounce = to_numpy(rays.ray_id), to_numpy(rays.bounce)
    u = ctx.rng.uniform(ray_id, bounce, EventSlot.VOLUME_DISTANCE)
    scatters_np = active_np & (u < to_numpy(probability_det))
    scatters = be.array(scatters_np)

    unscattered = active & ~scatters & reaches
    depth = be.where(unscattered, mu * distance, zeros)
    survival = be.exp(_detach(depth) - depth)
    if not scatters_np.any():
        rays.flux = rays.flux * survival
        return

    # Position of the event: the inverse of the exponential distribution cut
    # off at the hit, so it moves with the hit when the geometry changes.
    ratio = be.where(scatters, probability, zeros + 1.0) / be.where(
        scatters, probability_det, zeros + 1.0
    )
    t = -be.log(1.0 - be.where(scatters, be.array(u), zeros) * ratio) / mu_det
    weight = be.where(
        scatters, ratio * (mu / mu_det) * be.exp((mu_det - mu) * t), survival
    )

    g = rays.scatter_anisotropy
    g_np = to_numpy(g).astype(np.float64)
    cosine = _sample_cosine(
        ctx.rng.uniform(ray_id, bounce, EventSlot.VOLUME_COSINE), g_np
    )
    azimuth = 2.0 * np.pi * ctx.rng.uniform(ray_id, bounce, EventSlot.VOLUME_AZIMUTH)
    cosine_be = be.array(cosine)
    phase = _phase_function(cosine_be, g) / _phase_function(cosine_be, _detach(g))
    rays.flux = rays.flux * weight * be.where(scatters, phase, zeros + 1.0)

    alpha = 4.0 * be.pi * rays.k_current / rays.wavelength
    before = rays.flux
    # alpha is in 1/um and t in mm.
    rays.flux = before * be.where(scatters, be.exp(-alpha * t * 1e3), zeros + 1.0)
    ctx.stats.total_flux_bulk_absorbed += float(to_numpy(before - rays.flux).sum())

    ctx.path_recorder.log_hits(rays, scatters_np, EVENT_NAME, t_offset=t)
    rays.advance_hits(t, scatters)
    new_dirs = _turn(rays, cosine, azimuth)
    for name, new in zip(("L", "M", "N"), new_dirs, strict=True):
        setattr(rays, name, be.where(scatters, new, getattr(rays, name)))
    depolarize(rays, scatters)
    rays.bounce = be.where(scatters, rays.bounce + 1, rays.bounce)

    hits.comp_first = comp_first & ~scatters_np
    hits.det_first = det_first & ~scatters_np
    if hits.det_first_be is not None:
        hits.det_first_be = be.array(hits.det_first)
    # A scattered ray is still in the scene, even if nothing lay ahead of it.
    hits.any_comp_hit = np.asarray(hits.any_comp_hit) | scatters_np
