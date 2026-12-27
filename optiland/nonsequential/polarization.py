"""Polarization tracking for Non-Sequential Raytracing.

Each ray carries its complex electric field in global axes, normalized to unit
power; the ray's flux carries the power. The field has two columns that do not
interfere with each other. A fully polarized ray needs one of them, and
unpolarized light is two equal, orthogonal ones, so partly polarized light needs
no separate treatment. The Jones matrices, and with them every sign and phase
convention, are those of the sequential engine (:mod:`optiland.jones`).

Polarization is tracked when the trace asks for it, a source has a polarization
state, or a surface has a polarization-sensitive coating. Otherwise surfaces use
the average of the two polarizations and nothing here runs.

Kramer Harrison, 2026
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import numpy as np

import optiland.backend as be
from optiland.backend.utils import to_numpy
from optiland.coatings import (
    BaseCoating,
    BaseCoatingPolarized,
    FresnelCoating,
    PolarizerCoating,
    RetarderCoating,
    ThinFilmCoating,
)
from optiland.jones import JonesFresnel
from optiland.rays import PolarizedRays
from optiland.thin_film import ThinFilmStack

if TYPE_CHECKING:
    from optiland.jones import BaseJones
    from optiland.nonsequential.components.base import BaseComponent
    from optiland.nonsequential.ray_bundle import NSQRayBundle
    from optiland.nonsequential.scene import NSQScene
    from optiland.nonsequential.sources.base import BaseNSQSource
    from optiland.rays import PolarizationState

# Coatings with a reflected and a transmitted wave, and ideal films without a
# reflection. A film takes the light it does not pass.
_INTERFACE_COATINGS = (FresnelCoating, ThinFilmCoating)
_FILM_COATINGS = (PolarizerCoating, RetarderCoating)

# Largest index difference between a coating's outer media and the surface's.
_INDEX_TOLERANCE = 1e-3


def is_supported_coating(coating: BaseCoatingPolarized) -> bool:
    """Whether the engine can apply a polarization-sensitive coating.

    Args:
        coating: The coating.

    Returns:
        True for Fresnel, thin-film, polarizer and retarder coatings.
    """
    return isinstance(coating, _INTERFACE_COATINGS + _FILM_COATINGS)


def surface_coating(component: BaseComponent) -> object | None:
    """The coating or reflectance of a surface.

    Args:
        component: A scene surface.

    Returns:
        A refractive surface's coating, a mirror's reflectance, or ``None``.
    """
    coating = getattr(component, "coating", None)
    return getattr(component, "reflectance", None) if coating is None else coating


def scene_is_polarized(scene: NSQScene) -> bool:
    """Whether something in a scene needs polarization to be tracked.

    Args:
        scene: The scene.

    Returns:
        True if a source has a polarization state or a surface has a
        polarization-sensitive coating.
    """
    return any(
        getattr(source, "polarization", None) is not None for source in scene.sources
    ) or any(
        isinstance(surface_coating(surface), BaseCoatingPolarized)
        for surface in scene.surfaces
    )


def check_coating_sides(scene: NSQScene) -> None:
    """Check that each coating's outer media are those of its surface.

    Args:
        scene: The scene about to be traced.

    Raises:
        ValueError: If a coating on a refractive surface was made for other
            media, or for the same ones in the opposite order.
    """
    wavelengths = np.unique(
        np.concatenate([s.spectrum.wavelengths for s in scene.sources])
    )
    wl = be.array(wavelengths)
    for surface in scene.surfaces:
        coating = getattr(surface, "coating", None)
        if not isinstance(coating, _INTERFACE_COATINGS):
            continue
        for side, own, other in (
            ("front", surface.material_front, coating.material_pre),
            ("back", surface.material_back, coating.material_post),
        ):
            gap = np.abs(to_numpy(own.n(wl)) - to_numpy(other.n(wl)))
            if np.max(gap) > _INDEX_TOLERANCE:
                raise ValueError(
                    f"The {type(coating).__name__} on surface {surface.name!r} does "
                    f"not fit: its index on the {side} side differs from that of the "
                    f"surface by {np.max(gap):.3g}. Make the coating with "
                    "material_pre equal to material_front and material_post equal "
                    "to material_back."
                )


def _columns(*vectors: Any) -> Any:
    return be.to_complex(be.stack(vectors, axis=2))


def _transverse_axes(k: Any, x_axis: Any) -> tuple[Any, Any]:
    """The x axis projected across each ray, and the direction across both.

    Args:
        k: Ray directions, shape (N, 3).
        x_axis: Unit vector the first direction follows, shape (3,).

    Returns:
        Two orthonormal vectors per ray, each of shape (N, 3).
    """
    second = be.cross(k, be.broadcast_to(x_axis, k.shape))
    length = be.sum(second * second, axis=1)
    # Along the axis there is no projection; any other axis will do.
    other = be.array(np.roll(to_numpy(x_axis), 1))
    fallback = be.cross(k, be.broadcast_to(other, k.shape))
    second = be.where((length < 1e-12)[:, None], fallback, second)
    second = second / (be.sum(second * second, axis=1) ** 0.5)[:, None]
    return be.cross(second, k), second


def _directions(rays: NSQRayBundle) -> Any:
    return be.stack([be.array(rays.L), be.array(rays.M), be.array(rays.N)], axis=1)


def _unpolarized(k: Any) -> Any:
    first, second = _transverse_axes(k, be.array([1.0, 0.0, 0.0]))
    return _columns(first, second) * 0.5**0.5


def start_polarization(rays: NSQRayBundle, source: BaseNSQSource) -> None:
    """Give new rays the electric field that their source emits.

    Args:
        rays: Freshly generated rays, changed in place.
        source: Their source.
    """
    k = _directions(rays)
    state: PolarizationState | None = getattr(source, "polarization", None)
    if state is None or not state.is_polarized:
        rays.e_field = _unpolarized(k)
        return
    rotation = to_numpy(source.cs.get_effective_transform()[1])
    first, second = _transverse_axes(k, be.array(rotation[:, 0]))
    field = be.to_complex(first) * (
        state.Ex * be.exp(1j * state.phase_x)
    ) + be.to_complex(second) * (state.Ey * be.exp(1j * state.phase_y))
    rays.e_field = be.where(
        be.array(np.array([True, False])), field[:, :, None], 0.0 * field[:, :, None]
    )


def depolarize(rays: NSQRayBundle, mask: Any) -> None:
    """Make the light of some rays unpolarized.

    Args:
        rays: Ray bundle, changed in place. Nothing happens to a bundle whose
            polarization is not tracked.
        mask: Rays to change, shape (N,).
    """
    if rays.e_field is None:
        return
    new = _unpolarized(_directions(rays))
    rays.e_field = be.where(mask[:, None, None], new, rays.e_field)


def stokes_parameters(e_field: Any, k: Any, x_axis: Any) -> Any:
    """Normalized Stokes parameters of rays.

    Args:
        e_field: Electric fields of unit power, shape (N, 3, 2).
        k: Ray directions, shape (N, 3).
        x_axis: Unit vector that sets the reference direction, shape (3,). It is
            projected across each ray.

    Returns:
        ``(S1, S2, S3)`` over ``S0``, shape (N, 3). ``S1`` is 1 for light
        polarized along the reference direction x and -1 across it (y, with
        x, y and the ray direction right-handed). ``S2`` is 1 for light at 45
        degrees between x and y. ``S3`` is 1 if the y component's phase is
        90 degrees ahead of that of x, so the field turns from x to y, seen
        against the direction of travel.
    """
    x, y = (be.to_complex(axis) for axis in _transverse_axes(k, x_axis))
    e_x = be.sum(x[:, :, None] * e_field, axis=1)
    e_y = be.sum(y[:, :, None] * e_field, axis=1)
    cross = be.sum(be.conj(e_x) * e_y, axis=1)
    difference = be.sum(be.abs(e_x) ** 2 - be.abs(e_y) ** 2, axis=1)
    return be.stack([difference, 2.0 * be.real(cross), 2.0 * be.imag(cross)], axis=1)


@dataclass
class _Medium:
    """Index of one medium per ray, in the form :mod:`optiland.jones` reads."""

    index: Any
    extinction: Any

    def n(self, wavelength: Any) -> Any:
        return self.index

    def k(self, wavelength: Any) -> Any:
        return self.extinction

    _calculate_n = n
    _calculate_k = k


def _mirror_matrix(n: int, r_s: Any, r_p: Any) -> Any:
    matrix = be.to_complex(be.zeros((n, 3, 3)))
    matrix[:, 0, 0] = be.to_complex(r_s)
    matrix[:, 1, 1] = be.to_complex(r_p)
    return matrix


def _pass_matrix(n: int, t: float) -> Any:
    return _mirror_matrix(n, be.ones(n) * t, be.ones(n) * t)


class _Wave:
    """The incident rays and one outgoing direction, in the s/p frame."""

    def __init__(
        self, k0: Any, k1: Any, cosine: Any, wavelength: Any, rotation: Any = None
    ) -> None:
        self.rotation = rotation
        if rotation is not None:
            k0, k1 = k0 @ rotation, k1 @ rotation
        # Near normal incidence the plane of incidence is lost to rounding, and
        # s and p behave alike: use the exact direction, for which a frame
        # is chosen.
        eps = np.finfo(to_numpy(k0).dtype).eps
        cross = be.cross(k0, k1)
        parallel = be.sum(cross * cross, axis=1) < eps
        same = be.sum(k0 * k1, axis=1)[:, None] > 0
        k1 = be.where(parallel[:, None], be.where(same, k0, -k0), k1)
        _, _, _, self.into, self.out = PolarizedRays.get_local_basis(k0, k1)
        self.rays = SimpleNamespace(
            x=k0[:, 0],
            w=wavelength,
            L0=k0[:, 0],
            M0=k0[:, 1],
            N0=k0[:, 2],
            L=k1[:, 0],
            M=k1[:, 1],
            N=k1[:, 2],
        )
        # The derivative of arccos is infinite at 1.
        self.aoi = be.arccos(be.minimum(cosine, be.ones_like(cosine) * (1.0 - eps)))

    def matrix(self, jones: BaseJones, reflect: bool) -> Any:
        """Jones matrix in the s/p frame, shape (N, 3, 3)."""
        return jones.calculate_matrix(self.rays, reflect=reflect, aoi=self.aoi)

    def carry(self, jones_matrix: Any, field: Any) -> tuple[Any, Any]:
        """Apply a Jones matrix.

        Returns:
            The outgoing field of unit power and the power it had before that.
        """
        if self.rotation is not None:
            rotation = be.to_complex(self.rotation)
            field = rotation.T @ field
        field = be.matmul(be.to_complex(self.into), field)
        # The third row is the component along the ray, which light has not.
        field = be.matmul(jones_matrix[:, :2, :2], field[:, :2, :])
        field = be.matmul(be.to_complex(self.out)[:, :, :2], field)
        if self.rotation is not None:
            field = rotation @ field
        power = be.sum(
            be.sum(be.real(field) ** 2 + be.imag(field) ** 2, axis=2), axis=1
        )
        dark = power < 1e-30
        norm = be.where(dark, be.ones_like(power), power) ** 0.5
        return field / be.to_complex(norm)[:, None, None], be.cast(power)


@dataclass(frozen=True)
class PolarizedSplit:
    """Both outgoing waves of rays that hit a refractive surface.

    Attributes:
        R: Reflected fraction of the power, shape (N,).
        T: Transmitted fraction of the power, shape (N,).
        reflected: Field of the reflected wave, shape (N, 3, 2).
        transmitted: Field of the transmitted wave, shape (N, 3, 2).
    """

    R: Any
    T: Any
    reflected: Any
    transmitted: Any

    def select(self, rays: NSQRayBundle, hit_mask: Any, do_reflect: Any) -> None:
        """Give the hit rays the field of the wave they follow."""
        new = be.where(do_reflect[:, None, None], self.reflected, self.transmitted)
        rays.e_field = be.where(hit_mask[:, None, None], new, rays.e_field)


def _interface_matrices(
    coating: object | None, iface: Any, reflected: _Wave, transmitted: _Wave
) -> tuple[Any, Any]:
    """Jones matrices of the reflected and transmitted wave at a surface."""
    if isinstance(coating, _FILM_COATINGS):
        jones_t = transmitted.matrix(coating.jones, False)
        return be.zeros_like(jones_t), jones_t

    if isinstance(coating, ThinFilmCoating):
        stack = coating.stack
        backwards = ThinFilmStack(
            stack.substrate_material, stack.incident_material, stack.layers[::-1]
        )
        entering = iface.entering_back[:, None, None]
        there, back = type(coating.jones)(stack), type(coating.jones)(backwards)
        return tuple(
            be.where(entering, wave.matrix(there, refl), wave.matrix(back, refl))
            for wave, refl in ((reflected, True), (transmitted, False))
        )

    # Bare, or a FresnelCoating, which is the bare surface.
    fresnel = JonesFresnel(_Medium(iface.n1, iface.k1), _Medium(iface.n2, iface.k2))
    jones_r, jones_t = (
        reflected.matrix(fresnel, True),
        transmitted.matrix(fresnel, False),
    )
    if isinstance(coating, BaseCoating) and not isinstance(coating, FresnelCoating):
        # Only R and T are known: the phases are those of a mirror and of a window.
        n = int(iface.n1.shape[0])
        root_r = float(coating.reflectance) ** 0.5 * be.ones(n)
        plain = _mirror_matrix(n, -root_r, root_r)
        tir = iface.tir[:, None, None]
        jones_r = be.where(tir, jones_r, plain)
        jones_t = _pass_matrix(n, float(coating.transmittance) ** 0.5)
    return jones_r, jones_t


def split_at_interface(
    rays: NSQRayBundle,
    component: BaseComponent,
    iface: Any,
    normals: Any,
    refracted: Any,
    hit_mask: Any,
) -> PolarizedSplit:
    """Both waves that leave a refractive surface, for each ray's polarization.

    Args:
        rays: Rays, already at the surface.
        component: The refractive surface.
        iface: Its interface state (``refractive._Interface``).
        normals: Surface normals in global axes, shape (N, 3).
        refracted: Refracted directions, shape (N, 3).
        hit_mask: Rays that hit the surface, shape (N,).

    Returns:
        The two waves. Under total internal reflection nothing is transmitted.
    """
    k0, tir = iface.dirs, iface.tir[:, None]
    # A ray that misses the surface may have no normal; any valid one will do.
    normals = be.where(hit_mask[:, None], normals, -k0)
    dot = be.sum(k0 * normals, axis=1)
    cosine = be.abs(dot)
    k_r = k0 - 2.0 * dot[:, None] * normals
    k_t = be.where(tir | ~hit_mask[:, None], k0, refracted)
    coating = component.coating
    rotation = None
    if isinstance(coating, _FILM_COATINGS):
        rotation = be.array(to_numpy(component.cs.get_effective_transform()[1]))
    reflected = _Wave(k0, k_r, cosine, rays.wavelength)
    transmitted = _Wave(k0, k_t, cosine, rays.wavelength, rotation)

    jones_r, jones_t = _interface_matrices(coating, iface, reflected, transmitted)
    if isinstance(coating, _FILM_COATINGS):
        bare, _ = _interface_matrices(None, iface, reflected, transmitted)
        jones_r = be.where(tir[:, :, None], bare, jones_r)
    field_r, R = reflected.carry(jones_r, rays.e_field)
    field_t, T = transmitted.carry(jones_t, rays.e_field)
    T = be.where(iface.tir, be.zeros_like(T), T)
    return PolarizedSplit(R=R, T=T, reflected=field_r, transmitted=field_t)


def reflect_at_mirror(
    rays: NSQRayBundle,
    component: BaseComponent,
    dirs: Any,
    normals: Any,
    reflected: Any,
    hit_mask: Any,
    scalar: Any,
) -> Any:
    """Reflect the electric field of the rays that hit a mirror (in-place).

    Args:
        rays: Rays, already at the mirror.
        component: The mirror.
        dirs: Incident directions, shape (N, 3).
        normals: Surface normals in global axes, shape (N, 3).
        reflected: Reflected directions, shape (N, 3).
        hit_mask: Rays that hit it, shape (N,).
        scalar: Reflectance of a mirror with no polarization-sensitive coating,
            shape (N,), or ``None``. It reflects like an ideal metal.

    Returns:
        Reflected fraction of the power, shape (N,).
    """
    coating = component.reflectance
    rotation = None
    if isinstance(coating, _FILM_COATINGS):
        rotation = be.array(to_numpy(component.cs.get_effective_transform()[1]))
    hit = hit_mask[:, None]
    normals = be.where(hit, normals, -dirs)
    reflected = be.where(hit, reflected, -dirs)
    cosine = be.abs(be.sum(dirs * normals, axis=1))
    wave = _Wave(dirs, reflected, cosine, rays.wavelength, rotation)
    if scalar is None:
        jones = wave.matrix(coating.jones, True)
    else:
        one = be.ones_like(rays.wavelength)
        jones = _mirror_matrix(rays.num_rays, -one, one)
    field, power = wave.carry(jones, rays.e_field)
    rays.e_field = be.where(hit_mask[:, None, None], field, rays.e_field)
    return power if scalar is None else scalar


def with_polarized_split(iface: Any, split: PolarizedSplit) -> Any:
    """Interface state with the reflectance and transmittance of each ray's own
    polarization.

    Args:
        iface: Interface state for unpolarized light.
        split: The two outgoing waves.

    Returns:
        A copy of ``iface``.
    """
    return replace(iface, R_used=split.R, T_used=split.T)
