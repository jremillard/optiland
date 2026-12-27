"""Scalar diffraction through the surfaces of an optical system."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

import optiland.backend as be
from optiland.backend.utils import to_numpy
from optiland.interactions.refractive_reflective_model import RefractiveReflectiveModel
from optiland.interactions.thin_lens_interaction_model import ThinLensInteractionModel
from optiland.physical_optics.field import ScalarField
from optiland.propagation.homogeneous import HomogeneousPropagation

if TYPE_CHECKING:
    from optiland._types import BEArray
    from optiland.optic import Optic
    from optiland.surfaces.standard_surface import Surface

# Samples darker than this, relative to the peak, may be undersampled.
_LIT_FRACTION = 1e-6


@dataclass(frozen=True)
class SystemPropagation:
    """The field at every surface of a system, from surface 1 to the image.

    Attributes:
        before: Field arriving at the vertex plane of each surface.
        after: Field leaving the vertex plane of each surface.
    """

    before: list[ScalarField]
    after: list[ScalarField]

    def field_at(self, surface_number: int, side: str = "after") -> ScalarField:
        """Return the field at a surface.

        Args:
            surface_number: Surface index, from 1 to the image surface.
                Negative values count from the end, so -1 is the image.
            side: ``"before"`` or ``"after"`` the surface.

        Returns:
            The field in the vertex plane of that surface.

        Raises:
            ValueError: If the surface index or the side is not valid.
        """
        if side not in ("before", "after"):
            raise ValueError('side must be "before" or "after".')
        fields = getattr(self, side)
        index = surface_number - 1 if surface_number > 0 else surface_number
        if surface_number == 0 or not -len(fields) <= index < len(fields):
            raise ValueError(
                f"surface_number must be between 1 and {len(fields)} "
                f"(or negative), got {surface_number}."
            )
        return fields[index]


def propagate_through_system(optic: Optic, field: ScalarField) -> SystemPropagation:
    r"""Propagate a scalar field through all surfaces of a system.

    Between surfaces the field travels with
    :func:`~optiland.physical_optics.angular_spectrum`. Each surface is a thin
    phase screen in its vertex plane,

    .. math::

        \phi(x, y) = \frac{2\pi}{\lambda} (n_1 - n_2) \, \mathrm{sag}(x, y),

    and its physical aperture blocks the light outside, so the field shows the
    diffraction of a clipped beam. The screen treats light as if it crossed
    the glass parallel to the axis. This suits slow systems, such as laser
    beam trains; the error grows with the surface sag times the square of the
    ray angle. For a plano-convex lens of 9 mm diameter, the peak at the focus
    agrees with a PSF from real rays within 0.5 % at F/44 and 4 % at F/22.
    Use the wavefront and PSF classes for fast lenses.

    Only apertures set on a surface clip. A system aperture such as an
    entrance pupil diameter describes a bundle of rays, not a hole. Absorption
    in the glass is included. Fresnel losses are not, as in a ray trace
    without coatings.

    The grid is the same at every surface. For a focus that is much smaller
    than the grid spacing, take the field after the last powered surface and
    use :func:`~optiland.physical_optics.fresnel_transform`. The periodic grid
    must also leave room for the light; see
    :func:`~optiland.physical_optics.wraparound_diagnostic`.

    Gradients flow through the field, the surface shapes and the distances
    between surfaces, not through refractive indices.

    Args:
        optic: The system. Its surfaces must share one axis and must not be
            tilted (they may be decentered), and must be uncoated and
            refracting, or ideal thin lenses in air.
        field: Field in the vertex plane of surface 1, with its grid centered
            on the axis. Its lengths are in mm, including the wavelength, and
            its refractive index is that of the object space.

    Returns:
        The field before and after every surface from 1 to the image.

    Raises:
        TypeError: If ``field`` is not a ScalarField.
        ValueError: If the system is outside this model, if the index of the
            field differs from the object space, or if the grid is too coarse
            for a surface.
    """
    if not isinstance(field, ScalarField):
        raise TypeError("field must be a ScalarField.")
    wavelength = field.wavelength * 1e3  # material data are per µm
    surfaces = optic.surfaces.surfaces
    index = _refractive_index(surfaces[0], wavelength, 0)
    if abs(index - field.refractive_index) > 1e-9:
        raise ValueError(
            f"The field has refractive index {field.refractive_index:g}, but the "
            f"object space has {index:g}."
        )

    before: list[ScalarField] = []
    after: list[ScalarField] = []
    last = len(surfaces) - 1
    for number in range(1, len(surfaces)):
        surface, previous = surfaces[number], surfaces[number - 1]
        _check_supported(surface, number)
        if number > 1:
            distance = surface.geometry.cs.z - previous.geometry.cs.z
            field = field.propagate(_scalar(distance))
            field = _absorb(field, previous, distance, wavelength)
        before.append(field)
        # Nothing refracts at the image; light is only recorded there.
        next_index = (
            field.refractive_index
            if number == last
            else _refractive_index(surface, wavelength, number)
        )
        field = _cross_surface(field, surface, number, next_index)
        after.append(field)
    return SystemPropagation(before=before, after=after)


def _scalar(value):
    """A coordinate as the 0-d value that the propagator takes."""
    return value.reshape(()) if hasattr(value, "reshape") else float(value)


def _number(value) -> float:
    return float(to_numpy(value).reshape(-1)[0])


def _refractive_index(surface: Surface, wavelength: float, number: int) -> float:
    """Index of the medium after a surface, which must be homogeneous."""
    material = surface.material_post
    if not isinstance(material.propagation_model, HomogeneousPropagation):
        raise ValueError(f"The medium after surface {number} is not homogeneous.")
    return _number(material.n(wavelength))


def _check_supported(surface: Surface, number: int) -> None:
    """Refuse a surface that a thin phase screen does not describe."""
    model = surface.interaction_model
    cs = surface.geometry.cs
    problem = None
    if type(model) not in (RefractiveReflectiveModel, ThinLensInteractionModel):
        problem = f"has an interaction of type {type(model).__name__}"
    elif model.is_reflective:
        problem = "is a mirror"
    elif model.coating is not None or model.bsdf is not None:
        problem = "has a coating or scatters light"
    elif cs.reference_cs is not None or any(
        _number(angle) != 0.0 for angle in (cs.rx, cs.ry, cs.rz)
    ):
        problem = "is tilted"
    if problem:
        raise ValueError(
            f"Surface {number} {problem}. propagate_through_system supports "
            "uncoated refracting surfaces and thin lenses on an untilted axis."
        )


def _absorb(
    field: ScalarField, surface: Surface, distance, wavelength: float
) -> ScalarField:
    """Attenuate the amplitude over the last leg (distance in mm)."""
    k = _number(surface.material_post.k(wavelength))
    if k == 0.0:
        return field
    loss = be.exp(be.array(-2.0 * be.pi * k * distance / field.wavelength))
    return _with_data(field, field.data * loss, field.refractive_index)


def _with_data(field: ScalarField, data: BEArray, index: float) -> ScalarField:
    return ScalarField(data, field.dx, field.wavelength, field.dy, index)


def _cross_surface(
    field: ScalarField, surface: Surface, number: int, next_index: float
) -> ScalarField:
    """Apply the aperture and the phase screen of one surface."""
    cs = surface.geometry.cs
    x_axis, y_axis = field.coordinates()
    x, y = be.meshgrid(x_axis - cs.x, y_axis - cs.y)
    model = surface.interaction_model
    if isinstance(model, ThinLensInteractionModel):
        if field.refractive_index != 1.0 or next_index != 1.0:
            raise ValueError(f"The thin lens at surface {number} is not in air.")
        path = -(x * x + y * y) / (2.0 * model.f)
        inside = be.ones_like(x) > 0
    elif next_index == field.refractive_index:
        path = None
        inside = be.ones_like(x) > 0
    else:
        with np.errstate(invalid="ignore"):
            sag = surface.geometry.sag(x, y)
        # Past the edge of a sphere there is no surface that light could cross.
        inside = be.isfinite(sag)
        path = (field.refractive_index - next_index) * be.where(inside, sag, 0.0)
    if surface.aperture is not None:
        inside = inside & surface.aperture.contains(x, y)

    data = be.where(inside, field.data, 0.0 * field.data)
    if path is not None:
        phase = 2.0 * be.pi * path / field.wavelength
        _check_sampling(phase, data, number)
        screen = be.exp(1j * phase)
        data = data * (screen.to(data.dtype) if hasattr(screen, "to") else screen)
    return _with_data(field, data, next_index)


def _check_sampling(phase: BEArray, data: BEArray, number: int) -> None:
    """Refuse a grid on which the phase of lit samples steps by more than pi."""
    phase, intensity = to_numpy(phase), abs(to_numpy(data)) ** 2
    lit = intensity > _LIT_FRACTION * intensity.max()
    for step, both in (
        (phase[1:] - phase[:-1], lit[1:] & lit[:-1]),
        (phase[:, 1:] - phase[:, :-1], lit[:, 1:] & lit[:, :-1]),
    ):
        if both.any() and abs(step[both]).max() > be.pi:
            raise ValueError(
                f"The grid is too coarse for surface {number}: the phase "
                f"changes by {abs(step[both]).max():.1f} rad between samples, and "
                "must change by less than pi. Use a smaller grid spacing, a "
                "smaller beam or a weaker surface."
            )
