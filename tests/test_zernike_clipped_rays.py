"""A Zernike surface whose own aperture clips rays outside the unit circle."""

from __future__ import annotations

import pytest

import optiland.backend as be
from optiland.coordinate_system import CoordinateSystem
from optiland.geometries import ZernikePolynomialGeometry
from optiland.optic import Optic
from optiland.physical_apertures import RadialAperture

from .utils import assert_allclose

SEMI_APERTURE = 20.0
COEFFICIENTS = [0.0, 0.0, 0.0, 1.0e-3, 2.0e-3]


def _mirror(norm_radius, coefficients, aperture=None):
    """Return a mirror that a 10 % wider beam overfills."""
    optic = Optic()
    optic.surfaces.add(index=0, thickness=be.inf)
    optic.surfaces.add(index=1, thickness=100.0, is_stop=True)
    optic.surfaces.add(
        index=2, thickness=-100.0, radius=-400.0, material="mirror", aperture=aperture
    )
    optic.surfaces.add(index=3)
    optic.surfaces[2].geometry = ZernikePolynomialGeometry(
        CoordinateSystem(z=100.0),
        radius=-400.0,
        conic=-1.0,
        coefficients=coefficients,
        zernike_type="standard",
        norm_radius=norm_radius,
    )
    optic.set_aperture("EPD", 2.2 * SEMI_APERTURE)
    optic.fields.set_type("angle")
    optic.fields.add(y=0)
    optic.wavelengths.add(value=0.633, is_primary=True)
    return optic


def _trace(optic):
    return optic.trace(Hx=0, Hy=0, wavelength=0.633, num_rays=11, distribution="line_y")


def test_rays_that_the_aperture_clips_do_not_stop_the_trace(set_test_backend):
    aperture = RadialAperture(r_max=SEMI_APERTURE)
    rays = _trace(_mirror(SEMI_APERTURE, COEFFICIENTS, aperture))

    clipped = be.to_numpy(rays.i) == 0
    assert clipped.tolist() == [True] + [False] * 9 + [True]


def test_rays_inside_are_those_of_the_same_surface_with_a_larger_norm(
    set_test_backend,
):
    # 2 rho^2 - 1 at the radius 20 equals (2 rho^2 - 1) / 1.21 plus a constant
    # at the radius 22, so both surfaces have the same slopes but a piston.
    ratio = 1.1**2
    defocus = 1.0e-3
    piston = defocus * (ratio - 1) * be.to_numpy(be.sqrt(be.array(3.0))).item()
    aperture = RadialAperture(r_max=SEMI_APERTURE)
    small = _trace(_mirror(SEMI_APERTURE, [0, 0, 0, 0, defocus], aperture))
    large = _trace(
        _mirror(1.1 * SEMI_APERTURE, [piston, 0, 0, 0, ratio * defocus], aperture)
    )
    inside = slice(1, -1)
    for name in ("x", "y", "z", "L", "M", "N", "opd", "i"):
        assert_allclose(getattr(small, name)[inside], getattr(large, name)[inside])


@pytest.mark.parametrize("semi_aperture", [None, 1.2 * SEMI_APERTURE])
def test_a_ray_that_is_not_clipped_must_be_in_range(set_test_backend, semi_aperture):
    aperture = None if semi_aperture is None else RadialAperture(r_max=semi_aperture)
    optic = _mirror(SEMI_APERTURE, COEFFICIENTS, aperture)
    with pytest.raises(ValueError, match="Zernike coordinates must be normalized"):
        _trace(optic)
    # The failed trace must not turn off the check of the sag.
    with pytest.raises(ValueError, match="Zernike coordinates must be normalized"):
        optic.surfaces[2].geometry.sag(be.array([25.0]), be.array([0.0]))
