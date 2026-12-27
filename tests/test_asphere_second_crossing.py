"""A ray that meets a steep asphere twice stops where it goes in."""

from __future__ import annotations

import numpy as np
import pytest

import optiland.backend as be
from optiland.coordinate_system import CoordinateSystem
from optiland.geometries import EvenAsphere
from optiland.optic import Optic
from optiland.physical_apertures import RadialAperture
from optiland.rays import RealRays

from .utils import assert_allclose

# Surface 11 of Numerical Example 1 of US 8,654,242 B2, the last lens surface of a
# phone lens. Its rim bends back into rays that come from the axis at 30 degrees.
# test_patent_steep_asphere.py traces the whole lens.
RADIUS, CONIC = 2.216, -13.055
COEFFICIENTS = [
    0.0,
    -0.020428,
    0.0033677,
    -0.00078814,
    0.00011238,
    -9.0963e-06,
    3.1728e-07,
]
SLOPE = 0.500302
START = -1.3249
HEIGHTS = np.array([2.0, 2.2, 2.3, 2.4])


def _asphere():
    return EvenAsphere(CoordinateSystem(), RADIUS, CONIC, coefficients=COEFFICIENTS)


def _rays(heights=HEIGHTS, reverse=False):
    """Rays at 30 degrees that start inside the lens, or their mirror image."""
    n = len(heights)
    sign = -1.0 if reverse else 1.0
    N = sign * np.sqrt(1 - SLOPE**2)
    columns = (0.0, heights, sign * START, 0.0, SLOPE, N, 1.0, 0.5876)
    return RealRays(*(np.broadcast_to(c, n).astype(float) for c in columns))


def _crossings(height):
    """All crossings in front of a ray, from a dense scan of the sag."""
    t = np.linspace(0.0, 4.0, 40001)
    y = be.array(height + SLOPE * t)
    gap = be.to_numpy(_asphere().sag(be.zeros_like(y), y)) - START
    gap = gap - np.sqrt(1 - SLOPE**2) * t
    return t[np.flatnonzero(np.diff(np.sign(gap)))]


def _optic(aperture=None):
    optic = Optic()
    optic.surfaces.add(index=0, thickness=10.0)
    optic.surfaces.add(index=1, thickness=1.5, is_stop=True)
    optic.surfaces.add(
        index=2,
        thickness=4.0,
        surface_type="even_asphere",
        radius=RADIUS,
        conic=CONIC,
        coefficients=COEFFICIENTS,
        material="mirror",
        aperture=aperture,
    )
    optic.surfaces.add(index=3)
    return optic


def test_ray_stops_at_its_first_crossing(set_test_backend):
    first = [_crossings(height)[0] for height in HEIGHTS]
    assert all(len(_crossings(height)) == 2 for height in HEIGHTS)

    assert_allclose(_asphere().distance(_rays()), first, atol=2e-4)


def test_mirror_image_has_the_same_distances(set_test_backend):
    mirrored = EvenAsphere(
        CoordinateSystem(), -RADIUS, CONIC, coefficients=[-c for c in COEFFICIENTS]
    )
    expected = _asphere().distance(_rays())
    assert_allclose(mirrored.distance(_rays(reverse=True)), expected)


@pytest.mark.parametrize("r_min, sign", [(None, -1), (3.6, 1)])
def test_ray_that_starts_between_the_crossings(set_test_backend, r_min, sign):
    # The ray is past the surface and its vertex, as from a stop inside a lens, so
    # it went in at the crossing behind. Only an aperture around the other crossing,
    # as of a mirror, says that it comes out there.
    rays = _rays(np.array([2.3]))
    first, second = _crossings(2.3)
    middle = (first + second) / 2
    rays.y = rays.y + middle * rays.M
    rays.z = rays.z + middle * rays.N
    aperture = None if r_min is None else RadialAperture(r_max=5.0, r_min=r_min)
    distance = _asphere().distance(rays, aperture=aperture)
    assert_allclose(distance, [sign * (second - first) / 2], atol=2e-4)


@pytest.mark.parametrize("bounds, index", [((0.0, 5.0), 0), ((3.5, 5.0), 1)])
def test_aperture_decides_between_the_crossings(set_test_backend, bounds, index):
    r_min, r_max = bounds
    aperture = RadialAperture(r_max=r_max, r_min=r_min)
    distance = _asphere().distance(_rays(np.array([2.3])), aperture=aperture)
    assert_allclose(distance, [_crossings(2.3)[index]], atol=2e-4)


@pytest.mark.parametrize("r_max", [None, 5.0])
def test_trace_through_a_lens_finds_the_first_crossing(set_test_backend, r_max):
    # On NumPy, the compiled trace runs first and must hand these rays over.
    optic = _optic(None if r_max is None else RadialAperture(r_max=r_max))
    rays = _rays()
    rays.z = rays.z + 1.5
    optic.surfaces.trace(rays)
    expected = HEIGHTS + SLOPE * np.array([_crossings(h)[0] for h in HEIGHTS])
    assert_allclose(optic.surfaces.y[2], expected, atol=2e-4)


def test_gradient_is_that_of_the_first_crossing(set_test_backend):
    if be.get_backend() != "torch":
        pytest.skip("needs autograd")
    import torch

    with be.grad_mode.temporary_enable():
        surface = _asphere()
        surface.radius = torch.tensor(RADIUS, dtype=torch.float64, requires_grad=True)
        rays = _rays(np.array([2.3]))
        surface.distance(rays).sum().backward()
        gradient = surface.radius.grad
    step = 1e-4
    values = []
    for change in (step, -step):
        changed = _asphere()
        changed.radius = be.array(RADIUS + change)
        values.append(float(changed.distance(rays).detach()[0]))
    assert float(gradient) == pytest.approx(
        (values[0] - values[1]) / (2 * step), rel=0.02
    )


class _LimitedAsphere(EvenAsphere):
    """An asphere whose sag raises near the axis, as others do off their domain."""

    def sag(self, x=0, y=0):
        if bool(be.any(y < 3.2)):
            raise ValueError("off the domain")
        return super().sag(x, y)


def test_search_off_the_domain_of_the_sag_keeps_the_ray(set_test_backend):
    surface = _LimitedAsphere(
        CoordinateSystem(), RADIUS, CONIC, coefficients=COEFFICIENTS
    )
    distance = surface.distance(_rays(np.array([2.3])))
    assert_allclose(distance, [_crossings(2.3)[1]], atol=2e-4)
