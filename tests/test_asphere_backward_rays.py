"""Aspheres that lie behind the plane on which the rays start.

A stop can sit inside the sag of the next surface. The rays then travel back,
t < 0, to a surface that they cross near its vertex. The lenses are made up.
"""

from __future__ import annotations

import numpy as np
import pytest

import optiland.backend as be
from optiland.coordinate_system import CoordinateSystem
from optiland.geometries import EvenAsphere, PolynomialGeometry
from optiland.optic import Optic
from optiland.rays import RealRays
from tests.utils import assert_allclose


def _rays(y, z, angle):
    """Rays in the y-z plane, in the frame of the surface."""
    n = len(y)
    M, N = np.full(n, np.sin(angle)), np.full(n, np.cos(angle))
    zero, one = np.zeros(n), np.ones(n)
    return RealRays(zero, y, np.full(n, z), zero, M, N, one, 0.55 * one)


def _root(y, z, angle, coefficient, low, high):
    """The crossing of one ray with the asphere of radius 3, by bisection."""

    def residual(t):
        r2 = (y + t * np.sin(angle)) ** 2
        sag = r2 / (3 * (1 + np.sqrt(1 - r2 / 9))) + coefficient * r2**2
        return sag - (z + t * np.cos(angle))

    assert residual(low) * residual(high) < 0
    for _ in range(80):
        middle = (low + high) / 2
        if residual(low) * residual(middle) <= 0:
            high = middle
        else:
            low = middle
    return (low + high) / 2


def _even(coefficient):
    return EvenAsphere(
        CoordinateSystem(), radius=3.0, conic=0.0, coefficients=[0.0, coefficient]
    )


def _polynomial(coefficient):
    """The same surface as an XY polynomial: (x**2 + y**2)**2."""
    terms = np.zeros((5, 5))
    terms[4, 0] = terms[0, 4] = coefficient
    terms[2, 2] = 2 * coefficient
    return PolynomialGeometry(
        CoordinateSystem(), radius=3.0, conic=0.0, coefficients=terms
    )


@pytest.mark.parametrize("build", [_even, _polynomial])
def test_conic_in_front_but_surface_behind(set_test_backend, build):
    # From y = 1.2 to 1.45, the ray crosses the base sphere only in front, near
    # its equator, where the asphere has no crossing.
    y, angle = np.linspace(-1.5, 1.5, 61), np.radians(35.0)
    expected = [_root(value, 0.4, angle, -0.02, -0.5, 0.2) for value in y]
    distance = build(-0.02).distance(_rays(y, 0.4, angle))
    assert_allclose(distance, expected, atol=1e-8)


def test_conic_missed_and_surface_behind(set_test_backend):
    angle = np.radians(20.0)
    distance = _even(-0.03).distance(_rays(np.array([2.3]), 0.4, angle))
    expected = _root(2.3, 0.4, angle, -0.03, -0.4, 0.0)
    assert_allclose(distance, [expected], atol=1e-8)


def test_root_behind_a_ray_in_front_of_the_vertex_plane_is_a_miss(set_test_backend):
    # The ray starts at the rim, in front of the vertex plane but past the
    # surface, and travels away from it.
    geometry = EvenAsphere(
        CoordinateSystem(), radius=-3.0, conic=0.0, coefficients=[0.0, 0.03]
    )
    rays = _rays(np.array([2.9]), -1.0, np.radians(60.0))
    seed = -float(be.to_numpy(rays.z)[0]) / float(be.to_numpy(rays.N)[0])
    assert seed > 0
    assert np.isnan(be.to_numpy(geometry.distance(rays))).all()


def test_stop_inside_the_sag_of_an_asphere(set_test_backend):
    lens = Optic()
    lens.surfaces.add(index=0, thickness=be.inf)
    lens.surfaces.add(index=1, thickness=-0.4, is_stop=True)
    lens.surfaces.add(
        index=2,
        radius=3.0,
        thickness=2.0,
        material="N-BK7",
        surface_type="even_asphere",
        coefficients=[0.0, -0.02],
    )
    lens.surfaces.add(index=3, radius=-6.0, thickness=3.0)
    lens.surfaces.add(index=4)
    lens.set_aperture("EPD", 3.0)
    lens.fields.set_type("angle")
    lens.fields.add(y=0.0)
    lens.fields.add(y=35.0)
    lens.wavelengths.add(0.55, is_primary=True)

    lens.trace(Hx=0, Hy=1, wavelength=0.55, num_rays=6, distribution="hexapolar")
    assert np.isfinite(be.to_numpy(lens.surfaces.y)[1:]).all()


def test_gradient_of_a_ray_that_starts_again():
    torch = pytest.importorskip("torch")
    be.set_backend("torch")
    be.set_precision("float64")
    be.grad_mode.enable()
    try:
        rays = _rays(np.array([0.5, 1.3]), 0.4, np.radians(35.0))
        y = torch.tensor([0.5, 1.3], dtype=torch.float64, requires_grad=True)
        rays.y = y
        (gradient,) = torch.autograd.grad(_even(-0.02).distance(rays).sum(), y)
    finally:
        be.grad_mode.disable()
        be.set_backend("numpy")
    step = 1e-5
    expected = [
        (
            _root(value + step, 0.4, np.radians(35.0), -0.02, -0.5, 0.2)
            - _root(value - step, 0.4, np.radians(35.0), -0.02, -0.5, 0.2)
        )
        / (2 * step)
        for value in (0.5, 1.3)
    ]
    np.testing.assert_allclose(gradient.numpy(), expected, rtol=1e-6)
