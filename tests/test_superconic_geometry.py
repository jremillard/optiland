"""Tests of SuperconicGeometry against closed forms and an independent solver."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.optimize import brentq

import optiland.backend as be
from optiland import geometries
from optiland.coordinate_system import CoordinateSystem
from optiland.materials import IdealMaterial
from optiland.optic import Optic
from optiland.rays import RealRays
from optiland.wavefront import OPD

from .utils import assert_allclose

COEFFICIENTS = [2e-5, -3e-6, -4e-8, 6e-9]


def _superconic(radius=20.0, conic=-0.4, coefficients=COEFFICIENTS):
    return geometries.SuperconicGeometry(
        CoordinateSystem(), radius, conic, coefficients=list(coefficients)
    )


def _implicit(z, r2, radius, k, coefficients):
    """The defining equation, written out term by term."""
    q = r2 + z * z
    b = 1 + sum(v * q ** (i + 1) for i, v in enumerate(coefficients[0::2]))
    c = 1 / radius + sum(v * q ** (i + 1) for i, v in enumerate(coefficients[1::2]))
    return k * z * z / radius - 2 * b * z + c * q


def _oval(n1, n2, d, p):
    """Superconic parameters of the Cartesian oval from z = -d to z = p.

    They follow from squaring n1 |PA| + n2 |PB| = n1 d + n2 p twice.
    """
    alpha, beta = n1**2 - n2**2, n1**2 * d + n2**2 * p
    path = n1 * d + n2 * p
    scale = 1 / (4 * n1 * n2 * path * d * p * (n1 - n2))
    curvature = (n1 / d + n2 / p) / (n2 - n1)
    conic = 4 * beta**2 * scale / curvature
    return 1 / curvature, conic, [-2 * alpha * beta * scale, alpha**2 * scale]


def _imaging_system(radius, conic, coefficients, d, p, index, na):
    lens = Optic()
    lens.surfaces.add(index=0, thickness=d)
    lens.surfaces.add(
        index=1,
        surface_type="superconic",
        radius=radius,
        conic=conic,
        coefficients=coefficients,
        thickness=p,
        material=IdealMaterial(n=index),
        is_stop=True,
    )
    lens.surfaces.add(index=2, material=IdealMaterial(n=index))
    lens.set_aperture("objectNA", na)
    lens.fields.set_type("object_height")
    lens.fields.add(y=0)
    lens.wavelengths.add(0.55, is_primary=True)
    return lens


@pytest.mark.parametrize("conic", [-2.0, -1.0, -0.3, 0.0, 0.5])
def test_without_coefficients_it_is_the_conic(set_test_backend, conic):
    x, y = be.linspace(-9.0, 9.0, 31), be.linspace(-5.0, 6.0, 31)
    geometry = _superconic(15.0, conic, [])
    reference = geometries.StandardGeometry(CoordinateSystem(), 15.0, conic)
    assert_allclose(geometry.sag(x, y), reference.sag(x, y), atol=1e-13)
    rays = RealRays(x, y, x * 0 - 5, x * 0 + 0.1, x * 0, x * 0 + 0.99**0.5, 1, 0.5)
    assert_allclose(geometry.distance(rays), reference.distance(rays), atol=1e-9)
    for a, b in zip(
        geometry._surface_normal(x, y), reference._normal_components(x, y), strict=True
    ):
        assert_allclose(a, b, atol=1e-12)


@pytest.mark.parametrize("radius", [20.0, -20.0, 1e30, np.inf])
@pytest.mark.parametrize("n_terms", [1, 2, 3, 4])
def test_sag_matches_bracketed_root(set_test_backend, radius, n_terms):
    coefficients = COEFFICIENTS[:n_terms]
    r = np.linspace(0.0, 9.0, 13)
    bracket = 4.0
    expected = [
        brentq(
            _implicit,
            -bracket,
            bracket,
            args=(ri**2, radius, -0.4, coefficients),
            xtol=1e-14,
        )
        for ri in r
    ]
    geometry = _superconic(radius, -0.4, coefficients)
    sag = geometry.sag(be.array(0.6 * r), be.array(0.8 * r))
    assert_allclose(sag, np.array(expected), atol=1e-12)


def test_normal_matches_difference_quotient(set_test_backend):
    geometry = _superconic()
    x, y, h = be.array([1.0, -4.0, 6.0]), be.array([2.0, 5.0, -3.0]), 1e-4
    dx = (geometry.sag(x + h, y) - geometry.sag(x - h, y)) / (2 * h)
    dy = (geometry.sag(x, y + h) - geometry.sag(x, y - h)) / (2 * h)
    nx, ny, nz = geometry._surface_normal(x, y)
    assert_allclose(-nx / nz, dx, atol=1e-8)
    assert_allclose(-ny / nz, dy, atol=1e-8)


@pytest.mark.parametrize(
    ("n2", "d", "p", "na"), [(1.5, 50.0, 80.0, 0.3), (1.8, 30.0, 40.0, 0.2)]
)
def test_cartesian_oval_images_a_point_perfectly(set_test_backend, n2, d, p, na):
    """A Cartesian oval is a superconic, and has no spherical aberration at all."""
    radius, conic, coefficients = _oval(1.0, n2, d, p)
    lens = _imaging_system(radius, conic, coefficients, d, p, n2, na)
    rays = lens.trace(Hx=0, Hy=0, wavelength=0.55, num_rays=16)
    assert be.all(be.isfinite(rays.y))
    # The conic alone misses by much more, so the coefficients matter.
    base = _imaging_system(radius, conic, [], d, p, n2, na)
    base_rays = base.trace(Hx=0, Hy=0, wavelength=0.55, num_rays=16)
    assert np.nanmax(np.abs(be.to_numpy(base_rays.y))) > 1e-1
    assert_allclose(rays.x, 0 * rays.x, atol=1e-8)
    assert_allclose(rays.y, 0 * rays.y, atol=1e-8)
    wavefront = OPD(lens, (0, 0), 0.55).get_data((0, 0), 0.55).opd
    assert_allclose(wavefront, 0 * wavefront, atol=1e-5)


def test_third_order_spherical_aberration_of_an_oval_is_zero(set_test_backend):
    radius, conic, coefficients = _oval(1.0, 1.5, 50.0, 80.0)
    lens = _imaging_system(radius, conic, coefficients, 50.0, 80.0, 1.5, 0.1)
    base = _imaging_system(radius, conic, [], 50.0, 80.0, 1.5, 0.1)
    corrected = be.to_numpy(lens.aberrations.TSC())
    uncorrected = be.to_numpy(base.aberrations.TSC())
    assert np.max(np.abs(uncorrected)) > 1e-3
    assert np.max(np.abs(corrected)) < 1e-12


def test_sag_is_nan_where_the_surface_does_not_exist(set_test_backend):
    assert np.isnan(be.to_numpy(_superconic(10.0, 0.0, []).sag(be.array([11.0]), 0.0)))


def test_flip_and_scale(set_test_backend):
    r = be.linspace(0.0, 8.0, 9)
    geometry = _superconic()
    sag = geometry.sag(r, 0 * r)
    geometry.flip()
    assert_allclose(geometry.sag(r, 0 * r), -sag, atol=1e-13)
    geometry.flip()
    geometry.scale(2.5)
    assert_allclose(geometry.sag(2.5 * r, 0 * r), 2.5 * sag, atol=1e-12)


def test_to_dict_round_trip(set_test_backend):
    geometry = _superconic()
    copy = geometries.BaseGeometry.from_dict(geometry.to_dict())
    assert isinstance(copy, geometries.SuperconicGeometry)
    r = be.linspace(0.0, 8.0, 9)
    assert_allclose(copy.sag(r, r), geometry.sag(r, r), atol=0)
    with pytest.raises(ValueError, match="Missing required keys"):
        geometries.SuperconicGeometry.from_dict({"radius": 1.0})


def test_optimizer_finds_the_oval(set_test_backend):
    """b1 and c1 found from the ray heights alone give the stigmatic surface."""
    from optiland.optimization import LeastSquares, OptimizationProblem

    radius, conic, _ = _oval(1.0, 1.5, 50.0, 80.0)
    lens = _imaging_system(radius, conic, [0.0, 0.0], 50.0, 80.0, 1.5, 0.3)
    problem = OptimizationProblem()
    for py in (0.3, 0.6, 0.8, 1.0):
        problem.add_operand(
            "real_y_intercept",
            target=0,
            weight=1,
            input_data={
                "optic": lens,
                "surface_number": -1,
                "Hx": 0,
                "Hy": 0,
                "Px": 0,
                "Py": py,
                "wavelength": 0.55,
            },
        )
    for i in range(2):
        problem.add_variable(lens, "asphere_coeff", surface_number=1, coeff_number=i)
    before = float(be.to_numpy(problem.rss()))
    LeastSquares(problem).optimize(maxiter=200)
    assert float(be.to_numpy(problem.rss())) < 1e-3 * before


def test_torch_gradients_match_difference_quotients():
    torch = pytest.importorskip("torch")
    be.set_backend("torch")
    be.set_precision("float64")
    be.grad_mode.enable()
    try:
        parameters = torch.tensor(
            [20.0, -0.4, *COEFFICIENTS], dtype=torch.float64, requires_grad=True
        )
        scale = [1.0, 1.0, 1e-2, 1e-3, 1e-4, 1e-5]

        def distance(values):
            geometry = _superconic(1.0, 0.0, [])
            geometry.radius, geometry.k = values[0], values[1]
            geometry.coefficients = list(values[2:])
            zero = torch.zeros(3, dtype=torch.float64)
            m = torch.tensor([0.0, 0.1, -0.2], dtype=torch.float64)
            y = torch.tensor([3.0, 6.0, 25.0], dtype=torch.float64)
            rays = RealRays(zero, y, zero - 5, zero, m, (1 - m**2) ** 0.5, 1, 0.5)
            t = geometry.distance(rays)
            rays.x, rays.y, rays.z = zero, y + t * m, -5 + t * rays.N
            _, ny, _ = geometry.surface_normal(rays)
            # The last ray misses the surface. It must not spoil the others.
            return torch.stack([t[:2].sum(), ny[:2].sum()])

        jacobian = torch.autograd.functional.jacobian(distance, parameters)
        for i, step in enumerate(np.array(scale) * 1e-5):
            offset = torch.zeros_like(parameters)
            offset[i] = step
            quotient = (
                distance(parameters + offset) - distance(parameters - offset)
            ) / (2 * step)
            assert_allclose(jacobian[:, i], quotient.detach(), rtol=1e-5, atol=1e-7)
    finally:
        be.set_backend("numpy")
