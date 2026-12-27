from __future__ import annotations

import numpy as np
import pytest

import optiland.backend as be
from optiland import optic
from optiland.geometries import (
    BiconicGeometry,
    EvenAsphere,
    ForbesQ2dGeometry,
    ForbesQNormalSlopeGeometry,
    NurbsGeometry,
    Plane,
    PlaneGrating,
    StandardGeometry,
    StandardGratingGeometry,
)
from optiland.physical_apertures import RadialAperture

from .utils import assert_allclose


def test_scale_standard():
    lens = optic.Optic()
    lens.surfaces.add(index=0, radius=10, thickness=5, material="Air")
    lens.surfaces.add(index=1)  # Add a second surface so first one is not "last"
    lens.updater.scale_system(2.0)

    surface = lens.surfaces[0]
    assert isinstance(surface.geometry, StandardGeometry)
    assert surface.geometry.radius == 20
    assert surface.thickness == 10


def test_scale_keeps_ray_directions_through_decentered_surfaces(set_test_backend):
    """Every length grows by the factor, so no ray direction changes."""
    lens = optic.Optic()
    lens.surfaces.add(index=0, thickness=be.inf)
    lens.surfaces.add(index=1, thickness=10, is_stop=True)
    pose = {"dx": 0.5, "dy": 1.0, "rx": 0.03}
    lens.surfaces.add(index=2, radius=50, thickness=5, material="N-BK7", **pose)
    lens.surfaces.add(index=3, radius=-40, thickness=60, **pose)
    lens.surfaces.add(index=4, dy=-2.0)
    lens.set_aperture("EPD", 5)
    lens.fields.set_type("angle")
    lens.fields.add(y=0)
    lens.fields.add(y=3)
    lens.wavelengths.add(0.55, is_primary=True)

    def trace():
        rays = lens.trace_generic(0.0, 1.0, 0.6, -0.8, 0.55)
        points = [be.copy(getattr(lens.surfaces, name)) for name in ("x", "y")]
        return points, [be.copy(c) for c in (rays.L, rays.M, rays.N)]

    points, directions = trace()
    lens.updater.scale_system(2.0)
    scaled_points, scaled_directions = trace()

    for before, after in zip(points, scaled_points, strict=True):
        # The object is at infinity: its rays start at an arbitrary plane.
        assert_allclose(after[1:], 2.0 * before[1:])
    for before, after in zip(directions, scaled_directions, strict=True):
        assert_allclose(after, before)

    cs = lens.surfaces[2].geometry.cs
    assert_allclose(be.stack([cs.x, cs.y, cs.z]), be.array([1.0, 2.0, 20.0]))
    assert_allclose(cs.rx, 0.03)
    assert_allclose(lens.surfaces[4].geometry.cs.y, -4.0)


def test_scale_even_asphere():
    lens = optic.Optic()
    # C1 (r^4) -> index 0. C2 (r^6) -> index 1.
    coeffs = [1e-3, 1e-5]
    lens.surfaces.add(
        index=0,
        radius=10,
        thickness=2,
        surface_type="even_asphere",
        coefficients=coeffs,
    )
    lens.updater.scale_system(2.0)

    surface = lens.surfaces[0]
    assert isinstance(surface.geometry, EvenAsphere)
    assert surface.geometry.radius == 20

    s = 2.0
    expected_c0 = coeffs[0] * s ** (1 - 2 * (0 + 1))
    expected_c1 = coeffs[1] * s ** (1 - 2 * (1 + 1))

    assert np.isclose(surface.geometry.coefficients[0], expected_c0)
    assert np.isclose(surface.geometry.coefficients[1], expected_c1)


def test_scale_odd_asphere():
    lens = optic.Optic()
    # odd asphere: z = ... + sum(Ci * r^(i+1))
    # i=0 -> r^1.
    coeffs = [1e-2, 1e-4]
    lens.surfaces.add(
        index=0, radius=10, surface_type="odd_asphere", coefficients=coeffs
    )
    lens.updater.scale_system(2.0)

    surface = lens.surfaces[0]
    s = 2.0
    expected_c0 = coeffs[0] * s ** (1 - (0 + 1))
    expected_c1 = coeffs[1] * s ** (1 - (1 + 1))

    assert np.isclose(surface.geometry.coefficients[0], expected_c0)
    assert np.isclose(surface.geometry.coefficients[1], expected_c1)


def test_scale_polynomial():
    lens = optic.Optic()
    # Cij * x^i * y^j
    # i=1, j=1 -> xy. s^(1-(1+1)) = s^-1.
    coeffs = [[0, 0], [0, 1e-3]]  # C11
    lens.surfaces.add(
        index=0, radius=10, surface_type="polynomial", coefficients=coeffs
    )
    lens.updater.scale_system(2.0)

    surface = lens.surfaces[0]
    s = 2.0
    # coeffs[1][1] is x^1 y^1
    expected = 1e-3 * s ** (1 - (1 + 1))
    assert np.isclose(surface.geometry.coefficients[1][1], expected)


def test_scale_chebyshev():
    lens = optic.Optic()
    coeffs = [[0, 0], [0, 1e-3]]
    lens.surfaces.add(
        index=0,
        radius=10,
        surface_type="chebyshev",
        coefficients=coeffs,
        norm_x=1.0,
        norm_y=1.0,
    )
    lens.updater.scale_system(2.0)

    surface = lens.surfaces[0]
    s = 2.0

    assert surface.geometry.norm_x == 2.0
    assert surface.geometry.norm_y == 2.0
    # Chebyshev coeffs scale linearly with s if norms are scaled
    assert surface.geometry.coefficients[1][1] == 1e-3 * s


def test_scale_zernike():
    lens = optic.Optic()
    coeffs = [0, 1e-3, 1e-4]
    lens.surfaces.add(
        index=0, radius=10, surface_type="zernike", coefficients=coeffs, norm_radius=1.0
    )
    lens.updater.scale_system(2.0)

    surface = lens.surfaces[0]
    s = 2.0

    assert surface.geometry.norm_radius == 2.0
    assert np.allclose(surface.geometry.coefficients, np.array(coeffs) * s)


def test_scale_biconic():
    lens = optic.Optic()
    lens.surfaces.add(
        index=0, radius_x=10, surface_type="biconic", radius_y=10, conic_x=0, conic_y=0
    )  # using defaults
    lens.updater.scale_system(2.0)

    surface = lens.surfaces[0]
    assert isinstance(surface.geometry, BiconicGeometry)
    assert surface.geometry.Rx == 20
    assert surface.geometry.Ry == 20


def test_scale_toroidal():
    lens = optic.Optic()
    coeffs = [1e-3]
    lens.surfaces.add(
        index=0,
        radius_x=10,
        surface_type="toroidal",
        radius_y=5,
        toroidal_coeffs_poly_y=coeffs,
    )
    lens.updater.scale_system(2.0)

    surface = lens.surfaces[0]
    s = 2.0

    assert surface.geometry.R_rot == 20
    assert surface.geometry.R_yz == 10

    # Coeffs scaling: y^(2(i+1)). i=0 -> y^2.
    # s^(1 - 2) = s^-1.
    expected = coeffs[0] * s ** (1 - 2 * (1))
    assert np.isclose(surface.geometry.coeffs_poly_y[0], expected)


def _relay(field_type):
    """A lens with a finite object and one off-axis field in x and y."""
    lens = optic.Optic()
    lens.surfaces.add(index=0, thickness=100.0)
    lens.surfaces.add(index=1, radius=50, thickness=5, material="N-BK7", is_stop=True)
    lens.surfaces.add(index=2, radius=-40, thickness=60)
    lens.surfaces.add(index=3)
    lens.set_aperture("EPD", 5)
    lens.fields.set_type(field_type)
    lens.fields.add(y=0)
    lens.fields.add(y=4, x=3, vx=0.1, vy=0.2, weight=0.5)
    lens.wavelengths.add(0.55, is_primary=True)
    return lens


@pytest.mark.parametrize(
    "field_type", ["object_height", "paraxial_image_height", "real_image_height"]
)
def test_scale_field_heights(set_test_backend, field_type):
    """The scaled lens sees the scaled object, so no ray direction changes."""
    lens = _relay(field_type)
    before = lens.trace_generic(0.6, 0.8, 0.5, -0.5, 0.55)
    lens.updater.scale_system(2.0)
    after = lens.trace_generic(0.6, 0.8, 0.5, -0.5, 0.55)

    for name in ("L", "M", "N"):
        assert_allclose(getattr(after, name), getattr(before, name))
    for name in ("x", "y"):
        assert_allclose(getattr(after, name), 2.0 * getattr(before, name))
    assert lens.fields[1].to_dict() == {
        "x": 6.0,
        "y": 8.0,
        "vx": 0.1,
        "vy": 0.2,
        "weight": 0.5,
    }


def test_scale_keeps_field_angles(set_test_backend):
    lens = _relay("angle")
    before = lens.trace_generic(0.6, 0.8, 0.5, -0.5, 0.55)
    lens.updater.scale_system(2.0)
    after = lens.trace_generic(0.6, 0.8, 0.5, -0.5, 0.55)

    assert (lens.fields[1].x, lens.fields[1].y) == (3, 4)
    assert_allclose(after.M, before.M)
    assert_allclose(after.y, 2.0 * before.y)


def test_scale_plane():
    lens = optic.Optic()
    lens.surfaces.add(index=0, radius=np.inf, thickness=5)
    lens.surfaces.add(index=1)
    lens.updater.scale_system(2.0)

    surface = lens.surfaces[0]
    assert isinstance(surface.geometry, Plane)
    assert np.isinf(surface.geometry.radius)
    assert surface.thickness == 10


def test_scale_aperture_shared_by_two_surfaces(set_test_backend):
    """Each surface clips at twice the radius, so the same rays pass."""
    stop = RadialAperture(4)
    lens = optic.Optic()
    lens.surfaces.add(index=0, thickness=be.inf)
    lens.surfaces.add(
        index=1, radius=50, thickness=6, material="N-BK7", is_stop=True, aperture=stop
    )
    lens.surfaces.add(index=2, radius=-80, thickness=60, aperture=stop)
    lens.surfaces.add(index=3)
    lens.set_aperture("EPD", 10)
    lens.fields.set_type("angle")
    lens.fields.add(y=0)
    lens.wavelengths.add(0.55, is_primary=True)

    def passed():
        rays = lens.trace(0, 0, 0.55, 16, "uniform")
        return be.to_numpy(rays.i) > 0

    before = passed()
    assert 0 < before.sum() < before.size
    lens.updater.scale_system(2.0)

    assert lens.surfaces[1].aperture.r_max == 8
    assert lens.surfaces[2].aperture.r_max == 8
    assert np.array_equal(passed(), before)


def test_scale_plane_grating():
    lens = optic.Optic()
    # PlaneGrating
    lens.surfaces.add(
        index=0,
        radius=np.inf,
        surface_type="grating",
        grating_order=1,
        grating_period=1.0,
        groove_orientation_angle=0.0,
    )
    lens.updater.scale_system(2.0)

    surface = lens.surfaces[0]
    assert isinstance(surface.geometry, PlaneGrating)
    assert surface.geometry.grating_period == 2.0


def test_scale_standard_grating():
    lens = optic.Optic()
    lens.surfaces.add(
        index=0,
        radius=10,
        surface_type="grating",
        grating_order=1,
        grating_period=1.0,
        groove_orientation_angle=0.0,
    )
    lens.updater.scale_system(2.0)

    surface = lens.surfaces[0]
    assert isinstance(surface.geometry, StandardGratingGeometry)
    assert surface.geometry.radius == 20
    assert surface.geometry.grating_period == 2.0


def test_scale_forbes_qbfs():
    lens = optic.Optic()
    # ForbesQbfs
    # terms: {m: val}
    terms = {0: 1e-3, 1: 1e-4}
    # Save original values before scaling (terms dict may be mutated)
    original_terms = {k: v for k, v in terms.items()}
    lens.surfaces.add(
        index=0,
        radius=10,
        surface_type="forbes_qbfs",
        norm_radius=1.0,
        radial_terms=terms,
    )
    lens.updater.scale_system(2.0)

    surface = lens.surfaces[0]
    assert isinstance(surface.geometry, ForbesQNormalSlopeGeometry)
    assert surface.geometry.radius == 20
    assert surface.geometry.norm_radius == 2.0

    # Coefficients scale by s (linear with sag)
    s = 2.0
    assert np.allclose(surface.geometry.radial_terms[0], original_terms[0] * s)
    assert np.allclose(surface.geometry.radial_terms[1], original_terms[1] * s)


def test_scale_forbes_q2d():
    lens = optic.Optic()
    # ForbesQ2d
    # terms: {('a', m, n): val}
    terms = {("a", 0, 0): 1e-3}
    # Save original values before scaling (terms dict may be mutated)
    original_terms = {k: v for k, v in terms.items()}
    lens.surfaces.add(
        index=0,
        radius=10,
        surface_type="forbes_q2d",
        norm_radius=1.0,
        freeform_coeffs=terms,
    )
    lens.updater.scale_system(2.0)

    surface = lens.surfaces[0]
    assert isinstance(surface.geometry, ForbesQ2dGeometry)
    assert surface.geometry.radius == 20
    assert surface.geometry.norm_radius == 2.0

    s = 2.0
    assert np.allclose(
        surface.geometry.freeform_coeffs[("a", 0, 0)], original_terms[("a", 0, 0)] * s
    )


def test_scale_nurbs():
    lens = optic.Optic()
    # Nurbs
    # Simple nurbs with control points.
    # P shape (ndim, n+1, m+1)
    P = np.zeros((3, 5, 5))
    P[0, :, :] = 1.0  # x=1
    P[1, :, :] = 2.0  # y=2
    P[2, :, :] = 3.0  # z=3

    lens.surfaces.add(
        index=0,
        radius=np.inf,
        surface_type="nurbs",
        control_points=P,
        nurbs_norm_x=1.0,
        nurbs_norm_y=1.0,
        nurbs_x_center=0.5,
        nurbs_y_center=0.5,
    )
    lens.updater.scale_system(2.0)

    surface = lens.surfaces[0]
    assert isinstance(surface.geometry, NurbsGeometry)

    s = 2.0
    expected_P = P * s
    assert np.allclose(surface.geometry.P, expected_P)
    assert surface.geometry.nurbs_norm_x == 1.0 * s
    assert surface.geometry.nurbs_norm_y == 1.0 * s
    assert surface.geometry.x_center == 0.5 * s
    assert surface.geometry.y_center == 0.5 * s
