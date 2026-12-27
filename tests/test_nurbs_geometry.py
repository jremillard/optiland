from __future__ import annotations

import numpy as np
import pytest

from optiland import backend as be
from optiland.coordinate_system import CoordinateSystem
from optiland.geometries.nurbs.nurbs_geometry import NurbsGeometry
from optiland.materials.ideal import IdealMaterial
from optiland.optic.optic import Optic
from optiland.optimization import OptimizationProblem
from tests.utils import assert_allclose


def test_nurbs_geometry_init(set_test_backend):
    cs = CoordinateSystem()
    geo = NurbsGeometry(
        cs, nurbs_norm_x=20, nurbs_norm_y=20, n_points_u=10, n_points_v=10
    )
    geo.fit_surface()
    assert geo is not None


def test_nurbs_geometry_sag(set_test_backend):
    cs = CoordinateSystem()
    geo = NurbsGeometry(
        cs,
        radius=100,
        conic=-1,
        nurbs_norm_x=20,
        nurbs_norm_y=20,
        n_points_u=10,
        n_points_v=10,
    )
    geo.fit_surface()
    sag = geo.sag(
        x=be.asarray([0, 10], dtype=be.float64), y=be.asarray([0, 0], dtype=be.float64)
    )
    assert_allclose(sag[0], 0.0, atol=1e-4)
    assert_allclose(sag[1], 0.5, atol=1e-4)


class MockRays:
    def __init__(self, x, y):
        self.x = x
        self.y = y


def test_nurbs_geometry_normal(set_test_backend):
    cs = CoordinateSystem()
    geo = NurbsGeometry(
        cs,
        radius=100,
        conic=-1,
        nurbs_norm_x=20,
        nurbs_norm_y=20,
        n_points_u=10,
        n_points_v=10,
    )
    geo.fit_surface()
    rays = MockRays(
        x=be.asarray([0], dtype=be.float64), y=be.asarray([0], dtype=be.float64)
    )
    nx, ny, nz = geo.surface_normal(rays)
    assert_allclose(nx, 0.0, atol=1e-4)
    assert_allclose(ny, 0.0, atol=1e-4)
    assert_allclose(nz, 1.0, atol=1e-4)


def test_nurbs_get_value(set_test_backend):
    cs = CoordinateSystem()
    geo = NurbsGeometry(
        cs,
        radius=100,
        conic=-1,
        nurbs_norm_x=20,
        nurbs_norm_y=20,
        n_points_u=10,
        n_points_v=10,
    )
    geo.fit_surface()
    # Test a point that should be on the surface
    val = geo.get_value(
        u=be.asarray([0.5], dtype=be.float64), v=be.asarray([0.5], dtype=be.float64)
    )
    assert val.shape == (3, 1)


def test_nurbs_get_derivative(set_test_backend):
    cs = CoordinateSystem()
    geo = NurbsGeometry(
        cs,
        radius=100,
        conic=-1,
        nurbs_norm_x=20,
        nurbs_norm_y=20,
        n_points_u=10,
        n_points_v=10,
    )
    geo.fit_surface()
    # Test derivative at a point
    derivative = geo.get_derivative(
        u=be.asarray([0.5], dtype=be.float64),
        v=be.asarray([0.5], dtype=be.float64),
        order_u=1,
        order_v=0,
    )
    assert derivative.shape == (3, 1)


class MockRaysDistance:
    def __init__(self, x, y, z, L, M, N):
        self.x = x
        self.y = y
        self.z = z
        self.L = L
        self.M = M
        self.N = N


def test_nurbs_distance(set_test_backend):
    cs = CoordinateSystem()
    geo = NurbsGeometry(
        cs,
        radius=100,
        conic=-1,
        nurbs_norm_x=20,
        nurbs_norm_y=20,
        n_points_u=10,
        n_points_v=10,
    )
    geo.fit_surface()
    # Test distance to a ray
    rays = MockRaysDistance(
        x=be.asarray([0.0], dtype=be.float64),
        y=be.asarray([0.0], dtype=be.float64),
        z=be.asarray([-10.0], dtype=be.float64),
        L=be.asarray([0.0], dtype=be.float64),
        M=be.asarray([0.0], dtype=be.float64),
        N=be.asarray([1.0], dtype=be.float64),
    )
    distance = geo.distance(rays)
    assert_allclose(distance, 10, atol=1e-4)


@pytest.mark.parametrize(
    "given, surface_type, missing",
    [
        ("", "Bezier", ""),
        ("W", "R-Bezier", ""),
        ("pq", "B-Spline", ""),
        ("pqUV", "B-Spline", ""),
        ("UV", "B-Spline", "p q"),
        ("Wpq", "NURBS", ""),
        ("WpqUV", "NURBS", "P_size_u P_size_v"),
        ("pqU", "NURBS", "W V P_size_u P_size_v"),
        ("WpqV", "NURBS", "U P_size_u P_size_v"),
    ],
)
def test_constructor_defaults(set_test_backend, given, surface_type, missing):
    """Each combination of arguments keeps its type and its unset attributes."""
    knots = be.array([0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0])
    arguments = {
        "W": ("weights", 2.0 * be.ones((4, 4))),
        "p": ("u_degree", 2),
        "q": ("v_degree", 2),
        "U": ("u_knots", knots),
        "V": ("v_knots", knots),
    }
    kwargs = dict(arguments[name] for name in given)
    geometry = NurbsGeometry(
        CoordinateSystem(), control_points=be.ones((3, 4, 4)), **kwargs
    )

    assert geometry.surface_type == surface_type
    names = ("W", "p", "q", "U", "V", "P_size_u", "P_size_v")
    unset = {name for name in names if getattr(geometry, name, None) is None}
    assert unset == set(missing.split())
    if "p" not in given and "U" not in given:
        assert (geometry.p, geometry.q) == (3, 3)
    elif "U" not in given and "V" not in given:
        assert_allclose(geometry.U, knots)
        assert_allclose(geometry.V, knots)
    if geometry.W is not None:
        assert_allclose(geometry.W, (2.0 if "W" in given else 1.0) * be.ones((4, 4)))


def _two_nurbs_lens(net, weights):
    """A lens with two NURBS surfaces made from the same arrays."""
    lens = Optic()
    lens.surfaces.add(index=0, thickness=be.inf)
    for index, material in ((1, IdealMaterial(n=1.5)), (2, "air")):
        lens.surfaces.add(
            index=index,
            surface_type="nurbs",
            control_points=net,
            weights=weights,
            thickness=5.0,
            material=material,
            is_stop=index == 1,
        )
    lens.surfaces.add(index=3)
    lens.set_aperture("EPD", 10.0)
    lens.fields.set_type("angle")
    lens.fields.add(y=0)
    lens.wavelengths.add(0.55, is_primary=True)
    return lens


def _bowl_net():
    x, y = np.meshgrid(*[np.linspace(-8.0, 8.0, 4)] * 2, indexing="ij")
    return np.stack([x, y, (x**2 + y**2) / 100.0])


def _sag(lens, index):
    geometry = lens.surfaces[index].geometry
    return geometry.sag(be.array([3.0]), be.array([2.0]))


@pytest.mark.parametrize("requires_grad", [False, True])
def test_flip_of_two_nurbs_made_from_one_net(set_test_backend, requires_grad):
    if requires_grad and be.get_backend() != "torch":
        pytest.skip("NumPy arrays carry no gradient")
    net = be.array(_bowl_net())
    if requires_grad:
        net = net.detach().clone().requires_grad_(True)
    lens = _two_nurbs_lens(net, be.ones((4, 4)))
    before = _sag(lens, 1)
    assert abs(be.to_numpy(before).item()) > 0.1

    lens.updater.flip()

    assert_allclose(_sag(lens, 1), -before)
    assert_allclose(_sag(lens, 2), -before)
    assert_allclose(net, _bowl_net())


@pytest.mark.parametrize(
    "name, index", [("nurbs_control_point", (2, 1, 1)), ("nurbs_weight", (1, 1))]
)
def test_variable_of_one_nurbs_leaves_the_other_alone(set_test_backend, name, index):
    net, weights = be.array(_bowl_net()), be.ones((4, 4))
    lens = _two_nurbs_lens(net, weights)
    before = _sag(lens, 2)
    problem = OptimizationProblem()
    problem.add_variable(lens, name, surface_number=1, coeff_index=index)
    problem.variables[0].update(5.0)

    assert np.abs(be.to_numpy(_sag(lens, 1) - before)).item() > 1e-3
    assert_allclose(_sag(lens, 2), before)
    assert_allclose(net, _bowl_net())
    assert_allclose(weights, np.ones((4, 4)))


def test_nurbs_follows_a_net_that_requires_a_gradient(set_test_backend):
    """An optimizer that steps the caller's tensor in place moves the surface."""
    if be.get_backend() != "torch":
        pytest.skip("NumPy arrays carry no gradient")
    net = be.array(_bowl_net()).detach().clone().requires_grad_(True)
    geometry = NurbsGeometry(CoordinateSystem(), control_points=net)
    x, y = be.array([3.0]), be.array([2.0])
    before = be.to_numpy(geometry.sag(x, y))
    geometry.sag(x, y).sum().backward()
    assert net.grad is not None
    net.data[2] += 0.25
    assert_allclose(geometry.sag(x, y), before + 0.25)
