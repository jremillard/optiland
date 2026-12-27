from __future__ import annotations

import pytest

from optiland import backend as be
from optiland.phase.interpolators import GridInterpolator

from .utils import assert_allclose


@pytest.fixture
def interpolator_data():
    x = be.linspace(-1, 1, 100)
    y = be.linspace(-2, 2, 100)
    grid = be.array([[i**2 + j**3 for i in x] for j in y])
    return x, y, grid


def test_interpolator_height_exact(interpolator_data):
    x, y, grid = interpolator_data
    interp = GridInterpolator(x, y, grid)

    h = interp.height(be.array([x[5]]), be.array([y[7]]))
    assert_allclose(h, be.array([grid[7, 5]]), atol=1e-6)


def test_interpolator_height_interpolated(interpolator_data):
    x, y, grid = interpolator_data
    interp = GridInterpolator(x, y, grid)

    h = interp.height(be.array([0.15]), be.array([-0.33]))
    assert isinstance(h.item(), float)


def test_interpolator_gradient_values(interpolator_data):
    x, y, grid = interpolator_data
    interp = GridInterpolator(x, y, grid)

    px = be.array([0.5])
    py = be.array([1.0])

    dh_dx, dh_dy = interp.gradient(px, py)

    eps = 1e-4

    h_x_plus = interp.height(px + eps, py)
    h_x_minus = interp.height(px - eps, py)
    num_dx = (h_x_plus - h_x_minus) / (2 * eps)

    h_y_plus = interp.height(px, py + eps)
    h_y_minus = interp.height(px, py - eps)
    num_dy = (h_y_plus - h_y_minus) / (2 * eps)

    assert_allclose(dh_dx, num_dx, atol=1e-2)
    assert_allclose(dh_dy, num_dy, atol=1e-2)


def test_interpolator_boundary_values(interpolator_data):
    x, y, grid = interpolator_data
    interp = GridInterpolator(x, y, grid)

    boundary_points = [
        (x[0], y[0]),
        (x[-1], y[-1]),
        (x[0], y[-1]),
        (x[-1], y[0]),
    ]

    for xx, yy in boundary_points:
        h = interp.height(be.array([xx]), be.array([yy]))
        assert isinstance(h.item(), float)


def test_interpolator_gradient_boundary(interpolator_data):
    x, y, grid = interpolator_data
    interp = GridInterpolator(x, y, grid)

    px = be.array([x[0]])
    py = be.array([y[0]])

    dh_dx, dh_dy = interp.gradient(px, py)

    assert dh_dx.shape == (1,)
    assert dh_dy.shape == (1,)


def test_torch_interpolator_gradient_keeps_graph(set_test_backend):
    if be.get_backend() != "torch":
        pytest.skip("Torch-specific autograd test")

    coef = be.array(1.0)
    coef.requires_grad_(True)

    x = be.linspace(-1.0, 1.0, 5)
    y = be.linspace(-1.0, 1.0, 5)
    grid = coef * (y[:, None] ** 2 + x[None, :] ** 2)

    interp = GridInterpolator(x, y, grid)

    px = be.array([0.25])
    py = be.array([0.25])

    dh_dx, dh_dy = interp.gradient(px, py)

    assert dh_dx.requires_grad
    assert dh_dy.requires_grad


def _plane_grid(x_nodes, y_nodes):
    """An interpolator of 3x + y, which every interpolation reproduces exactly."""
    x, y = be.array(x_nodes), be.array(y_nodes)
    return GridInterpolator(x, y, 3 * x[None, :] + y[:, None])


UNEVEN_X = [-5.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 2.0, 3.0, 5.0]
UNEVEN_Y = [-4.0, -1.0, -0.25, 0.0, 2.0, 2.5]


def test_height_and_gradient_on_uneven_coordinates(set_test_backend):
    """The points include grid nodes, where the cells on both sides differ in size."""
    interp = _plane_grid(UNEVEN_X, UNEVEN_Y)
    x = be.array([2.5, -1.2, 0.0, -3.0, 4.9])
    y = be.array([0.7, -3.0, 0.0, -1.0, 2.4])

    assert_allclose(interp.height(x, y), 3 * x + y, atol=1e-6)
    dh_dx, dh_dy = interp.gradient(x, y)
    assert_allclose(dh_dx, 3 * be.ones_like(x), atol=1e-6)
    assert_allclose(dh_dy, be.ones_like(x), atol=1e-6)


def test_height_keeps_the_shape_of_the_points(set_test_backend):
    interp = _plane_grid(UNEVEN_X, UNEVEN_Y)
    x, y = be.array([[2.5, -1.2], [0.3, 1.0]]), be.array([[0.7, -3.0], [1.0, 2.0]])
    assert_allclose(interp.height(x, y), 3 * x + y, atol=1e-6)


def test_torch_even_grid_is_bilinear_and_falls_to_zero_outside(set_test_backend):
    if be.get_backend() != "torch":
        pytest.skip("NumPy uses a spline")
    nodes = be.array([0.0, 1.0, 2.0])
    grid = be.array([[1.0, 2.0, 4.0], [3.0, 5.0, 8.0], [6.0, 7.0, 9.0]])
    interp = GridInterpolator(nodes, nodes, grid)
    # Inside: (2 + 4 + 5 + 8) / 4. Outside: half and all of a cell past the edge.
    x, y = be.array([1.5, 2.5, 3.5]), be.array([0.5, 1.0, 1.0])
    assert_allclose(interp.height(x, y), [4.75, 4.0, 0.0])


def test_torch_accepts_descending_coordinates(set_test_backend):
    if be.get_backend() != "torch":
        pytest.skip("the spline needs ascending coordinates")
    interp = _plane_grid(UNEVEN_X[::-1], UNEVEN_Y[::-1])
    x, y = be.array([2.5, -1.2]), be.array([0.7, -3.0])
    assert_allclose(interp.height(x, y), 3 * x + y, atol=1e-6)
