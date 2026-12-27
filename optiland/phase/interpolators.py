"""
Backend-agnostic 2D grid interpolation with NumPy (spline) and Torch (bilinear).

Gustavo Vasconcelos, 2026
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from optiland import backend as be

if TYPE_CHECKING:
    from collections.abc import Callable

try:
    from scipy.interpolate import RectBivariateSpline
except Exception:
    RectBivariateSpline = None


def _pad_axis(nodes: be.Array, values: be.Array) -> tuple[be.Array, be.Array]:
    """Add a row of zeros one cell outside each end of an axis.

    The height so falls to zero within one cell outside the grid.

    Args:
        nodes: The node coordinates of axis 0, in ascending or descending order.
        values: The grid values, with the axis of the nodes first.

    Returns:
        The coordinates in ascending order and the values that belong to them.
    """
    if nodes[0] > nodes[-1]:
        nodes, values = be.flip(nodes), be.flip(values)
    before = 2 * nodes[:1] - nodes[1:2]
    after = 2 * nodes[-1:] - nodes[-2:-1]
    zeros = be.zeros_like(values[:1])
    return (
        be.concatenate([before, nodes, after]),
        be.concatenate([zeros, values, zeros]),
    )


def _locate(nodes: be.Array, points: be.Array) -> tuple[be.Array, be.Array]:
    """Find the cell of each point and the position in that cell.

    Args:
        nodes: The node coordinates in ascending order.
        points: The coordinates to look up.

    Returns:
        The index of the lower node, and the fraction of the way to the next one.
    """
    index = be.searchsorted(nodes, points, side="right") - 1
    index = be.clip(index, 0, len(nodes) - 2)
    low, high = nodes[index], nodes[index + 1]
    return index, be.clip((points - low) / (high - low), 0.0, 1.0)


class GridInterpolator:
    """Backend-agnostic interpolator for a 2D grid.

    Provides:
      - height(x, y) -> values sampled from the grid
      - gradient(x, y) -> tuple(dx, dy) of partial derivatives

    x_coords and y_coords are 1D arrays describing the grid axis ordering:
    grid should have shape (len(y_coords), len(x_coords)). The coordinates may be
    unevenly spaced.
    """

    def __init__(self, x_coords: be.Array, y_coords: be.Array, grid: be.Array):
        self.backend = be.get_backend()
        self.x_coords = x_coords
        self.y_coords = y_coords
        self.grid = grid

        setup = {"numpy": self._setup_numpy, "torch": self._setup_torch}.get(
            self.backend
        )
        if setup is None:
            raise ValueError(f"Unsupported backend: {self.backend}")

        setup()

    def _setup_numpy(self) -> None:
        if RectBivariateSpline is None:
            raise ImportError("scipy is required for numpy interpolator")

        x_np = be.to_numpy(self.x_coords)
        y_np = be.to_numpy(self.y_coords)
        grid_np = be.to_numpy(self.grid)
        self._spline = RectBivariateSpline(y_np, x_np, grid_np)

        def height_fn(x: be.Array, y: be.Array) -> be.Array:
            out = self._spline.ev(be.to_numpy(y), be.to_numpy(x))
            return be.array(out)

        def grad_fn(x: be.Array, y: be.Array) -> tuple[be.Array, be.Array]:
            x_np = be.to_numpy(x)
            y_np = be.to_numpy(y)
            dh_dx = self._spline.ev(y_np, x_np, dy=1)
            dh_dy = self._spline.ev(y_np, x_np, dx=1)
            return be.array(dh_dx), be.array(dh_dy)

        self._height_fn: Callable[[be.Array, be.Array], be.Array] = height_fn
        self._grad_fn: Callable[[be.Array, be.Array], tuple[be.Array, be.Array]] = (
            grad_fn
        )

    def _setup_torch(self) -> None:
        grid = self.grid.reshape(self.grid.shape[-2:])
        x_nodes, columns = _pad_axis(self.x_coords, grid.T)
        y_nodes, padded = _pad_axis(self.y_coords, columns.T)

        def height_fn(x: be.Array, y: be.Array) -> be.Array:
            i, tx = _locate(x_nodes, x)
            j, ty = _locate(y_nodes, y)
            lower = padded[j, i] * (1 - tx) + padded[j, i + 1] * tx
            upper = padded[j + 1, i] * (1 - tx) + padded[j + 1, i + 1] * tx
            return lower * (1 - ty) + upper * ty

        def grad_fn(x: be.Array, y: be.Array):
            x = be.array(x)
            y = be.array(y)

            x_req = x.detach().clone().requires_grad_(True)
            y_req = y.detach().clone().requires_grad_(True)

            phi = height_fn(x_req, y_req)

            grad_x, grad_y = be.autograd.grad(
                phi,
                (x_req, y_req),
                grad_outputs=be.ones_like(phi),
                create_graph=True,
                retain_graph=True,
            )

            return grad_x, grad_y

        self._height_fn = height_fn
        self._grad_fn = grad_fn

    def height(self, x: be.Array, y: be.Array) -> be.Array:
        return self._height_fn(x, y)

    def vertex_curvature_y(self) -> be.Array:
        """Second derivative of the grid data in y at (0, 0).

        It is the second difference of the three nodes around the vertex, which
        is exact for a quadratic. The interpolant itself has no useful value here
        on every backend: a bilinear surface has zero curvature in each cell.

        Returns:
            The second derivative, 0-d.
        """
        y_nodes = be.to_numpy(self.y_coords)
        if len(y_nodes) < 3:
            return be.array(0.0)
        k = int(abs(y_nodes).argmin())
        k = min(max(k, 1), len(y_nodes) - 2)
        y = self.y_coords[k - 1 : k + 2]
        h = self.height(be.zeros_like(y), y)
        slopes = be.diff(h) / be.diff(y)
        return 2 * (slopes[1] - slopes[0]) / (y[2] - y[0])

    def gradient(self, x: be.Array, y: be.Array) -> tuple[be.Array, be.Array]:
        return self._grad_fn(x, y)
