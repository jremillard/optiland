"""Base renderer ABCs for NSQ visualization.

Kramer Harrison, 2026
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from optiland.coordinate_system import CoordinateSystem
    from optiland.nonsequential.components.compound import CompoundComponent


# Profile of a body around its local z axis. Takes unit vectors across the axis,
# shape (M, 2), and returns the signed distances from the axis, shape (N,), and
# the local z along each vector, shape (N, M) [mm].
Contour = Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]


class ComponentRenderer2D(ABC):
    """Abstract base for 2D compound-component renderers.

    Each concrete subclass knows how to draw one :class:`CompoundComponent`
    type onto a Matplotlib :class:`~matplotlib.axes.Axes`.
    """

    @abstractmethod
    def render(
        self,
        component: CompoundComponent,
        ax: Axes,
        theme=None,
        projection: str = "YZ",
    ) -> None:
        """Draw the component cross-section onto *ax*.

        Args:
            component: The compound component to render.
            ax: Matplotlib axes to draw on.
            theme: Optional theme object (colours, line-width, etc.).
            projection: Projection plane -- ``'YZ'``, ``'XZ'``, or ``'XY'``.
        """


class ComponentRenderer3D(ABC):
    """Abstract base for 3D compound-component renderers (VTK)."""

    @abstractmethod
    def render(
        self,
        component: CompoundComponent,
        renderer,
        theme=None,
    ) -> None:
        """Add VTK actors for *component* to *renderer*.

        Args:
            component: The compound component to render.
            renderer: VTK renderer to add actors to.
            theme: Optional theme object.
        """


def _sweep(contour: Contour, angles: np.ndarray) -> np.ndarray:
    """Points of a contour in several meridional planes, in local coordinates.

    Args:
        contour: Profile of the body.
        angles: Azimuths of the planes [rad], shape (M,). As a profile covers
            both sides of the axis, half a turn covers the body.

    Returns:
        Array of shape (N, M, 3) [mm].
    """
    directions = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    s, z = contour(directions)
    return np.concatenate([s[:, None, None] * directions, z[..., None]], axis=2)


def _swept_actor(contour: Contour, cs: CoordinateSystem):
    """Sweep a contour about its own axis and place the body.

    Args:
        contour: Profile of the body.
        cs: Coordinate system of the component.

    Returns:
        The VTK actor. Its user matrix holds the placement.
    """
    from vtkmodules.util.numpy_support import numpy_to_vtk  # noqa: PLC0415

    from optiland.visualization import _vtk as vtk  # noqa: PLC0415
    from optiland.visualization.system.utils import _place_actor  # noqa: PLC0415

    mesh = _sweep(contour, np.linspace(0.0, np.pi, 129))
    points = vtk.vtkPoints()
    points.SetData(numpy_to_vtk(mesh.reshape(-1, 3), deep=True))
    grid = vtk.vtkStructuredGrid()
    grid.SetDimensions(mesh.shape[1], mesh.shape[0], 1)
    grid.SetPoints(points)
    surface = vtk.vtkStructuredGridGeometryFilter()
    surface.SetInputData(grid)
    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputConnection(surface.GetOutputPort())
    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    return _place_actor(actor, cs)
