"""Base renderer ABCs for NSQ visualization.

Kramer Harrison, 2026
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from optiland.coordinate_system import CoordinateSystem
    from optiland.nonsequential.components.compound import CompoundComponent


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


def _revolved_actor(r: np.ndarray, z: np.ndarray, cs: CoordinateSystem):
    """Revolve a local (r, z) contour about its own axis and place the body.

    Args:
        r: Distances from the local z axis [mm], shape (N,).
        z: Local z coordinates [mm], shape (N,).
        cs: Coordinate system of the component.

    Returns:
        The VTK actor. Its user matrix holds the placement.
    """
    from optiland.visualization.system.utils import (  # noqa: PLC0415
        _place_actor,
        revolve_contour,
    )

    # revolve_contour turns about z, so the placement has to come after it.
    return _place_actor(revolve_contour(np.zeros_like(r), r, z), cs)
