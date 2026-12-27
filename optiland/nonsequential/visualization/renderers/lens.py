"""2D and 3D renderers for Lens compound components.

Kramer Harrison, 2026
"""

from __future__ import annotations

from itertools import pairwise
from typing import TYPE_CHECKING

import numpy as np

import optiland.backend as be
from optiland.nonsequential._utils import as_float
from optiland.nonsequential.visualization.renderers.base import (
    ComponentRenderer2D,
    ComponentRenderer3D,
    Contour,
    _sweep,
    _swept_actor,
)

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from optiland._types import ScalarOrArrayT
    from optiland.coordinate_system import CoordinateSystem
    from optiland.nonsequential.components.compound import CompoundComponent
    from optiland.nonsequential.components.geometry.adapter import (
        SequentialGeometryAdapter,
    )
    from optiland.nonsequential.components.geometry.analytic import ConicGeometry


def _project_contour(
    contour: Contour, cs: CoordinateSystem, projection: str
) -> tuple[np.ndarray, np.ndarray]:
    """Project a body, given by its profile, onto a plane.

    The body is cut along its own axis, by the plane that shows its full
    diameter. In the XY projection, and in any other that looks along the axis,
    the convex outline of the whole body is returned instead.

    Args:
        contour: Profile of the body.
        cs: Coordinate system of the component.
        projection: Projection plane -- ``'YZ'``, ``'XZ'``, or ``'XY'``.

    Returns:
        Horizontal and vertical global coordinates [mm].
    """
    from optiland.nonsequential.components.base import (
        _get_transform,  # noqa: PLC0415
    )

    translation, rot = _get_transform(cs)
    axes = list(_projection_indices(projection))
    horizontal, vertical = np.eye(3)[axes]
    # Local direction across the body: normal to its axis and to the line of sight.
    across = np.cross(rot.T @ np.cross(horizontal, vertical), [0.0, 0.0, 1.0])
    face_on = np.linalg.norm(across) < 1e-9
    if projection.upper() != "XY" and not face_on:
        local = _sweep(contour, np.arctan2(across[1:2], across[:1]))
        return tuple((local.reshape(-1, 3) @ rot.T + translation)[:, axes].T)

    local = _sweep(contour, np.linspace(0.0, np.pi, 91)).reshape(-1, 3)
    points = (local @ rot.T + translation)[:, axes]
    # The convex outline runs through the farthest point in each direction.
    angle = np.linspace(0.0, 2.0 * np.pi, 181)
    reach = points @ np.stack([np.cos(angle), np.sin(angle)])
    return tuple(points[np.argmax(reach, axis=0)].T)


def _face_contour(
    geometry: ConicGeometry | SequentialGeometryAdapter, vertex_z: float = 0.0
) -> Contour:
    """Profile of an optical face, from the geometry that the trace uses.

    Args:
        geometry: Geometry of the face.
        vertex_z: Local z of its vertex in the component [mm].

    Returns:
        The profile, from rim to rim.
    """

    def contour(directions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        from optiland.nonsequential.components.geometry.adapter import (  # noqa: PLC0415
            SequentialGeometryAdapter,
        )

        radius = as_float(geometry.aperture_radius)
        s = np.linspace(-radius, radius, 129)
        if not isinstance(geometry, SequentialGeometryAdapter):
            z = _sag_array(as_float(geometry.radius), as_float(geometry.conic), s)
            return s, np.tile(vertex_z + z[:, None], len(directions))
        x, y = (be.array(np.outer(s, d).ravel()) for d in directions.T)
        z = np.reshape(be.to_numpy(geometry.geometry.sag(x, y)), (len(s), -1))
        return s, vertex_z + z

    return contour


def _element_contour(front: Contour, back: Contour) -> Contour:
    """Closed profile of a glass element: two faces, joined at their rims.

    Args:
        front: Profile of the front face.
        back: Profile of the back face.

    Returns:
        The profile: front face, one rim, back face, other rim.
    """

    def contour(directions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        (front_s, front_z), (back_s, back_z) = front(directions), back(directions)
        rims = _rim_paths(front_s[-1], back_s[-1], front_z, back_z)
        (top_s, top_z), (bottom_s, bottom_z) = (zip(*rim, strict=True) for rim in rims)
        return (
            np.concatenate([front_s, top_s, back_s[::-1], bottom_s]),
            np.concatenate([front_z, top_z, back_z[::-1], bottom_z]),
        )

    return contour


def _element_contours(
    component: CompoundComponent, *thicknesses: ScalarOrArrayT
) -> list[Contour]:
    """Closed profiles of the glass elements of a lens or doublet.

    Args:
        component: The compound component; its optical faces come first.
        *thicknesses: Center thickness of each element [mm].

    Returns:
        One profile per element.
    """
    vertices = np.cumsum([0.0, *(as_float(t) for t in thicknesses)])
    faces = [
        _face_contour(surface.geometry, vertex_z)
        for surface, vertex_z in zip(component.surfaces, vertices, strict=False)
    ]
    return [_element_contour(front, back) for front, back in pairwise(faces)]


def _rim_paths(
    front_r: float,
    back_r: float,
    front_z: np.ndarray,
    back_z: np.ndarray,
) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    """Rim/annulus (y, z) paths joining the front and back faces of a lens.

    Args:
        front_r: Front aperture radius.
        back_r: Back aperture radius.
        front_z: Local-frame front-face sag profile (bottom to top).
        back_z: Local-frame back-face sag profile (bottom to top).

    Returns:
        Tuple of (top rim path, bottom rim path), each a list of (y, z) pairs.
    """
    wider_r = max(front_r, back_r)
    front_top, back_top = (front_r, front_z[-1]), (back_r, back_z[-1])
    front_bot, back_bot = (-front_r, front_z[0]), (-back_r, back_z[0])
    wide_front_top, wide_back_top = (wider_r, front_z[-1]), (wider_r, back_z[-1])
    wide_front_bot, wide_back_bot = (-wider_r, front_z[0]), (-wider_r, back_z[0])
    if front_r > back_r:
        return (
            [wide_front_top, wide_back_top, back_top],
            [back_bot, wide_back_bot, wide_front_bot],
        )
    if back_r > front_r:
        return (
            [front_top, wide_front_top, wide_back_top],
            [wide_back_bot, wide_front_bot, front_bot],
        )
    return [front_top, back_top], [back_bot, front_bot]


class LensRenderer2D(ComponentRenderer2D):
    """Renders a Lens as a filled cross-section polygon in 2D.

    Reuses the sag-profile approach from the sequential visualizer:
    compute front- and back-face sag profiles in global coordinates, extend
    the narrower face with a rim line to match the wider aperture, close the
    contour, and fill it.
    """

    def render(
        self,
        component: CompoundComponent,
        ax: Axes,
        theme=None,
        projection: str = "YZ",
    ) -> None:
        """Draw the lens cross-section onto *ax*.

        Args:
            component: A Lens CompoundComponent.
            ax: Matplotlib axes.
            theme: Optional theme (colour, alpha, etc.).
            projection: Projection plane.
        """
        from optiland.nonsequential.components.lens import Lens  # noqa: PLC0415

        if not isinstance(component, Lens):
            return

        (contour,) = _element_contours(component, component._config.thickness)
        contour_h, contour_v = _project_contour(
            contour, component.coordinate_system, projection
        )

        face_color = (0.8, 0.8, 0.8, 0.6)
        if theme is not None:
            face_color = theme.parameters.get("lens.color", face_color)

        edge_color = (0.5, 0.5, 0.5)
        if theme is not None:
            edge_color = theme.parameters.get("axes.edgecolor", edge_color)

        ax.fill(contour_h, contour_v, facecolor=face_color, zorder=2)
        ax.plot(contour_h, contour_v, color=edge_color, linewidth=1.0, zorder=3)


class DoubletRenderer2D(ComponentRenderer2D):
    """Renders a cemented Doublet as two filled cross-sections in 2D."""

    def render(
        self,
        component: CompoundComponent,
        ax: Axes,
        theme=None,
        projection: str = "YZ",
    ) -> None:
        """Draw the doublet cross-section onto *ax*.

        Args:
            component: A Doublet CompoundComponent.
            ax: Matplotlib axes.
            theme: Optional theme.
            projection: Projection plane.
        """
        from optiland.nonsequential.components.doublet import Doublet  # noqa: PLC0415

        if not isinstance(component, Doublet):
            return

        cfg = component._config
        (c1h, c1v), (c2h, c2v) = (
            _project_contour(element, component.coordinate_system, projection)
            for element in _element_contours(component, cfg.thickness1, cfg.thickness2)
        )

        face_color = (0.8, 0.8, 0.8, 0.6)
        if theme is not None:
            face_color = theme.parameters.get("lens.color", face_color)

        edge_color = (0.5, 0.5, 0.5)
        if theme is not None:
            edge_color = theme.parameters.get("axes.edgecolor", edge_color)

        ax.fill(c1h, c1v, facecolor=face_color, zorder=2)
        ax.fill(c2h, c2v, facecolor=face_color, zorder=2)
        ax.plot(c1h, c1v, color=edge_color, linewidth=1.0, zorder=3)
        ax.plot(c2h, c2v, color=edge_color, linewidth=1.0, zorder=3)


class LensRenderer3D(ComponentRenderer3D):
    """Renders a Lens as a revolved 3D surface in VTK."""

    def render(
        self,
        component: CompoundComponent,
        renderer,
        theme=None,
    ) -> None:
        """Add VTK actors for the lens to *renderer*.

        The cross-section contour is revolved about the axis of the lens.

        Args:
            component: A Lens CompoundComponent.
            renderer: VTK renderer.
            theme: Optional theme.
        """
        from optiland.nonsequential.components.lens import Lens  # noqa: PLC0415

        if not isinstance(component, Lens):
            return

        (contour,) = _element_contours(component, component._config.thickness)
        actor = _swept_actor(contour, component.coordinate_system)

        # Configure material matching Sequential Lens3D
        color = (0.9, 0.9, 1.0)
        if theme is not None:
            from matplotlib.colors import to_rgb

            color_hex = theme.parameters.get("lens.color", "#E5E5FF")
            color = to_rgb(color_hex)
        prop = actor.GetProperty()
        prop.SetOpacity(0.5)
        prop.SetColor(color)
        prop.SetSpecular(1.0)
        prop.SetSpecularPower(50.0)

        renderer.AddActor(actor)


class DoubletRenderer3D(ComponentRenderer3D):
    """Renders a Doublet as two revolved 3D surfaces in VTK."""

    def render(
        self,
        component: CompoundComponent,
        renderer,
        theme=None,
    ) -> None:
        """Add VTK actors for the doublet to *renderer*."""
        from optiland.nonsequential.components.doublet import Doublet  # noqa: PLC0415

        if not isinstance(component, Doublet):
            return

        # Style matching Sequential Lens3D
        color = (0.9, 0.9, 1.0)
        if theme is not None:
            from matplotlib.colors import to_rgb  # noqa: PLC0415

            color_hex = theme.parameters.get("lens.color", "#E5E5FF")
            color = to_rgb(color_hex)

        cfg = component._config
        for element in _element_contours(component, cfg.thickness1, cfg.thickness2):
            actor = _swept_actor(element, component.coordinate_system)
            prop = actor.GetProperty()
            prop.SetOpacity(0.5)
            prop.SetColor(color)
            prop.SetSpecular(1.0)
            prop.SetSpecularPower(50.0)
            renderer.AddActor(actor)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _sag_array(radius: float, conic: float, r: np.ndarray) -> np.ndarray:
    """Compute conic sag for an array of radial positions.

    Args:
        radius: Vertex radius of curvature [mm].
        conic: Conic constant.
        r: Radial positions [mm], shape (N,).

    Returns:
        Sag values [mm], shape (N,).
    """
    if radius == 0.0:
        return np.zeros_like(r)
    r2 = r * r
    R = radius
    K = conic
    under_root = np.maximum(1.0 - (1.0 + K) * r2 / (R * R), 0.0)
    return r2 / (R * (1.0 + np.sqrt(under_root)))


def _projection_indices(projection: str) -> tuple[int, int]:
    """Return (horizontal_index, vertical_index) for the given projection.

    Args:
        projection: One of ``'YZ'``, ``'XZ'``, ``'XY'``.

    Returns:
        Tuple of array column indices for the horizontal and vertical axes.
    """
    _map = {"YZ": (2, 1), "XZ": (2, 0), "XY": (0, 1)}
    return _map.get(projection.upper(), (2, 1))
