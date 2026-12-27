"""2D and 3D renderers for Lens compound components.

Kramer Harrison, 2026
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from optiland.nonsequential.visualization.renderers.base import (
    ComponentRenderer2D,
    ComponentRenderer3D,
)

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from optiland.coordinate_system import CoordinateSystem
    from optiland.nonsequential.components.compound import CompoundComponent


def _project_contour(
    s: np.ndarray, z: np.ndarray, cs: CoordinateSystem, projection: str
) -> tuple[np.ndarray, np.ndarray]:
    """Project a body of revolution, given by its profile, onto a plane.

    The body is cut along its own axis, by the plane that shows its full
    diameter. In the XY projection, and in any other that looks along the axis,
    the convex outline of the whole body is returned instead.

    Args:
        s: Signed distances from the local z axis [mm], shape (N,).
        z: Local z coordinates [mm], shape (N,).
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
    length = np.linalg.norm(across)
    face_on = length < 1e-9
    if projection.upper() != "XY" and not face_on:
        local = np.outer(s, across / length) + np.outer(z, [0.0, 0.0, 1.0])
        return tuple((local @ rot.T + translation)[:, axes].T)

    angle = np.linspace(0.0, 2.0 * np.pi, 181)
    around = np.stack([np.cos(angle), np.sin(angle)], axis=1)
    ring = np.zeros((len(s), len(angle), 3))
    ring[..., :2] = s[:, None, None] * around
    ring[..., 2] = z[:, None]
    points = (ring.reshape(-1, 3) @ rot.T + translation)[:, axes]
    # The convex outline runs through the farthest point in each direction.
    return tuple(points[np.argmax(points @ around.T, axis=0)].T)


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

        cfg = component._config
        back_r = cfg.back_aperture_radius or cfg.front_aperture_radius
        front_r = cfg.front_aperture_radius
        n_pts = 64

        front_y = np.linspace(-front_r, front_r, n_pts)
        back_y = np.linspace(-back_r, back_r, n_pts)

        # Sag values in local frame
        front_z_local = _sag_array(cfg.r1, cfg.conic1, front_y)
        back_z_local = _sag_array(cfg.r2, cfg.conic2, back_y) + cfg.thickness

        # Determine edge and annulus paths based on which face is wider
        top_yz, bottom_yz = _rim_paths(front_r, back_r, front_z_local, back_z_local)

        # Contour: front (bottom->top) -> rim top -> back (top->bottom) -> rim bottom
        contour_s, contour_z = np.concatenate(
            [
                np.stack([front_y, front_z_local], axis=1),
                top_yz,
                np.stack([back_y, back_z_local], axis=1)[::-1],
                bottom_yz,
            ]
        ).T
        contour_h, contour_v = _project_contour(
            contour_s, contour_z, component.coordinate_system, projection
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
        r = cfg.aperture_radius
        n_pts = 64
        y = np.linspace(-r, r, n_pts)

        # Local sags
        z1 = _sag_array(cfg.r1, cfg.conic1, y)
        z2 = _sag_array(cfg.r2, cfg.conic2, y) + cfg.thickness1
        z3 = _sag_array(cfg.r3, cfg.conic3, y) + cfg.thickness1 + cfg.thickness2

        # Each element: front face -> top edge -> back face -> bottom edge
        contour_y = np.concatenate([y, [r], y[::-1], [-r]])
        (c1h, c1v), (c2h, c2v) = (
            _project_contour(
                contour_y,
                np.concatenate([front, [back[-1]], back[::-1], [front[0]]]),
                component.coordinate_system,
                projection,
            )
            for front, back in ((z1, z2), (z2, z3))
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

        For rotationally symmetric lenses, revolves the 2D YZ cross-section
        contour using :func:`~optiland.visualization.system.utils.revolve_contour`.

        Args:
            component: A Lens CompoundComponent.
            renderer: VTK renderer.
            theme: Optional theme.
        """
        from optiland.nonsequential.components.lens import Lens  # noqa: PLC0415

        if not isinstance(component, Lens):
            return

        try:
            from optiland.visualization.system.utils import (  # noqa: PLC0415
                revolve_contour,
            )
        except ImportError:
            return

        cfg = component._config
        cs = component._cs

        from optiland.nonsequential.components.base import (
            _get_transform,  # noqa: PLC0415
        )

        translation, rot = _get_transform(cs)

        back_r = cfg.back_aperture_radius or cfg.front_aperture_radius
        front_r = cfg.front_aperture_radius
        n_pts = 64

        r_front = np.linspace(0.0, front_r, n_pts)
        r_back = np.linspace(0.0, back_r, n_pts)

        z_front = _sag_array(cfg.r1, cfg.conic1, r_front)
        z_back = _sag_array(cfg.r2, cfg.conic2, r_back) + cfg.thickness

        # Build contour for revolution: r along +y axis, z along optical axis
        # Contour: front face + rim + back face (reversed) + axis segment
        wider_r = max(front_r, back_r)

        if front_r > back_r:
            # Annulus at the back
            y_edge = [wider_r, wider_r, back_r]
            z_edge = [z_front[-1], z_back[-1], z_back[-1]]
        elif back_r > front_r:
            # Annulus at the front
            y_edge = [front_r, wider_r, wider_r]
            z_edge = [z_front[-1], z_front[-1], z_back[-1]]
        else:
            y_edge = [wider_r]
            z_edge = [z_back[-1]]

        y_contour = np.concatenate([r_front, y_edge, r_back[::-1], [0.0]])
        z_contour = np.concatenate([z_front, z_edge, z_back[::-1], [0.0]])
        x_contour = np.zeros_like(y_contour)

        # Transform contour points to global
        pts_local = np.stack([x_contour, y_contour, z_contour], axis=1)
        pts_global = pts_local @ rot.T + translation
        xg = pts_global[:, 0]
        yg = pts_global[:, 1]
        zg = pts_global[:, 2]

        actor = revolve_contour(xg, yg, zg)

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

        try:
            from optiland.visualization.system.utils import (  # noqa: PLC0415
                revolve_contour,
            )
        except ImportError:
            return

        cfg = component._config
        cs = component._cs

        from optiland.nonsequential.components.base import (
            _get_transform,  # noqa: PLC0415
        )

        translation, rot = _get_transform(cs)

        r = cfg.aperture_radius
        n_pts = 64
        rs = np.linspace(0.0, r, n_pts)

        z1 = _sag_array(cfg.r1, cfg.conic1, rs)
        z2 = _sag_array(cfg.r2, cfg.conic2, rs) + cfg.thickness1
        z3 = _sag_array(cfg.r3, cfg.conic3, rs) + cfg.thickness1 + cfg.thickness2

        # Element 1 contour
        y_c1 = np.concatenate([rs, [r], rs[::-1], [0.0]])
        z_c1 = np.concatenate([z1, [z2[-1]], z2[::-1], [0.0]])

        # Element 2 contour
        y_c2 = np.concatenate([rs, [r], rs[::-1], [0.0]])
        z_c2 = np.concatenate([z2, [z3[-1]], z3[::-1], [0.0]])

        def build_actor(y_c, z_c):
            pts_local = np.stack([np.zeros_like(y_c), y_c, z_c], axis=1)
            pts_global = pts_local @ rot.T + translation
            return revolve_contour(pts_global[:, 0], pts_global[:, 1], pts_global[:, 2])

        actor1 = build_actor(y_c1, z_c1)
        actor2 = build_actor(y_c2, z_c2)

        # Style matching Sequential Lens3D
        color = (0.9, 0.9, 1.0)
        if theme is not None:
            from matplotlib.colors import to_rgb  # noqa: PLC0415

            color_hex = theme.parameters.get("lens.color", "#E5E5FF")
            color = to_rgb(color_hex)

        for actor in [actor1, actor2]:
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
