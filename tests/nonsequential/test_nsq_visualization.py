"""Tests for NSQ visualization refactor — BaseViewer2D / BaseViewer3D hierarchy.

Kramer Harrison, 2026
"""

from __future__ import annotations

import numpy as np
import pytest

from optiland.visualization.base import BaseViewer2D, BaseViewer3D

# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------


def _make_minimal_scene():
    """Return a minimal NSQScene with one lens, one source, one detector."""
    from optiland.coordinate_system import CoordinateSystem
    from optiland.nonsequential import (
        CollimatedSourceConfig,
        IrradianceDetectorConfig,
        LensConfig,
        NSQScene,
        Spectrum,
    )

    scene = NSQScene()
    spectrum = Spectrum.monochromatic(0.55)

    scene.add_source(
        "S1",
        CoordinateSystem(z=-15.0),
        CollimatedSourceConfig(spectrum=spectrum, total_flux=1.0, aperture_radius=5.0),
    )
    scene.add_lens(
        "L1",
        CoordinateSystem(z=0.0),
        LensConfig(
            r1=50.0,
            r2=-50.0,
            thickness=5.0,
            material="N-BK7",
            front_aperture_radius=10.0,
        ),
    )
    scene.add_detector(
        "D1",
        CoordinateSystem(z=60.0),
        IrradianceDetectorConfig(
            width=5.0, height=5.0, num_pixels_x=64, num_pixels_y=64
        ),
    )
    return scene


@pytest.fixture
def minimal_scene():
    return _make_minimal_scene()


# ---------------------------------------------------------------------------
# BaseViewer2D helper tests
# ---------------------------------------------------------------------------


class _ConcreteViewer2D(BaseViewer2D):
    """Minimal concrete subclass for testing shared helpers."""

    def view(self, **kwargs):
        return None


class _ConcreteViewer3D(BaseViewer3D):
    """Minimal concrete subclass for testing shared helpers."""

    def view(self, **kwargs):
        return None


def test_base_viewer_2d_resolve_theme_none():
    """_resolve_theme(None) must return a real Theme, not None."""
    from optiland.visualization.themes import Theme

    viewer = _ConcreteViewer2D(None)
    result = viewer._resolve_theme(None)
    assert result is not None
    assert isinstance(result, Theme)


def test_base_viewer_2d_resolve_theme_passthrough():
    """_resolve_theme(my_theme) must return the same object unchanged."""
    from optiland.visualization.themes import get_active_theme

    viewer = _ConcreteViewer2D(None)
    my_theme = get_active_theme()
    result = viewer._resolve_theme(my_theme)
    assert result is my_theme


def test_base_viewer_2d_make_figure_returns_fig_ax():
    """_make_figure(theme) must return (Figure, Axes)."""
    import matplotlib.figure
    from matplotlib.axes import Axes

    from optiland.visualization.themes import get_active_theme

    viewer = _ConcreteViewer2D(None)
    theme = get_active_theme()
    fig, ax = viewer._make_figure(theme)
    assert isinstance(fig, matplotlib.figure.Figure)
    assert isinstance(ax, Axes)
    import matplotlib.pyplot as plt

    plt.close(fig)


def test_base_viewer_2d_make_figure_reuses_ax():
    """When ax is passed to _make_figure, it must reuse the existing figure."""
    import matplotlib.pyplot as plt

    from optiland.visualization.themes import get_active_theme

    viewer = _ConcreteViewer2D(None)
    theme = get_active_theme()

    fig0, ax0 = plt.subplots()
    fig_result, ax_result = viewer._make_figure(theme, ax=ax0)
    assert fig_result is fig0
    assert ax_result is ax0
    plt.close(fig0)


def test_base_viewer_2d_apply_axes_style_labels():
    """_apply_axes_style sets the correct axis labels for each projection."""
    import matplotlib.pyplot as plt

    from optiland.visualization.themes import get_active_theme

    viewer = _ConcreteViewer2D(None)
    theme = get_active_theme()

    expected = {
        "YZ": ("Z [mm]", "Y [mm]"),
        "XZ": ("Z [mm]", "X [mm]"),
        "XY": ("X [mm]", "Y [mm]"),
    }

    for proj, (expected_x, expected_y) in expected.items():
        fig, ax = plt.subplots()
        viewer._apply_axes_style(ax, proj, theme)
        assert ax.get_xlabel() == expected_x, f"Projection {proj}: xlabel mismatch"
        assert ax.get_ylabel() == expected_y, f"Projection {proj}: ylabel mismatch"
        plt.close(fig)


# ---------------------------------------------------------------------------
# NSQViewer2D tests
# ---------------------------------------------------------------------------


def test_nsq_viewer_2d_view_returns_fig_ax(minimal_scene):
    """NSQViewer2D.view() must return a (fig, ax) 2-tuple."""
    import matplotlib.pyplot as plt

    from optiland.nonsequential.visualization import NSQViewer2D

    viewer = NSQViewer2D(minimal_scene)
    result = viewer.view(num_rays=0)
    assert len(result) == 2
    fig, ax = result
    import matplotlib.figure

    assert isinstance(fig, matplotlib.figure.Figure)
    plt.close(fig)


def test_nsq_viewer_2d_view_accepts_figsize(minimal_scene):
    """NSQViewer2D.view() must accept figsize kwarg."""
    import matplotlib.pyplot as plt

    from optiland.nonsequential.visualization import NSQViewer2D

    viewer = NSQViewer2D(minimal_scene)
    fig, ax = viewer.view(num_rays=0, figsize=(8, 4))
    plt.close(fig)


def test_nsq_viewer_2d_view_accepts_title(minimal_scene):
    """NSQViewer2D.view() must apply a custom title."""
    import matplotlib.pyplot as plt

    from optiland.nonsequential.visualization import NSQViewer2D

    viewer = NSQViewer2D(minimal_scene)
    fig, ax = viewer.view(num_rays=0, title="Custom Title")
    assert ax.get_title() == "Custom Title"
    plt.close(fig)


def test_nsq_viewer_2d_default_title(minimal_scene):
    """NSQViewer2D.view() uses a default title when none is specified."""
    import matplotlib.pyplot as plt

    from optiland.nonsequential.visualization import NSQViewer2D

    viewer = NSQViewer2D(minimal_scene)
    fig, ax = viewer.view(num_rays=0)
    assert "NSQ" in ax.get_title() or ax.get_title() != ""
    plt.close(fig)


# ---------------------------------------------------------------------------
# NSQViewer2D: extents of the drawn components in each projection
# ---------------------------------------------------------------------------


def _drawn_extents_2d(kind, projection, **cs):
    """(hmin, hmax, vmin, vmax) of a drawn flat-faced part of radius 10 mm.

    The faces of the lens and of the doublet are 6 mm apart.
    """
    import matplotlib.pyplot as plt

    from optiland.coordinate_system import CoordinateSystem
    from optiland.nonsequential import (
        DoubletConfig,
        LensConfig,
        MirrorConfig,
        NSQScene,
    )
    from optiland.nonsequential.visualization import NSQViewer2D

    scene = NSQScene()
    cs = CoordinateSystem(**cs)
    if kind == "lens":
        scene.add_lens("L", cs, LensConfig(0.0, 0.0, 6.0, "N-BK7", 10.0))
    elif kind == "doublet":
        config = DoubletConfig(0.0, 0.0, 0.0, 4.0, 2.0, "N-BK7", "N-SF6", 10.0)
        scene.add_doublet("L", cs, config)
    else:
        scene.add_mirror("M", cs, MirrorConfig(0.0, 1.0, aperture_radius=10.0))
    fig, ax = NSQViewer2D(scene).view(num_rays=0, projection=projection)
    h, v = np.concatenate([line.get_xydata() for line in ax.lines]).T
    plt.close(fig)
    return h.min(), h.max(), v.min(), v.max()


@pytest.mark.parametrize(
    "kind, thickness", [("lens", 6.0), ("doublet", 6.0), ("mirror", 0.0)]
)
@pytest.mark.parametrize("projection", ["YZ", "XZ", "XY"])
def test_2d_view_shows_the_full_diameter_in_every_projection(
    set_test_backend, kind, thickness, projection
):
    """A part at (5, -3, 20) mm is a side view in YZ and XZ and a disk in XY."""
    expected = {
        "YZ": (20, 20 + thickness, -13, 7),
        "XZ": (20, 20 + thickness, -5, 15),
        "XY": (-5, 15, -13, 7),
    }[projection]
    drawn = _drawn_extents_2d(kind, projection, x=5.0, y=-3.0, z=20.0)
    assert drawn == pytest.approx(expected, abs=5e-3)


@pytest.mark.parametrize(
    "projection, angles, half_h, half_v",
    [
        ("XZ", {"ry": np.pi / 4}, 10 / np.sqrt(2), 10 / np.sqrt(2)),
        ("YZ", {"rx": np.pi / 4}, 10 / np.sqrt(2), 10 / np.sqrt(2)),
        # The drawn section does not depend on a turn about the part's own axis.
        ("YZ", {"rz": np.pi / 2}, 0.0, 10.0),
        # In XY the rim of a tilted mirror is an ellipse, and a line edge-on.
        ("XY", {"rx": np.pi / 4}, 10.0, 10 / np.sqrt(2)),
        ("XY", {"ry": np.pi / 2}, 0.0, 10.0),
        # Along its axis a part is seen face-on.
        ("YZ", {"ry": np.pi / 2}, 10.0, 10.0),
    ],
)
def test_2d_view_of_a_turned_flat_mirror(
    set_test_backend, projection, angles, half_h, half_v
):
    drawn = _drawn_extents_2d("mirror", projection, **angles)
    assert drawn == pytest.approx((-half_h, half_h, -half_v, half_v), abs=5e-3)


def test_2d_view_of_a_curved_mirror_follows_its_sag(set_test_backend):
    """R = -100 mm: the rim of a 20 mm mirror lies 0.501 mm before its vertex."""
    import matplotlib.pyplot as plt

    from optiland.coordinate_system import CoordinateSystem
    from optiland.nonsequential import MirrorConfig, NSQScene
    from optiland.nonsequential.visualization import NSQViewer2D

    for projection in ("YZ", "XZ"):
        scene = NSQScene()
        config = MirrorConfig(-100.0, 1.0, aperture_radius=10.0)
        scene.add_mirror("M", CoordinateSystem(z=50.0), config)
        fig, ax = NSQViewer2D(scene).view(num_rays=0, projection=projection)
        z, height = ax.lines[0].get_data()
        plt.close(fig)
        assert z == pytest.approx(50.0 - 100.0 + np.sqrt(1e4 - height**2), abs=1e-3)
        assert (height[0], height[-1]) == pytest.approx((-10.0, 10.0))


# ---------------------------------------------------------------------------
# ray_paths pass-through test
# ---------------------------------------------------------------------------


def test_nsq_viewer_2d_uses_existing_ray_paths(minimal_scene):
    """When a result with ray_paths=None is passed, NSQViewer2D must not crash.

    This exercises the result.ray_paths pass-through path: if ray_paths is
    None on the result, NSQRays2D falls through to tracing fresh rays
    (num_rays > 0) -- we just verify no AttributeError is raised.
    """
    import matplotlib.pyplot as plt

    from optiland.nonsequential.tracer import SimulationResult
    from optiland.nonsequential.visualization import NSQViewer2D

    # A result without ray_paths (the common case before record_paths=True)
    result = SimulationResult(ray_paths=None)
    viewer = NSQViewer2D(minimal_scene)
    # Should not raise; num_rays=0 skips ray drawing
    fig, ax = viewer.view(result=result, num_rays=0)
    plt.close(fig)


# ---------------------------------------------------------------------------
# OpticViewer backward-compat test
# ---------------------------------------------------------------------------


def _make_simple_optic():
    """Return a minimal sequential Optic for backward-compat testing."""
    from optiland.optic import Optic

    optic = Optic()
    optic.add_surface(index=0, thickness=float("inf"))
    optic.add_surface(
        index=1, radius=50.0, thickness=5.0, material="N-BK7", is_stop=True
    )
    optic.add_surface(index=2, radius=-50.0, thickness=50.0)
    optic.add_surface(index=3)
    optic.set_aperture(aperture_type="EPD", value=10.0)
    optic.set_field_type(field_type="angle")
    optic.add_field(y=0.0)
    optic.add_wavelength(value=0.55, is_primary=True)
    return optic


def test_optic_viewer_backward_compat():
    """OpticViewer.view() must still return a 3-tuple (fig, ax, interaction_manager)."""
    import matplotlib.pyplot as plt

    from optiland.visualization.system.optic_viewer import OpticViewer

    optic = _make_simple_optic()
    viewer = OpticViewer(optic)
    result = viewer.view()
    assert len(result) == 3
    fig, ax, im = result
    plt.close(fig)


# ---------------------------------------------------------------------------
# NSQViewer3D: placement of the drawn components
# ---------------------------------------------------------------------------


def _drawn_bounds_3d(scene):
    """Global (xmin, xmax, ymin, ymax, zmin, zmax) of all drawn actors."""
    vtk = pytest.importorskip("vtk")
    from optiland.nonsequential.visualization import NSQViewer3D

    renderer = vtk.vtkRenderer()
    NSQViewer3D(scene)._plot_scene(renderer, num_rays=0)
    return renderer.ComputeVisiblePropBounds()


def _plano_scene(kind, **cs):
    """A scene with one flat-faced part of radius 10 mm.

    The faces of the lens and of the doublet are 6 mm apart.
    """
    from optiland.coordinate_system import CoordinateSystem
    from optiland.nonsequential import (
        DoubletConfig,
        LensConfig,
        MirrorConfig,
        NSQScene,
    )

    scene = NSQScene()
    cs = CoordinateSystem(**cs)
    if kind == "lens":
        scene.add_lens("L", cs, LensConfig(0.0, 0.0, 6.0, "N-BK7", 10.0))
    elif kind == "doublet":
        config = DoubletConfig(0.0, 0.0, 0.0, 4.0, 2.0, "N-BK7", "N-SF6", 10.0)
        scene.add_doublet("L", cs, config)
    else:
        scene.add_mirror("M", cs, MirrorConfig(0.0, 1.0, aperture_radius=10.0))
    return scene


@pytest.mark.parametrize(
    "kind, thickness", [("lens", 6.0), ("doublet", 6.0), ("mirror", 0.0)]
)
def test_3d_view_draws_components_where_they_are(set_test_backend, kind, thickness):
    """Extents by hand: a disk of radius 10 mm, on axis, decentered and turned."""
    centered = _drawn_bounds_3d(_plano_scene(kind, z=20.0))
    assert centered == pytest.approx((-10, 10, -10, 10, 20, 20 + thickness), abs=5e-3)

    decentered = _drawn_bounds_3d(_plano_scene(kind, x=-5.0, y=30.0, z=20.0))
    assert decentered == pytest.approx((-15, 5, 20, 40, 20, 20 + thickness), abs=5e-3)

    # A quarter turn about y points the local +z axis along global +x.
    turned = _drawn_bounds_3d(_plano_scene(kind, x=3.0, z=20.0, ry=np.pi / 2))
    assert turned == pytest.approx((3, 3 + thickness, -10, 10, 10, 30), abs=5e-3)


def test_3d_view_draws_a_fold_mirror_as_a_tilted_disk(set_test_backend):
    """A flat 20 mm mirror at 45 deg about x is 20 cos(45 deg) long in y and z."""
    half = 10.0 * np.cos(np.pi / 4)
    bounds = _drawn_bounds_3d(_plano_scene("mirror", z=50.0, rx=np.pi / 4))
    expected = (-10, 10, -half, half, 50 - half, 50 + half)
    assert bounds == pytest.approx(expected, abs=5e-3)


# ---------------------------------------------------------------------------
# Faces with their own geometry or aperture
# ---------------------------------------------------------------------------


def _freeform_face(**kwargs):
    """A face with the sag 0.01 x**2 + 0.05 y, in mm."""
    from optiland.coordinate_system import CoordinateSystem
    from optiland.geometries import PolynomialGeometry
    from optiland.nonsequential import SurfaceConfig

    coefficients = np.zeros((3, 2))
    coefficients[2, 0], coefficients[0, 1] = 0.01, 0.05
    geometry = PolynomialGeometry(
        CoordinateSystem(), radius=np.inf, coefficients=coefficients
    )
    return SurfaceConfig(geometry=geometry, **kwargs)


def _freeform_scene(kind, **cs):
    """A part of radius 10 mm with a freeform front face and its vertex at cs."""
    from optiland.coordinate_system import CoordinateSystem
    from optiland.nonsequential import (
        DoubletConfig,
        LensConfig,
        MirrorConfig,
        NSQScene,
    )

    scene = NSQScene()
    cs = CoordinateSystem(**cs)
    face = _freeform_face()
    if kind == "lens":
        config = LensConfig(0.0, 0.0, 6.0, "N-BK7", 10.0, front=face)
        scene.add_lens("L", cs, config)
    elif kind == "doublet":
        config = DoubletConfig(
            0.0, 0.0, 0.0, 6.0, 4.0, "N-BK7", "N-SF6", 10.0, front=face
        )
        scene.add_doublet("L", cs, config)
    else:
        config = MirrorConfig(0.0, 1.0, aperture_radius=10.0, surface=face)
        scene.add_mirror("M", cs, config)
    return scene


@pytest.mark.parametrize("kind", ["mirror", "lens", "doublet"])
@pytest.mark.parametrize("projection", ["YZ", "XZ"])
def test_2d_view_draws_the_freeform_face(set_test_backend, kind, projection):
    """The profile is 0.05 y in the YZ plane and 0.01 x**2 in the XZ plane."""
    import matplotlib.pyplot as plt

    from optiland.nonsequential.visualization import NSQViewer2D

    scene = _freeform_scene(kind, z=20.0)
    fig, ax = NSQViewer2D(scene).view(num_rays=0, projection=projection)
    z, height = ax.lines[0].get_data()
    plt.close(fig)
    front = z < 20.0 + 3.0  # the other faces are at 26 and 30 mm
    z, height = z[front], height[front]
    assert (height.min(), height.max()) == pytest.approx((-10.0, 10.0))
    expected = 0.05 * height if projection == "YZ" else 0.01 * height**2
    assert z == pytest.approx(20.0 + expected, abs=1e-5)


@pytest.mark.parametrize("kind", ["mirror", "lens", "doublet"])
def test_3d_view_draws_the_freeform_face(set_test_backend, kind):
    """Every drawn point of the front face is on it, all around the axis."""
    vtk = pytest.importorskip("vtk")
    from vtk.util.numpy_support import vtk_to_numpy

    from optiland.nonsequential.visualization import NSQViewer3D

    renderer = vtk.vtkRenderer()
    NSQViewer3D(_freeform_scene(kind))._plot_scene(renderer, num_rays=0)
    mapper = renderer.GetActors().GetLastActor().GetMapper()
    if kind == "doublet":  # the crown is the first of two actors
        mapper = renderer.GetActors().GetItemAsObject(0).GetMapper()
    mapper.Update()
    x, y, z = vtk_to_numpy(mapper.GetInput().GetPoints().GetData()).T
    front = z < 3.0
    x, y, z = x[front], y[front], z[front]
    assert np.hypot(x, y).max() == pytest.approx(10.0, abs=1e-4)
    # All eight octants are drawn, out to the rim.
    rim = np.hypot(x, y) > 9.99
    octants = np.floor(np.arctan2(y[rim], x[rim]) / (np.pi / 4)).astype(int)
    assert set(octants) >= set(range(-4, 4))
    assert z == pytest.approx(0.01 * x**2 + 0.05 * y, abs=1e-5)


def test_mirror_is_drawn_with_the_aperture_of_its_surface(set_test_backend):
    """``surface.aperture_radius`` overrides that of the mirror, as in the trace."""
    from optiland.coordinate_system import CoordinateSystem
    from optiland.nonsequential import MirrorConfig, NSQScene, SurfaceConfig

    scene = NSQScene()
    surface = SurfaceConfig(aperture_radius=4.0)
    config = MirrorConfig(0.0, 1.0, aperture_radius=10.0, surface=surface)
    scene.add_mirror("M", CoordinateSystem(), config)
    assert _drawn_bounds_3d(scene) == pytest.approx((-4, 4, -4, 4, 0, 0), abs=1e-3)
