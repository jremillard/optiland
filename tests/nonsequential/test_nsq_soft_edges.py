"""Gradients of the light that an edge lets through, against exact areas."""

from __future__ import annotations

import numpy as np
import pytest

import optiland.backend as be
from optiland.coordinate_system import CoordinateSystem
from optiland.materials import IdealMaterial
from optiland.nonsequential import (
    AbsorbingComponent,
    AnnularPlaneGeometry,
    CollimatedSourceConfig,
    FinitePlaneGeometry,
    IrradianceDetectorConfig,
    LensConfig,
    MirrorConfig,
    NSQScene,
    Spectrum,
)
from optiland.nonsequential.backends.base import UnsupportedSceneError
from optiland.nonsequential.backends.numpy_backend import NumpyBackend
from optiland.nonsequential.ir.scene_ir import SamplingPolicy
from optiland.nonsequential.materials.nsq_material import NSQMaterial
from tests.utils import assert_allclose

BEAM = 10.0
NUM_RAYS = 100_000


@pytest.fixture
def torch_grad():
    """The torch backend in double precision with gradients on."""
    torch = pytest.importorskip("torch")
    be.set_backend("torch")
    be.set_precision("float64")
    be.grad_mode.enable()
    yield torch
    be.grad_mode.disable()
    be.set_precision("float32")
    be.set_backend("numpy")


def beam_scene(edge_width, detector_z=100.0, pixels=30):
    """A uniform 1 W beam of radius 10 mm along z, and a detector."""
    scene = NSQScene()
    config = CollimatedSourceConfig(
        spectrum=Spectrum.monochromatic(0.55), aperture_radius=BEAM
    )
    scene.add_source("beam", CoordinateSystem(z=0.0), config)
    config = IrradianceDetectorConfig(
        width=60.0, height=60.0, num_pixels_x=pixels, num_pixels_y=pixels
    )
    scene.add_detector("D", CoordinateSystem(z=detector_z), config)
    scene.sampling_policy = SamplingPolicy(edge_width=edge_width)
    return scene


def add_stop(scene, geometry, name="stop", **position):
    position = {"z": 50.0, **position}
    scene.add_component(
        name, AbsorbingComponent(CoordinateSystem(**position), geometry)
    )


def flux(scene, seed=1, num_rays=NUM_RAYS):
    result = scene.trace(num_rays, seed=seed)
    assert result.flux_conservation_error < 1e-9
    return result.detectors["D"].total_flux


def assert_gradient(value, expected, edge_length, width):
    """Within four standard errors of the expected derivative.

    One ray in the edge adds ``(pi / width) * tan`` or ``cot`` of the draw, whose
    mean square over the edge is ``pi**2 / (2 width)`` per unit length.
    """
    density = 1.0 / (np.pi * BEAM**2)
    error = (edge_length * density * np.pi**2 / (2 * width) / NUM_RAYS) ** 0.5
    assert abs(float(value) - expected) < 4 * error
    assert 4 * error < 0.25 * abs(expected)


@pytest.mark.parametrize("width", [0.5, 1.0])
def test_radius_of_an_opening(torch_grad, width):
    radius = torch_grad.tensor(5.0, requires_grad=True)
    scene = beam_scene(width)
    add_stop(scene, AnnularPlaneGeometry(radius, 20.0))
    passed = flux(scene)
    passed.backward()
    assert_allclose(float(passed.detach()), 0.25, atol=4e-3)
    assert_gradient(radius.grad, 2 * 5.0 / BEAM**2, 2 * np.pi * 5.0, width)


def test_radius_of_an_obstacle(torch_grad):
    radius = torch_grad.tensor(5.0, requires_grad=True)
    scene = beam_scene(1.0)
    add_stop(scene, FinitePlaneGeometry(aperture_radius=radius))
    flux(scene).backward()
    assert_gradient(radius.grad, -2 * 5.0 / BEAM**2, 2 * np.pi * 5.0, 1.0)


def test_width_and_height_of_a_blade(torch_grad):
    width = torch_grad.tensor(8.0, requires_grad=True)
    height = torch_grad.tensor(6.0, requires_grad=True)
    scene = beam_scene(1.0)
    add_stop(scene, FinitePlaneGeometry(width=width, height=height))
    flux(scene).backward()
    area = np.pi * BEAM**2
    # Both edges move by half of the change.
    assert_gradient(2 * width.grad, -2 * 6.0 / area, 2 * 6.0, 1.0)
    assert_gradient(2 * height.grad, -2 * 8.0 / area, 2 * 8.0, 1.0)


def test_rim_of_a_mirror(torch_grad):
    radius = torch_grad.tensor(6.0, requires_grad=True)
    scene = beam_scene(1.0, detector_z=-20.0)
    config = MirrorConfig(radius=-200.0, reflectance=0.5, aperture_radius=radius)
    scene.add_mirror("mirror", CoordinateSystem(z=50.0), config)
    reflected = flux(scene)
    reflected.backward()
    assert_allclose(float(reflected.detach()), 0.5 * 0.36, atol=4e-3)
    assert_gradient(2 * radius.grad, 2 * 6.0 / BEAM**2, 2 * np.pi * 6.0, 1.0)


def test_two_overlapping_openings(torch_grad):
    """Each circle's gradient is the length of its arc inside the other."""
    radii = [torch_grad.tensor(r, requires_grad=True) for r in (5.0, 4.0)]
    offset = 4.5
    scene = beam_scene(0.5)
    add_stop(scene, AnnularPlaneGeometry(radii[0], 30.0), "first", z=40.0)
    add_stop(scene, AnnularPlaneGeometry(radii[1], 30.0), "second", z=60.0, x=offset)
    flux(scene).backward()
    for a, b, gradient in ((5.0, 4.0, radii[0].grad), (4.0, 5.0, radii[1].grad)):
        half_angle = np.arccos((a**2 + offset**2 - b**2) / (2 * a * offset))
        arc = 2 * a * half_angle
        assert_gradient(gradient, arc / (np.pi * BEAM**2), arc, 0.5)


def height_behind_lens(h, curvature_radius, index, distance):
    """Height of an axial ray behind a flat-convex lens face at z = 0."""
    sag = curvature_radius - np.sqrt(curvature_radius**2 - h**2)
    angle = np.arcsin(h / curvature_radius)
    inner = angle - np.arcsin(np.sin(angle) / index)
    h_back = h - np.tan(inner) * (4.0 - sag)
    outer = np.arcsin(index * np.sin(inner))
    return h_back - np.tan(outer) * (distance - 4.0)


def test_lens_that_steers_light_through_an_opening(torch_grad):
    """The edge is fixed, and the beam moves over it."""
    index, distance, opening = 1.5, 40.0, 4.0

    def passed_flux(curvature_radius):
        low, high = 0.0, BEAM
        for _ in range(60):
            middle = 0.5 * (low + high)
            height = height_behind_lens(middle, curvature_radius, index, distance)
            low, high = (middle, high) if height < opening else (low, middle)
        return (low / BEAM) ** 2

    radius = torch_grad.tensor(50.0, requires_grad=True)
    scene = beam_scene(0.4)
    config = LensConfig(
        r1=radius,
        r2=np.inf,
        thickness=4.0,
        material=NSQMaterial(IdealMaterial(index)),
        front_aperture_radius=15.0,
    )
    scene.add_lens("lens", CoordinateSystem(z=10.0), config)
    add_stop(scene, AnnularPlaneGeometry(opening, 30.0), z=10.0 + distance)
    passed = flux(scene)
    passed.backward()
    slope = (passed_flux(50.0 + 1e-4) - passed_flux(50.0 - 1e-4)) / 2e-4
    # Two bare faces pass (1 - 0.04)**2 of the light.
    transmission = 0.96**2
    assert_allclose(float(passed.detach()), transmission * passed_flux(50.0), atol=5e-3)
    assert_allclose(float(radius.grad), transmission * slope, rtol=0.1)


def test_gradient_of_the_map_sits_at_the_edge(torch_grad):
    pixel = torch_grad.arange(30.0) * 2.0 - 29.0
    distance = (pixel[None, :] ** 2 + pixel[:, None] ** 2) ** 0.5
    near = (abs(distance - 6.0) < 3.5).reshape(-1)
    for inside_ring in (True, False):
        radius = torch_grad.tensor(6.0, requires_grad=True)
        scene = beam_scene(0.5, pixels=30)
        add_stop(scene, AnnularPlaneGeometry(radius, 20.0))
        data = scene.trace(NUM_RAYS, seed=1).detectors["D"].data.reshape(-1)
        data[near if inside_ring else ~near].sum().backward()
        if inside_ring:
            assert abs(float(radius.grad)) > 0.0
        else:
            assert float(radius.grad) == 0.0


def test_opening_is_found_by_gradient_descent(torch_grad):
    """The opening that passes a given share of the beam."""
    radius = torch_grad.tensor(4.0, requires_grad=True)
    optimizer = torch_grad.optim.Adam([radius], lr=0.3)
    for step in range(60):
        optimizer.zero_grad()
        scene = beam_scene(1.0)
        add_stop(scene, AnnularPlaneGeometry(radius, 20.0))
        ((flux(scene, seed=step, num_rays=5000) - 0.49) ** 2).backward()
        optimizer.step()
    assert_allclose(float(radius.detach()), 7.0, atol=0.15)


def test_sharp_edges_have_no_gradient(torch_grad):
    radius = torch_grad.tensor(5.0, requires_grad=True)
    scene = beam_scene(0.0)
    add_stop(scene, AnnularPlaneGeometry(radius, 20.0))
    passed = flux(scene)
    if passed.requires_grad:
        (gradient,) = torch_grad.autograd.grad(passed, radius, allow_unused=True)
        assert gradient is None or float(gradient) == 0.0


def test_result_does_not_depend_on_batches_or_backend():
    def run(batch_size):
        scene = beam_scene(1.0)
        add_stop(scene, AnnularPlaneGeometry(5.0, 20.0))
        result = scene.trace(4000, seed=2, batch_size=batch_size)
        return be.to_numpy(result.detectors["D"].data)

    reference = run(4000)
    assert_allclose(run(300), reference, atol=1e-12)
    pytest.importorskip("torch")
    be.set_backend("torch")
    try:
        assert_allclose(run(4000), reference, atol=1e-6)
    finally:
        be.set_backend("numpy")


def test_closed_bodies_keep_sharp_edges(set_test_backend):
    def run(width):
        scene = beam_scene(width)
        config = LensConfig(
            r1=40.0,
            r2=-40.0,
            thickness=6.0,
            material="N-BK7",
            front_aperture_radius=7.0,
        )
        scene.add_lens("lens", CoordinateSystem(z=20.0), config)
        return scene.trace(3000, seed=1).detectors["D"].data

    assert_allclose(run(1.0), run(0.0), atol=0.0)


@pytest.mark.parametrize("width, match", [(-1.0, "negative"), (12.0, "too wide")])
def test_unusable_widths_are_refused(width, match):
    scene = beam_scene(width)
    add_stop(scene, AnnularPlaneGeometry(5.0, 20.0))
    with pytest.raises(ValueError, match=match):
        scene.trace(10)


def test_backend_without_soft_edges_refuses_the_scene():
    class Plain(NumpyBackend):
        supports_soft_edges = False

    scene = beam_scene(1.0)
    with pytest.raises(UnsupportedSceneError, match="edge"):
        scene.trace(10, backend=Plain())
