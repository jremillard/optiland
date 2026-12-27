"""``TorchBackend(gradient_mode="replay")`` against the ordinary graph."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

import optiland.backend as be
from optiland.coordinate_system import CoordinateSystem
from optiland.nonsequential import (
    CollimatedSourceConfig,
    FarFieldDetectorConfig,
    IrradianceDetectorConfig,
    LensConfig,
    NSQScene,
    RayDatabaseConfig,
    Spectrum,
)
from optiland.nonsequential.backends import _replay
from optiland.nonsequential.backends.torch_backend import TorchBackend
from optiland.nonsequential.testing import run_conformance
from tests.utils import assert_allclose

NUM_RAYS = 3000


@pytest.fixture(autouse=True, params=[True, False], ids=["grad_mode", "plain"])
def torch_float64(request):
    """Double precision, with and without gradients on new arrays."""
    be.set_backend("torch")
    be.set_precision("float64")
    be.grad_mode.requires_grad = request.param
    yield
    be.grad_mode.disable()
    be.set_precision("float32")
    be.set_backend("numpy")


def parameter(value):
    return torch.tensor(value, dtype=torch.float64, requires_grad=True)


def lens_scene(radius, total_flux=1.0, z=60.0):
    """A lens, a detector that lets light pass, and three that end it."""
    scene = NSQScene()
    config = CollimatedSourceConfig(
        spectrum=Spectrum.monochromatic(0.55),
        total_flux=total_flux,
        aperture_radius=8.0,
    )
    scene.add_source("s", CoordinateSystem(z=0.0), config)
    config = LensConfig(
        r1=radius,
        r2=-50.0,
        thickness=5.0,
        material="N-BK7",
        front_aperture_radius=10.0,
    )
    scene.add_lens("l", CoordinateSystem(z=10.0), config)
    size = {"width": 30.0, "height": 30.0, "num_pixels_x": 16, "num_pixels_y": 16}
    config = IrradianceDetectorConfig(**size, absorb=False)
    scene.add_detector("tap", CoordinateSystem(z=30.0), config)
    scene.add_detector("D", CoordinateSystem(z=z), IrradianceDetectorConfig(**size))
    config = RayDatabaseConfig(width=80.0, height=80.0)
    scene.add_detector("rays", CoordinateSystem(z=80.0), config)
    scene.add_detector("back", CoordinateSystem(z=-20.0), FarFieldDetectorConfig())
    return scene


def run(scene, mode, batch_size=700, **kwargs):
    backend = TorchBackend(gradient_mode=mode)
    return scene.trace(
        NUM_RAYS, seed=3, batch_size=batch_size, backend=backend, **kwargs
    )


def loss_of(result):
    """Not linear in the maps, and uses two detectors."""
    maps = result.detectors
    return (maps["D"].data ** 2).sum() * maps["tap"].data[:100].sum()


@pytest.mark.parametrize("batch_size", [100, 700, 5000])
def test_same_maps_and_gradients(batch_size):
    outcomes = []
    for mode in ("autograd", "replay"):
        radius, flux = parameter(50.0), parameter(2.0)
        result = run(lens_scene(radius, flux), mode, batch_size)
        loss = loss_of(result)
        gradients = torch.autograd.grad(loss, (radius, flux))
        outcomes.append((result.detectors["D"].data.detach(), *gradients))
        assert all(abs(float(g)) > 0.0 for g in gradients)
    for expected, actual in zip(*outcomes, strict=True):
        assert_allclose(actual, expected, rtol=1e-10, atol=0.0)


def test_parameters_computed_from_shared_leaves():
    """Both a leaf and a value derived from it are in the scene."""
    outcomes = []
    for mode in ("autograd", "replay"):
        leaf = parameter(2.0)
        curvature = torch.exp(-2.0 * leaf)
        loss_of(run(lens_scene(1.0 / curvature, leaf), mode)).backward()
        outcomes.append(leaf.grad)
    assert_allclose(outcomes[1], outcomes[0], rtol=1e-10, atol=0.0)


def test_same_scene_traced_twice_before_backward():
    outcomes = []
    for mode in ("autograd", "replay"):
        radius = parameter(50.0)
        scene = lens_scene(radius)
        first = loss_of(run(scene, mode))
        second = loss_of(run(scene, mode, max_depth=4))
        (first - 3.0 * second).backward()
        outcomes.append(radius.grad)
    assert_allclose(outcomes[1], outcomes[0], rtol=1e-10, atol=0.0)


def test_backward_leaves_the_collected_data_alone():
    scene = lens_scene(parameter(50.0))
    result = run(scene, "replay")

    def collected():
        by_name = dict(zip(scene.detector_names, scene.detectors, strict=True))
        return (
            be.to_numpy(by_name["D"].get_result().data).copy(),
            by_name["rays"].get_result().x.copy(),
            by_name["back"].get_result().intensity.copy(),
        )

    before = collected()
    loss_of(result).backward()
    for expected, actual in zip(before, collected(), strict=True):
        assert_allclose(actual, expected, atol=0.0)


def test_replay_keeps_no_graph():
    """Graph nodes alive after the trace do not grow with the number of rays."""

    def alive_after(num_rays):
        scene = lens_scene(parameter(50.0))
        backend = TorchBackend(gradient_mode="replay")
        result = scene.trace(num_rays, seed=1, batch_size=500, backend=backend)
        node = result.detectors["D"].data.grad_fn
        seen = set()
        stack = [node]
        while stack:
            item = stack.pop()
            if item is not None and item not in seen:
                seen.add(item)
                stack.extend(child for child, _ in item.next_functions)
        return len(seen)

    assert alive_after(500) == alive_after(3000) < 100


@pytest.mark.parametrize("change", ["parameter", "scene"])
def test_changed_scene_is_refused(change):
    radius = parameter(50.0)
    scene = lens_scene(radius)
    loss = loss_of(run(scene, "replay"))
    if change == "parameter":
        with torch.no_grad():
            radius += 0.5
    else:
        scene.remove_component("l")
    with pytest.raises(RuntimeError, match="changed between"):
        loss.backward()
    assert radius.grad is None


def test_parameter_that_was_not_found_is_refused(monkeypatch):
    radius, flux = parameter(50.0), parameter(1.0)
    scene = lens_scene(radius, flux)
    monkeypatch.setattr(_replay, "scene_leaves", lambda scene: {id(flux): flux})
    loss = loss_of(run(scene, "replay"))
    with pytest.raises(RuntimeError, match="no object of the scene holds"):
        loss.backward()


def test_scene_without_parameters_has_no_gradient():
    be.grad_mode.disable()
    data = run(lens_scene(50.0), "replay").detectors["D"].data
    assert not data.requires_grad


def test_unknown_mode_is_refused():
    with pytest.raises(ValueError, match="gradient_mode"):
        TorchBackend(gradient_mode="other")


def test_conformance_kit():
    """Mirrors, coatings, scatter and glass against finite differences."""
    report = run_conformance(TorchBackend(gradient_mode="replay"), "gradient")
    assert report.passed, str(report)
