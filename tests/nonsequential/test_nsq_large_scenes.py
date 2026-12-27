"""Fast paths for scenes with many surfaces give the results of the plain ones."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

import optiland.backend as be
from optiland.coordinate_system import CoordinateSystem
from optiland.nonsequential import (
    AbsorbingComponent,
    CollimatedSourceConfig,
    IrradianceDetectorConfig,
    LambertianBSDF,
    MirrorConfig,
    NSQScene,
    PlaneGeometry,
    Spectrum,
    SurfaceConfig,
)
from optiland.nonsequential.backends import _intersect
from optiland.nonsequential.backends._sphere_tree import SphereTree
from optiland.nonsequential.ir import interpreter
from optiland.nonsequential.ir.scene_ir import SamplingPolicy
from optiland.nonsequential.testing.scenes import lens_array_scene
from tests.utils import assert_allclose, assert_bits_equal


def switch(monkeypatch, *, fast: bool) -> None:
    """Use the fast paths for every surface, or not at all."""
    monkeypatch.setattr(_intersect, "_TREE_MIN", 2 if fast else 10**9)
    monkeypatch.setattr(interpreter, "_GATHER_FRACTION", 1.0 if fast else -1.0)


def mirror_forest() -> NSQScene:
    """Tilted lossy mirrors, some of them scattering, between absorbers."""
    scene = NSQScene()
    config = CollimatedSourceConfig(
        spectrum=Spectrum.monochromatic(0.55), aperture_radius=20.0
    )
    scene.add_source("s", CoordinateSystem(z=-40.0), config)
    rng = np.random.default_rng(4)
    for i in range(80):
        x, y, z = rng.uniform(-20.0, 20.0, 3)
        rx, ry = rng.uniform(-1.0, 1.0, 2)
        config = MirrorConfig(
            radius=30.0 if i % 2 else np.inf,
            reflectance=0.8,
            aperture_radius=4.0,
            surface=SurfaceConfig(bsdf=LambertianBSDF(0.7)) if i % 5 == 0 else None,
        )
        scene.add_mirror(f"m{i}", CoordinateSystem(x, y, z, rx, ry), config)
    stop = AbsorbingComponent(CoordinateSystem(z=60.0), PlaneGeometry())
    scene.add_component("floor", stop)
    config = IrradianceDetectorConfig(
        width=60.0, height=60.0, num_pixels_x=20, num_pixels_y=20
    )
    scene.add_detector("D", CoordinateSystem(z=50.0), config)
    return scene


def splitting_array() -> NSQScene:
    scene = lens_array_scene(5)
    scene.sampling_policy = SamplingPolicy(split_depth=2)
    return scene


@pytest.mark.parametrize(
    "build", [lambda: lens_array_scene(6), splitting_array, mirror_forest]
)
@pytest.mark.parametrize("paths", [False, True])
def test_traces_have_the_same_bits(monkeypatch, build, paths):
    results = []
    for fast in (False, True):
        switch(monkeypatch, fast=fast)
        scene = build()
        results.append(scene.trace(4000, seed=5, record_paths=200, paths=paths))
    plain, quick = results
    assert_bits_equal(quick.detectors["D"].data, plain.detectors["D"].data)
    assert_bits_equal(quick.detectors["D"].flux_sq, plain.detectors["D"].flux_sq)
    # The books are sums over arrays of another length: equal up to rounding.
    for field in dataclasses.fields(plain):
        value = getattr(plain, field.name)
        if field.name.startswith(("total_flux", "num_rays")):
            assert_allclose(getattr(quick, field.name), value, rtol=1e-12, atol=1e-15)
    error = plain.flux_conservation_error
    assert_allclose(quick.flux_conservation_error, error, atol=1e-12)
    if paths:
        assert str(quick.paths.rank("D")) == str(plain.paths.rank("D"))


def test_torch_maps_and_gradients(monkeypatch):
    torch = pytest.importorskip("torch")
    be.set_backend("torch")
    be.set_precision("float64")
    try:
        outcomes = []
        for fast in (False, True):
            switch(monkeypatch, fast=fast)
            radius = torch.tensor(3.0, dtype=torch.float64, requires_grad=True)
            result = lens_array_scene(3, radius=radius).trace(600, seed=5)
            data = result.detectors["D"].data
            (data**2).sum().backward()
            outcomes.append((data.detach(), radius.grad))
        assert float(outcomes[0][1]) != 0.0
        for plain, quick in zip(*outcomes, strict=True):
            assert_allclose(quick, plain, rtol=1e-12, atol=0.0)
    finally:
        be.set_precision("float32")
        be.set_backend("numpy")


def spheres_and_rays(kind, count=300, rays=400):
    rng = np.random.default_rng(7)
    centres = rng.uniform(-50.0, 50.0, (count, 3))
    radii = rng.uniform(0.0, 3.0, count)
    if kind == "coincident":
        centres[:] = centres[0]
    elif kind == "far away":
        centres += 1e6
    elif kind == "one huge":
        radii[17] = 1e4
    pos = centres.mean(axis=0) + rng.uniform(-80.0, 80.0, (rays, 3))
    dirs = rng.normal(size=(rays, 3)) * rng.uniform(0.1, 10.0, (rays, 1))
    return centres, radii, pos, dirs


@pytest.mark.parametrize("kind", ["plain", "coincident", "far away", "one huge"])
def test_tree_finds_the_pairs_of_a_direct_search(kind):
    centres, radii, pos, dirs = spheres_and_rays(kind)
    unit = dirs / np.linalg.norm(dirs, axis=1, keepdims=True)
    offset = centres[None] - pos[:, None]
    along = np.maximum((offset * unit[:, None]).sum(axis=2), 0.0)
    distance = np.linalg.norm(offset - along[..., None] * unit[:, None], axis=2)

    found = np.zeros(distance.shape, dtype=bool)
    ray, sphere = SphereTree(centres, radii, 1e-14).query(pos, dirs)
    assert np.all(np.diff(ray) >= 0)
    found[ray, sphere] = True
    assert found.sum() == ray.size  # no pair twice

    assert np.all(found[distance <= radii])
    # The margin lets few others through.
    margin = 1e-5 * (np.linalg.norm(pos, axis=1).max() + np.abs(centres).max() * 2)
    assert not np.any(found[distance > radii + margin])


def test_tree_of_one_sphere_and_no_rays():
    tree = SphereTree(np.zeros((1, 3)), np.ones(1), 0.0)
    ray, sphere = tree.query(np.array([[0.0, 0.5, -5.0]]), np.array([[0.0, 0.0, 1.0]]))
    assert ray.tolist() == sphere.tolist() == [0]
    assert tree.query(np.empty((0, 3)), np.empty((0, 3)))[0].size == 0


def test_grazing_rays_are_kept():
    """Rays aimed at the very rim of the mirrors, at every scale."""
    rng = np.random.default_rng(2)
    for scale in (1e-3, 1.0, 1e4):
        angle = rng.uniform(0.0, 2.0 * np.pi, 200)
        centres = scale * rng.uniform(-100.0, 100.0, (200, 3))
        rim = centres + scale * np.stack(
            [np.cos(angle), np.sin(angle), 0.0 * angle], axis=1
        )
        dirs = np.stack([-np.sin(angle), np.cos(angle), 0.0 * angle], axis=1)
        tree = SphereTree(centres, np.full(200, scale), 1e-14)
        ray, sphere = tree.query(rim - 5.0 * scale * dirs, dirs)
        pairs = set(zip(ray.tolist(), sphere.tolist(), strict=True))
        assert all((i, i) in pairs for i in range(200))
