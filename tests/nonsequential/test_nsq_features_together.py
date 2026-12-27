"""Polarization, volume scatter, soft edges, replay and fast paths in one scene."""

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
    IrradianceDetectorConfig,
    LensConfig,
    NSQScene,
    Spectrum,
    VolumeScatter,
)
from optiland.nonsequential.backends import _intersect
from optiland.nonsequential.backends.torch_backend import TorchBackend
from optiland.nonsequential.ir import interpreter
from optiland.nonsequential.ir.scene_ir import SamplingPolicy
from optiland.nonsequential.materials.nsq_material import NSQMaterial
from tests.utils import assert_allclose, assert_bits_equal


def cloudy_lens(coefficient=0.05, opening=4.0):
    """A lens of scattering glass behind a stop with a soft edge."""
    scene = NSQScene()
    config = CollimatedSourceConfig(
        spectrum=Spectrum.monochromatic(0.55), aperture_radius=6.0
    )
    scene.add_source("s", CoordinateSystem(z=0.0), config)
    stop = AnnularPlaneGeometry(opening, 20.0)
    scene.add_component("stop", AbsorbingComponent(CoordinateSystem(z=5.0), stop))
    glass = NSQMaterial(
        IdealMaterial(1.5), volume_scatter=VolumeScatter(coefficient, 0.8)
    )
    config = LensConfig(
        r1=40.0, r2=-40.0, thickness=6.0, material=glass, front_aperture_radius=8.0
    )
    scene.add_lens("lens", CoordinateSystem(z=10.0), config)
    config = IrradianceDetectorConfig(
        width=40.0, height=40.0, num_pixels_x=16, num_pixels_y=16
    )
    scene.add_detector("D", CoordinateSystem(z=50.0), config)
    scene.sampling_policy = SamplingPolicy(edge_width=0.5)
    return scene


def test_fast_paths_keep_the_bits(monkeypatch):
    maps = []
    for tree_min, fraction in ((10**9, -1.0), (2, 1.0)):
        monkeypatch.setattr(_intersect, "_TREE_MIN", tree_min)
        monkeypatch.setattr(interpreter, "_GATHER_FRACTION", fraction)
        result = cloudy_lens().trace(5000, seed=3, polarized=True)
        assert result.flux_conservation_error < 1e-6
        maps.append(result.detectors["D"].data)
    assert_bits_equal(*maps)
    assert np.count_nonzero(maps[0]) > 20


def test_replay_gives_the_gradients_of_the_graph():
    torch = pytest.importorskip("torch")
    be.set_backend("torch")
    be.set_precision("float64")
    try:
        outcomes = []
        for mode in ("autograd", "replay"):
            params = [torch.tensor(v, requires_grad=True) for v in (0.05, 4.0)]
            result = cloudy_lens(*params).trace(
                3000,
                seed=3,
                batch_size=800,
                backend=TorchBackend(gradient_mode=mode),
                polarized=True,
            )
            loss = (result.detectors["D"].data ** 2).sum()
            outcomes.append(torch.autograd.grad(loss, params))
        for expected, actual in zip(*outcomes, strict=True):
            assert float(expected) != 0.0
            assert_allclose(actual, expected, rtol=1e-6, atol=0.0)
    finally:
        be.set_precision("float32")
        be.set_backend("numpy")
