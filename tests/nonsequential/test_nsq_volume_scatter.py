"""Scattering inside a medium in the non-sequential engine."""

from __future__ import annotations

import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

import optiland.backend as be
from optiland.coordinate_system import CoordinateSystem
from optiland.materials.ideal import IdealMaterial
from optiland.nonsequential import (
    VACUUM,
    CollimatedSourceConfig,
    FarFieldDetectorConfig,
    IrradianceDetectorConfig,
    LensConfig,
    NSQMaterial,
    NSQScene,
    PointSourceConfig,
    RefractiveComponent,
    Spectrum,
    VolumeScatter,
)
from optiland.nonsequential.backends._trace_phases import BounceHits, TraceStats
from optiland.nonsequential.backends._volume_scatter import (
    _sample_cosine,
    scatter_in_volume,
)
from optiland.nonsequential.backends.base import UnsupportedSceneError
from optiland.nonsequential.backends.numpy_backend import NumpyBackend
from optiland.nonsequential.backends.torch_backend import TorchBackend
from optiland.nonsequential.components.geometry.analytic.plane import PlaneGeometry
from optiland.nonsequential.ir.lower import lower
from optiland.nonsequential.paths import ghost_order
from optiland.nonsequential.path_recording import PathRecorder
from optiland.nonsequential.ray_bundle import NSQRayBundle
from optiland.nonsequential.rng import NSQRng
from optiland.nonsequential.serialization import scene_from_dict, scene_to_dict
from tests.utils import assert_allclose

WAVELENGTH = 0.55
SPECTRUM = Spectrum.monochromatic(WAVELENGTH)


def _medium(mu_s, g=0.0, mu_a=0.0, n=1.0) -> NSQMaterial:
    """A medium with coefficients in 1/mm."""
    if n == 1.0 and mu_a == 0.0:
        return NSQMaterial(volume_scatter=VolumeScatter(mu_s, g))
    k = mu_a * WAVELENGTH * 1e-3 / (4.0 * math.pi)
    return NSQMaterial(IdealMaterial(n=n, k=k), volume_scatter=VolumeScatter(mu_s, g))


def _slab(medium, thickness: float, splat: str = "hard") -> NSQScene:
    """A thin beam onto an endless slab, with a detector on either side."""
    scene = NSQScene()
    scene.add_source(
        "S",
        CoordinateSystem(z=-0.5),
        CollimatedSourceConfig(spectrum=SPECTRUM, total_flux=1.0, aperture_radius=0.1),
    )
    faces = (("entry", 0.0, VACUUM, medium), ("exit", thickness, medium, VACUUM))
    for name, z, front, back in faces:
        scene.add_component(
            name,
            RefractiveComponent(CoordinateSystem(z=z), PlaneGeometry(), front, back),
        )
    config = IrradianceDetectorConfig(
        width=1e4, height=1e4, num_pixels_x=2, num_pixels_y=2, splat=splat
    )
    scene.add_detector("behind", CoordinateSystem(z=thickness + 0.1), config)
    scene.add_detector("before", CoordinateSystem(z=-1.0), config)
    return scene


def _flux(result, name: str) -> float:
    return float(be.to_numpy(result.detectors[name].total_flux))


def test_slab_matches_published_table(set_test_backend):
    # Reflected and transmitted fractions of a slab without index step, from
    # van de Hulst, Multiple Light Scattering (1980), as tabulated by Wang,
    # Jacques and Zheng, Comput. Methods Programs Biomed. 47, 131 (1995).
    result = _slab(_medium(9.0, 0.75, mu_a=1.0), 0.2).trace(
        num_rays=200_000, max_depth=100, seed=3
    )
    assert _flux(result, "before") == pytest.approx(0.09739, abs=0.0025)
    assert _flux(result, "behind") == pytest.approx(0.66096, abs=0.0035)
    assert result.flux_conservation_error < 1e-5


def test_deep_medium_with_index_step_matches_published_value():
    # Giovanelli, Optica Acta 2, 153 (1955): a deep medium of index 1.5 with
    # isotropic scattering reflects 0.2600, tabulated in the same paper.
    result = _slab(_medium(9.0, 0.0, mu_a=1.0, n=1.5), 50.0).trace(
        num_rays=200_000, max_depth=400, seed=5
    )
    assert _flux(result, "before") == pytest.approx(0.2600, abs=0.004)
    assert result.num_rays_depth_killed == 0


def test_unscattered_beam_follows_the_exponential_law(set_test_backend):
    # A detector the size of the beam, far behind the slab, sees little else.
    scene = _slab(_medium(0.4), 2.0)
    scene.add_detector(
        "far",
        CoordinateSystem(z=2000.0),
        IrradianceDetectorConfig(width=0.4, height=0.4, splat="hard"),
    )
    scene.detectors[0].absorb = False
    result = scene.trace(num_rays=100_000, max_depth=200, seed=1)
    assert _flux(result, "far") == pytest.approx(math.exp(-0.8), abs=0.006)
    # Nothing is absorbed, so all light comes out of one of the faces.
    total = _flux(result, "before") + _flux(result, "behind")
    assert total == pytest.approx(1.0, abs=1e-3)


@pytest.mark.parametrize("g", [-0.6, 0.0, 1e-7, 0.3, 0.95])
def test_scattering_angle_distribution(g):
    u = (np.arange(200_000) + 0.5) / 200_000
    cosine = _sample_cosine(u, np.full_like(u, g))
    # Legendre moments of the Henyey-Greenstein function are powers of g.
    assert_allclose(cosine.mean(), g, atol=1e-6)
    assert_allclose((1.5 * cosine**2 - 0.5).mean(), g**2, atol=1e-6)


@pytest.mark.parametrize("direction", [(0, 0, 0), (0.7, 0.3, 0), (math.pi, 0, 0)])
def test_mean_direction_after_scattering(set_test_backend, direction):
    # A narrow beam inside an endless medium: after n events its mean
    # direction has shrunk by g**n and has no part across the beam.
    if be.get_backend() == "torch":
        # Sources inside a medium read its index as a plain array.
        be.grad_mode.disable()
    g = 0.8
    rx, ry, rz = direction
    scene = NSQScene()
    scene.add_source(
        "S",
        CoordinateSystem(rx=rx, ry=ry, rz=rz),
        CollimatedSourceConfig(
            spectrum=SPECTRUM, aperture_radius=1e-3, medium=_medium(1.0, g)
        ),
    )
    # A scene needs a detector; no ray gets this far in three events.
    scene.add_detector("far", CoordinateSystem(z=1e4), FarFieldDetectorConfig())
    result = scene.trace(num_rays=40_000, max_depth=3, seed=2, record_paths=True)
    events = result.ray_paths["events"]
    axis = np.array([events[0][c] for c in "LMN"])
    dirs = np.stack([events[c] for c in "LMN"], axis=1)
    assert_allclose(np.linalg.norm(dirs, axis=1), 1.0, atol=1e-6)
    for bounce in range(4):
        rows = (events["bounce"] == bounce) & (events["event_type"] != "death")
        if bounce == 3:
            rows = events["event_type"] == "death"
        assert_allclose(dirs[rows].mean(axis=0), g**bounce * axis, atol=0.012)
    steps = events[(events["event_type"] == "hit") & (events["bounce"] == 0)]
    path = np.stack([steps[c] for c in "xyz"], axis=1) @ axis
    assert path.mean() == pytest.approx(1.0, abs=0.02)
    assert set(events["component_name"]) == {
        "source_0",
        "volume_scatter",
        "depth_killed",
    }


def test_result_does_not_depend_on_batch_size():
    scene = _slab(_medium(5.0, 0.5, mu_a=0.2, n=1.4), 0.5)
    results = [
        scene.trace(num_rays=5_000, max_depth=100, seed=7, batch_size=size)
        for size in (5_000, 700)
    ]
    for name in ("before", "behind"):
        assert _flux(results[0], name) == pytest.approx(_flux(results[1], name))


def test_backends_agree():
    fluxes = []
    for name in ("numpy", "torch"):
        be.set_backend(name)
        if name == "torch":
            be.set_precision("float64")
        result = _slab(_medium(5.0, 0.5, mu_a=0.2, n=1.4), 0.5).trace(
            num_rays=5_000, max_depth=100, seed=7
        )
        fluxes.append([_flux(result, d) for d in ("before", "behind")])
    be.set_precision("float32")
    be.set_backend("numpy")
    assert_allclose(fluxes[0], fluxes[1], rtol=1e-9)


def test_scene_without_scattering_is_unchanged(set_test_backend):
    plain = NSQMaterial(IdealMaterial(n=1.5))
    still = NSQMaterial(IdealMaterial(n=1.5), volume_scatter=VolumeScatter(0.0))
    fluxes = [
        _flux(_slab(m, 1.0).trace(num_rays=2_000, seed=1), "behind")
        for m in (plain, still)
    ]
    assert fluxes[0] == fluxes[1]


@pytest.fixture
def torch_float64():
    torch = pytest.importorskip("torch")
    be.set_backend("torch")
    be.set_precision("float64")
    be.grad_mode.enable()
    yield torch
    be.grad_mode.disable()
    be.set_precision("float32")
    be.set_backend("numpy")


@pytest.mark.parametrize("parameter", ["coefficient", "anisotropy"])
def test_gradient_matches_difference_quotient(torch_float64, parameter):
    torch = torch_float64
    start = {"coefficient": 2.0, "anisotropy": 0.5}

    def transmitted(value, seed):
        values = {**start, parameter: value}
        medium = _medium(values["coefficient"], values["anisotropy"], mu_a=0.5)
        result = _slab(medium, 0.5, "bilinear").trace(num_rays=60_000, max_depth=40, seed=seed)
        return result.detectors["behind"].total_flux

    value = torch.tensor(start[parameter], requires_grad=True)
    transmitted(value, 1).backward()
    h = 0.2
    with torch.no_grad():
        quotient = (
            transmitted(start[parameter] + h, 2) - transmitted(start[parameter] - h, 2)
        ) / (2 * h)
    assert float(value.grad) == pytest.approx(float(quotient), rel=0.12)


def test_backscatter_gradient(torch_float64):
    # For pure backscatter the light stays on one line and a slab transmits
    # 1 / (1 + mu * d).
    mu = torch_float64.tensor(0.8, requires_grad=True)
    scene = _slab(_medium(mu, -0.9999), 1.0, "bilinear")
    result = scene.trace(num_rays=50_000, max_depth=60, seed=1)
    transmitted = result.detectors["behind"].total_flux
    transmitted.backward()
    assert float(transmitted) == pytest.approx(1.0 / 1.8, rel=0.02)
    assert float(mu.grad) == pytest.approx(-1.0 / 1.8**2, rel=0.05)


def test_gradient_with_respect_to_the_distance_to_the_hit(torch_float64):
    torch, n, mu = torch_float64, 200_000, 0.7
    d = torch.tensor(1.5, requires_grad=True)
    be.grad_mode.disable()
    rays = NSQRayBundle(
        **{name: be.zeros(n) for name in ("x", "y", "z", "L", "M")},
        **{name: be.ones(n) for name in ("N", "flux", "wavelength", "n_current")},
        bounce=torch.zeros(n, dtype=torch.int32),
        alive=torch.ones(n, dtype=torch.bool),
        ray_id=np.arange(n),
        k_current=be.zeros(n),
    )
    rays.scatter_coefficient, rays.scatter_anisotropy = mu * be.ones(n), be.zeros(n)
    hits = BounceHits(
        t_min=d * be.ones(n),
        normals=None,
        n_geom=None,
        comp_idx=np.zeros(n, dtype=int),
        det_idx=np.full(n, -1),
        det_t_safe=be.zeros(n),
        comp_first=np.ones(n, dtype=bool),
        det_first=np.zeros(n, dtype=bool),
        any_comp_hit=np.ones(n, dtype=bool),
        any_det_hit=np.zeros(n, dtype=bool),
    )
    ctx = SimpleNamespace(
        rng=NSQRng(1), stats=TraceStats(), path_recorder=PathRecorder(False, n, 1)
    )
    scatter_in_volume(rays, hits, ctx)
    survival = math.exp(-mu * 1.5)
    reached = (rays.flux * be.array(hits.comp_first)).sum() / n
    (slope,) = torch.autograd.grad(reached, d, retain_graph=True)
    assert float(reached) == pytest.approx(survival, rel=0.01)
    assert float(slope) == pytest.approx(-mu * survival, rel=0.01)
    # Sum of the depths of the events, integral of mu z exp(-mu z) up to d.
    (slope,) = torch.autograd.grad((rays.flux * rays.z).sum() / n, d)
    assert float(slope) == pytest.approx(mu * 1.5 * survival, rel=0.02)


def test_source_inside_the_medium_fills_all_directions():
    scene = NSQScene()
    scene.add_source(
        "S",
        CoordinateSystem(),
        PointSourceConfig(spectrum=SPECTRUM, half_angle_deg=5.0, medium=_medium(1.0)),
    )
    scene.add_detector("far", CoordinateSystem(z=0.1), FarFieldDetectorConfig())
    result = scene.trace(num_rays=2_000, max_depth=20, seed=1)
    assert result.num_rays_escaped == 0
    assert result.num_rays_depth_killed > 0
    assert result.flux_conservation_error < 1e-6


def test_scene_round_trips_through_json():
    scene = NSQScene()
    glass = NSQMaterial.from_glass("N-BK7")
    glass.volume_scatter = VolumeScatter(0.3, 0.6)
    scene.add_lens(
        "L",
        CoordinateSystem(),
        LensConfig(50.0, -50.0, 4.0, glass, front_aperture_radius=5.0),
    )
    scene.add_source(
        "S",
        CoordinateSystem(z=-10),
        CollimatedSourceConfig(
            spectrum=SPECTRUM,
            aperture_radius=1.0,
            medium=NSQMaterial(volume_scatter=VolumeScatter(0.01)),
        ),
    )
    scene.add_detector("far", CoordinateSystem(z=50), FarFieldDetectorConfig())
    loaded = scene_from_dict(json.loads(json.dumps(scene_to_dict(scene))))
    interior = loaded.surfaces[0].material_back
    assert interior.volume_scatter == VolumeScatter(0.3, 0.6)
    assert interior.optiland_material.name == "N-BK7"
    assert loaded.sources[0].medium.volume_scatter == VolumeScatter(0.01, 0.0)
    fluxes = [
        s.trace(num_rays=2_000, seed=1).total_flux_escaped for s in (scene, loaded)
    ]
    assert fluxes[0] == pytest.approx(fluxes[1])


def test_ir_describes_each_scattering_medium():
    clear, milky = NSQMaterial.from_glass("N-BK7"), NSQMaterial.from_glass("N-BK7")
    milky.volume_scatter = VolumeScatter(0.3, 0.6)
    scene = _slab(milky, 1.0)
    scene.add_component(
        "clear",
        RefractiveComponent(CoordinateSystem(z=5), PlaneGeometry(), VACUUM, clear),
    )
    found = [m.volume_scatter for m in lower(scene).media if m.name == "N-BK7"]
    expected = {"kind": "henyey_greenstein", "coefficient": 0.3, "anisotropy": 0.6}
    assert found == [expected, None]


def test_path_signatures_are_refused():
    scene = _slab(_medium(1.0), 1.0)
    with pytest.raises(NotImplementedError, match="record_paths"):
        scene.trace(num_rays=10, paths=True)
    scene = _slab(_medium(1.0), 1.0)
    scene.add_detector(
        "ghosts",
        CoordinateSystem(z=3.0),
        IrradianceDetectorConfig(width=1.0, height=1.0, path_filter=ghost_order(2)),
    )
    with pytest.raises(NotImplementedError, match="record_paths"):
        scene.trace(num_rays=10)


def test_backend_without_support_refuses_the_scene():
    class Old(NumpyBackend):
        supports_volume_scatter = False

    with pytest.raises(UnsupportedSceneError, match="scattering inside a medium"):
        _slab(_medium(1.0), 1.0).trace(num_rays=10, backend=Old())
    assert TorchBackend.supports_volume_scatter


@pytest.mark.parametrize(
    ("coefficient", "anisotropy"), [(-1.0, 0.0), (math.inf, 0.0), (1.0, 1.0)]
)
def test_invalid_parameters(coefficient, anisotropy):
    with pytest.raises(ValueError, match="must be"):
        VolumeScatter(coefficient, anisotropy)
