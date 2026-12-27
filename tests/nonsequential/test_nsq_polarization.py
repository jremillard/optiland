"""Polarization in the non-sequential engine, against closed-form optics."""

from __future__ import annotations

import json

import numpy as np
import pytest

import optiland.backend as be
from optiland.coatings import (
    CartesianJonesCoating,
    FresnelCoating,
    PolarizerCoating,
    RetarderCoating,
    SimpleCoating,
    ThinFilmCoating,
)
from optiland.coordinate_system import CoordinateSystem
from optiland.materials import IdealMaterial
from optiland.nonsequential import NSQScene
from optiland.nonsequential.backends.base import TracerBackend, UnsupportedSceneError
from optiland.nonsequential.backends.numpy_backend import NumpyBackend
from optiland.nonsequential.bsdf.lambertian import LambertianBSDF
from optiland.nonsequential.components.configs import LensConfig, SurfaceConfig
from optiland.nonsequential.components.geometry import PlaneGeometry
from optiland.nonsequential.components.reflective import ReflectiveComponent
from optiland.nonsequential.components.refractive import RefractiveComponent
from optiland.nonsequential.detectors.configs import (
    IrradianceDetectorConfig,
    RayDatabaseConfig,
)
from optiland.nonsequential.ir.scene_ir import SamplingPolicy
from optiland.nonsequential.materials.nsq_material import VACUUM, NSQMaterial
from optiland.nonsequential.polarization import stokes_parameters
from optiland.nonsequential.serialization import scene_from_dict, scene_to_dict
from optiland.nonsequential.sources.base import Spectrum
from optiland.nonsequential.sources.configs import CollimatedSourceConfig
from optiland.optic import Optic
from optiland.rays import PolarizationState, PolarizedRays
from tests.utils import assert_allclose

WAVELENGTH = 0.55
SPLIT = SamplingPolicy(split_depth=1)


def glass(index=1.5, k=0.0):
    return NSQMaterial(IdealMaterial(index, k))


def linear(angle_deg=0.0):
    """Light polarized at an angle from the source's x axis."""
    a = np.radians(angle_deg)
    return PolarizationState(True, np.cos(a), np.sin(a), 0.0, 0.0)


def add_beam(scene, polarization=None, theta=0.0, medium=None, distance=10.0):
    """Thin beam to the origin, tilted by theta in the xz plane (x is p)."""
    cs = CoordinateSystem(
        x=-distance * np.sin(theta), z=-distance * np.cos(theta), ry=theta
    )
    config = CollimatedSourceConfig(
        spectrum=Spectrum.monochromatic(WAVELENGTH),
        aperture_radius=0.1,
        polarization=polarization,
        medium=medium,
    )
    scene.add_source("beam", cs, config)


def add_detector(scene, name, **position):
    config = RayDatabaseConfig(width=400.0, height=400.0)
    scene.add_detector(name, CoordinateSystem(**position), config)


def film(coating, z=0.0, rz=0.0, medium=VACUUM):
    """A coating in a single medium, so that it does not bend the light."""
    cs = CoordinateSystem(z=z, rz=rz)
    return RefractiveComponent(cs, PlaneGeometry(), medium, medium, coating=coating)


def interface(back, coating=None, front=VACUUM, **kwargs):
    cs = CoordinateSystem()
    return RefractiveComponent(
        cs, PlaneGeometry(), front, back, coating=coating, name="face", **kwargs
    )


def mirror(reflectance, **cs):
    return ReflectiveComponent(CoordinateSystem(**cs), PlaneGeometry(), reflectance)


def trace_surface(component, polarization, theta=0.0, medium=None, **kwargs):
    """Trace both waves of one surface; returns the (R, T) ray databases."""
    scene = NSQScene()
    add_beam(scene, polarization, theta, medium)
    scene.add_component("surface", component)
    add_detector(scene, "R", z=-20.0)
    add_detector(scene, "T", z=20.0)
    if be.get_backend() == "numpy":
        # Both waves of every ray, so the fluxes have no noise.
        scene.sampling_policy = SPLIT
    result = scene.trace(kwargs.pop("num_rays", 2000), seed=3, **kwargs)
    return result.detectors["R"], result.detectors["T"]


def fresnel(n1, n2, theta):
    """Textbook amplitude reflection coefficients, r_p with E_p along k x s."""
    c1 = np.cos(theta)
    c2 = np.sqrt(1 - (n1 * np.sin(theta) / n2) ** 2 + 0j)
    r_s = (n1 * c1 - n2 * c2) / (n1 * c1 + n2 * c2)
    r_p = (n2 * c1 - n1 * c2) / (n2 * c1 + n1 * c2)
    return r_s, r_p


def mean_stokes(database):
    return np.average(database.stokes, axis=0, weights=database.flux)


@pytest.mark.parametrize("theta_deg", [0.0, 30.0, 56.309932, 75.0])
def test_s_and_p_follow_the_fresnel_equations(theta_deg):
    theta = np.radians(theta_deg)
    r_s, r_p = fresnel(1.0, 1.5, theta)
    for angle, r in ((90.0, r_s), (0.0, r_p)):
        reflected, transmitted = trace_surface(interface(glass()), linear(angle), theta)
        assert_allclose(reflected.total_flux, abs(r) ** 2, atol=1e-9)
        assert_allclose(transmitted.total_flux, 1 - abs(r) ** 2, atol=1e-9)


def test_sampled_branches_agree_with_fresnel(set_test_backend):
    theta = np.radians(60.0)
    r_s, r_p = fresnel(1.0, 1.5, theta)
    reflected, _ = trace_surface(
        interface(glass()), linear(90.0), theta, num_rays=40_000
    )
    R_s = abs(r_s) ** 2
    assert_allclose(reflected.total_flux, R_s, atol=5 * (R_s / 40_000) ** 0.5)
    assert_allclose(mean_stokes(reflected), [-1, 0, 0], atol=1e-6)


def test_unpolarized_light_becomes_partly_polarized(set_test_backend):
    theta = np.radians(50.0)
    R_s, R_p = (abs(r) ** 2 for r in fresnel(1.0, 1.5, theta))
    reflected, transmitted = trace_surface(
        interface(glass()), None, theta, polarized=True
    )
    # Detectors face z, so their x axis lies in the plane of incidence (p).
    expected = (R_p - R_s) / (R_p + R_s)
    assert_allclose(mean_stokes(reflected), [expected, 0, 0], atol=1e-6)
    expected = (R_s - R_p) / (2 - R_p - R_s)
    assert_allclose(mean_stokes(transmitted), [expected, 0, 0], atol=1e-6)


def test_pile_of_plates():
    """Incoherent multiple reflections in tilted plates, at Brewster's angle."""
    theta = np.arctan(1.5)
    R_s = abs(fresnel(1.0, 1.5, theta)[0]) ** 2
    scene = NSQScene()
    add_beam(scene, None, theta)
    body = glass()
    for i in range(2):
        for z, front, back in ((0.0, VACUUM, body), (0.5, body, VACUUM)):
            scene.add_component(
                f"{i}{z}",
                RefractiveComponent(
                    CoordinateSystem(z=i + z), PlaneGeometry(), front, back
                ),
            )
    add_detector(scene, "R", z=-20.0)
    add_detector(scene, "T", z=20.0)
    n = 100_000
    result = scene.trace(n, max_depth=100, seed=2, polarized=True)
    faces = 4
    T_s = (1 - R_s) / (1 + (faces - 1) * R_s)
    assert_allclose(result.detectors["T"].total_flux, (1 + T_s) / 2, atol=2.5 / n**0.5)
    stokes = mean_stokes(result.detectors["T"])
    assert_allclose(stokes[0], (1 - T_s) / (1 + T_s), atol=5e-3)
    # The average of s and p gives another answer after the first surface.
    average = scene.trace(n, max_depth=100, seed=2).detectors["T"].total_flux
    R = R_s / 2
    assert_allclose(average, (1 - R) / (1 + 3 * R), atol=2.5 / n**0.5)
    assert abs(average - (1 + T_s) / 2) > 0.01


@pytest.mark.parametrize("angle", [0.0, 30.0, 60.0, 90.0])
def test_malus_law(set_test_backend, angle):
    scene = NSQScene()
    add_beam(scene)
    scene.add_component("polarizer", film(PolarizerCoating()))
    scene.add_component(
        "analyzer", film(PolarizerCoating(), z=5.0, rz=np.radians(angle))
    )
    add_detector(scene, "T", z=20.0)
    result = scene.trace(500, seed=1)
    a = np.radians(angle)
    assert_allclose(result.detectors["T"].total_flux, np.cos(a) ** 2 / 2, atol=1e-6)
    assert_allclose(result.total_flux_coating, 1 - np.cos(a) ** 2 / 2, atol=1e-6)
    if angle < 90.0:
        expected = [np.cos(2 * a), np.sin(2 * a), 0.0]
        assert_allclose(mean_stokes(result.detectors["T"]), expected, atol=1e-6)


def test_quarter_wave_plate_makes_circular_light(set_test_backend):
    plate = film(RetarderCoating(np.pi / 2))
    _, transmitted = trace_surface(plate, linear(45.0))
    assert_allclose(transmitted.total_flux, 1.0, atol=1e-6)
    # The phase of the fast axis (x) falls behind by a quarter in e^{+i phase}.
    assert_allclose(mean_stokes(transmitted), [0, 0, 1], atol=1e-6)


@pytest.mark.parametrize("reflectance", [0.8, SimpleCoating(0.0, 0.8)])
def test_mirror_reverses_circular_light(set_test_backend, reflectance):
    circular = PolarizationState(True, 1.0, 1.0, 0.0, np.pi / 2)
    scene = NSQScene()
    add_beam(scene, circular)
    scene.add_component("mirror", mirror(reflectance))
    add_detector(scene, "R", z=-20.0)
    result = scene.trace(100, seed=1)
    assert_allclose(result.detectors["R"].total_flux, 0.8, atol=1e-6)
    # The y axis across the ray turns with it, so a linear state at 45 degrees
    # and the handedness both change sign.
    assert_allclose(mean_stokes(result.detectors["R"]), [0, 0, -1], atol=1e-6)


def test_two_folds_turn_the_polarization(set_test_backend):
    """z to x to y: light polarized along x leaves polarized along z."""
    scene = NSQScene()
    add_beam(scene, linear(0.0))
    scene.add_component("m1", mirror(1.0, ry=-np.pi / 4))
    scene.add_component("m2", mirror(1.0, x=10.0, ry=np.pi / 2, rx=np.pi / 4))
    add_detector(scene, "out", x=10.0, y=20.0, rx=np.pi / 2)
    add_detector(scene, "back", x=10.0, y=-20.0, rx=np.pi / 2)
    result = scene.trace(100, seed=1)
    out = max(result.detectors.values(), key=lambda d: d.total_flux)
    assert_allclose(out.total_flux, 1.0, atol=1e-6)
    assert_allclose(np.abs(out.M), np.ones(100), atol=1e-6)
    # The detectors' x axis is the global one, which light along y shows as S1.
    assert_allclose(mean_stokes(out), [-1, 0, 0], atol=1e-6)


def test_fresnel_rhomb(set_test_backend):
    """Two total internal reflections turn linear into circular light."""
    n = 1.51
    theta = np.radians(54.6)
    delta = 2 * np.arctan(
        np.cos(theta) * np.sqrt(np.sin(theta) ** 2 - 1 / n**2) / np.sin(theta) ** 2
    )
    body = glass(n)
    scene = NSQScene()
    # The light starts 2 mm below the top face of a 3 mm slab. It crosses the
    # detector in between on its way up, down, and up again.
    add_beam(scene, linear(45.0), theta, distance=2.0 / np.cos(theta))
    scene.add_component("top", interface(VACUUM, front=body))
    bottom = RefractiveComponent(
        CoordinateSystem(z=-3.0), PlaneGeometry(), VACUUM, body
    )
    scene.add_component("bottom", bottom)
    add_detector(scene, "inside", z=-1.0)
    scene.detectors[0].absorb = False
    database = scene.trace(50, max_depth=6, seed=1).detectors["inside"]
    once, twice = (database.stokes[50 * i : 50 * (i + 1)] for i in (1, 2))
    assert_allclose(database.flux[:150], np.full(150, 0.02), atol=1e-7)
    assert_allclose(np.abs(once[:, 2]), np.full(50, np.sin(delta)), atol=1e-5)
    assert_allclose(np.abs(twice[:, 2]), np.full(50, np.sin(2 * delta)), atol=1e-5)
    assert np.abs(twice[:, 2]).min() > 0.9999


def stack_coating(front, back):
    """Three quarter-wave layers, one of them absorbing a little."""
    layers = [
        (IdealMaterial(2.3), 60.0, None),
        (IdealMaterial(1.38, 0.02), 100.0, None),
        (IdealMaterial(2.3), 60.0, None),
    ]
    return ThinFilmCoating(front.optiland_material, back.optiland_material, layers)


def characteristic_matrix(indices, thicknesses, theta, pol):
    """R and T of a stack from its characteristic matrix (Born and Wolf)."""
    kx = indices[0] * np.sin(theta)
    q = [np.sqrt(n**2 - kx**2 + 0j) for n in indices]
    if pol == "p":
        q = [n**2 / v for n, v in zip(indices, q, strict=True)]
    m = np.eye(2, dtype=complex)
    for n, d, eta in zip(indices[1:-1], thicknesses, q[1:-1], strict=True):
        phase = 2 * np.pi * np.sqrt(n**2 - kx**2 + 0j) * d / WAVELENGTH
        m = m @ np.array(
            [
                [np.cos(phase), -1j * np.sin(phase) / eta],
                [-1j * np.sin(phase) * eta, np.cos(phase)],
            ]
        )
    b, c = m @ np.array([1.0, q[-1]])
    r = (q[0] * b - c) / (q[0] * b + c)
    return abs(r) ** 2, 4 * q[0].real * q[-1].real / abs(q[0] * b + c) ** 2


@pytest.mark.parametrize("from_glass", [False, True])
@pytest.mark.parametrize("angle, pol", [(0.0, "p"), (90.0, "s")])
def test_thin_film_from_either_side(from_glass, angle, pol):
    air, body = glass(1.0), glass(1.52)
    front, back = (body, air) if from_glass else (air, body)
    # The coating is always described from the front of the surface, z < 0, so
    # light that starts in the glass meets it either way round.
    theta = np.radians(35.0)
    component = interface(back, stack_coating(front, back), front=front)
    reflected, transmitted = trace_surface(component, linear(angle), theta, front)
    indices = [1.0, 2.3, 1.38 + 0.02j, 2.3, 1.52]
    if from_glass:
        indices = indices[::-1]
    R, T = characteristic_matrix(indices, [0.06, 0.1, 0.06], theta, pol)
    assert_allclose(reflected.total_flux, R, atol=1e-9)
    assert_allclose(transmitted.total_flux, T, atol=1e-9)

    # The same surface turned around, hit from its back.
    turned = RefractiveComponent(
        CoordinateSystem(),
        PlaneGeometry(),
        back,
        front,
        coating=stack_coating(back, front),
    )
    scene = NSQScene()
    config = CollimatedSourceConfig(
        spectrum=Spectrum.monochromatic(WAVELENGTH),
        aperture_radius=0.1,
        polarization=linear(angle),
        medium=front,
    )
    cs = CoordinateSystem(x=-10 * np.sin(theta), z=10 * np.cos(theta), ry=np.pi - theta)
    scene.add_source("beam", cs, config)
    scene.add_component("surface", turned)
    add_detector(scene, "R", z=20.0)
    add_detector(scene, "T", z=-20.0)
    scene.sampling_policy = SPLIT
    detectors = scene.trace(500, seed=1).detectors
    assert_allclose(detectors["R"].total_flux, R, atol=1e-9)
    assert_allclose(detectors["T"].total_flux, T, atol=1e-9)


def test_metal_mirror_ellipsometry(set_test_backend):
    """Psi and Delta of bare aluminium at 70 degrees."""
    index = 0.96 + 6.69j
    metal = IdealMaterial(index.real, index.imag)
    coating = FresnelCoating(IdealMaterial(1.0), metal)
    theta = np.radians(70.0)
    r_s, r_p = fresnel(1.0, index, theta)
    scene = NSQScene()
    add_beam(scene, linear(45.0), theta)
    scene.add_component("mirror", mirror(coating))
    add_detector(scene, "R", z=-20.0)
    result = scene.trace(100, seed=1)
    R = (abs(r_s) ** 2 + abs(r_p) ** 2) / 2
    assert_allclose(result.detectors["R"].total_flux, R, atol=1e-6)
    stokes = mean_stokes(result.detectors["R"])
    assert_allclose(stokes[0], (abs(r_p) ** 2 - abs(r_s) ** 2) / (2 * R), atol=1e-6)
    cross = r_p * np.conj(r_s) / R
    assert_allclose(abs(stokes[1]), abs(cross.real), atol=1e-6)
    assert_allclose(abs(stokes[2]), abs(cross.imag), atol=1e-6)
    assert_allclose(np.linalg.norm(stokes), 1.0, atol=1e-6)


def test_absorbing_film_under_total_internal_reflection():
    """The film takes power from the evanescent wave, so R stays below 1."""
    body, air = glass(1.52), glass(1.0)
    coating = ThinFilmCoating(
        body.optiland_material,
        air.optiland_material,
        [(IdealMaterial(0.06, 3.6), 50.0, None)],
    )
    theta = np.radians(50.0)
    component = interface(air, coating, front=body)
    reflected, transmitted = trace_surface(component, linear(0.0), theta, body)
    R = coating.stack.compute_rtRTA(WAVELENGTH, theta, "p")["R"].item()
    assert R < 0.99
    assert_allclose(reflected.total_flux, R, atol=1e-9)
    assert transmitted.num_rays == 0 or transmitted.total_flux == 0.0


def test_lens_agrees_with_the_sequential_engine():
    """Flux and polarization of each skew ray through a coated singlet."""
    state = PolarizationState(True, 0.6, 0.8, 0.0, 1.0)
    index, air = IdealMaterial(1.6), IdealMaterial(1.0)
    layers = [(IdealMaterial(1.38), 100.0, None)]
    radii, tilt, n = (12.0, -15.0), 0.2, 400

    scene = NSQScene()
    config = CollimatedSourceConfig(
        spectrum=Spectrum.monochromatic(WAVELENGTH),
        aperture_radius=4.0,
        polarization=state,
    )
    source = CoordinateSystem(z=-5.0, rx=tilt)
    scene.add_source("beam", source, config)
    lens = LensConfig(
        r1=radii[0],
        r2=radii[1],
        thickness=4.0,
        material=NSQMaterial(index),
        front_aperture_radius=6.0,
        front=SurfaceConfig(coating=ThinFilmCoating(air, index, layers)),
        back=SurfaceConfig(coating=ThinFilmCoating(index, air, layers)),
    )
    scene.add_lens("lens", CoordinateSystem(z=0.0), lens)
    add_detector(scene, "start", z=-2.0)
    scene.detectors[0].absorb = False
    add_detector(scene, "end", z=10.0)
    scene.sampling_policy = SamplingPolicy(split_depth=3)
    detectors = scene.trace(n, seed=5).detectors
    start, end = detectors["start"], detectors["end"]

    lens_data = Optic()
    lens_data.surfaces.add(index=0, thickness=2.0)
    lens_data.surfaces.add(index=1, thickness=0.0, is_stop=True)
    coating = ThinFilmCoating(air, index, layers)
    lens_data.surfaces.add(
        index=2, radius=radii[0], thickness=4.0, material=index, coating=coating
    )
    coating = ThinFilmCoating(index, air, layers)
    lens_data.surfaces.add(index=3, radius=radii[1], thickness=6.0, coating=coating)
    lens_data.surfaces.add(index=4)
    rays = PolarizedRays(
        *(getattr(start, name)[:n] for name in ("x", "y", "z", "L", "M", "N")),
        np.ones(n),
        np.full(n, WAVELENGTH),
    )
    lens_data.surfaces.trace(rays)
    rays.update_intensity(state)

    assert_allclose(end.x[:n], rays.x, atol=1e-9)
    assert_allclose(end.y[:n], rays.y, atol=1e-9)
    assert_allclose(end.flux[:n] * n, rays.i, atol=1e-9)
    field = rays.get_exit_fields(state)[0] / rays.i[:, None] ** 0.5
    k = np.stack([rays.L, rays.M, rays.N], axis=1)
    expected = stokes_parameters(field[:, :, None], k, np.array([1.0, 0.0, 0.0]))
    assert_allclose(end.stokes[:n], expected, atol=1e-9)
    assert np.ptp(end.stokes[:n], axis=0).min() > 1e-3


def test_fresnel_coating_is_the_bare_surface(set_test_backend):
    body = glass()
    coating = FresnelCoating(IdealMaterial(1.0), body.optiland_material)
    theta = 0.7
    bare = trace_surface(interface(body), linear(20.0), theta)
    coated = trace_surface(interface(body, coating), linear(20.0), theta)
    for a, b in zip(bare, coated, strict=True):
        assert_allclose(a.flux, b.flux)
        assert_allclose(a.stokes, b.stokes)


def test_unpolarized_coating_keeps_its_reflectance(set_test_backend):
    component = interface(glass(), SimpleCoating(0.7, 0.2))
    reflected, transmitted = trace_surface(
        component, linear(30.0), 0.5, num_rays=20_000
    )
    assert_allclose(reflected.total_flux, 0.2, atol=0.02)
    assert_allclose(transmitted.total_flux, 0.7, atol=0.02)


def test_scattered_light_is_unpolarized(set_test_backend):
    component = ReflectiveComponent(
        CoordinateSystem(), PlaneGeometry(), 1.0, bsdf=LambertianBSDF()
    )
    scene = NSQScene()
    add_beam(scene, linear(0.0))
    scene.add_component("diffuser", component)
    add_detector(scene, "R", z=-20.0)
    stokes = scene.trace(500, seed=1).detectors["R"].stokes
    assert_allclose(stokes, np.zeros_like(stokes), atol=1e-6)


def test_batches_do_not_change_the_result(set_test_backend):
    component = interface(glass())
    runs = [
        trace_surface(component, linear(40.0), 1.0, batch_size=size)[0]
        for size in (100, 10_000)
    ]
    assert_allclose(runs[0].stokes, runs[1].stokes)
    assert_allclose(runs[0].flux, runs[1].flux)


def test_gradient_through_a_polarized_reflection():
    torch = pytest.importorskip("torch")
    be.set_backend("torch")
    be.set_precision("float64")
    be.grad_mode.enable()
    try:
        theta = 0.9
        index = torch.tensor(1.5, dtype=torch.float64, requires_grad=True)

        class Glass(IdealMaterial):
            def _calculate_n(self, wavelength, **kwargs):
                return index * torch.ones_like(torch.as_tensor(wavelength))

            def n(self, wavelength, **kwargs):
                return self._calculate_n(wavelength)

        scene = NSQScene()
        add_beam(scene, linear(90.0), theta)
        scene.add_component("face", interface(NSQMaterial(Glass(1.5))))
        config = IrradianceDetectorConfig(
            width=200.0, height=200.0, num_pixels_x=2, num_pixels_y=2
        )
        scene.add_detector("R", CoordinateSystem(z=-20.0), config)
        flux = scene.trace(60_000, seed=4).detectors["R"].total_flux
        flux.backward()

        def R(n):
            return abs(fresnel(1.0, n, theta)[0]) ** 2

        slope = (R(1.5 + 1e-5) - R(1.5 - 1e-5)) / 2e-5
        # The weights are exact, so the error is that of the number of
        # reflected rays: about 1 % here.
        assert_allclose(float(index.grad), slope, rtol=0.04)
    finally:
        be.grad_mode.disable()
        be.set_precision("float32")
        be.set_backend("numpy")


def test_other_polarized_coatings_are_refused():
    with pytest.raises(NotImplementedError, match="polarized"):
        interface(glass(), CartesianJonesCoating())
    with pytest.raises(NotImplementedError, match="polarized"):
        mirror(CartesianJonesCoating())


def test_coating_for_other_media_is_refused():
    body = glass()
    coating = FresnelCoating(body.optiland_material, IdealMaterial(1.0))
    with pytest.raises(ValueError, match="front side"):
        trace_surface(interface(body, coating), None)


def test_backend_without_polarization_refuses_the_scene():
    class Plain(NumpyBackend):
        supports_polarization = False

    scene = NSQScene()
    add_beam(scene, linear())
    add_detector(scene, "T", z=20.0)
    with pytest.raises(UnsupportedSceneError, match="polarization"):
        scene.trace(10, backend=Plain())
    assert not TracerBackend.supports_polarization


def test_source_polarization_survives_json():
    scene = NSQScene()
    add_beam(scene, PolarizationState(True, 0.6, 0.8, 0.1, 0.4))
    add_detector(scene, "T", z=20.0)
    copy = scene_from_dict(json.loads(json.dumps(scene_to_dict(scene))))
    expected = scene.sources[0].polarization.to_dict()
    assert copy.sources[0].polarization.to_dict() == expected
    a, b = (s.trace(10, seed=1).detectors["T"].stokes for s in (scene, copy))
    assert_allclose(a, b)


def test_tracking_is_off_unless_asked_for(tmp_path):
    scene = NSQScene()
    add_beam(scene)
    add_detector(scene, "T", z=20.0)
    assert scene.trace(10, seed=1).detectors["T"].stokes is None
    database = scene.trace(10, seed=1, polarized=True).detectors["T"]
    assert_allclose(database.stokes, np.zeros((10, 3)))
    assert list(database.to_dataframe().columns[-3:]) == ["S1", "S2", "S3"]
    database.save(tmp_path / "rays.npz")
    assert "S3" in np.load(tmp_path / "rays.npz")
