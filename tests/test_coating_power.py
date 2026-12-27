"""Regression checks for coating-independent ray power conventions."""

from __future__ import annotations

import numpy as np
import pytest

import optiland.backend as be
from optiland import coatings, jones, materials, optic, rays

from .utils import assert_allclose


@pytest.mark.parametrize("polarization", ["H", "V", "unpolarized"])
@pytest.mark.parametrize(
    ("front", "rear", "expected"),
    [("ar", "bare", 0.96), ("bare", "zero-layer", 0.9216)],
)
def test_mixed_coating_trace_power(
    set_test_backend, polarization, front, rear, expected
):
    """A first-pass trace must multiply power, irrespective of coating type."""
    wavelength = 0.55
    air = materials.IdealMaterial(n=1.0)
    glass = materials.IdealMaterial(n=1.5)

    def make_coating(kind, pre, post):
        if kind == "bare":
            return coatings.FresnelCoating(pre, post)
        if kind == "ar":
            n = np.sqrt(1.5)
            # A lossless quarter-wave matching film is exactly reflectionless.
            layers = [(materials.IdealMaterial(n=n), 1000 * wavelength / (4 * n), "AR")]
            return coatings.ThinFilmCoating(pre, post, layers=layers)
        return coatings.ThinFilmCoating(pre, post)

    system = optic.Optic()
    system.surfaces.add(index=0, thickness=np.inf)
    system.surfaces.add(index=1, thickness=10, material=glass, is_stop=True)
    system.surfaces.add(index=2, thickness=5, material=air)
    system.surfaces.add(index=3)
    system.set_aperture(aperture_type="EPD", value=2)
    system.fields.set_type("angle")
    system.fields.add(y=0)
    system.wavelengths.add(wavelength, is_primary=True)
    system.surfaces[1].interaction_model.coating = make_coating(front, air, glass)
    system.surfaces[2].interaction_model.coating = make_coating(rear, glass, air)
    system.updater.set_polarization(rays.create_polarization(polarization))

    result = system.trace(0.0, 0.0, wavelength, 3, "hexapolar")
    power = np.ravel(be.to_numpy(result.i))
    assert power.size == 37
    assert_allclose(power, np.full(37, expected), rtol=1e-12, atol=1e-12)


def _ray_batch(count, wavelength=0.55):
    zero, one = be.zeros(count), be.ones(count)
    return rays.RealRays(
        x=zero,
        y=zero,
        z=zero,
        L=zero,
        M=zero,
        N=one,
        intensity=one,
        wavelength=be.full((count,), wavelength),
    )


def _fresnel_reference(n0, ns, theta, pol):
    """Full-field Fresnel amplitudes and exact normal Poynting power factors."""
    cos_i = np.cos(theta)
    cos_t = np.sqrt(1 - (n0 * np.sin(theta) / complex(ns)) ** 2 + 0j)
    # Select the physical transmitted wave, including total internal reflection.
    normal_k = ns * cos_t
    cos_t = np.where(normal_k.imag < 0, -cos_t, cos_t)
    if pol == "s":
        denominator = n0 * cos_i + ns * cos_t
        r = (n0 * cos_i - ns * cos_t) / denominator
        flux = np.real(ns * cos_t) / (n0 * cos_i)
    else:
        denominator = ns * cos_i + n0 * cos_t
        r = (ns * cos_i - n0 * cos_t) / denominator
        flux = np.real(ns * np.conj(cos_t)) / (n0 * cos_i)
    t = 2 * n0 * cos_i / denominator
    return r, t * np.sqrt(flux)


@pytest.mark.parametrize("model", ["fresnel", "zero-layer"])
@pytest.mark.parametrize(
    ("n0", "ns", "degrees"),
    [
        (1.0, 1.5, [0.0, 20.0, 40.0, 70.0]),
        (1.5, 1.0, [0.0, 30.0, 60.0]),
        (1.0, 1.5 + 0.2j, [0.0, 20.0, 40.0, 70.0]),
    ],
)
@pytest.mark.parametrize(("pol", "axis"), [("s", 0), ("p", 1)])
def test_interface_jones_flux(set_test_backend, model, n0, ns, degrees, pol, axis):
    """Both interfaces conserve Fresnel power and preserve their reflection phase."""
    pre = materials.IdealMaterial(n=n0)
    post = materials.IdealMaterial(n=ns.real, k=ns.imag)
    interface = (
        jones.JonesFresnel(pre, post)
        if model == "fresnel"
        else coatings.JonesThinFilm(coatings.ThinFilmStack(pre, post))
    )
    theta = np.radians(degrees)
    ray = _ray_batch(len(theta))
    aoi = be.array(theta)
    reflected = interface.calculate_matrix(ray, reflect=True, aoi=aoi)[:, axis, axis]
    transmitted = interface.calculate_matrix(ray, reflect=False, aoi=aoi)[:, axis, axis]
    expected_r, expected_t = _fresnel_reference(n0, ns, theta, pol)
    if model == "zero-layer":
        stack_r = interface.stack.compute_rtRTA_elementwise(ray.w, aoi, pol)["r"]
        assert_allclose(
            reflected, stack_r if pol == "s" else -stack_r, rtol=1e-12, atol=1e-12
        )
    assert_allclose(reflected, expected_r, rtol=1e-12, atol=1e-12)
    assert_allclose(
        be.abs(reflected) ** 2, np.abs(expected_r) ** 2, rtol=1e-12, atol=1e-12
    )
    assert_allclose(transmitted, expected_t, rtol=1e-12, atol=1e-12)
    assert_allclose(
        be.abs(reflected) ** 2 + be.abs(transmitted) ** 2,
        np.ones(len(theta)),
        rtol=1e-12,
        atol=1e-12,
    )


@pytest.mark.parametrize(("pol", "axis"), [("s", 0), ("p", 1)])
@pytest.mark.parametrize("k", [0.0, 0.08])
def test_multilayer_jones_matches_stack_power(set_test_backend, pol, axis, k):
    """A real multilayer stack preserves TMM phase and accounts for absorption."""
    theta = np.radians([0.0, 20.0, 40.0, 70.0])
    wavelength = 0.55
    pre = materials.IdealMaterial(n=1.0)
    ns = 1.5 + 0.02j
    post = materials.IdealMaterial(n=ns.real, k=ns.imag)
    stack = coatings.ThinFilmStack(pre, post)
    stack.add_layer_nm(materials.IdealMaterial(n=1.3), 120.0)
    stack.add_layer_nm(materials.IdealMaterial(n=1.8, k=k), 90.0)
    ray = _ray_batch(len(theta), wavelength)
    aoi = be.array(theta)
    coeff = stack.compute_rtRTA_elementwise(ray.w, aoi, pol)
    film = coatings.JonesThinFilm(stack)
    reflected = film.calculate_matrix(ray, reflect=True, aoi=aoi)[:, axis, axis]
    transmitted = film.calculate_matrix(ray, reflect=False, aoi=aoi)[:, axis, axis]
    raw_t = be.to_numpy(coeff["t"])
    if pol == "p":
        raw_t = raw_t * np.cos(theta) / np.sqrt(1 - (np.sin(theta) / ns) ** 2)
    # The full-field phase, not tangential p phase, is the Jones convention.
    expected_t = raw_t / np.abs(raw_t) * np.sqrt(be.to_numpy(coeff["T"]))
    expected_r = coeff["r"] if pol == "s" else -coeff["r"]
    assert_allclose(transmitted, expected_t, rtol=1e-12, atol=1e-12)
    assert_allclose(reflected, expected_r, rtol=1e-12, atol=1e-12)
    assert_allclose(be.abs(transmitted) ** 2, coeff["T"], rtol=1e-12, atol=1e-12)
    assert_allclose(be.abs(reflected) ** 2, coeff["R"], rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("model", ["fresnel", "zero-layer"])
@pytest.mark.parametrize(("pol", "axis"), [("s", 0), ("p", 1)])
def test_interface_power_gradient_at_total_internal_reflection(
    set_test_backend, model, pol, axis
):
    """An evanescent ray must not poison the gradient of propagating rays."""
    if be.get_backend() != "torch":
        pytest.skip("Autograd is a Torch capability")
    import torch

    n0, ns = 1.5, 1.0
    pre, post = materials.IdealMaterial(n=n0), materials.IdealMaterial(n=ns)
    interface = (
        jones.JonesFresnel(pre, post)
        if model == "fresnel"
        else coatings.JonesThinFilm(coatings.ThinFilmStack(pre, post))
    )
    theta = np.radians([0.0, 30.0, 60.0])
    aoi = torch.tensor(theta, dtype=torch.float64, requires_grad=True)
    ray = _ray_batch(len(theta))
    matrix = interface.calculate_matrix(ray, reflect=False, aoi=aoi)
    power = torch.abs(matrix[:, axis, axis]) ** 2
    (gradient,) = torch.autograd.grad(power.sum(), aoi)

    def reference_power(angle):
        return np.abs(_fresnel_reference(n0, ns, angle, pol)[1]) ** 2

    step = 1e-6
    expected_gradient = (
        reference_power(theta + step) - reference_power(theta - step)
    ) / (2 * step)
    assert_allclose(power, reference_power(theta), rtol=1e-12, atol=1e-12)
    assert_allclose(gradient, expected_gradient, rtol=1e-6, atol=1e-9)
    assert power[-1].item() == gradient[-1].item() == 0


FLIP_FILMS = ((2.1, 120.0), (1.38, 100.0))  # index and nm, from the incident side


def _film_power(n0, films, ns, wavelength=0.55):
    """Transmittance of lossless films at normal incidence, matrix by matrix."""
    matrix = np.eye(2, dtype=complex)
    for n, nm in films:
        d = 2 * np.pi * n * nm / 1000 / wavelength
        film = [[np.cos(d), 1j * np.sin(d) / n], [1j * n * np.sin(d), np.cos(d)]]
        matrix = matrix @ film
    b, c = matrix @ [1, ns]
    return 4 * n0 * ns / abs(n0 * b + c) ** 2


def _coated_plate(front, rear):
    system = optic.Optic()
    system.surfaces.add(index=0, thickness=np.inf)
    system.surfaces.add(
        index=1,
        thickness=5,
        material=materials.IdealMaterial(1.52),
        is_stop=True,
        coating=front,
    )
    system.surfaces.add(index=2, thickness=5, coating=rear)
    system.surfaces.add(index=3)
    system.set_aperture("EPD", 1)
    system.fields.set_type("angle")
    system.fields.add(y=0)
    system.wavelengths.add(0.55, is_primary=True)
    system.updater.set_polarization(rays.PolarizationState())
    return system


def _flip_coating(films=FLIP_FILMS):
    return coatings.ThinFilmCoating(
        materials.IdealMaterial(1.0),
        materials.IdealMaterial(1.52),
        [(materials.IdealMaterial(n), nm, f"n={n}") for n, nm in films],
    )


def _plate_power(system):
    return be.to_numpy(system.trace(0, 0, 0.55, 3, "hexapolar").i)


@pytest.mark.parametrize("whole_system", [True, False])
@pytest.mark.parametrize("films", [FLIP_FILMS[:1], FLIP_FILMS])
def test_flip_turns_thin_film_coating_round(set_test_backend, whole_system, films):
    system = _coated_plate(_flip_coating(films), None)
    assert_allclose(_plate_power(system), _film_power(1.0, films, 1.52), rtol=1e-10)

    flip = system.updater.flip if whole_system else lambda: system.surfaces.flip(1, 3)
    flip()
    turned = _film_power(1.52, films[::-1], 1.0)
    assert_allclose(_plate_power(system), turned, rtol=1e-10)
    flip()
    assert_allclose(_plate_power(system), _film_power(1.0, films, 1.52), rtol=1e-10)


def test_flip_reverses_a_coating_shared_by_two_surfaces_once(set_test_backend):
    coating = _flip_coating()
    system = _coated_plate(coating, coating)
    system.updater.flip()
    # Both faces now meet the low-index film first.
    films = FLIP_FILMS[::-1]
    expected = _film_power(1.0, films, 1.52) * _film_power(1.52, films, 1.0)
    assert_allclose(_plate_power(system), expected, rtol=1e-10)
    assert [layer.name for layer in coating.stack.layers] == ["n=2.1", "n=1.38"]


@pytest.mark.parametrize("whole_system", [True, False])
def test_flip_keeps_the_coated_side_of_a_mirror(set_test_backend, whole_system):
    """Light meets the oxide on the metal first, whichever way the lens is used."""
    oxide, metal = 2.1, 0.96 + 6.7j  # the metal is thick enough to be opaque
    nm = 60.0
    air = materials.IdealMaterial(1.0)
    coating = coatings.ThinFilmCoating(
        air,
        air,
        [
            (materials.IdealMaterial(oxide), nm, "oxide"),
            (materials.IdealMaterial(metal.real, metal.imag), 1000.0, "metal"),
        ],
    )
    system = optic.Optic()
    system.surfaces.add(index=0, thickness=np.inf)
    system.surfaces.add(
        index=1, thickness=-5, material="mirror", is_stop=True, coating=coating
    )
    system.surfaces.add(index=2, thickness=8, material="mirror")
    system.surfaces.add(index=3)
    system.set_aperture("EPD", 1)
    system.fields.set_type("angle")
    system.fields.add(y=0)
    system.wavelengths.add(0.55, is_primary=True)
    system.updater.set_polarization(rays.PolarizationState())

    # Airy formula of one film on a thick metal, at normal incidence.
    front, back = (1 - oxide) / (1 + oxide), (oxide - metal) / (oxide + metal)
    phase = np.exp(4j * np.pi * oxide * nm / 550.0)
    expected = abs((front + back * phase) / (1 + front * back * phase)) ** 2
    bare_metal = abs((1 - metal) / (1 + metal)) ** 2
    assert abs(expected - bare_metal) > 0.01

    assert_allclose(_plate_power(system), expected, rtol=1e-8)
    flip = system.updater.flip if whole_system else lambda: system.surfaces.flip(1, 3)
    flip()
    assert_allclose(_plate_power(system), expected, rtol=1e-8)


def test_layer_thickness_edits_reach_a_flipped_coating(set_test_backend):
    coating = _flip_coating()
    system = _coated_plate(coating, None)
    system.updater.flip()
    coating.stack.layers[0].update_thickness(0.05)
    expected = _film_power(1.52, [(1.38, 100.0), (2.1, 50.0)], 1.0)
    assert_allclose(_plate_power(system), expected, rtol=1e-10)


def test_flip_coating_swaps_its_media(set_test_backend):
    coating = _flip_coating()
    air, glass = coating.material_pre, coating.material_post
    coating.flip()
    assert (coating.material_pre, coating.material_post) == (glass, air)
    stack = coating.stack
    assert (stack.incident_material, stack.substrate_material) == (glass, air)
    assert coating.jones.stack is stack


def _bare_plate(polarization, aperture=None):
    """A plate of index 1.5 with bare surfaces, lit at 40 degrees in the yz plane."""
    system = optic.Optic()
    system.surfaces.add(index=0, thickness=np.inf)
    system.surfaces.add(
        index=1,
        thickness=6,
        material=materials.IdealMaterial(n=1.5),
        is_stop=True,
        coating="fresnel",
        aperture=aperture,
    )
    system.surfaces.add(index=2, thickness=5, coating="fresnel")
    system.surfaces.add(index=3)
    system.set_aperture(aperture_type="EPD", value=2)
    system.fields.set_type("angle")
    system.fields.add(y=0)
    system.fields.add(y=40)
    system.wavelengths.add(0.55, is_primary=True)
    system.updater.set_polarization(rays.create_polarization(polarization))
    return system


def _plate_transmission(polarization):
    """Transmission of the plate at 40 degrees, without multiple reflections.

    The light is incident in the yz plane, so H (along x) is s-polarized. Both
    surfaces transmit the same fraction (Stokes relations).
    """
    power = {
        pol: abs(_fresnel_reference(1.0, 1.5, np.radians(40.0), pol)[1]) ** 4
        for pol in ("s", "p")
    }
    unpolarized = (power["s"] + power["p"]) / 2
    return {"H": power["s"], "V": power["p"], "unpolarized": unpolarized}[polarization]


@pytest.mark.parametrize("polarization", ["H", "V", "unpolarized"])
def test_trace_generic_includes_the_coating_losses(set_test_backend, polarization):
    system = _bare_plate(polarization)
    result = system.trace_generic(0.0, 1.0, 0.0, np.array([0.0, 0.5]), 0.55)
    expected = _plate_transmission(polarization)
    assert_allclose(result.i, np.full(2, expected), rtol=1e-9)

    full = system.trace(0.0, 1.0, 0.55, 3, "hexapolar")
    assert_allclose(full.i, np.full(37, expected), rtol=1e-9)


def test_resumed_trace_includes_the_coating_losses(set_test_backend):
    system = _bare_plate("unpolarized")
    expected = _plate_transmission("unpolarized")
    tracer = system.ray_tracer
    result, snapshot = tracer._trace(0.0, 1.0, 0.0, 0.5, 0.55)
    assert_allclose(result.i, expected, rtol=1e-9)
    for start in range(len(snapshot)):
        resumed = tracer._trace_from(start, snapshot)
        assert_allclose(resumed.i, expected, rtol=1e-9)


def test_trace_generic_of_a_sequence_includes_the_coating_losses(set_test_backend):
    sequence = _bare_plate("H").add_sequence("direct", steps=[0, 1, 2, 3])
    result = sequence.trace_generic(0.0, 1.0, 0.0, 0.5, 0.55)
    assert_allclose(result.i, _plate_transmission("H"), rtol=1e-9)


def test_trace_generic_keeps_clipped_polarized_rays_dark(set_test_backend):
    system = _bare_plate("H", aperture=1.0)
    result = system.trace_generic(0.0, 1.0, 0.0, np.array([0.2, 1.0]), 0.55)
    assert_allclose(result.i, [_plate_transmission("H"), 0.0], rtol=1e-9)
