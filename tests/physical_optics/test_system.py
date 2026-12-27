"""Scalar diffraction through a system, against rays, Gaussian beams and PSFs."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.special import j1

import optiland.backend as be
from optiland.analysis import GaussianBeamAnalysis
from optiland.coatings import SimpleCoating
from optiland.materials import IdealMaterial
from optiland.optic import Optic
from optiland.physical_optics import (
    GaussianBeam,
    ScalarField,
    gaussian_field,
    propagate_through_system,
)
from optiland.psf import HuygensPSF
from tests.utils import assert_allclose

WAVELENGTH = 1.064  # um
LAM = WAVELENGTH * 1e-3  # mm


def system(*surfaces, **aperture):
    """Object at infinity, the given surfaces, and an image plane."""
    optic = Optic()
    optic.surfaces.add(index=0, thickness=np.inf)
    for index, surface in enumerate(surfaces, start=1):
        optic.surfaces.add(index=index, is_stop=index == 1, **surface)
    optic.surfaces.add(index=len(surfaces) + 1)
    optic.set_aperture("EPD", aperture.get("epd", 2.0))
    optic.fields.set_type("angle")
    optic.fields.add(y=0)
    optic.wavelengths.add(value=WAVELENGTH, is_primary=True)
    return optic


def telescope():
    """A beam expander of two thick lenses."""
    return system(
        {"radius": 250.0, "thickness": 4.0, "material": "N-BK7"},
        {"radius": -250.0, "thickness": 620.0},
        {"radius": 500.0, "thickness": 5.0, "material": "N-SF11"},
        {"radius": np.inf, "thickness": 200.0},
    )


def test_gaussian_beam_follows_the_abcd_matrices(set_test_backend):
    optic = telescope()
    waist = 0.5
    field = gaussian_field((400, 400), dx=0.02, wavelength=LAM, waist_radius=waist)
    result = propagate_through_system(optic, field)
    beam = GaussianBeam.from_waist(waist, wavelength=WAVELENGTH)
    analysis = GaussianBeamAnalysis(optic, beam)

    for number in range(1, 6):
        for side in ("before", "after"):
            sampled = result.field_at(number, side)
            expected = analysis.beam_at(number, side)
            x, y = be.meshgrid(*sampled.coordinates())
            r2 = x**2 + y**2
            # Mode overlap: 1 only if width and wavefront curvature agree.
            # exp(+ikz) convention: the conjugate of Siegman's q.
            q = expected.q_real - 1j * expected.q_imag
            k = 2 * math.pi * sampled.refractive_index / LAM
            mode = np.exp(1j * k * be.to_numpy(r2) / (2 * complex(be.to_numpy(q))))
            data = be.to_numpy(sampled.data)
            overlap = abs((np.conj(mode) * data).sum()) ** 2
            overlap /= (abs(mode) ** 2).sum() * (abs(data) ** 2).sum()
            assert overlap > 0.9999, (number, side)
    # The only loss is the absorption of the two glasses.
    loss = sum(
        4 * math.pi * optic.surfaces[i].material_post.k(WAVELENGTH) * d / LAM
        for i, d in ((1, 4.0), (3, 5.0))
    )
    expected = math.exp(-float(be.to_numpy(loss).item()))
    assert_allclose(result.field_at(-1).power / field.power, expected, rtol=1e-6)


def test_airy_pattern_of_a_clipped_plane_wave(set_test_backend):
    radius, focal_length = 1.0, 800.0
    optic = system(
        {
            "surface_type": "paraxial",
            "f": focal_length,
            "thickness": focal_length,
            "aperture": 2 * radius,
        }
    )
    # This spacing keeps every frequency of the grid inside its window.
    size, dx = 601, 0.04
    field = ScalarField(be.ones((size, size)), dx=dx, wavelength=LAM)
    result = propagate_through_system(optic, field)

    passed = be.to_numpy(result.field_at(1).power)
    assert_allclose(passed, math.pi * radius**2, rtol=1e-2)
    intensity = be.to_numpy(result.field_at(-1).intensity)
    middle = size // 2
    peak = (passed / (LAM * focal_length)) ** 2
    assert_allclose(intensity[middle, middle], peak, rtol=5e-3)
    line = intensity[middle, middle:] / peak
    v = 2 * math.pi * radius * dx * np.arange(1, 40) / (LAM * focal_length)
    assert_allclose(line[1:40], (2 * j1(v) / v) ** 2, atol=3e-3)


def test_aberrated_focus_as_in_the_ray_based_psf():
    """The Huygens PSF gets the wavefront from real rays."""
    diameter = 9.0
    lens = [
        {"radius": 200.0, "thickness": 3.0, "material": "N-BK7", "aperture": diameter},
        {"radius": np.inf, "thickness": 388.0},
    ]
    optic = system(*lens, epd=diameter)
    size, dx = 1575, 0.008  # odd: one sample lies on the axis
    field = ScalarField(be.ones((size, size)), dx=dx, wavelength=LAM)
    result = propagate_through_system(optic, field)
    intensity = be.to_numpy(result.field_at(-1).intensity)
    ideal = (be.to_numpy(result.field_at(1).power) / (LAM * 389.99)) ** 2
    strehl = intensity[size // 2, size // 2] / ideal
    psf = HuygensPSF(optic, field=(0, 0), wavelength=WAVELENGTH, image_size=65)
    reference = float(psf.psf[32, 32]) / 100.0
    assert reference < 0.8  # defocus and spherical aberration
    assert_allclose(strehl, reference, rtol=0.005)


def test_decentered_lens_steers_the_beam(set_test_backend):
    offset, focal_length, distance = 0.3, 500.0, 400.0
    n = 1.5
    optic = system(
        {
            "radius": focal_length * (n - 1.0),
            "thickness": 1e-6,
            "material": IdealMaterial(n),
            "dx": offset,
        },
        {"thickness": distance},
    )
    field = gaussian_field((300, 300), dx=0.02, wavelength=LAM, waist_radius=0.5)
    final = propagate_through_system(optic, field).field_at(-1)
    x, _ = be.meshgrid(*final.coordinates())
    centroid = be.sum(x * final.intensity) / be.sum(final.intensity)
    assert_allclose(centroid, offset * distance / focal_length, rtol=2e-3)


def test_absorption_follows_beer_lambert(set_test_backend):
    k, thickness = 1e-5, 20.0
    optic = system(
        {"thickness": thickness, "material": IdealMaterial(1.5, k)},
        {"thickness": 10.0},
    )
    field = gaussian_field((64, 64), dx=0.05, wavelength=LAM, waist_radius=0.5)
    final = propagate_through_system(optic, field).field_at(-1)
    expected = math.exp(-4 * math.pi * k * thickness / LAM)
    assert_allclose(final.power / field.power, expected, rtol=1e-6)


def test_light_beyond_the_edge_of_a_sphere_is_blocked(set_test_backend):
    optic = system(
        {"radius": 1.0, "thickness": 0.0, "material": IdealMaterial(1.0 + 1e-6)},
        {"thickness": 0.0},
    )
    field = ScalarField(be.ones((101, 101)), dx=0.03, wavelength=LAM)
    final = propagate_through_system(optic, field).field_at(1)
    assert be.to_numpy(be.isfinite(final.intensity)).all()
    assert_allclose(final.power, math.pi, rtol=0.01)


def test_gradients_match_finite_differences():
    torch = pytest.importorskip("torch")
    be.set_backend("torch")
    be.set_precision("float64")
    try:

        def on_axis(radius, thickness):
            optic = telescope()
            optic.surfaces[1].geometry.radius = radius
            for surface in optic.surfaces.surfaces[2:]:
                surface.geometry.cs.z = surface.geometry.cs.z + thickness - 4.0
            field = gaussian_field(
                (128, 128), dx=0.05, wavelength=LAM, waist_radius=0.5
            )
            final = propagate_through_system(optic, field).field_at(-1)
            return final.intensity[64, 64]

        point = [torch.tensor(v, requires_grad=True) for v in (250.0, 4.0)]
        gradients = torch.autograd.grad(on_axis(*point), point)
        for i, step in ((0, 1e-2), (1, 1e-3)):
            high, low = ([250.0, 4.0] for _ in range(2))
            high[i] += step
            low[i] -= step
            tensors = [[torch.tensor(v) for v in values] for values in (high, low)]
            slope = (on_axis(*tensors[0]) - on_axis(*tensors[1])) / (2 * step)
            assert float(gradients[i]) != 0.0
            assert_allclose(gradients[i], slope, rtol=1e-3)
    finally:
        be.set_precision("float32")
        be.set_backend("numpy")


GLASS = {"radius": 100.0, "thickness": 3.0, "material": "N-BK7"}


@pytest.mark.parametrize(
    "surfaces, match",
    [
        ([{"radius": -100.0, "thickness": -50.0, "material": "mirror"}], "mirror"),
        ([{**GLASS, "rx": 0.1}, {"thickness": 10.0}], "tilted"),
        (
            [{**GLASS, "coating": SimpleCoating(0.9, 0.1)}, {"thickness": 9.0}],
            "coating",
        ),
        ([{**GLASS, "radius": 3.0}, {"thickness": 10.0}], "too coarse"),
    ],
)
def test_systems_outside_the_model_are_refused(set_test_backend, surfaces, match):
    field = gaussian_field((64, 64), dx=0.05, wavelength=LAM, waist_radius=0.5)
    with pytest.raises(ValueError, match=match):
        propagate_through_system(system(*surfaces), field)


def test_bad_input_is_refused(set_test_backend):
    optic = telescope()
    with pytest.raises(TypeError, match="ScalarField"):
        propagate_through_system(optic, be.ones((8, 8)))
    data = be.ones((8, 8))
    with pytest.raises(ValueError, match="object space"):
        propagate_through_system(
            optic, ScalarField(data, 0.05, LAM, refractive_index=1.3)
        )
    result = propagate_through_system(optic, ScalarField(data, 0.05, LAM))
    for number in (0, 6, -6):
        with pytest.raises(ValueError, match="surface_number"):
            result.field_at(number)
    with pytest.raises(ValueError, match="side"):
        result.field_at(1, "inside")
