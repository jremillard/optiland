"""First-order and chief-ray wavefront results for a doubly telecentric relay.

In an exact 4f relay the entrance and exit pupils are both at infinity. The
paraxial marginal ray must take its slope from the object-space NA, and the
chief-ray OPD must be the limit of an infinite reference radius.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

import optiland.backend as be
from optiland.mtf import FFTMTF
from optiland.optic import Optic
from optiland.psf import HuygensPSF
from optiland.psf.huygens_fresnel_strategies import HuygensFresnelSummation
from optiland.rays.polarization_state import create_polarization
from optiland.wavefront import OPD
from optiland.wavefront.reference_geometry import (
    SphericalReference,
    TelecentricSphericalReference,
)
from optiland.wavefront.strategy import chief_reference_sphere
from tests.utils import assert_allclose

NA = 0.02
# Stop diameter that sets the same object-space cone as NA: the stop sits at the
# back focal plane of L1 (f1 = 100), so its semi-diameter is f1 * tan(u).
STOP_DIAMETER = 4.0


def _relay(
    shift: float = 0.0,
    telecentric: bool = True,
    defocus: float = 0.0,
    aperture: str = "objectNA",
) -> Optic:
    """4f relay, f1 = 100 and f2 = 50; the stop sits ``shift`` past the focus.

    ``defocus`` moves the image plane away from the second lens.
    """
    optic = Optic()
    optic.surfaces.add(index=0, thickness=100.0)
    optic.surfaces.add(
        index=1, surface_type="paraxial", f=100.0, thickness=100.0 + shift
    )
    optic.surfaces.add(index=2, thickness=50.0 - shift, is_stop=True)
    optic.surfaces.add(
        index=3, surface_type="paraxial", f=50.0, thickness=50.0 + defocus
    )
    optic.surfaces.add(index=4)
    if aperture == "objectNA":
        optic.set_aperture("objectNA", NA)
    else:
        optic.set_aperture("float_by_stop_size", STOP_DIAMETER)
    optic.fields.set_type("object_height")
    optic.obj_space_telecentric = telecentric
    optic.fields.add(y=0.0)
    optic.fields.add(y=5.0)
    optic.wavelengths.add(0.55, is_primary=True)
    return optic


def _scalar(value) -> float:
    return float(be.to_numpy(be.ravel(be.as_array_1d(value)))[0])


def test_pupils_are_at_infinity(set_test_backend):
    optic = _relay()
    assert not math.isfinite(_scalar(optic.paraxial.EPL()))
    assert not math.isfinite(_scalar(optic.paraxial.XPL()))


def test_magnification_is_finite(set_test_backend):
    assert_allclose(_relay().paraxial.magnification(), -0.5, atol=1e-12)


def test_marginal_ray_slope_from_object_na(set_test_backend):
    ya, ua = _relay().paraxial.marginal_ray()
    slope = math.tan(math.asin(NA))
    assert_allclose(ua[0], slope, atol=1e-15)
    assert_allclose(ya[1], 100.0 * slope, atol=1e-12)
    assert_allclose(ya[-1], 0.0, atol=1e-12)
    assert bool(be.all(be.isfinite(ya))) and bool(be.all(be.isfinite(ua)))


def test_marginal_ray_slope_from_stop_size(set_test_backend):
    ya, ua = _relay(aperture="float_by_stop_size").paraxial.marginal_ray()
    assert_allclose(ua[0], STOP_DIAMETER / 2 / 100.0, atol=1e-15)
    assert_allclose(ya[2], STOP_DIAMETER / 2, atol=1e-12)
    assert_allclose(ya[-1], 0.0, atol=1e-12)
    assert bool(be.all(be.isfinite(ya))) and bool(be.all(be.isfinite(ua)))


def test_stop_size_magnification_is_finite(set_test_backend):
    optic = _relay(aperture="float_by_stop_size")
    assert_allclose(optic.paraxial.magnification(), -0.5, atol=1e-12)


@pytest.mark.parametrize("shift", [-1e-6, 1e-6])
def test_stop_size_marginal_ray_continuous_with_near_telecentric(
    set_test_backend, shift
):
    _, exact = _relay(aperture="float_by_stop_size").paraxial.marginal_ray()
    near = _relay(shift=shift, telecentric=False, aperture="float_by_stop_size")
    _, ua = near.paraxial.marginal_ray()
    assert_allclose(exact[0], ua[0], rtol=1e-6)


@pytest.mark.parametrize("aiming", ["paraxial", "iterative", "robust"])
def test_stop_size_real_rays_fill_the_stop(set_test_backend, aiming):
    optic = _relay(aperture="float_by_stop_size")
    optic.ray_tracer.set_aiming(aiming)
    optic.trace(Hx=0, Hy=1, wavelength=0.55, num_rays=5, distribution="line_y")
    # The first lens is perfect, so the rays of every field meet the stop, in
    # its focal plane, at f1 times their launch slope.
    heights = STOP_DIAMETER / 2 * be.linspace(-1.0, 1.0, 5)
    assert_allclose(optic.surfaces.y[2], heights, atol=1e-9)
    # The field is 5 mm and the magnification -0.5.
    assert_allclose(optic.surfaces.y[-1], -2.5 * be.ones(5), atol=1e-9)


def test_stop_size_real_rays_match_the_same_object_na(set_test_backend):
    # The NA of the cone whose marginal slope is stop radius / f1.
    slope = STOP_DIAMETER / 2 / 100.0
    by_stop, by_na = _relay(aperture="float_by_stop_size"), _relay()
    by_na.set_aperture("objectNA", math.sin(math.atan(slope)))
    for optic in (by_stop, by_na):
        optic.trace(Hx=0, Hy=1, wavelength=0.55, num_rays=6, distribution="hexapolar")
    for name in ("x", "y", "L", "M", "N", "opd"):
        assert_allclose(
            getattr(by_stop.surfaces, name)[1:],
            getattr(by_na.surfaces, name)[1:],
            atol=1e-12,
        )


def test_stop_size_fft_mtf_default_strategy(set_test_backend):
    exact = FFTMTF(_relay(aperture="float_by_stop_size"), num_rays=32, max_freq=100)
    near = FFTMTF(
        _relay(shift=1e-6, telecentric=False, aperture="float_by_stop_size"),
        num_rays=32,
        max_freq=100,
    )
    for exact_curve, near_curve in zip(exact.mtf, near.mtf, strict=True):
        for a, b in zip(exact_curve, near_curve, strict=True):
            assert_allclose(a, b, atol=1e-6)


def test_stop_size_slope_is_none_for_object_at_infinity(set_test_backend):
    optic = Optic()
    optic.surfaces.add(index=0, thickness=be.inf)
    optic.surfaces.add(index=1, surface_type="paraxial", f=100.0, thickness=100.0)
    optic.surfaces.add(index=2, is_stop=True)
    optic.set_aperture("float_by_stop_size", STOP_DIAMETER)
    optic.fields.set_type("angle")
    optic.fields.add(y=0.0)
    optic.wavelengths.add(0.55, is_primary=True)
    assert optic.aperture.object_space_marginal_slope(optic.paraxial) is None


def test_stop_size_slope_requires_object_surface(set_test_backend):
    optic = _relay(aperture="float_by_stop_size")
    paraxial = SimpleNamespace(optic=SimpleNamespace(object_surface=None))
    with pytest.raises(ValueError, match="requires a defined object surface"):
        optic.aperture.object_space_marginal_slope(paraxial)


def test_aperture_without_fixed_cone_raises(set_test_backend):
    optic = _relay(telecentric=False)
    optic.set_aperture("EPD", 4.0)
    with pytest.raises(ValueError, match="entrance pupil is at infinity"):
        optic.paraxial.marginal_ray()


def test_chief_ray_opd_on_axis_is_zero(set_test_backend):
    opd = OPD(_relay(), (0, 0), "primary", strategy="chief_ray")
    assert_allclose(opd.rms(), 0.0, atol=1e-9)


def test_chief_ray_opd_continuous_with_near_telecentric(set_test_backend):
    exact = OPD(_relay(), (0, 1), "primary", strategy="chief_ray")
    near = OPD(
        _relay(shift=1e-6, telecentric=False), (0, 1), "primary", strategy="chief_ray"
    )
    assert math.isfinite(_scalar(exact.rms()))
    assert_allclose(exact.rms(), near.rms(), rtol=1e-6)


def test_fft_mtf_default_strategy(set_test_backend):
    mtf = FFTMTF(_relay(), num_rays=32, max_freq=100)
    near = FFTMTF(_relay(shift=1e-6, telecentric=False), num_rays=32, max_freq=100)
    for exact_curve, near_curve in zip(mtf.mtf, near.mtf, strict=True):
        for a, b in zip(exact_curve, near_curve, strict=True):
            assert_allclose(a, b, atol=1e-6)


@pytest.mark.parametrize("shift", [-1e-6, 1e-6])
def test_defocused_chief_ray_opd_is_continuous(set_test_backend, shift):
    exact = OPD(_relay(defocus=10.0), (0, 1), 0.55, strategy="chief_ray")
    near = OPD(
        _relay(shift=shift, telecentric=False, defocus=10.0),
        (0, 1),
        0.55,
        strategy="chief_ray",
    )
    assert_allclose(exact.rms(), near.rms(), atol=1e-6, rtol=0)


def test_defocused_fft_mtf_is_continuous(set_test_backend):
    exact = FFTMTF(_relay(defocus=10.0), num_rays=32, max_freq=50)
    near = FFTMTF(
        _relay(shift=1e-6, telecentric=False, defocus=10.0), num_rays=32, max_freq=50
    )
    for exact_curve, near_curve in zip(exact.mtf, near.mtf, strict=True):
        for a, b in zip(exact_curve, near_curve, strict=True):
            assert_allclose(a, b, atol=1e-6)


def test_chief_reference_sphere_finite_pupil(set_test_backend):
    ref = chief_reference_sphere(
        (be.array(0.0), be.array(3.0), be.array(0.0)),
        (be.array(0.0), be.array(0.0), be.array(4.0)),
        be.array(10.0),
        1.0,
    )
    assert type(ref) is SphericalReference
    assert_allclose(ref.radius, 5.0)


def test_chief_reference_sphere_pupil_at_infinity(set_test_backend):
    ref = chief_reference_sphere(
        (be.array(0.0), be.array(0.0), be.array(0.0)),
        (be.array(math.nan), be.array(math.nan), be.array(-math.inf)),
        be.array(-300.0),
        1.5,
    )
    assert isinstance(ref, TelecentricSphericalReference)
    # The finite radius only places the pupil samples.
    assert_allclose(ref.radius, 200.0)
    with pytest.raises(ValueError, match="exit pupil is at infinity"):
        chief_reference_sphere(
            (be.array(0.0), be.array(0.0), be.array(0.0)),
            (be.array(math.nan), be.array(math.nan), be.array(-math.inf)),
            None,
            1.0,
        )


def test_telecentric_reference_is_limit_of_large_sphere(set_test_backend):
    rays = SimpleNamespace(
        x=be.array([0.3, -1.2]),
        y=be.array([2.0, 0.4]),
        z=be.array([10.0, 10.0]),
        L=be.array([0.01, -0.02]),
        M=be.array([0.015, 0.005]),
        N=be.array(
            [math.sqrt(1 - 0.01**2 - 0.015**2), math.sqrt(1 - 0.02**2 - 0.005**2)]
        ),
    )
    center = (0.0, 0.5, 0.0)
    limit = TelecentricSphericalReference(center, 300.0)._relative_path_length(
        rays, 1.5
    )
    large = SphericalReference(center, 1e12)._relative_path_length(rays, 1.5)
    assert_allclose(limit, large, atol=1e-9)


def _huygens(optic: Optic, field=(0, 1), **options) -> HuygensPSF:
    options = {"num_rays": 32, "image_size": 32, "pixel_pitch": 0.004, **options}
    return HuygensPSF(optic, field=field, wavelength=0.55, **options)


@pytest.mark.parametrize("polarized", [False, True], ids=["scalar", "vectorial"])
@pytest.mark.parametrize("defocus", [0.0, 2.0, 10.0])
def test_huygens_psf_continuous_with_near_telecentric(
    set_test_backend, defocus, polarized
):
    if polarized and be.get_backend() == "torch":
        pytest.skip("The polarization matrices are not accurate enough on PyTorch.")
    exact = _relay(defocus=defocus)
    # A larger shift than in the tests above: with an exit pupil 2.5e9 mm away,
    # round-off in the phase 2 pi R / wavelength of the spherical waves is visible.
    near = _relay(shift=1e-3, telecentric=False, defocus=defocus)
    if polarized:
        for optic in (exact, near):
            optic.updater.set_polarization(create_polarization("unpolarized"))
    # The sums themselves, without the factor 1 / R of the spherical waves.
    sums = [_huygens(optic, normalization=100.0) for optic in (exact, near)]
    psf, reference = (s.psf * s.get_data((0, 1), 0.55).radius ** 2 for s in sums)
    assert_allclose(psf, reference, atol=2e-3 * float(be.max(reference)), rtol=0)


def test_huygens_psf_axis_matches_the_defocused_disc(set_test_backend):
    # In a telecentric relay the wave at the image is a uniform disc of plane
    # waves, so the axial intensity is sinc(W)**2 with W the defocus at the edge
    # of the pupil in waves. This needs no reference sphere.
    defocus = 1.0
    slope = 2 * math.tan(math.asin(NA))
    edge = defocus * (1 - 1 / math.hypot(1, slope)) / 0.55e-3
    expected = 100 * (math.sin(math.pi * edge) / (math.pi * edge)) ** 2
    psf = _huygens(_relay(defocus=defocus), (0, 0), num_rays=256, image_size=2)
    assert_allclose(psf.psf[1, 1], expected, rtol=0.03)


def test_plane_wave_sums_of_the_strategies_agree(set_test_backend):
    # The compiled NumPy loop against the generic sum of the base class.
    psf = _huygens(_relay(defocus=10.0))
    data = psf.get_data((0, 1), 0.55)
    offsets = tuple(be.array([[a, -a]]) for a in (0.01, 0.02, 0.005))
    args = (offsets, data.ray_directions, data.intensity, data.opd * 0.55e-3, 0.55e-3)
    strategy = psf._summation_strategy
    generic = HuygensFresnelSummation.compute_plane_waves(strategy, *args)
    assert_allclose(strategy.compute_plane_waves(*args), generic, rtol=1e-9)
