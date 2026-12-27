"""The RMS wavefront error: one definition, correct weights, valid gradients."""

from __future__ import annotations

import math

import numpy as np
import pytest

import optiland.backend as be
from optiland.analysis import RmsWavefrontErrorVsField
from optiland.distribution import create_distribution
from optiland.optic import Optic
from optiland.optimization.operand import ImageQualityOperand
from optiland.physical_apertures import RadialAperture
from optiland.samples.objectives import CookeTriplet, DoubleGauss
from optiland.wavefront import OPD, WavefrontData
from optiland.wavefront._rms import weighted_rms
from tests.utils import assert_allclose
from tests.validation.systems import parabola

WAVELENGTH = 0.55
FIELDS = [(0, 0), (0, 1)]


def _vignetted_triplet():
    lens = CookeTriplet()
    lens.surfaces[1].aperture = RadialAperture(r_max=6.0)
    return lens


@pytest.mark.parametrize("field", FIELDS)
@pytest.mark.parametrize("lens_type", [CookeTriplet, DoubleGauss])
def test_default_sampling_is_within_one_percent(set_test_backend, lens_type, field):
    lens = lens_type()
    converged = ImageQualityOperand.rms_wavefront(lens, *field, 24, WAVELENGTH)
    assert_allclose(OPD(lens, field, WAVELENGTH).rms(), converged, rtol=0.01, atol=0)


@pytest.mark.parametrize("distribution", ["hexapolar", "gaussian_quad", "uniform"])
@pytest.mark.parametrize("make_lens", [CookeTriplet, _vignetted_triplet])
def test_every_entry_point_gives_the_same_value(
    set_test_backend, make_lens, distribution
):
    lens = make_lens()
    sampling = {"num_rays": 6, "distribution": distribution}
    curve = RmsWavefrontErrorVsField(
        lens, num_fields=2, wavelengths=[WAVELENGTH], **sampling
    )
    for k, field in enumerate(FIELDS):
        rms = OPD(lens, field, WAVELENGTH, **sampling).rms()
        operand = ImageQualityOperand.rms_wavefront(
            lens, *field, wavelength=WAVELENGTH, **sampling
        )
        assert_allclose(rms, operand, rtol=1e-12, atol=0)
        assert_allclose(curve._wavefront_error[k, 0], rms, rtol=1e-12, atol=0)


def test_defocus_matches_the_closed_form(set_test_backend):
    """The RMS of pure defocus is the peak-to-valley value over 2 sqrt(3)."""
    opd = OPD(parabola(defocus=0.1), (0, 0), WAVELENGTH)
    samples = be.to_numpy(opd.get_data((0, 0), WAVELENGTH).opd)
    assert_allclose(opd.rms(), np.ptp(samples) / (2 * math.sqrt(3)), rtol=2e-3, atol=0)


def test_piston_does_not_count(set_test_backend):
    opd = OPD(CookeTriplet(), (0, 1), WAVELENGTH)
    before = be.to_numpy(opd.rms())
    data = opd.get_data((0, 1), WAVELENGTH)
    data.opd = data.opd + 3.7
    assert_allclose(opd.rms(), before, rtol=1e-12, atol=0)


def test_vignetted_rays_do_not_count(set_test_backend):
    opd = OPD(_vignetted_triplet(), (0, 1), WAVELENGTH)
    data = opd.get_data((0, 1), WAVELENGTH)
    clipped = be.to_numpy(data.intensity) == 0
    assert 0 < clipped.sum() < clipped.size
    before = be.to_numpy(opd.rms())
    assert np.isfinite(before)
    data.opd = be.where(data.intensity > 0, data.opd, be.full_like(data.opd, 1e3))
    assert_allclose(opd.rms(), before, rtol=1e-12, atol=0)


def _samples(lost_value: float, intensity: float = 1.0):
    """Coma and defocus on 4 rings; the last ray is lost."""
    pupil = create_distribution("hexapolar")
    pupil.generate_points(4)
    x, y = be.to_numpy(pupil.x), be.to_numpy(pupil.y)
    opd = (x**2 + y**2) * (1 + y)
    power = np.full_like(x, intensity)
    for values in (x, y, opd):
        values[-1] = lost_value
    power[-1] = 0.0
    arrays = [be.array(v) for v in (x, y, np.zeros_like(x), opd, power)]
    return WavefrontData(*arrays, radius=100.0), pupil


@pytest.mark.parametrize("remove_tilt", [False, True])
def test_nan_in_a_lost_ray(set_test_backend, remove_tilt):
    expected = weighted_rms(*_samples(0.0), remove_tilt)
    data, pupil = _samples(math.nan)
    if be.get_backend() == "torch":
        data.opd = data.opd.detach().clone().requires_grad_(True)
    rms = weighted_rms(data, pupil, remove_tilt)
    assert_allclose(rms, expected, rtol=1e-12, atol=0)
    if be.get_backend() == "torch":
        rms.backward()
        gradient = be.to_numpy(data.opd.grad)
        assert np.isfinite(gradient).all()
        assert gradient[-1] == 0


def test_no_valid_ray(set_test_backend):
    opd = OPD(CookeTriplet(), (0, 0), WAVELENGTH, num_rays=3)
    data = opd.get_data((0, 0), WAVELENGTH)
    data.intensity = be.zeros_like(data.intensity)
    with pytest.raises(ValueError, match="No valid rays"):
        opd.rms()


@pytest.mark.parametrize("make_lens", [CookeTriplet, _vignetted_triplet])
def test_gradient_agrees_with_finite_differences(set_test_backend, make_lens):
    if be.get_backend() != "torch":
        pytest.skip("autograd needs the torch backend")
    import torch

    def rms(radius):
        lens = make_lens()
        lens.surfaces[1].geometry.radius = radius
        return OPD(lens, (0, 1), WAVELENGTH, num_rays=6).rms()

    r0, step = float(CookeTriplet().surfaces[1].geometry.radius), 1e-4
    radius = torch.tensor(r0, dtype=torch.float64, requires_grad=True)
    gradient = torch.autograd.grad(rms(radius), radius)[0]
    with torch.no_grad():
        upper, lower = (
            rms(torch.tensor(r0 + s, dtype=torch.float64)) for s in (step, -step)
        )
    assert_allclose(gradient, (upper - lower) / (2 * step), rtol=1e-5, atol=0)


def _triplet_with_fold(rx=0.0, ry=0.0, decenter=0.0):
    """Cooke triplet, 1 mm out of focus, with one flat mirror (none for rx = ry = 0).

    The path length from the lens to the image is the same for every angle.
    """
    first, second, defocus = 20.0, 22.2, 1.0
    lens = Optic()
    lens.surfaces.add(index=0, thickness=math.inf)
    z = 0.0
    prescription = CookeTriplet().surfaces
    for k in range(1, 7):
        lens.surfaces.add(
            index=k,
            radius=prescription[k].geometry.radius,
            z=z,
            y=decenter,
            material=prescription[k].material_post,
            is_stop=k == 4,
        )
        z += float(be.to_numpy(prescription[k].thickness).item()) if k < 6 else first
    # A mirror tilted by a turns the beam by 2a.
    axis = np.array([np.sin(2 * ry), -np.sin(2 * rx), np.cos(2 * (rx + ry))])
    distance = second + defocus
    if rx or ry:
        axis = -axis
        lens.surfaces.add(index=7, y=decenter, z=z, rx=rx, ry=ry, material="mirror")
    else:
        lens.surfaces.add(index=7, y=decenter, z=z)
    x, y, dz = distance * axis
    lens.surfaces.add(index=8, x=x, y=y + decenter, z=z + dz, rx=2 * rx, ry=2 * ry)
    lens.set_aperture("EPD", 10)
    lens.fields.set_type("angle")
    lens.fields.add(y=0)
    lens.fields.add(y=14)
    lens.wavelengths.add(WAVELENGTH, is_primary=True)
    return lens


@pytest.mark.parametrize("field", FIELDS)
@pytest.mark.parametrize("fold", [{"rx": np.pi / 4}, {"rx": -0.6}, {"ry": np.pi / 4}])
def test_flat_mirror_does_not_change_the_wavefront_without_tilt(
    set_test_backend, fold, field
):
    """A flat mirror adds no aberration, so the straight lens is the reference."""
    lenses = _triplet_with_fold(), _triplet_with_fold(**fold)
    straight, folded = (
        OPD(lens, field, WAVELENGTH, remove_tilt=True) for lens in lenses
    )
    expected = straight.get_data(field, WAVELENGTH).opd
    assert straight.rms() > 1
    assert_allclose(folded.get_data(field, WAVELENGTH).opd, expected, atol=1e-6)
    operands = [
        ImageQualityOperand.rms_wavefront(
            lens, *field, 6, WAVELENGTH, remove_tilt=True
        )
        for lens in lenses
    ]
    assert_allclose(operands[1], operands[0], rtol=1e-7, atol=0)


def test_removed_tilt_does_not_depend_on_the_place_of_the_lens(set_test_backend):
    """Moving the whole lens sideways must not add a piston."""
    field = (0, 1)
    expected, moved = (
        OPD(_triplet_with_fold(decenter=y), field, WAVELENGTH, remove_tilt=True)
        for y in (0.0, 40.0)
    )
    assert_allclose(
        moved.get_data(field, WAVELENGTH).opd,
        expected.get_data(field, WAVELENGTH).opd,
        atol=1e-6,
    )


def test_only_tilt_is_removed_for_an_upright_image(set_test_backend):
    """The tilt is fitted along the global x and y axes, as (1, x, y)."""
    field = (0, 1)
    lens = _triplet_with_fold()
    data = OPD(lens, field, WAVELENGTH).get_data(field, WAVELENGTH)
    x, y, opd = (be.to_numpy(v) for v in (data.pupil_x, data.pupil_y, data.opd))
    design = np.stack([np.ones_like(x), x, y], axis=1)
    _, cx, cy = np.linalg.lstsq(design, opd, rcond=None)[0]
    detrended = OPD(lens, field, WAVELENGTH, remove_tilt=True)
    assert_allclose(
        detrended.get_data(field, WAVELENGTH).opd, opd - cx * x - cy * y, atol=1e-7
    )
