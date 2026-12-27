"""Tests for the split of the blur by aberration and by surface."""

from __future__ import annotations

import numpy as np
import pytest

import optiland.backend as be
from optiland.design import _ray_errors as rays
from optiland.distribution import create_distribution
from optiland.samples.objectives import CookeTriplet, DoubleGauss, WideAngle170FOV
from optiland.samples.telescopes import HubbleTelescope

pytestmark = [
    pytest.mark.filterwarnings("ignore:Gradient tracking"),
    pytest.mark.filterwarnings("ignore:Material"),
]


def _edge(lens):
    x, y = lens.fields.get_field_coords()[-1]
    return float(x), float(y)


@pytest.mark.parametrize(
    "sample", [CookeTriplet, DoubleGauss, WideAngle170FOV, HubbleTelescope]
)
def test_surfaces_add_up_to_the_real_ray_errors(set_test_backend, sample):
    """To all orders: also at 85 degrees, and with mirrors and a curved image."""
    lens = sample()
    errors = rays.trace_errors(lens, _edge(lens))
    # They add up to the distance from one point, the paraxial image point.
    offset = errors.total - errors.shares.sum(axis=0)
    assert np.ptp(offset, axis=(0, 2)).max() < 1e-9 * np.abs(errors.shares).max()


def test_surfaces_agree_with_seidel_theory_for_a_small_aperture(set_test_backend):
    lens = CookeTriplet()
    lens.set_aperture("EPD", 1.0)
    lens.fields.fields.clear()
    for y in (0, 2):
        lens.fields.add(y=y)
    lens.updater.update_paraxial()
    errors = rays.trace_errors(lens, (0.0, 1.0), [float(lens.primary_wavelength)])
    parts = rays.split_blur(errors)
    seidel = lens.aberrations
    for name, expected in (
        (rays.SPHERICAL, seidel.TSC()),
        (rays.COMA, seidel.CC()),
        (rays.ASTIGMATISM, seidel.TAC()),
    ):
        *found, image = rays.part_by_surface(errors, parts[name])
        ratio = np.array(found) / np.ravel(be.to_numpy(expected))
        # RMS radius over ray error at the rim: the same factor at each surface.
        np.testing.assert_allclose(ratio, ratio.mean(), rtol=5e-3)
        assert abs(image) < 1e-3 * np.abs(found).max()


def test_parts_of_the_blur_are_orthogonal_and_complete(set_test_backend):
    lens = CookeTriplet()
    errors = rays.trace_errors(lens, (0.0, 1.0))
    parts = rays.split_blur(errors)
    flat = errors.total.reshape(3, -1)
    centroid = errors.weights @ errors.total.mean(axis=2)
    blur = flat - np.repeat(centroid, errors.pupil.shape[1])
    np.testing.assert_allclose(sum(parts.values()), blur, atol=1e-12)
    squares = sum(rays.rms(errors, part) ** 2 for part in parts.values())
    assert squares == pytest.approx(rays.rms(errors, blur) ** 2, rel=1e-9)
    for part in parts.values():
        by_surface = rays.part_by_surface(errors, part)
        assert by_surface.sum() == pytest.approx(rays.rms(errors, part), rel=1e-6)


def _synthetic(pattern):
    """Ray errors of two wavelengths from ``pattern(x, y, sign)``."""
    pupil = create_distribution("hexapolar")
    pupil.generate_points(8)
    points = np.stack([be.to_numpy(pupil.x), be.to_numpy(pupil.y)])
    total = np.stack([np.stack(pattern(*points, sign)) for sign in (-1, 1)])
    return rays.RayErrors((0.0, 1.0), np.array([0.5, 0.5]), points, None, total)


@pytest.mark.parametrize(
    ("name", "pattern"),
    [
        (rays.LATERAL_COLOR, lambda x, y, s: (0 * x, s + 0 * y)),
        (rays.DEFOCUS, lambda x, y, s: (x, y)),  # noqa: ARG005
        (rays.AXIAL_COLOR, lambda x, y, s: (s * x, s * y)),
        (rays.ASTIGMATISM, lambda x, y, s: (x, -y)),  # noqa: ARG005
        (rays.COMA, lambda x, y, s: (2 * x * y, x**2 + 3 * y**2)),  # noqa: ARG005
        (rays.COLOR_VARIATION, lambda x, y, s: (s * x, -s * y)),
    ],
)
def test_a_pure_aberration_is_named(name, pattern):
    errors = _synthetic(pattern)
    parts = rays.split_blur(errors)
    sizes = {key: rays.rms(errors, part) for key, part in parts.items()}
    assert max(sizes, key=sizes.__getitem__) == name
    total = np.sqrt(sum(size**2 for size in sizes.values()))
    assert sizes[name] == pytest.approx(total, rel=1e-9)


@pytest.mark.parametrize("surface", range(1, 7))
def test_a_changed_conic_shows_at_its_surface(surface):
    lens = CookeTriplet()
    before = rays.trace_errors(lens, (0.0, 0.7)).shares
    lens.updater.set_conic(0.05, surface)
    change = rays.trace_errors(lens, (0.0, 0.7)).shares - before
    change -= change.mean(axis=(1, 3), keepdims=True)
    sizes = np.sqrt((change[:-1] ** 2).sum(axis=(1, 2, 3)))
    assert np.argmax(sizes) + 1 == surface


def test_no_split_by_surface_off_axis():
    lens = CookeTriplet()
    lens.surfaces[3].geometry.cs.y = be.array(0.1)
    errors = rays.trace_errors(lens, (0.0, 1.0))
    assert errors.shares is None
    assert rays.part_by_surface(errors, errors.total.reshape(3, -1)) is None
    assert rays.chief_shares(lens, (0.0, 1.0), 0.55) is None


def test_chief_ray_shares_add_up_to_the_distortion():
    lens = CookeTriplet()
    shares = rays.chief_shares(lens, (0.0, 1.0), 0.55)
    lens.trace_generic(0.0, 1.0, 0.0, 0.0, 0.55)
    real = float(np.ravel(lens.surfaces.y[-1])[0])
    ideal = float(np.ravel(lens.paraxial.chief_ray()[0])[-1])
    assert shares.sum() == pytest.approx(real - ideal, abs=1e-9)
    assert rays.chief_shares(lens, (0.0, 0.0), 0.55) is None


def test_steepest_angles_match_snell(set_test_backend):
    lens = CookeTriplet()
    found = rays.steepest_angles(lens, [(0.0, 0.0), (0.0, 1.0)], 0.55)
    assert [a.surface for a in found] == list(range(1, 7))
    # A ray through the rim of surface 1, by hand.
    lens.trace_generic(0.0, 0.0, 0.0, 1.0, 0.55)
    height = float(be.to_numpy(lens.surfaces.y)[1, 0])
    radius = float(be.to_numpy(lens.surfaces.radii)[1])
    axis = rays.steepest_angles(lens, [(0.0, 0.0)], 0.55)[0]
    by_hand = np.degrees(np.arcsin(height / radius))
    assert axis.incidence == pytest.approx(by_hand, rel=1e-6)
    assert axis.slope == pytest.approx(by_hand, rel=1e-6)
