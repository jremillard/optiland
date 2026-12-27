"""Surfaces record the intensity of polarized rays with their coating losses."""

from __future__ import annotations

import numpy as np
import pytest

import optiland.backend as be
from optiland.analysis import RadiantIntensity, SpotDiagram
from optiland.coatings import PolarizerCoating, SimpleCoating
from optiland.materials import IdealMaterial
from optiland.optic import Optic
from optiland.physical_apertures import RectangularAperture
from optiland.rays import PolarizationState, create_polarization
from optiland.wavefront import Wavefront

from .utils import assert_allclose

X, Y, DIAGONAL = (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (1.0, 1.0, 0.0)
FRESNEL = 0.96  # 1 - ((1.5 - 1) / (1.5 + 1))^2


def _plate(front, rear, index=1.5, polarization="H", aperture=None):
    """A plane plate in collimated light at normal incidence."""
    optic = Optic()
    optic.surfaces.add(index=0, thickness=np.inf)
    optic.surfaces.add(
        index=1,
        thickness=5,
        material=IdealMaterial(index),
        is_stop=True,
        coating=front,
        aperture=aperture,
    )
    optic.surfaces.add(index=2, thickness=20, coating=rear)
    optic.surfaces.add(index=3, aperture=RectangularAperture(-4, 4, -4, 4))
    optic.set_aperture("EPD", 4)
    optic.fields.set_type("angle")
    optic.fields.add(y=0)
    optic.wavelengths.add(0.55, is_primary=True)
    if polarization is not None:
        optic.updater.set_polarization(create_polarization(polarization))
    return optic


@pytest.mark.parametrize("polarization", ["H", "V", "unpolarized"])
def test_each_surface_records_the_fresnel_losses_so_far(set_test_backend, polarization):
    optic = _plate("fresnel", "fresnel", polarization=polarization)
    rays = optic.trace(0, 0, 0.55, 2, "hexapolar")

    expected = np.array([1.0, FRESNEL, FRESNEL**2, FRESNEL**2])
    assert_allclose(
        optic.surfaces.intensity, np.tile(expected[:, None], (1, 19)), rtol=1e-12
    )
    assert_allclose(optic.surfaces.intensity[-1], rays.i, rtol=1e-12)


@pytest.mark.parametrize(
    "polarization,expected",
    [("H", [1, 0.5, 0.25, 0.25]), ("unpolarized", [1, 0.5, 0.25, 0.25])],
)
def test_polarizers_follow_malus_law(set_test_backend, polarization, expected):
    optic = _plate(
        PolarizerCoating(DIAGONAL), PolarizerCoating(Y), 1.0, polarization=polarization
    )
    optic.trace(0, 0, 0.55, 1, "hexapolar")
    assert_allclose(optic.surfaces.intensity[:, 0], expected, rtol=1e-12)


def test_records_do_not_change_the_rays_or_their_retained_power(set_test_backend):
    """The power of the other polarization survives a surface that blocks one."""
    optic = _plate(PolarizerCoating(X), None, 1.0, polarization="V")
    rays = optic.trace(0, 0, 0.55, 1, "hexapolar")
    assert_allclose(optic.surfaces.intensity[1:], np.zeros((3, 7)), atol=1e-20)

    rays.update_intensity(create_polarization("H"))
    assert_allclose(rays.i, np.ones(7), rtol=1e-12)


def test_scalar_losses_and_clipping_stay_in_the_record(set_test_backend):
    optic = _plate(SimpleCoating(0.5), "fresnel", aperture=2.2)
    optic.trace(0, 0, 0.55, 4, "hexapolar")
    radius = be.to_numpy(be.sqrt(optic.surfaces.x[1] ** 2 + optic.surfaces.y[1] ** 2))
    inside = radius < 1.1
    assert 0 < inside.sum() < inside.size

    intensity = be.to_numpy(optic.surfaces.intensity)
    assert_allclose(intensity[1], np.where(inside, 0.5, 0.0), rtol=1e-12)
    assert_allclose(intensity[2], np.where(inside, 0.5 * FRESNEL, 0.0), rtol=1e-12)


def test_unpolarized_ray_trace_records_the_ray_intensity(set_test_backend):
    optic = _plate(SimpleCoating(0.5), None, polarization=None)
    rays = optic.trace(0, 0, 0.55, 1, "hexapolar")
    assert_allclose(optic.surfaces.intensity[-1], np.full(7, 0.5), rtol=1e-12)
    assert_allclose(rays.i, np.full(7, 0.5), rtol=1e-12)


def test_analyses_of_the_recorded_intensity_include_the_losses(set_test_backend):
    optic = _plate("fresnel", "fresnel")

    spot = SpotDiagram(optic, fields=[(0, 0)], wavelengths=[0.55], num_rings=2)
    assert_allclose(spot.data[0][0].intensity, np.full(19, FRESNEL**2), rtol=1e-12)

    angles = {"theta_x_min": -5, "theta_x_max": 5, "theta_y_min": -5, "theta_y_max": 5}
    radiant = RadiantIntensity(
        optic,
        21,
        21,
        *angles.values(),
        use_absolute_units=False,
        num_rays=2,
        distribution="hexapolar",
        fields=[(0, 0)],
        wavelengths=[0.55],
    )
    total = np.sum(be.to_numpy(radiant.data[0][0][0]))
    assert total == pytest.approx(19 * FRESNEL**2)


def test_wavefront_strategies_weight_the_pupil_alike(set_test_backend):
    """A lens in air: both reference spheres get the intensity of the rays."""
    optic = _plate("fresnel", "fresnel")
    optic.surfaces[1].geometry.radius = be.array(20.0)
    optic.updater.set_polarization(PolarizationState(True, 1.0, 2.0, 0.0, 1.0))
    rays = optic.trace(0, 0, 0.55, 3, "hexapolar")
    for strategy in ("chief_ray", "centroid_sphere"):
        data = Wavefront(
            optic,
            fields=[(0, 0)],
            wavelengths=[0.55],
            num_rays=3,
            distribution="hexapolar",
            strategy=strategy,
        ).get_data((0, 0), 0.55)
        assert_allclose(data.intensity, rays.i, rtol=1e-12)
        assert float(be.max(data.intensity)) < 0.95
