"""Tests for optic_at_temperature on surfaces with a phase profile."""

from __future__ import annotations

import pytest

import optiland.backend as be
from optiland.environment import optic_at_temperature
from optiland.materials import IdealMaterial
from optiland.optic import Optic
from optiland.phase import (
    ConstantPhaseProfile,
    GridPhaseProfile,
    HeightProfile,
    LinearGratingPhaseProfile,
    RadialPhaseProfile,
    WavelengthDependentPhaseProfile,
)
from optiland.phase.base import BasePhaseProfile

from ..utils import assert_allclose

WAVELENGTH = 0.5876
REFERENCE = 20.0
PLASTIC_CTE = 7e-5
HEATING = 100.0
EXPANSION = 1.0 + PLASTIC_CTE * HEATING


def _scalar(value) -> float:
    """Convert a backend scalar to a Python float."""
    return float(be.to_numpy(value).reshape(-1)[0])


def _phase_plate(profile):
    """A plane plate (n = 1.5) with a phase profile on its back surface."""
    lens = Optic()
    lens.surfaces.add(index=0, thickness=be.inf)
    lens.surfaces.add(index=1, thickness=3.0, material=IdealMaterial(1.5), is_stop=True)
    lens.surfaces.add(
        index=2, thickness=100.0, interaction_type="phase", phase_profile=profile
    )
    lens.surfaces.add(index=3)
    lens.set_aperture("EPD", 5.0)
    lens.fields.set_type("angle")
    lens.fields.add(y=0.0)
    lens.wavelengths.add(WAVELENGTH, is_primary=True)
    return lens


def _heated(lens):
    return optic_at_temperature(lens, REFERENCE + HEATING, medium_cte={1: PLASTIC_CTE})


def _exit_ray(lens, pupil_y):
    """Height and direction cosine M behind the phase surface."""
    rays = lens.trace_generic(0.0, 0.0, 0.0, pupil_y, WAVELENGTH)
    return _scalar(lens.surfaces.y[2]), _scalar(rays.M)


def test_diffractive_lens_focal_length_grows_with_the_zones(set_test_backend):
    """Zone radii grow by s, so f = r^2 / (2 m lambda) grows by s^2."""
    lens = _phase_plate(RadialPhaseProfile([-50.0]))
    y_cold, m_cold = _exit_ray(lens, 0.01)
    y_hot, m_hot = _exit_ray(_heated(lens), 0.01)
    assert_allclose((y_hot / m_hot) / (y_cold / m_cold), EXPANSION**2, rtol=1e-7)


def test_grating_phase_period_expands(set_test_backend):
    """Normal incidence: the direction cosine is lambda / (s d)."""
    profile = LinearGratingPhaseProfile(period=0.005, angle=be.pi / 2)
    lens = _phase_plate(WavelengthDependentPhaseProfile({WAVELENGTH: profile}))
    _, m_hot = _exit_ray(_heated(lens), 0.0)
    assert_allclose(m_hot, WAVELENGTH * 1e-3 / (0.005 * EXPANSION), rtol=1e-12)
    # The nominal lens keeps its period.
    assert_allclose(_exit_ray(lens, 0.0)[1], WAVELENGTH * 1e-3 / 0.005, rtol=1e-12)


@pytest.mark.parametrize(
    ("profile", "height_factor"),
    [
        (lambda x, h: RadialPhaseProfile([-3.0, 0.2, 0.01]), 1.0),
        (lambda x, h: GridPhaseProfile(x, x, h), 1.0),
        (lambda x, h: HeightProfile(x, x, h), EXPANSION),
        (lambda x, h: ConstantPhaseProfile(0.7), 1.0),
    ],
    ids=["radial", "grid", "height", "constant"],
)
def test_phase_pattern_moves_with_the_substrate(
    set_test_backend, profile, height_factor
):
    """The point (x, y) keeps its phase and moves to (s x, s y).

    A relief also grows in height, which adds the factor s to its phase.
    """
    axis = be.linspace(-3.0, 3.0, 7)
    lens = _phase_plate(profile(axis, be.reshape(axis, (7, 1)) * axis * 1e-4))
    nominal, hot = (
        optic.surfaces[2].interaction_model.phase_profile
        for optic in (lens, _heated(lens))
    )
    x, y = be.array([0.3, -1.2]), be.array([0.8, 0.5])
    wavelength = be.array([WAVELENGTH, WAVELENGTH])
    assert_allclose(
        hot.get_phase(x * EXPANSION, y * EXPANSION, wavelength),
        nominal.get_phase(x, y, wavelength) * height_factor,
        rtol=1e-9,
    )


def test_custom_phase_profile_without_expansion_warns(set_test_backend):
    class FlatProfile(BasePhaseProfile):
        def get_phase(self, x, y, wavelength=None):
            return be.zeros_like(x)

        def get_gradient(self, x, y, wavelength=None):
            return be.zeros_like(x), be.zeros_like(x), be.zeros_like(x)

        def get_paraxial_gradient(self, y, wavelength=None):
            return be.zeros_like(y)

    lens = _phase_plate(FlatProfile())
    with pytest.warns(UserWarning, match="FlatProfile does not define expand"):
        _heated(lens)
