"""updater.scale_system scales the phase profiles of the surfaces."""

from __future__ import annotations

import numpy as np
import pytest

from optiland import backend as be
from optiland.materials.ideal import IdealMaterial
from optiland.optic import Optic
from optiland.phase import (
    BasePhaseProfile,
    ConstantPhaseProfile,
    GridPhaseProfile,
    HeightProfile,
    LinearGratingPhaseProfile,
    RadialPhaseProfile,
    WavelengthDependentPhaseProfile,
)

from .utils import assert_allclose


def _quadratic_map(size, coeff):
    """Grid over a square of half-width ``size`` with values coeff * r^2."""
    axis = np.linspace(-size, size, 41)
    xx, yy = np.meshgrid(axis, axis)
    return be.array(axis), be.array(axis), be.array(coeff * (xx**2 + yy**2))


def _scalable_profile(kind):
    if kind == "radial":
        return RadialPhaseProfile([-57.0, 0.4, 0.01])
    if kind == "grating":
        return LinearGratingPhaseProfile(period=0.01, angle=0.7)
    if kind == "grid":
        return GridPhaseProfile(*_quadratic_map(6.0, -57.0))
    if kind == "height":
        return HeightProfile(*_quadratic_map(6.0, -0.01))
    child = RadialPhaseProfile([-57.0, 0.4])
    return WavelengthDependentPhaseProfile({0.48: child, 0.55: child})


@pytest.mark.parametrize("kind", ["radial", "grating", "grid", "height", "table"])
def test_scaled_system_keeps_ray_directions(set_test_backend, kind):
    """Similar systems: equal directions, heights and phases s times larger."""
    s = 2.5
    lens = Optic()
    lens.surfaces.add(index=0, thickness=be.inf)
    lens.surfaces.add(
        index=1,
        thickness=45,
        is_stop=True,
        material=IdealMaterial(n=1.5),
        phase_profile=_scalable_profile(kind),
    )
    lens.surfaces.add(index=2)
    lens.set_aperture("EPD", 10)
    lens.fields.set_type("angle")
    lens.fields.add(y=0)
    lens.fields.add(y=2)
    lens.wavelengths.add(0.55, is_primary=True)

    def trace():
        rays = lens.trace_generic(0.0, 1.0, 0.31, 0.62, 0.55)
        return [be.copy(v) for v in (rays.x, rays.y, rays.L, rays.M)]

    x, y, L, M = trace()
    phase = be.copy(_phase_at(lens, 1.3, -0.7))
    lens.updater.scale_system(s)
    xs, ys, Ls, Ms = trace()

    assert_allclose(Ls, L)
    assert_allclose(Ms, M)
    assert_allclose(xs, s * x)
    assert_allclose(ys, s * y)
    assert_allclose(_phase_at(lens, s * 1.3, -s * 0.7), s * phase)


def _phase_at(lens, x, y):
    profile = lens.surfaces[1].interaction_model.phase_profile
    return profile.get_phase(be.array([x]), be.array([y]), be.array([0.55]))


def test_scaled_metalens_has_the_scaled_focal_length(set_test_backend):
    """phi = -pi r^2 / (wavelength f): twice the focal length halves the phase."""
    metalens = RadialPhaseProfile([-np.pi / (0.55e-3 * 50.0)])
    expected = -np.pi / (0.55e-3 * 100.0)
    assert_allclose(metalens.scale(2.0).coefficients[0], expected)


def test_profile_shared_by_two_surfaces_is_scaled_once(set_test_backend):
    shared = RadialPhaseProfile([-57.0])
    lens = Optic()
    lens.surfaces.add(index=0, thickness=be.inf)
    lens.surfaces.add(index=1, thickness=5, is_stop=True, phase_profile=shared)
    lens.surfaces.add(index=2, thickness=5, phase_profile=shared)
    lens.surfaces.add(index=3)

    lens.updater.scale_system(2.0)

    for surface in (lens.surfaces[1], lens.surfaces[2]):
        model = surface.interaction_model
        assert_allclose(model.phase_profile.coefficients[0], -28.5)
        assert model.phase_profile.parent_surface is surface


def test_constant_phase_scales_like_an_optical_path():
    assert ConstantPhaseProfile(0.4).scale(2.5).phase == 0.4 * 2.5


def test_scaled_profile_keeps_a_subclass_and_its_efficiency(monkeypatch):
    monkeypatch.setattr(BasePhaseProfile, "_registry", {})

    class LossyRadialProfile(RadialPhaseProfile):
        efficiency = 0.8

    original = LossyRadialProfile([-57.0])
    scaled = original.scale(2.0)
    assert (scaled.efficiency, scaled.coefficients) == (0.8, [-28.5])
    assert original.coefficients == [-57.0]


def test_custom_profile_without_scale_warns(monkeypatch):
    monkeypatch.setattr(BasePhaseProfile, "_registry", {})

    class CustomProfile(ConstantPhaseProfile):
        scale = BasePhaseProfile.scale

    profile = CustomProfile(0.4)
    with pytest.warns(UserWarning, match="CustomProfile does not define scale"):
        assert profile.scale(2.0) is profile
