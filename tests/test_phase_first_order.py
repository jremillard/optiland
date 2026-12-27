"""First-order quantities of systems with a phase profile (metalens, DOE)."""

from __future__ import annotations

import pytest

from optiland import backend as be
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

from .utils import assert_allclose

WAVELENGTH = 0.55
N_GLASS = 1.5
F_PHASE = 50.0


def _k0():
    return 2 * be.pi / (WAVELENGTH * 1e-3)


def _radial(f=F_PHASE):
    """A focusing phase, phi = -k0 r^2 / (2 f)."""
    return RadialPhaseProfile([-_k0() / (2 * f)])


class _UserDefinedProfile(BasePhaseProfile):
    """A profile with only the abstract methods, plus a linear phase."""

    def get_phase(self, x, y, wavelength=None):
        return _radial().get_phase(x, y) + 200.0 * y

    def get_gradient(self, x, y, wavelength=None):
        d_dx, d_dy, d_dz = _radial().get_gradient(x, y)
        return d_dx, d_dy + 200.0, d_dz

    def get_paraxial_gradient(self, y, wavelength=None):
        return _radial().get_paraxial_gradient(y) + 200.0


def _sampled(cls, scale, num):
    x = be.linspace(-6.0, 6.0, 9)
    y = be.linspace(-6.0, 6.0, num)
    return cls(x, y, scale * (x[None, :] ** 2 + y[:, None] ** 2))


PROFILES = {
    "radial": _radial,
    "grid with a node at the vertex": lambda: _sampled(
        GridPhaseProfile, -_k0() / (2 * F_PHASE), 13
    ),
    "grid without a node at the vertex": lambda: _sampled(
        GridPhaseProfile, -_k0() / (2 * F_PHASE), 12
    ),
    # phi = k0 (n - 1) h
    "height": lambda: _sampled(HeightProfile, -1 / (2 * F_PHASE * (N_GLASS - 1)), 13),
    "wavelength dependent": lambda: WavelengthDependentPhaseProfile(
        {WAVELENGTH: _radial(), 0.65: _radial(200.0)}
    ),
    "user defined": _UserDefinedProfile,
}


def _system(surfaces, epd=4.0, stop=1):
    """An optic in air, from (thickness, surface arguments) pairs."""
    lens = Optic()
    lens.surfaces.add(index=0, thickness=be.inf)
    for k, (thickness, kwargs) in enumerate(surfaces, start=1):
        lens.surfaces.add(index=k, thickness=thickness, is_stop=k == stop, **kwargs)
    lens.surfaces.add(index=len(surfaces) + 1)
    lens.set_aperture("EPD", epd)
    lens.fields.set_type("angle")
    lens.fields.add(y=0)
    lens.wavelengths.add(WAVELENGTH, is_primary=True)
    return lens


def _plano_convex(profile):
    front = {"radius": 60.0, "material": IdealMaterial(N_GLASS)}
    if profile is not None:
        front["phase_profile"] = profile
    return _system([(4.0, front), (30.0, {})])


@pytest.mark.parametrize("name", PROFILES)
def test_focal_length_includes_the_phase_power(set_test_backend, name):
    """The powers of the curved face and of its phase add up."""
    lens = _plano_convex(PROFILES[name]())
    expected = 1 / ((N_GLASS - 1) / 60.0 + 1 / F_PHASE)

    assert_allclose(lens.paraxial.f2(), expected, rtol=1e-6)
    assert_allclose(lens.paraxial.f1(), -expected, rtol=1e-6)
    assert_allclose(lens.paraxial.FNO(), expected / 4.0, rtol=1e-6)
    assert_allclose(lens.paraxial.f2_range(1, 2), expected, rtol=1e-6)


def test_focal_length_equals_that_of_a_near_axis_real_ray(set_test_backend):
    lens = _plano_convex(_radial())
    rays = lens.trace_generic(0.0, 0.0, 0.0, 1e-3, WAVELENGTH)
    expected = -2e-3 / (rays.M / rays.N)
    assert_allclose(lens.paraxial.f2(), expected[0], rtol=1e-6)


@pytest.mark.parametrize(
    "profile",
    [
        ConstantPhaseProfile(3.0),
        LinearGratingPhaseProfile(period=0.05, angle=be.pi / 2),
    ],
)
def test_phase_without_curvature_has_no_power(set_test_backend, profile):
    """A linear phase deflects all rays alike, so it must not change f2."""
    lens = _plano_convex(profile)
    assert_allclose(lens.paraxial.f2(), 60.0 / (N_GLASS - 1), rtol=1e-9)
    assert_allclose(lens.paraxial.f1(), -60.0 / (N_GLASS - 1), rtol=1e-9)


def test_reflecting_metalens_equals_a_concave_mirror(set_test_backend):
    phase = _system([(-50.0, {"phase_profile": _radial(), "material": "mirror"})])
    mirror = _system([(-50.0, {"radius": -2 * F_PHASE, "material": "mirror"})])

    for quantity in ("f1", "f2", "F2", "FNO"):
        assert_allclose(
            getattr(phase.paraxial, quantity)(),
            getattr(mirror.paraxial, quantity)(),
            atol=1e-9,
        )
    y, u = phase.paraxial.marginal_ray()
    assert_allclose(y[-1], [0.0], atol=1e-9)
    assert_allclose(u[1], [2.0 / F_PHASE])


@pytest.mark.parametrize("f", [F_PHASE, -F_PHASE])
def test_metalens_behind_a_mirror_equals_a_thin_lens(set_test_backend, f):
    """The phase keeps its power for light that travels along -z."""

    def folded(element):
        return _system([(-20.0, {"material": "mirror"}), (-50.0, element)])

    metalens = folded({"phase_profile": _radial(f)})
    thin_lens = folded({"surface_type": "paraxial", "f": f})
    for quantity in ("f1", "f2", "F1", "F2", "XPL"):
        assert_allclose(
            getattr(metalens.paraxial, quantity)(),
            getattr(thin_lens.paraxial, quantity)(),
        )


def test_pupils_are_imaged_by_the_metalens(set_test_backend):
    distance = 20.0
    image = distance * F_PHASE / (F_PHASE - distance)  # virtual, |s'| > |s|

    stop_behind = _system(
        [(distance, {"phase_profile": _radial()}), (30.0, {})], stop=2
    )
    assert_allclose(stop_behind.paraxial.EPL(), image)

    stop_before = _system([(distance, {}), (30.0, {"phase_profile": _radial()})])
    assert_allclose(stop_before.paraxial.XPL(), -image - 30.0)


def test_image_solve_finds_the_focus_of_the_real_rays(set_test_backend):
    lens = _system([(10.0, {"phase_profile": _radial()})], epd=0.2)
    lens.updater.image_solve()
    assert_allclose(lens.surfaces[-1].geometry.cs.z, F_PHASE, rtol=1e-9)
    rays = lens.trace_generic(0.0, 0.0, 0.0, 1.0, WAVELENGTH)
    assert_allclose(rays.y, [0.0], atol=1e-6)


def test_transfer_matrix_agrees_with_the_traces(set_test_backend):
    lens = _system(
        [
            (5.0, {"radius": 40.0, "material": IdealMaterial(N_GLASS)}),
            (20.0, {"radius": -90.0, "phase_profile": _radial()}),
        ]
    )
    y, u = lens.paraxial.trace_generic(1.0, 0.02, 0.0, WAVELENGTH)
    matrix = lens.paraxial.ray_transfer_matrix(1, 3)
    assert_allclose(matrix[0, 0] + 0.02 * matrix[0, 1], y[-1, 0], rtol=1e-12)
    assert_allclose(matrix[1, 0] + 0.02 * matrix[1, 1], u[-1, 0], rtol=1e-12)

    lens.paraxial.trace(0.0, 1.0, WAVELENGTH)
    marginal, _ = lens.paraxial.marginal_ray()
    assert_allclose(lens.surfaces.y[1:], marginal[1:], rtol=1e-12)


def test_focal_length_is_differentiable_in_the_phase(set_test_backend):
    if be.get_backend() != "torch":
        pytest.skip("gradient flow is a PyTorch-only property")
    import torch

    a_2 = torch.tensor(-_k0() / (2 * F_PHASE), dtype=torch.float64, requires_grad=True)
    lens = _system([(50.0, {"phase_profile": RadialPhaseProfile([a_2])})])
    lens.paraxial.f2().backward()
    # f = -k0 / (2 a_2)
    assert_allclose(a_2.grad, _k0() / (2 * a_2.detach() ** 2), rtol=1e-6)
