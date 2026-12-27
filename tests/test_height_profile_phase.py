from __future__ import annotations

import pytest

from optiland import backend as be
from optiland.materials.ideal import IdealMaterial
from optiland.optic import Optic
from optiland.phase import (
    GridPhaseProfile,
    RadialPhaseProfile,
    WavelengthDependentPhaseProfile,
)
from optiland.phase.height_profile import HeightProfile

from .utils import assert_allclose


class DummySurface:
    def __init__(self, material_pre, material_post):
        self.material_pre = material_pre
        self.material_post = material_post


@pytest.fixture
def height_data():
    x = be.linspace(-1, 1, 25)
    y = be.linspace(-1, 1, 25)
    height_map = be.array([[i + j for i in x] for j in y])
    material_pre = IdealMaterial(n=1.0)
    material_post = IdealMaterial(n=1.5)
    return x, y, height_map, material_pre, material_post


@pytest.fixture
def height_profile(height_data):
    x, y, height_map, material_pre, material_post = height_data
    profile = HeightProfile(x, y, height_map)
    profile.parent_surface = DummySurface(
        material_pre=material_pre,
        material_post=material_post,
    )
    return profile


def test_height_profile_init(height_data):
    x, y, height_map, _, _ = height_data
    profile = HeightProfile(x, y, height_map)

    assert profile.x_coords.shape[0] == len(x)
    assert profile.y_coords.shape[0] == len(y)
    assert profile.height_map.shape == (len(y), len(x))


def test_height_profile_get_phase(height_profile):
    wavelength = be.array([1.0])
    px = be.array([0.0])
    py = be.array([0.0])

    phase = height_profile.get_phase(px, py, wavelength)

    assert phase.shape == (1,)
    assert isinstance(phase.item(), float)


def test_height_profile_phase_matches_height(height_data, height_profile):
    _, _, _, material_pre, material_post = height_data

    wavelength = be.array([1.0])
    px = be.array([0.5])
    py = be.array([0.25])

    h = height_profile._interpolate_height(px, py)
    phi = height_profile.get_phase(px, py, wavelength)

    n_pre = material_pre.n(wavelength)
    n_post = material_post.n(wavelength)
    factor = 2 * be.pi / (wavelength * 1e-3) * (n_post - n_pre)

    assert_allclose(phi, factor * h, atol=1e-6)


def test_height_profile_get_gradient(height_profile):
    wavelength = be.array([1.0])
    grad_x, grad_y, grad_z = height_profile.get_gradient(
        be.array([0.0]), be.array([0.0]), wavelength
    )

    assert grad_x.shape == grad_y.shape == grad_z.shape
    assert_allclose(grad_z, be.zeros_like(grad_z), atol=1e-6)


def test_height_profile_gradient_values(height_data, height_profile):
    _, _, _, material_pre, material_post = height_data

    wavelength = be.array([1.0])
    grad_x, grad_y, grad_z = height_profile.get_gradient(
        be.array([0.0]), be.array([0.0]), wavelength
    )

    n_pre = material_pre.n(wavelength)
    n_post = material_post.n(wavelength)
    factor = 2 * be.pi / (wavelength * 1e-3) * (n_post - n_pre)

    assert_allclose(grad_x, factor, atol=1e-6)
    assert_allclose(grad_y, factor, atol=1e-6)
    assert_allclose(grad_z, be.zeros_like(grad_z), atol=1e-6)


def test_height_profile_get_paraxial_gradient(height_profile):
    wavelength = be.array([1.0])
    y_vals = be.array([0.0, 0.5])

    paraxial = height_profile.get_paraxial_gradient(y_vals, wavelength)

    assert paraxial.shape[0] == 2


def test_height_profile_paraxial_value(height_data, height_profile):
    _, _, _, material_pre, material_post = height_data

    wavelength = be.array([1.0])
    y_vals = be.array([0.0, 0.5, 1.0])

    paraxial = height_profile.get_paraxial_gradient(y_vals, wavelength)

    n_pre = material_pre.n(wavelength)
    n_post = material_post.n(wavelength)
    factor = 2 * be.pi / (wavelength * 1e-3) * (n_post - n_pre)

    assert_allclose(paraxial, factor * be.ones_like(y_vals), atol=1e-6)


def test_height_profile_to_from_dict(height_data):
    x, y, height_map, _, _ = height_data
    profile = HeightProfile(x, y, height_map)

    data = profile.to_dict()

    assert data["phase_type"] == "height_profile"
    assert "x_coords" in data
    assert "y_coords" in data
    assert "height_map" in data

    new_profile = HeightProfile(
        x_coords=be.array(data["x_coords"]),
        y_coords=be.array(data["y_coords"]),
        height_map=be.array(data["height_map"]),
    )

    assert isinstance(new_profile, HeightProfile)
    assert_allclose(new_profile.x_coords, x, atol=1e-6)
    assert_allclose(new_profile.y_coords, y, atol=1e-6)
    assert_allclose(new_profile.height_map, height_map, atol=1e-6)


def _plate_with_phase(profile, f_spacing=100.0):
    """A plate of n = 1.5 with a phase profile on its rear face."""
    lens = Optic()
    lens.surfaces.add(index=0, thickness=be.inf)
    lens.surfaces.add(index=1, thickness=5.0, material=IdealMaterial(1.5), is_stop=True)
    lens.surfaces.add(index=2, thickness=f_spacing, phase_profile=profile)
    lens.surfaces.add(index=3)
    lens.set_aperture("EPD", 8)
    lens.fields.set_type("angle")
    lens.fields.add(y=0)
    lens.wavelengths.add(0.55, is_primary=True)
    return lens


def _height_map(sag_radius=100.0):
    coords = be.linspace(-8.0, 8.0, 33)
    return coords, (coords[None, :] ** 2 + coords[:, None] ** 2) / (2 * sag_radius)


@pytest.mark.parametrize("wrapped", [False, True])
def test_flipped_height_profile_keeps_its_phase(set_test_backend, wrapped):
    """The materials change places in a flip, the phase does not change."""
    coords, height = _height_map()
    height_before = be.copy(height)
    profile = HeightProfile(coords, coords, height)
    if wrapped:
        # One child for two wavelengths must be flipped once.
        profile = WavelengthDependentPhaseProfile({0.55: profile, 0.65: profile})
    lens = _plate_with_phase(profile)
    # phi = k0 (n_post - n_pre) h with n_post - n_pre = -0.5
    x, y, w = be.array([1.0]), be.array([3.0]), be.array([0.55])
    expected = 2 * be.pi / 0.55e-3 * -0.5 * (1.0 + 9.0) / 200.0
    assert_allclose(profile.get_phase(x, y, w), expected)

    lens.updater.flip()
    assert_allclose(profile.get_phase(x, y, w), expected)
    assert_allclose(height, height_before)  # the array of the caller

    lens.updater.flip()
    assert_allclose(profile.get_phase(x, y, w), expected)


def test_flipped_height_profile_still_focuses(set_test_backend):
    """The thin plano-convex element has f = R / (n - 1) = 200 from both sides."""
    coords, height = _height_map()
    lens = _plate_with_phase(HeightProfile(coords, coords, height))
    for _ in range(2):
        rays = lens.trace_generic(0.0, 0.0, 0.0, 1.0, 0.55)
        # Interpolation on torch is bilinear, so its slope is constant in a cell.
        assert_allclose(rays.M / rays.N, -4.0 / 200.0, rtol=0.1)
        lens.updater.flip()


@pytest.mark.parametrize("kind", ["radial", "grid"])
def test_flip_leaves_a_stored_phase_unchanged(set_test_backend, kind):
    coords, height = _height_map()
    if kind == "radial":
        profile = RadialPhaseProfile([-50.0, 0.1])
    else:
        profile = GridPhaseProfile(coords, coords, -1000.0 * height)
    lens = _plate_with_phase(profile)
    x, y = be.array([1.0]), be.array([3.0])
    before = profile.get_phase(x, y)

    lens.updater.flip()
    assert_allclose(profile.get_phase(x, y), before)
