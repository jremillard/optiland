from __future__ import annotations

import numpy as np
import pytest
from scipy.ndimage import zoom

import optiland.backend as be
from optiland.analysis.image_simulation import (
    DistortionWarper,
    ImageSimulationEngine,
    PSFBasisGenerator,
    SpatiallyVariableSimulator,
)
from optiland.materials import IdealMaterial
from optiland.optic import Optic
from optiland.psf import FFTPSF
from optiland.samples.objectives import ReverseTelephoto, Telephoto
from tests.utils import assert_allclose


def create_grid_image(size=128, step=20, thickness=2):
    """Creates a synthetic grid image for testing."""
    img = np.zeros((size, size), dtype=np.float32)
    for x in range(0, size, step):
        img[:, x : x + thickness] = 1.0
    for y in range(0, size, step):
        img[y : y + thickness, :] = 1.0
    return img


def test_distortion_warper(set_test_backend):
    """Test distortion map generation and image warping."""
    optic = ReverseTelephoto()
    warper = DistortionWarper(optic)

    img_size = 128
    wavelength = 0.55

    # Generate Map
    d_map = warper.generate_distortion_map(wavelength, (img_size, img_size))
    assert d_map.shape == (1, img_size, img_size, 2)
    # Polynomial fitting may overshoot slightly, so we allow a small margin
    assert be.max(d_map) <= 1.05
    assert be.min(d_map) >= -1.05

    # Warp Image
    input_img = be.array(create_grid_image(img_size))
    warped_img = warper.warp_image(input_img, d_map)

    assert warped_img.shape == (img_size, img_size)
    assert warped_img.dtype == input_img.dtype


def test_psf_basis_generator(set_test_backend):
    """Test PSF basis generation."""
    optic = Telephoto()
    gen = PSFBasisGenerator(
        optic=optic, wavelength=0.55, grid_shape=(3, 3), num_rays=32, psf_grid_size=32
    )

    n_components = 2
    eigen_psfs, coeffs, mean_psf = gen.generate_basis(n_components=n_components)

    # Check shapes
    assert eigen_psfs.shape == (n_components, 32, 32)
    assert coeffs.shape == (n_components, 3, 3)
    assert mean_psf.shape == (32, 32)

    # Check resizing
    target_shape = (64, 64)
    coeffs_resized = gen.resize_coefficient_map(coeffs, target_shape)
    assert coeffs_resized.shape == (n_components, 64, 64)


@pytest.mark.parametrize("n", [3, 5])
def test_resized_coefficient_map_spans_the_full_field(set_test_backend, n):
    """A coefficient that is linear in the field stays that linear function."""

    def linear_maps(ny, nx):
        y = np.linspace(-1.0, 1.0, ny)[:, None]
        x = np.linspace(-1.0, 1.0, nx)[None, :]
        return np.stack([0.5 + 2.0 * y - 3.0 * x, 1.0 * y + 0.0 * x])

    resized = PSFBasisGenerator.resize_coefficient_map(
        be.array(linear_maps(n, n)), (33, 48)
    )
    assert_allclose(resized, linear_maps(33, 48), atol=1e-12)


def test_resized_coefficient_map_is_linear_between_grid_points(set_test_backend):
    """Hand-calculated values of a single map with a peak in the middle."""
    grid = be.array([[0.0, 1.0, 0.0], [0.0, 1.0, 0.0]])
    resized = PSFBasisGenerator.resize_coefficient_map(grid, (2, 9))
    row = [0.0, 0.25, 0.5, 0.75, 1.0, 0.75, 0.5, 0.25, 0.0]
    assert_allclose(resized, np.array([row, row]), atol=1e-12)


def test_spatially_variable_simulator(set_test_backend):
    """Test the convolution simulator."""
    sim = SpatiallyVariableSimulator()

    B = 2
    H, W = 64, 64
    P = 16
    K = 2

    source = be.ones((B, H, W))
    eigen_psfs = be.ones((K, P, P)) / (P * P)  # simple kernels
    coeffs = be.ones((K, H, W)) * 0.5
    mean_psf = be.ones((P, P)) / (P * P)

    result = sim.simulate(source, eigen_psfs, coeffs, mean_psf)

    assert result.shape == (B, H, W)
    assert be.all(result >= 0)


def test_image_simulation_engine_run(set_test_backend):
    """Test the full engine pipeline."""
    optic = Telephoto()
    source_np = create_grid_image(64)
    source_rgb = np.stack([source_np] * 3, axis=-1)  # (64, 64, 3)

    engine = ImageSimulationEngine(
        optic=optic,
        config={
            "wavelengths": [0.55, 0.55, 0.55],
            "psf_grid_shape": (3, 3),
            "psf_size": 32,
            "num_rays": 32,
            "n_components": 2,
            "oversample": 1,
            "padding": 16,
        },
    )

    result = engine.run(source_rgb)

    assert result.shape == (1, 3, 64, 64)
    assert not be.any(be.isnan(result))


def test_image_simulation_engine_run_batch(set_test_backend):
    """Test the full engine pipeline with batched input."""
    optic = Telephoto()
    source_np = create_grid_image(64)
    source_rgb = np.stack([source_np] * 3, axis=0)  # (3, 64, 64)
    source_batch = np.stack([source_rgb, source_rgb], axis=0).astype(np.float32)

    engine = ImageSimulationEngine(
        optic=optic,
        config={
            "wavelengths": [0.55, 0.55, 0.55],
            "psf_grid_shape": (3, 3),
            "psf_size": 32,
            "num_rays": 32,
            "n_components": 2,
            "oversample": 1,
            "padding": 16,
        },
    )

    result = engine.run(source_batch)

    assert result.shape == (2, 3, 64, 64)
    assert not be.any(be.isnan(result))


def test_image_simulation_engine_resampling_preserves_backend_contract(
    set_test_backend,
):
    """Oversampling preserves values and the active backend contract."""
    engine = ImageSimulationEngine(
        optic=None,
        config={"oversample": 2, "padding": 1},
    )
    source_np = np.arange(20, dtype=np.float64).reshape(1, 1, 4, 5)

    if be.get_backend() == "torch":
        import torch

        image = torch.tensor(
            source_np,
            device=be.get_device(),
            requires_grad=True,
        )
    else:
        image = source_np

    engine.source_image = image
    upsampled, pad_info = engine._preprocess(image)
    result = engine._postprocess(upsampled, pad_info)

    assert upsampled.shape == (1, 1, 12, 14)
    assert result.shape == image.shape
    assert upsampled.dtype == image.dtype
    assert result.dtype == image.dtype

    padded = np.pad(
        source_np,
        ((0, 0), (0, 0), (1, 1), (1, 1)),
        mode="reflect",
    )
    expected_upsampled = zoom(padded, (1, 1, 2, 2), order=1)
    assert_allclose(upsampled, expected_upsampled)

    expected = zoom(expected_upsampled, (1, 1, 0.5, 0.5), order=1)
    expected = expected[:, :, 1:5, 1:6]
    assert_allclose(result, expected)

    if be.get_backend() == "torch":
        assert upsampled.device == image.device
        assert result.device == image.device

        upsample_grad = torch.autograd.grad(
            upsampled.sum(), image, retain_graph=True, allow_unused=True
        )[0]
        result_grad = torch.autograd.grad(
            result.sum(), image, allow_unused=True
        )[0]

        assert upsample_grad is not None
        assert result_grad is not None
        assert torch.all(torch.isfinite(upsample_grad))
        assert torch.all(torch.isfinite(result_grad))
        assert torch.any(result_grad != 0)


def test_psf_basis_is_integrated_over_the_image_pixels(set_test_backend):
    """A pixel of 5 PSF samples collects blocks of 5 samples around the origin."""
    optic = ReverseTelephoto()
    num_rays, grid_size, samples_per_pixel = 32, 64, 5
    # On axis the sample pitch is wavelength * F-number / Q, with
    # Q = grid_size / (num_rays - 1) and the F-number of the real marginal ray.
    sin_u = abs(float(be.to_numpy(optic.trace_generic(0, 0, 0, 1, 0.55).M)[0]))
    sample = 0.55e-3 / (2 * sin_u) * (num_rays - 1) / grid_size
    pixel = samples_per_pixel * sample

    # The middle PSF of the 3 x 3 field grid is the one on axis.
    gen = PSFBasisGenerator(
        optic, 0.55, (3, 3), num_rays, grid_size, pixel_pitch=(pixel, pixel)
    )
    eigen_psfs, coefficients, mean_psf = gen.generate_basis(n_components=9)
    psf = be.to_numpy(
        mean_psf + be.sum(coefficients[:, 1, 1][:, None, None] * eigen_psfs, axis=0)
    )

    raw = be.to_numpy(FFTPSF(optic, (0, 0), 0.55, num_rays, grid_size).psf)
    raw = raw / raw.sum()
    origin, middle = grid_size // 2, psf.shape[0] // 2
    assert psf.shape[0] == psf.shape[1]
    assert psf.shape[0] % 2 == 1
    for row in (-2, 0, 1):
        for col in (-1, 0, 2):
            block = raw[
                origin + 5 * row - 2 : origin + 5 * row + 3,
                origin + 5 * col - 2 : origin + 5 * col + 3,
            ]
            assert_allclose(psf[middle + row, middle + col], block.sum(), atol=1e-5)
    assert_allclose(psf.sum(), 1.0)


@pytest.mark.parametrize("size", [65, 257])
def test_blur_has_the_physical_width_of_the_psf(set_test_backend, size):
    """The middle pixel of a one-pixel line keeps the energy that falls on it."""
    optic = ReverseTelephoto()
    num_rays, grid_size = 32, 64
    config = {
        "wavelengths": [0.55],
        "psf_grid_shape": (3, 3),
        "psf_size": grid_size,
        "num_rays": num_rays,
        "n_components": 8,
        "padding": 16,
    }
    line = np.zeros((size, size))
    line[size // 2] = 1.0
    result = ImageSimulationEngine(optic, config).run(line)
    middle = be.to_numpy(result)[0, 0, size // 2, size // 2]

    # Line spread function in um, against the pixel from chief rays (mm).
    sin_u = abs(float(be.to_numpy(optic.trace_generic(0, 0, 0, 1, 0.55).M)[0]))
    sample = 0.55 / (2 * sin_u) * (num_rays - 1) / grid_size
    line_spread = be.to_numpy(
        FFTPSF(optic, (0, 0), 0.55, num_rays, grid_size).psf
    ).sum(axis=1)
    cumulative = np.concatenate([[0], np.cumsum(line_spread)]) / line_spread.sum()
    edges = (np.arange(grid_size + 1) - grid_size // 2 - 0.5) * sample
    chief = optic.trace_generic(be.array([-1.0, 1.0]), 0, 0, 0, 0.55).x
    pixel = abs(np.diff(be.to_numpy(chief))[0]) * 1e3 / size
    expected = np.diff(np.interp([-pixel / 2, pixel / 2], edges, cumulative))[0]

    assert_allclose(middle, expected, atol=0.01)


def test_blur_keeps_a_uniform_image_uniform(set_test_backend):
    """Exact for one PSF; the change of the PSF over the field leaves 0.1 %."""
    config = {
        "wavelengths": [0.55],
        "psf_grid_shape": (3, 3),
        "psf_size": 64,
        "num_rays": 32,
        "padding": 16,
    }
    result = ImageSimulationEngine(ReverseTelephoto(), config).run(np.ones((33, 33)))
    assert_allclose(be.to_numpy(result)[0, 0, 4:-4, 4:-4], 1.0, atol=5e-3)


def _tilted_detector():
    """Ideal lens with an image that is sharp at Hy = -1 and defocused at Hy = +1.

    The detector is tilted about the x axis and passes through the paraxial image
    of Hy = -1.
    """
    tilt, half_field = np.radians(20.0), 1.0
    optic = Optic()
    optic.surfaces.add(index=0, z=-np.inf)
    optic.surfaces.add(index=1, surface_type="paraxial", f=50.0, z=0, is_stop=True)
    shift = 50 * np.tan(tilt) * np.tan(np.radians(half_field))
    optic.surfaces.add(index=2, z=50 + shift, rx=tilt)
    optic.set_aperture("EPD", 10.0)
    optic.fields.set_type("angle")
    optic.fields.add(y=0)
    optic.fields.add(y=half_field)
    optic.wavelengths.add(0.55, is_primary=True)
    return optic


def _singlet_with_coma(finite_object):
    """Singlet in paraxial focus; the image of the finite object is inverted."""
    optic = Optic()
    optic.surfaces.add(index=0, thickness=200.0 if finite_object else np.inf)
    optic.surfaces.add(
        index=1, radius=40.0, thickness=4.0, material=IdealMaterial(1.5), is_stop=True
    )
    optic.surfaces.add(index=2, radius=-60.0, thickness=60.0)
    optic.surfaces.add(index=3)
    optic.set_aperture("EPD", 8.0)
    optic.fields.set_type("object_height" if finite_object else "angle")
    optic.fields.add(y=0)
    optic.fields.add(y=6.0 if finite_object else 2.0)
    optic.wavelengths.add(0.55, is_primary=True)
    height, slope = optic.paraxial.marginal_ray()
    focus = float(be.to_numpy(height[-1] / slope[-1])[0])
    optic.updater.set_thickness(60.0 - focus, 2)
    return optic


def _simulate_point(optic, row, col, size=129):
    """Centroid and rms width in pixels of the image of a 3 x 3 pixel point."""
    config = {
        "wavelengths": [0.55],
        "psf_grid_shape": (5, 5),
        "psf_size": 128,
        "num_rays": 48,
        "n_components": 24,
        "padding": 0,
    }
    source = np.zeros((size, size))
    source[row - 1 : row + 2, col - 1 : col + 2] = 1.0
    image = be.to_numpy(ImageSimulationEngine(optic, config).run(source))[0, 0]
    image = image / image.sum()
    rows, cols = np.indices(image.shape)
    y, x = (image * rows).sum(), (image * cols).sum()
    width = np.sqrt((image * ((rows - y) ** 2 + (cols - x) ** 2)).sum())
    return y, x, width


def _traced_spot(optic, hx, hy):
    """Traced centroid relative to the chief ray and rms radius, in mm."""
    rays = optic.trace(hx, hy, 0.55, 30, "hexapolar")
    chief = optic.trace_generic(hx, hy, 0.0, 0.0, 0.55)
    x, y = be.to_numpy(rays.x), be.to_numpy(rays.y)
    x0, y0 = be.to_numpy(chief.x)[0], be.to_numpy(chief.y)[0]
    return x.mean() - x0, y.mean() - y0, np.sqrt(x.var() + y.var())


def test_blur_varies_over_the_field_in_the_direction_of_the_image(set_test_backend):
    """The top row of the picture is Hy = +1, where the traced spot is large."""
    optic = _tilted_detector()
    # Row 32 of 129 is Hy = +0.5 and row 96 is Hy = -0.5.
    _, _, top = _simulate_point(optic, 32, 64)
    _, _, bottom = _simulate_point(optic, 96, 64)

    pitch = float(DistortionWarper(optic).image_pixel_pitch(0.55, (129, 129))[1])
    traced_top = _traced_spot(optic, 0.0, 0.5)[2] / pitch
    traced_bottom = _traced_spot(optic, 0.0, -0.5)[2] / pitch
    assert traced_top > 2 * traced_bottom
    # The source point of 3 x 3 pixels has a mean square radius of 2 * (3**2 - 1) / 12.
    assert_allclose(top, np.sqrt(traced_top**2 + 4 / 3), atol=0.35)
    assert_allclose(bottom, np.sqrt(traced_bottom**2 + 4 / 3), atol=0.35)


@pytest.mark.parametrize("finite_object", [False, True])
@pytest.mark.parametrize("axis", ["x", "y"])
def test_coma_points_the_same_way_as_the_traced_rays(
    set_test_backend, finite_object, axis
):
    """The blur moves the centroid to the side where the traced rays land."""
    optic = _singlet_with_coma(finite_object)
    warper = DistortionWarper(optic)
    pitch = float(warper.image_pixel_pitch(0.55, (129, 129))[0])
    # In the source picture x runs along the columns and y against the rows.
    if axis == "x":
        points, fields = [(64, 96), (64, 32)], [(0.5, 0.0), (-0.5, 0.0)]
    else:
        points, fields = [(32, 64), (96, 64)], [(0.0, 0.5), (0.0, -0.5)]

    shifts = []
    for row, col in points:
        blurred_y, blurred_x, _ = _simulate_point(optic, row, col)
        source = np.zeros((129, 129))
        source[row - 1 : row + 2, col - 1 : col + 2] = 1.0
        sharp = be.to_numpy(
            warper.warp_image(
                source, warper.generate_distortion_map(0.55, source.shape)
            )
        )
        rows, cols = np.indices(sharp.shape)
        sharp_y = (sharp * rows).sum() / sharp.sum()
        sharp_x = (sharp * cols).sum() / sharp.sum()
        shifts.append(blurred_x - sharp_x if axis == "x" else sharp_y - blurred_y)
    traced = [_traced_spot(optic, *field)[axis == "y"] / pitch for field in fields]

    assert abs(traced[0]) > 0.03
    # NumPy agrees within 4 %. Torch lays the PSF coefficients over the picture by
    # another interpolation rule and gives shifts that are 30 % larger.
    assert_allclose(shifts, traced, atol=0.4 * abs(traced[0]))


def test_reversed_image_axes(set_test_backend):
    """Only the image of the finite object is inverted."""
    for finite_object in (False, True):
        warper = DistortionWarper(_singlet_with_coma(finite_object))
        assert warper.reversed_image_axes(0.55) == (finite_object, finite_object)
