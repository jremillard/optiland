from __future__ import annotations

import numpy as np
import pytest

import optiland.backend as be
from optiland.analysis.image_simulation import (
    DistortionWarper,
    ImageSimulationEngine,
    PSFBasisGenerator,
)
from optiland.samples.objectives import CookeTriplet, ReverseTelephoto
from optiland.optic import Optic
from tests.utils import assert_allclose


def _remote_stop_singlet():
    """A dispersive singlet behind a distant stop, with large lateral color."""
    optic = Optic()
    optic.surfaces.add(index=0, thickness=np.inf)
    optic.surfaces.add(index=1, thickness=15, is_stop=True)
    optic.surfaces.add(index=2, radius=np.inf, thickness=5, material="N-SF6")
    optic.surfaces.add(index=3, radius=-40, thickness=48)
    optic.surfaces.add(index=4)
    optic.set_aperture("EPD", 1)
    optic.fields.set_type("angle")
    optic.fields.add(y=0)
    optic.fields.add(y=20)
    optic.wavelengths.add(0.45)
    optic.wavelengths.add(0.55, is_primary=True)
    optic.wavelengths.add(0.65)
    return optic


class TestImageSimulation:
    @pytest.fixture
    def optic(self):
        return CookeTriplet()

    @pytest.fixture
    def source_image(self):
        # Create a small dummy image (green square in black background)
        img = np.zeros((32, 32, 3), dtype=np.float32)
        img[10:22, 10:22, 1] = 1.0
        return img

    def test_engine_init(self, optic, source_image):
        engine = ImageSimulationEngine(optic)

        assert engine.source_image is None
        assert engine.simulated_image is None
        assert engine.config is not None

    def test_engine_run(self, optic, source_image):
        # Use very loose config for speed
        config = {
            "psf_grid_shape": (3, 3),
            "psf_size": 32,
            "num_rays": 32,
            "n_components": 2,
            "oversample": 1,
            "wavelengths": [0.55],  # Mono
        }
        engine = ImageSimulationEngine(optic, config=config)
        result = engine.run(source_image)

        assert result.shape == (1, 1, 32, 32)
        assert not be.any(be.isnan(result))

        # Let's check typical RGB case
        config["wavelengths"] = [0.65, 0.55, 0.45]
        engine = ImageSimulationEngine(optic, config=config)
        result = engine.run(source_image)

        assert result.shape == (1, 3, 32, 32)
        assert not be.any(be.isnan(result))
        assert be.max(result) > 0  # Should have some signal

    def test_distortion_warper(self, optic):
        warper = DistortionWarper(optic)
        H, W = 32, 32
        dist_map = warper.generate_distortion_map(wavelength=0.55, image_shape=(H, W))
        assert dist_map.shape == (1, H, W, 2)

        # Warp a dummy image
        img = be.ones((1, H, W))
        warped = warper.warp_image(img, dist_map)
        assert warped.shape == (1, H, W)

    def test_psf_basis_generator(self, optic):
        gen = PSFBasisGenerator(
            optic, wavelength=0.55, grid_shape=(3, 3), num_rays=32, psf_grid_size=32
        )
        eigen_psfs, coeffs, mean_psf = gen.generate_basis(n_components=2)

        assert eigen_psfs.shape == (2, 32, 32)
        assert coeffs.shape == (2, 3, 3)
        assert mean_psf.shape == (32, 32)

        resized_coeffs = gen.resize_coefficient_map(coeffs, (64, 64))
        assert resized_coeffs.shape == (2, 64, 64)

    def test_engine_prepare_grayscale(self, optic):
        image = np.ones((32, 32), dtype=np.float32)

        engine = ImageSimulationEngine(optic)
        prepared = engine._prepare_source_image(image)

        assert prepared.shape == (1, 1, 32, 32)

    def test_engine_rejects_invalid_input(self, optic):
        engine = ImageSimulationEngine(optic)

        invalid_rgb = np.ones((3, 32, 32), dtype=np.float32)
        invalid_batch = np.ones((2, 2, 32, 32), dtype=np.float32)

        with pytest.raises(ValueError, match="3D source_image"):
            engine._prepare_source_image(invalid_rgb)

        with pytest.raises(ValueError, match="4D source_image"):
            engine._prepare_source_image(invalid_batch)

    def test_engine_view_validation(self, optic, source_image):
        engine = ImageSimulationEngine(optic)

        with pytest.raises(RuntimeError, match="Call run"):
            engine.view(show=False)

        config = {
            "psf_grid_shape": (3, 3),
            "psf_size": 32,
            "num_rays": 32,
            "n_components": 2,
            "oversample": 1,
            "wavelengths": [0.65, 0.55, 0.45],
        }

        engine = ImageSimulationEngine(optic, config=config)
        engine.run(source_image)

        with pytest.raises(IndexError, match="index must be between"):
            engine.view(index=1, show=False)

class TestDistortionMapWavelengths:
    @pytest.mark.parametrize("wavelength", [0.45, 0.55, 0.65])
    def test_map_sends_every_wavelength_to_its_chief_ray_height(
        self, set_test_backend, wavelength
    ):
        """All wavelengths share the detector grid set by the primary one."""
        optic = _remote_stop_singlet()
        size = 101
        grid = DistortionWarper(optic).generate_distortion_map(wavelength, (size, size))
        row = be.to_numpy(grid)[0, size // 2, :, 0]
        column = be.to_numpy(grid)[0, :, size // 2, 1]

        def height(field, wave):
            return float(be.to_numpy(optic.trace_generic(field, 0, 0, 0, wave).x)[0])

        # Detector position, in units of the primary image height, at which the
        # map shows the object point at 0.7 field.
        detector = np.linspace(-1, 1, size)
        expected = height(0.7, wavelength) / height(1.0, 0.55)
        assert_allclose(np.interp(0.7, row, detector), expected, atol=1e-4)
        assert_allclose(np.interp(0.7, column, detector), expected, atol=1e-4)

    def test_primary_wavelength_fills_the_frame(self, set_test_backend):
        grid = DistortionWarper(_remote_stop_singlet()).generate_distortion_map(
            0.55, (33, 33)
        )
        grid = be.to_numpy(grid)[0]
        assert_allclose(grid[16, [0, -1], 0], [-1, 1], atol=1e-3)
        assert_allclose(grid[[0, -1], 16, 1], [-1, 1], atol=1e-3)

class TestGuardBand:
    """The guard band avoids edge artifacts and changes nothing else."""

    @staticmethod
    def _simulate(image, padding, oversample=1):
        config = {
            "wavelengths": [0.55],
            "psf_grid_shape": (3, 3),
            "psf_size": 32,
            "num_rays": 16,
            "n_components": 2,
            "padding": padding,
            "oversample": oversample,
        }
        engine = ImageSimulationEngine(ReverseTelephoto(), config)
        return be.to_numpy(engine.run(image))[0, 0]

    @pytest.mark.parametrize("padding", [0, 64])
    def test_distortion_matches_the_chief_rays(self, set_test_backend, padding):
        size = 129
        x = (np.arange(size) + 0.5) / size * 2 - 1  # the full field, -1 to 1

        def separation(field):
            """Distance between the images of stripes at +field and -field."""
            centers = []
            for sign in (1, -1):
                stripe = np.exp(-(((x - sign * field) / 0.03) ** 2))
                image = np.tile(stripe, (size, 1))
                row = self._simulate(image, padding)[size // 2]
                row = np.maximum(row - 0.3 * row.max(), 0)
                centers.append((row * x).sum() / row.sum())
            return centers[0] - centers[1]

        chief = ReverseTelephoto().trace_generic(
            be.array([0.7, 0.35]), 0, 0, 0, 0.55
        )
        heights = be.to_numpy(chief.x)
        expected = heights[0] / heights[1]  # 2 without distortion
        assert_allclose(separation(0.7) / separation(0.35), expected, atol=0.01)

    @pytest.mark.parametrize("oversample", [1, 2])
    def test_image_does_not_depend_on_the_padding(self, set_test_backend, oversample):
        image = np.random.default_rng(0).random((48, 64))
        narrow = self._simulate(image, 20, oversample)
        wide = self._simulate(image, 40, oversample)
        # Both bands are wider than half the PSF. The remaining difference with
        # oversampling is that of its end-aligned resampling.
        atol = 1e-6 if oversample == 1 else 0.03
        assert_allclose(wide, narrow, atol=atol)
