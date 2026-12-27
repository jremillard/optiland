"""Tests of the interferogram analysis with maps whose true height is known."""

from __future__ import annotations

import struct

import matplotlib.pyplot as plt
import numpy as np
import pytest

import optiland.backend as be
from optiland.coordinate_system import CoordinateSystem
from optiland.geometries import StandardGeometry
from optiland.optic import Optic
from optiland.wavefront import OPD
from optiland.wavefront.interferogram import (
    Interferogram,
    phase_from_frames,
    read_zygo_dat,
    unwrap_phase,
)
from tests.utils import assert_allclose

WAVELENGTH = 0.6328


def _grid(rows=81, columns=81):
    """Pixel centers of a map on [-1, 1] squared, with a circular aperture."""
    y, x = np.mgrid[-1 : 1 : rows * 1j, -1 : 1 : columns * 1j]
    return x, y, x**2 + y**2 <= 1 + 1e-9


def _wrap(phase):
    return np.angle(np.exp(1j * phase))


def _zygo_file(path, counts, intensity=None, **changes):
    """Write a MetroPro file from raw phase counts, given in file order."""
    header = bytearray(834)
    frames = b"" if intensity is None else intensity.astype(">u2").tobytes()
    fields = {
        0: (">I", 0x881B036F),
        4: (">H", 1),
        6: (">I", 834),
        60: (">I", len(frames)),
        68: (">H", counts.shape[1]),
        70: (">H", counts.shape[0]),
        164: (">f", 0.5),
        168: (">f", 0.6328e-6),
        176: (">f", 1.0),
        184: (">f", 1e-4),
        218: (">H", 1),
    }
    if intensity is not None:
        fields |= {
            52: (">H", intensity.shape[1]),
            54: (">H", intensity.shape[0]),
            56: (">H", 1),
        }
    for offset, value in changes.items():
        fields[int(offset[1:])] = value
    for offset, (kind, value) in fields.items():
        struct.pack_into(kind, header, offset, value)
    path.write_bytes(bytes(header) + frames + counts.astype(">i4").tobytes())
    return path


class TestPhaseFromFrames:
    @pytest.mark.parametrize(
        "shifts",
        [
            np.arange(3) * 2 * np.pi / 3,
            np.arange(4) * np.pi / 2,
            np.arange(5) * np.pi / 2,
            np.array([0.1, 1.3, 2.9, 4.0, 5.5, 7.7]),
        ],
    )
    def test_recovers_phase_and_modulation(self, shifts):
        x, y, _ = _grid(20, 30)
        phase = 3 * x**2 - 2 * y
        background, modulation = 100 + 20 * x, 0.2 + 0.1 * y
        frames = [background * (1 + modulation * np.cos(phase + s)) for s in shifts]
        wrapped, measured = phase_from_frames(frames, shifts)
        np.testing.assert_allclose(_wrap(wrapped - phase), 0, atol=1e-12)
        np.testing.assert_allclose(measured, modulation, atol=1e-12)

    @pytest.mark.parametrize(
        "shifts", [[0, 1], [0, np.pi, 2 * np.pi], [0, 2 * np.pi, 1]]
    )
    def test_rejects_shifts_that_do_not_determine_the_phase(self, shifts):
        with pytest.raises(ValueError, match="do not determine"):
            phase_from_frames(np.ones((len(shifts), 2, 2)), shifts)

    def test_rejects_mismatched_shapes(self):
        with pytest.raises(ValueError, match="one shift per frame"):
            phase_from_frames(np.ones((3, 2, 2)), [0, 1])


class TestUnwrapPhase:
    def test_recovers_a_phase_with_a_hole_and_many_fringes(self):
        x, y, inside = _grid(120, 140)
        true = 40 * (x**2 + 0.7 * y**2) + 9 * x * y**3
        true[~inside | ((np.abs(x - 0.3) < 0.1) & (np.abs(y) < 0.3))] = np.nan
        result = unwrap_phase(_wrap(true))
        difference = result - true
        assert np.array_equal(np.isnan(result), np.isnan(true))
        assert np.nanmax(difference) - np.nanmin(difference) < 1e-9
        periods = difference[np.isfinite(difference)] / (2 * np.pi)
        np.testing.assert_allclose(periods, np.round(periods), atol=1e-9)

    def test_noise_changes_few_pixels(self):
        x, y, _ = _grid(120, 120)
        rng = np.random.default_rng(3)
        true = 15 * (x**2 + y**2) + rng.normal(0, 0.5, x.shape)
        difference = unwrap_phase(_wrap(true)) - true
        difference -= 2 * np.pi * np.round(np.median(difference) / (2 * np.pi))
        assert np.mean(np.abs(difference) > 1) < 1e-3

    def test_a_line_through_a_residue_does_not_spread(self):
        """A vortex has no true phase, but the pixels away from it stay smooth."""
        x, y, _ = _grid(60, 60)
        vortex = np.arctan2(y - 0.01, x - 0.01)
        steps = np.abs(np.diff(unwrap_phase(vortex), axis=1))
        assert np.count_nonzero(steps > np.pi) <= 60

    def test_separate_regions_are_near_zero(self):
        phase = np.full((9, 20), np.nan)
        phase[:, :8] = np.linspace(100, 110, 8)
        phase[:, 12:] = np.linspace(-50, -40, 8)
        result = unwrap_phase(phase)
        for part in (result[:, :8], result[:, 12:]):
            assert abs(np.median(part)) <= np.pi
            np.testing.assert_allclose(np.diff(part[0]), 10 / 7)

    @pytest.mark.parametrize("shape", [(1, 9), (9, 2), (2, 2)])
    def test_small_maps(self, shape):
        true = np.linspace(0, 12, 9 * 9).reshape(9, 9)[: shape[0], : shape[1]]
        result = unwrap_phase(_wrap(true))
        assert np.ptp(result - true) < 1e-9

    def test_rejects_a_line(self):
        with pytest.raises(ValueError, match="two-dimensional"):
            unwrap_phase(np.zeros(5))


class TestZygo:
    def test_height_orientation_and_calibration(self, tmp_path):
        counts = np.array([[32768, 0, -16384], [2147483640, 65536, 2147483647]])
        intensity = np.array([[1, 2], [3, 400]])
        data = read_zygo_dat(_zygo_file(tmp_path / "a.dat", counts, intensity))
        # A fringe is half a wave of height. The last file row has the smallest y.
        fringe = 0.6328e-3 / 2
        expected = np.array([[np.nan, 2, np.nan], [1, 0, -0.5]]) * fringe
        np.testing.assert_allclose(data.height, expected, rtol=1e-6)
        np.testing.assert_array_equal(data.intensity, [[3, 400], [1, 2]])
        assert data.pixel_size == pytest.approx(0.1)
        assert data.wavelength == pytest.approx(0.6328)
        assert data.scale_factor == 0.5

    @pytest.mark.parametrize(("code", "counts"), [(0, 4096), (1, 32768), (2, 131072)])
    def test_phase_resolution(self, tmp_path, code, counts):
        path = _zygo_file(
            tmp_path / "a.dat", np.array([[counts, 0]]), _218=(">H", code)
        )
        fringes = read_zygo_dat(path).height[0, 0] / (0.6328e-3 / 2)
        assert fringes == pytest.approx(1)

    def test_uncalibrated_file_has_no_pixel_size(self, tmp_path):
        path = _zygo_file(tmp_path / "a.dat", np.zeros((2, 2)), _184=(">f", 0.0))
        data = read_zygo_dat(path)
        assert data.pixel_size is None
        assert data.intensity is None
        assert Interferogram.from_zygo_dat(path).radius is None

    def test_rejects_bad_files(self, tmp_path):
        path = tmp_path / "a.dat"
        path.write_bytes(b"not a phase map" * 100)
        with pytest.raises(ValueError, match="not a binary MetroPro"):
            read_zygo_dat(path)
        _zygo_file(path, np.zeros((4, 4)))
        path.write_bytes(path.read_bytes()[:-1])
        with pytest.raises(ValueError, match="ends before"):
            read_zygo_dat(path)
        with pytest.raises(ValueError, match="no phase map"):
            read_zygo_dat(_zygo_file(path, np.zeros((0, 0))))
        with pytest.raises(ValueError, match="phase resolution"):
            read_zygo_dat(_zygo_file(path, np.zeros((2, 2)), _218=(">H", 9)))


class TestInterferogram:
    def test_height_statistics(self):
        x, _, inside = _grid(401, 401)
        height = np.where(inside, x, np.nan) * WAVELENGTH * 1e-3
        interferogram = Interferogram(height, wavelength=WAVELENGTH)
        assert interferogram.pv() == pytest.approx(2)
        assert interferogram.rms() == pytest.approx(0.5, rel=1e-2)
        assert interferogram.pv("nm") == pytest.approx(2 * 632.8)
        assert interferogram.pv("mm") == pytest.approx(2 * 632.8e-6)
        with pytest.raises(ValueError, match="unit must be"):
            interferogram.rms("inch")

    def test_from_wrapped_phase_to_zernikes(self, set_test_backend):
        """A phase map of known Fringe terms gives these terms in waves."""
        x, y, inside = _grid()
        r2 = x**2 + y**2
        coma, astigmatism, spherical = 0.5, -0.3, 0.4  # waves of height
        height = coma * (3 * r2 - 2) * x + astigmatism * (x**2 - y**2)
        height += spherical * (6 * r2**2 - 6 * r2 + 1)
        phase = np.where(inside, height, np.nan) * 4 * np.pi
        interferogram = Interferogram.from_phase(_wrap(phase), 0.25, WAVELENGTH)
        fit = interferogram.zernike_fit(num_terms=16)
        coeffs = be.to_numpy(fit.coeffs)
        expected = np.zeros(16)
        expected[[4, 6, 8]] = astigmatism, coma, spherical
        # The unwrapped phase has an unknown piston.
        np.testing.assert_allclose(coeffs[1:], expected[1:], atol=1e-9)
        assert interferogram.radius == pytest.approx(10)
        in_nm = be.to_numpy(interferogram.zernike_fit(num_terms=16, unit="nm").coeffs)
        assert in_nm[8] == pytest.approx(spherical * 632.8)

    def test_mirror_error_doubles_in_the_wavefront(self, set_test_backend):
        """A mirror as made has twice its height error in the wavefront."""
        x, y, inside = _grid()
        r2 = x**2 + y**2
        height = 2e-5 * ((x**2 - y**2) + 0.5 * (6 * r2**2 - 6 * r2 + 1))
        height[~inside] = np.nan
        lens = Optic()
        lens.surfaces.add(index=0, thickness=be.inf)
        lens.surfaces.add(
            index=1,
            radius=-4000,
            conic=-1,
            thickness=-2000,
            material="mirror",
            is_stop=True,
        )
        lens.surfaces.add(index=2)
        lens.set_aperture("EPD", 40)
        lens.fields.set_type("angle")
        lens.fields.add(y=0)
        lens.wavelengths.add(WAVELENGTH, is_primary=True)
        assert float(be.to_numpy(OPD(lens, (0, 0), WAVELENGTH).rms())) < 1e-6

        surface = lens.surfaces[1]
        surface.geometry = Interferogram(height, 0.5).sag_error(
            surface.geometry, "-z", 16
        )
        opd = OPD(lens, (0, 0), WAVELENGTH)
        px, py = (be.to_numpy(v) for v in (opd.distribution.x, opd.distribution.y))
        r2 = px**2 + py**2
        expected = 2e-5 * ((px**2 - py**2) + 0.5 * (6 * r2**2 - 6 * r2 + 1))
        expected *= 2 / (WAVELENGTH * 1e-3)
        actual = be.to_numpy(opd.get_data((0, 0), WAVELENGTH).opd)
        np.testing.assert_allclose(
            actual - actual.mean(), expected - expected.mean(), atol=2e-4
        )

    def test_remove_leaves_the_higher_terms(self, set_test_backend):
        x, y, inside = _grid()
        r2 = x**2 + y**2
        astigmatism = 1e-4 * (x**2 - y**2)
        height = 5e-3 + 2e-3 * x - 1e-3 * y + 4e-3 * (2 * r2 - 1) + astigmatism
        height[~inside] = np.nan
        interferogram = Interferogram(height, 0.1)
        rest = interferogram.remove()
        np.testing.assert_allclose(rest.height[inside], astigmatism[inside], atol=1e-12)
        assert np.all(np.isnan(rest.height[~inside]))
        assert rest.pixel_size == 0.1
        np.testing.assert_array_equal(interferogram.height, height)

    @pytest.mark.parametrize("seen_from", ["-z", "+z"])
    def test_sag_error_adds_the_measured_height(self, set_test_backend, seen_from):
        """The sag of the as-built surface, on a map that is not symmetric."""
        x, y, inside = _grid()
        height = 1e-3 * ((3 * (x**2 + y**2) - 2) * x + 0.5 * y)
        height[~inside] = np.nan
        nominal = StandardGeometry(CoordinateSystem(), 50.0, -0.5)
        made = Interferogram(height, 0.25).sag_error(nominal, seen_from, 16)
        # From -z, a point at map x is at -x on the surface, and high is low.
        side = 1 if seen_from == "+z" else -1
        px, py = be.array([3.0, -6.0, 0.0]), be.array([4.0, 2.0, -9.0])
        mx, my = side * be.to_numpy(px) / 10, be.to_numpy(py) / 10
        expected = side * 1e-3 * ((3 * (mx**2 + my**2) - 2) * mx + 0.5 * my)
        assert_allclose(made.sag(px, py) - nominal.sag(px, py), expected, atol=1e-10)

    def test_sag_error_needs_a_radius_and_a_side(self, set_test_backend):
        nominal = StandardGeometry(CoordinateSystem(), 50.0)
        interferogram = Interferogram(np.random.default_rng(0).random((20, 20)))
        with pytest.raises(ValueError, match="give norm_radius"):
            interferogram.sag_error(nominal, "+z")
        with pytest.raises(ValueError, match="seen_from"):
            interferogram.sag_error(nominal, "left", norm_radius=5)
        assert interferogram.sag_error(nominal, "+z", norm_radius=5.0) is not None

    def test_rejects_maps_without_data(self):
        with pytest.raises(ValueError, match="no valid pixel"):
            Interferogram(np.full((3, 3), np.nan))
        with pytest.raises(ValueError, match="two-dimensional"):
            Interferogram(np.zeros(3))
        lonely = np.full((3, 3), np.nan)
        lonely[1, 1] = 0
        with pytest.raises(ValueError, match="no aperture"):
            Interferogram(lonely).zernike_fit()

    def test_view(self):
        _, ax = Interferogram(np.eye(4), 0.5).view("nm", show=False)
        assert ax.get_xlabel() == "x (mm)"
        assert "nm" in ax.get_title()
        plt.close("all")
