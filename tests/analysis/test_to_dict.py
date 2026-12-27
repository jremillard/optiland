"""Tests for BaseAnalysis.to_dict()."""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pytest

import optiland.backend as be
from optiland import analysis
from optiland.mtf import FFTMTF, GeometricMTF, HuygensMTF
from optiland.mtf.base import BaseMTF
from optiland.samples.objectives import CookeTriplet

from tests.utils import assert_allclose

OUTER_KEYS = {
    "analysis",
    "optiland_version",
    "fields",
    "wavelengths",
    "units",
    "results",
}


def _check_envelope(result, name, lens):
    json.dumps(result, allow_nan=False)
    assert set(result) == OUTER_KEYS
    assert result["analysis"] == name
    assert_allclose(result["wavelengths"], [w.value for w in lens.wavelengths])


def test_spot_diagram(set_test_backend):
    lens = CookeTriplet()
    spot = analysis.SpotDiagram(lens, num_rings=3)
    result = spot.to_dict()

    _check_envelope(result, "SpotDiagram", lens)
    assert len(result["fields"]) == 3
    spots = result["results"]["spots"]
    assert len(spots) == 3
    assert len(spots[0]) == 3
    assert_allclose(spots[1][0]["x"], spot.data[1][0].x)
    assert_allclose(spots[1][0]["rms_radius"], spot.rms_spot_radius()[1][0])
    assert result["units"]["rms_radius"] == "mm"


def test_ray_fan_gives_none_for_failed_rays_without_changing_data(
    set_test_backend,
):
    lens = CookeTriplet()
    fan = analysis.RayFan(lens, num_points=11)
    curve = fan.data[f"{fan.fields[0].coord}"][f"{fan.wavelengths[0].value}"]
    curve["intensity_x"][0] = 0.0
    before = be.to_numpy(curve["x"]).copy()

    result = fan.to_dict()

    _check_envelope(result, "RayFan", lens)
    fans = result["results"]["fans"]
    assert fans[0][0]["x"][0] is None
    assert_allclose(fans[0][0]["x"][1:], before[1:])
    assert_allclose(curve["x"], before)
    assert len(result["results"]["Px"]) == len(fans[0][0]["x"]) == 11


def test_distortion(set_test_backend):
    lens = CookeTriplet()
    distortion = analysis.Distortion(lens, num_points=8)
    result = distortion.to_dict()

    _check_envelope(result, "Distortion", lens)
    assert result["fields"] == []
    assert result["units"]["field"] == "deg"
    assert_allclose(result["results"]["field"][-1], lens.fields.max_field)
    assert_allclose(result["results"]["distortion"][1], distortion.data[1])


def _lines(figure):
    """The (x, y) values of the curves that ``view`` draws."""
    lines = [line for axes in figure.axes for line in axes.get_lines()]
    return [np.array(line.get_data(), dtype=float) for line in lines]


def _flat(values):
    """The numbers of nested lists of curves, one row per curve."""
    array = np.array(values, dtype=float)
    return array.reshape(-1, array.shape[-1])


def _view(result):
    mtf = isinstance(result, BaseMTF | GeometricMTF)
    kwargs = {"add_reference": True} if mtf else {"show": False}
    figure = result.view(**kwargs)[0]
    lines = _lines(figure)
    plt.close(figure)
    return lines


# Each case: a factory, the keys of (x, y) of the curves in the order in which
# ``view`` draws them, and the factors from the JSON values to the plot.
CURVES = [
    (
        lambda lens: analysis.FieldCurvature(lens, num_points=7),
        [("tangential", "field"), ("sagittal", "field")],
        (1, 1),
    ),
    (
        lambda lens: analysis.LateralColor(lens, num_points=7),
        [("lateral_color", "Hy")],
        (1e3, 20.0),
    ),
    (
        lambda lens: analysis.LongitudinalAberration(lens, num_points=7),
        [("delta_z", "Py")],
        (1, 1),
    ),
    (
        lambda lens: analysis.ChromaticFocalShift(lens, num_points=7),
        [
            ("wavelengths", "focal_shift"),
            ("defined_wavelengths", "defined_focal_shift"),
        ],
        (1, 1e3),
    ),
    (
        lambda lens: analysis.RelativeIllumination(lens, num_fields=7, num_pupil=12),
        [("Hy", "relative_illumination")],
        (20.0, 1),
    ),
    (
        lambda lens: analysis.RmsSpotSizeVsField(lens, num_fields=7),
        [("Hy", "rms_spot_size")],
        (1, 1),
    ),
    (
        lambda lens: analysis.RmsWavefrontErrorVsField(lens, num_fields=5, num_rays=4),
        [("Hy", "rms_wavefront_error")],
        (1, 1),
    ),
    (
        lambda lens: analysis.EncircledEnergy(
            lens, num_rays=8, distribution="hexapolar", num_points=16
        ),
        [("radius", "encircled_energy")],
        (1, 1),
    ),
    (
        lambda lens: GeometricMTF(lens, num_rays=16, num_points=16),
        [
            ("frequency", "tangential"),
            ("frequency", "sagittal"),
            ("frequency", "diffraction_limit"),
        ],
        (1, 1),
    ),
    (
        lambda lens: FFTMTF(lens, num_rays=32, grid_size=64),
        [
            ("frequency_tangential", "tangential"),
            ("frequency_sagittal", "sagittal"),
        ],
        (1, 1),
    ),
    (
        lambda lens: HuygensMTF(lens, num_rays=16, image_size=16),
        [
            ("frequency_tangential", "tangential"),
            ("frequency_sagittal", "sagittal"),
        ],
        (1, 1),
    ),
]


@pytest.mark.parametrize(("factory", "keys", "factors"), CURVES)
def test_curves_are_those_of_the_plot(set_test_backend, factory, keys, factors):
    lens = CookeTriplet()
    result = factory(lens)
    data = result.to_dict()
    json.dumps(data, allow_nan=False)
    assert set(data) == OUTER_KEYS
    assert data["analysis"] == type(result).__name__
    named = {key for pair in keys for key in pair}
    assert named <= set(data["results"])
    assert named <= set(data["units"])

    lines = _view(result)
    count = 0
    for x_key, y_key in keys:
        x, y = (_flat(data["results"][key]) for key in (x_key, y_key))
        for i in range(max(len(x), len(y))):
            expected = np.array([x[i % len(x)] * factors[0], y[i % len(y)] * factors[1]])
            assert any(
                line.shape == expected.shape and np.allclose(line, expected)
                for line in lines
            ), (x_key, y_key, i)
            count += 1
    assert count >= len(keys)


def test_mtf_gives_its_resolved_fields_and_wavelengths(set_test_backend):
    lens = CookeTriplet()
    result = FFTMTF(lens, wavelength="all", num_rays=32, grid_size=64).to_dict()
    assert result["fields"] == [[0.0, 0.0], [0.0, 0.7], [0.0, 1.0]]
    assert_allclose(result["wavelengths"], [w.value for w in lens.wavelengths])
    result = FFTMTF(lens, fields=[(0, 0.5)], num_rays=32, grid_size=64).to_dict()
    assert result["fields"] == [[0.0, 0.5]]
    assert_allclose(result["wavelengths"], [lens.primary_wavelength])


def test_unscaled_geometric_mtf_has_no_diffraction_limit(set_test_backend):
    mtf = GeometricMTF(CookeTriplet(), num_rays=16, num_points=16, scale=False)
    assert mtf.to_dict()["results"]["diffraction_limit"] is None


def test_encircled_energy_reaches_the_total(set_test_backend):
    ee = analysis.EncircledEnergy(
        CookeTriplet(), num_rays=8, distribution="hexapolar", num_points=16
    )
    results = ee.to_dict()["results"]
    for curves, totals in zip(
        results["encircled_energy"], results["total_energy"], strict=True
    ):
        assert_allclose(curves[0][-1], totals[0])
        assert np.all(np.diff(curves[0]) >= 0)


def test_seidel_diagram(set_test_backend):
    lens = CookeTriplet()
    result = analysis.SeidelDiagram(lens).to_dict()
    results = result["results"]
    assert results["coefficients"] == ["SI", "SII", "SIII", "SIV", "SV"]
    assert_allclose(results["sum"], lens.aberrations.seidels())
    assert_allclose(np.sum(results["per_surface"], axis=1), results["sum"])
    assert len(results["per_surface"][0]) == len(lens.surfaces) - 2


def test_grid_distortion(set_test_backend):
    lens = CookeTriplet()
    result = analysis.GridDistortion(lens, wavelength="all", num_points=5).to_dict()
    assert_allclose(result["wavelengths"], [lens.wavelengths[0].value])
    results = result["results"]
    # The last grid point has Hx = Hy = sqrt(2) / 2.
    lens.trace_generic(0.5**0.5, 0.5**0.5, 0, 0, lens.wavelengths[0].value)
    assert_allclose(results["x_real"][-1][-1], lens.surfaces.x[-1, 0])
    assert_allclose(results["y_real"][-1][-1], lens.surfaces.y[-1, 0])
    # ``y`` changes along the outer list, and ``x`` along the inner one.
    assert_allclose(np.diff(results["y_ideal"], axis=1), np.zeros((5, 4)), atol=1e-9)


def test_pupil_aberration_gives_none_for_vignetted_rays(set_test_backend):
    lens = CookeTriplet()
    pupil = analysis.PupilAberration(lens, num_points=5)
    entry = pupil.data[f"{pupil.fields[1].coord}"][f"{pupil.wavelengths[2].value}"]
    entry["y"][0] = be.nan
    results = pupil.to_dict()["results"]
    curve = results["aberrations"][1][2]["y"]
    assert curve[0] is None
    assert_allclose(curve[1:], entry["y"][1:])


def test_mtf_through_focus_and_vs_field_agree(set_test_backend):
    """Both sample the same MTF at nominal focus."""
    lens = CookeTriplet()
    primary = [lens.primary_wavelength]
    focus = analysis.ThroughFocusMTF(
        lens, 20.0, delta_focus=0.05, num_steps=3, fields=[(0, 1)], num_rays=16
    ).to_dict()
    field = analysis.MTFvsField(
        lens, [20.0, 40.0], num_fields=3, wavelengths=primary, num_rays=16
    ).to_dict()
    for data in (focus, field):
        json.dumps(data, allow_nan=False)
        assert set(data) == OUTER_KEYS
    assert_allclose(focus["results"]["defocus"], [-0.05, 0.0, 0.05], atol=1e-9)
    assert focus["fields"] == [[0.0, 1.0]]
    for axis in ("tangential", "sagittal"):
        assert_allclose(
            focus["results"][axis][0][1], field["results"][axis][0][0][-1], atol=1e-9
        )


def test_thermal_focus_shift(set_test_backend):
    result = analysis.ThermalFocusShift(CookeTriplet(), temperatures=[10, 20]).to_dict()
    results = result["results"]
    assert results["temperatures"] == [10.0, 20.0]
    assert results["defocus"][1] == pytest.approx(0, abs=1e-9)
    assert results["defocus"][0] != 0


@pytest.mark.parametrize("factory", [analysis.YYbar, analysis.JonesPupil])
def test_unsupported_analysis_raises(set_test_backend, factory):
    result = factory(CookeTriplet())
    with pytest.raises(NotImplementedError, match="does not support to_dict"):
        result.to_dict()
