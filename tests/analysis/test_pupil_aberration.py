"""Pupil aberration when the stop is not perpendicular to and on the global z axis."""

from __future__ import annotations

import numpy as np
import pytest

import optiland.backend as be
from optiland.analysis import PupilAberration
from optiland.optic import Optic

from tests.utils import assert_allclose

HALF_PI = np.pi / 2


def _finish(optic: Optic) -> Optic:
    optic.set_aperture("EPD", 10)
    optic.fields.set_type("angle")
    optic.fields.add(y=0)
    optic.fields.add(x=2, y=3)
    optic.wavelengths.add(0.55, is_primary=True)
    return optic


def _lens_before_stop(fold: str | None = None, stop_tilt: float = -HALF_PI) -> Optic:
    """A thick lens and a stop 45 mm behind it.

    Args:
        fold: The axis along which a 45 degree mirror halfway to the stop
            deflects the light, "x" or "y", or None for a straight system.
        stop_tilt: The rotation of the stop and the image in a folded system.
            Both +90 and -90 degrees put them perpendicular to the beam.
    """
    optic = Optic()
    optic.surfaces.add(index=0, thickness=be.inf)
    optic.surfaces.add(index=1, z=0, radius=150, material="N-BK7")
    optic.surfaces.add(index=2, z=5, radius=-150)
    if fold is None:
        optic.surfaces.add(index=3, z=50, is_stop=True)
        optic.surfaces.add(index=4, z=60)
        return _finish(optic)
    # The mirror sends the light towards -x or +y.
    rotation, arm = ("ry", ("x", -1)) if fold == "x" else ("rx", ("y", 1))
    axis, sign = arm
    optic.surfaces.add(index=3, z=30, material="mirror", **{rotation: np.pi / 4})
    for index, distance in ((4, 20), (5, 30)):
        optic.surfaces.add(
            index=index,
            z=30,
            is_stop=index == 4,
            **{axis: sign * distance, rotation: stop_tilt},
        )
    return _finish(optic)


def _curves(optic: Optic) -> list:
    data = PupilAberration(optic, num_points=9).data
    fields = [value for key, value in data.items() if key not in ("Px", "Py")]
    return [curve for field in fields for curve in field["0.55"].values()]


@pytest.mark.parametrize("fold", ["x", "y"])
@pytest.mark.parametrize("stop_tilt", [-HALF_PI, HALF_PI])
def test_a_fold_mirror_before_the_stop_does_not_change_the_pupil_aberration(
    set_test_backend, fold, stop_tilt
):
    plain = _curves(_lens_before_stop())
    folded = _curves(_lens_before_stop(fold, stop_tilt))
    # The lens gives an aberration, so the comparison is not one of zeros.
    assert np.max(np.abs(be.to_numpy(plain[1]))) > 0.05
    for expected, value in zip(plain, folded, strict=True):
        assert_allclose(value, expected, atol=1e-7)


def test_a_stop_in_front_of_an_unsupported_paraxial_layout(set_test_backend):
    # A prism face steers the light, so a paraxial trace through the folded
    # system is refused. The stop comes first and does not need one.
    optic = Optic()
    optic.surfaces.add(index=0, thickness=be.inf)
    optic.surfaces.add(index=1, z=0, material="N-BK7", is_stop=True)
    optic.surfaces.add(index=2, z=5, rx=0.1)
    optic.surfaces.add(index=3, z=30, rx=np.pi / 4, material="mirror")
    optic.surfaces.add(index=4, z=30, y=30, rx=HALF_PI)
    for curve in _curves(_finish(optic))[:2]:
        assert_allclose(curve, np.zeros(9), atol=1e-7)


def _free_space(stop: dict) -> Optic:
    """A stop and no power, so that rays reach the stop at paraxial heights."""
    optic = Optic()
    optic.surfaces.add(index=0, thickness=be.inf)
    optic.surfaces.add(index=1, z=0)
    optic.surfaces.add(index=2, z=20, is_stop=True, **stop)
    optic.surfaces.add(index=3, z=50)
    optic.set_aperture("EPD", 10)
    optic.fields.set_type("angle")
    optic.fields.add(y=0)
    optic.wavelengths.add(0.55, is_primary=True)
    return optic


@pytest.mark.parametrize("stop", [{}, {"rx": np.pi / 4}, {"ry": np.pi / 4}, {"rz": 1.0}])
def test_free_space_has_no_pupil_aberration_for_a_tilted_or_rolled_stop(
    set_test_backend, stop
):
    for curve in _curves(_free_space(stop)):
        assert_allclose(curve, np.zeros(9), atol=1e-7)


def test_heights_are_measured_from_the_vertex_of_a_decentered_stop(set_test_backend):
    x_curve, y_curve = _curves(_free_space({"x": -1.0, "y": 2.0}))
    # The rays stay centered on the z axis; the stop radius is 5 mm.
    assert_allclose(x_curve, np.full(9, -1.0 / 5 * 100), atol=1e-7)
    assert_allclose(y_curve, np.full(9, 2.0 / 5 * 100), atol=1e-7)


def test_one_mirror_at_normal_incidence_keeps_the_sign_of_the_heights(
    set_test_backend,
):
    optic = Optic()
    optic.surfaces.add(index=0, thickness=be.inf)
    optic.surfaces.add(index=1, thickness=-20, material="mirror")
    optic.surfaces.add(index=2, thickness=-30, is_stop=True)
    optic.surfaces.add(index=3)
    for curve in _curves(_finish(optic))[:2]:
        assert_allclose(curve, np.zeros(9), atol=1e-7)
