"""Telecentric object space in .zmx files (the second number of ``FTYP``).

With a telecentric object space the chief ray of every field leaves the object
parallel to the axis, whatever the lens behind it.
"""

from __future__ import annotations

import warnings

import pytest

from optiland.fileio import load_zemax_file, save_zemax_file
from tests.utils import assert_allclose

_TEXT = """VERS 1
MODE SEQ
UNIT MM X W X CM MR CPMM
{aperture}
FTYP {field_type} {telecentric} 2 1 0 0 0
WAVM 1 0.55 1
PWAV 1
XFLN 0 0
YFLN 0 5
SURF 0
  TYPE STANDARD
  CURV 0
  DISZ {distance}
SURF 1
  TYPE STANDARD
  CURV 0.02
  DISZ 5
  GLAS ___BLANK 1 0 1.5 0
SURF 2
  TYPE STANDARD
  CURV -0.02
  DISZ 30
SURF 3
  TYPE STANDARD
  STOP
  CURV 0
  DISZ 60
SURF 4
  TYPE STANDARD
  CURV 0
  DISZ 0
"""


def _write(
    tmp_path, telecentric=1, aperture="OBNA 0.05 0", field_type=1, distance="50"
):
    path = tmp_path / "lens.zmx"
    path.write_text(
        _TEXT.format(
            telecentric=telecentric,
            aperture=aperture,
            field_type=field_type,
            distance=distance,
        ),
        encoding="utf-8",
    )
    return str(path)


def test_chief_rays_start_parallel_to_the_axis(tmp_path, set_test_backend):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        lens = load_zemax_file(_write(tmp_path))
    assert lens.obj_space_telecentric
    lens.trace_generic(0.0, 1.0, 0.0, 0.0, 0.55)
    assert_allclose(lens.surfaces.M[0], [0.0], atol=1e-12)
    assert_allclose(lens.surfaces.y[1], [5.0], rtol=1e-9)


def test_lens_without_the_flag_aims_at_the_stop(tmp_path, set_test_backend):
    lens = load_zemax_file(_write(tmp_path, telecentric=0))
    assert not lens.obj_space_telecentric
    lens.trace_generic(0.0, 1.0, 0.0, 0.0, 0.55)
    # From (y, z) = (5, -50) towards the entrance pupil. Thin steps of the stop
    # back through the lens: s' of the stop seen through R = -50, then R = 50.
    s = 1.5 / (1 / 30 - 0.5 / 50)  # 1.5/s + 1/30 = 0.5/50 with s < 0
    pupil = 1 / (1.5 / (s + 5) - 0.5 / 50)
    slope = -5.0 / (50.0 + pupil)
    assert_allclose(lens.surfaces.M[0] / lens.surfaces.N[0], [slope], rtol=1e-6)


@pytest.mark.parametrize("telecentric", [0, 1])
def test_flag_survives_a_round_trip(tmp_path, set_test_backend, telecentric):
    lens = load_zemax_file(_write(tmp_path, telecentric=telecentric))
    saved = tmp_path / "saved.zmx"
    save_zemax_file(lens, str(saved))
    ftyp = next(
        line.split()
        for line in saved.read_text(encoding="utf-16").splitlines()
        if line.startswith("FTYP")
    )
    assert ftyp[:5] == ["FTYP", "1", str(telecentric), "2", "1"]
    assert load_zemax_file(str(saved)).obj_space_telecentric is bool(telecentric)


@pytest.mark.parametrize(
    "settings, reason",
    [
        ({"aperture": "ENPD 5"}, "the aperture type is 'EPD'"),
        ({"field_type": 0}, "the fields are angles"),
        (
            {"distance": "INFINITY", "field_type": 0, "aperture": "ENPD 5"},
            "the object is at infinity",
        ),
    ],
)
def test_unsupported_settings_warn_and_can_be_traced(
    tmp_path, set_test_backend, settings, reason
):
    with pytest.warns(UserWarning, match=f"telecentric object space.*{reason}"):
        lens = load_zemax_file(_write(tmp_path, **settings))
    assert not lens.obj_space_telecentric
    lens.trace_generic(0.0, 1.0, 0.0, 0.0, 0.55)
