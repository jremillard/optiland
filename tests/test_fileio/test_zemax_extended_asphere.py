"""Tests for the Zemax extended odd asphere (XOSPHERE)."""

from __future__ import annotations

import pytest

import optiland.backend as be
from optiland.fileio import load_zemax_file, save_zemax_file
from optiland.optic import Optic
from tests.utils import assert_allclose, assert_array_equal

ODD = [0.0, 0.0, 1e-4, -2e-5, 0.0, 3e-6, 1e-7, -2e-7, 5e-9, -1e-10]


def _lens(coefficients: list[float]) -> Optic:
    optic = Optic()
    optic.surfaces.add(index=0, thickness=be.inf)
    optic.surfaces.add(
        index=1,
        surface_type="odd_asphere",
        radius=20.0,
        conic=-0.6,
        coefficients=coefficients,
        thickness=4.0,
        material="N-BK7",
        is_stop=True,
    )
    optic.surfaces.add(index=2, thickness=35.0)
    optic.surfaces.add(index=3)
    optic.set_aperture("EPD", 8.0)
    optic.fields.set_type("angle")
    optic.fields.add(y=0.0)
    optic.fields.add(y=5.0)
    optic.wavelengths.add(0.5876, is_primary=True)
    return optic


def _lines(path) -> list[list[str]]:
    return [line.split() for line in path.read_text(encoding="utf-16").splitlines()]


def test_round_trip(tmp_path, set_test_backend):
    optic = _lens(ODD)
    path = tmp_path / "out.zmx"
    save_zemax_file(optic, str(path))
    assert ["TYPE", "XOSPHERE"] in _lines(path)

    reloaded = load_zemax_file(str(path))
    assert_array_equal(
        be.array(reloaded.surfaces[1].geometry.coefficients), be.array(ODD)
    )
    rays, reloaded_rays = (
        o.trace_generic(0.0, 1.0, 0.6, -0.8, 0.5876) for o in (optic, reloaded)
    )
    assert_allclose(rays.x, reloaded_rays.x, rtol=0.0, atol=1e-6)
    assert_allclose(rays.y, reloaded_rays.y, rtol=0.0, atol=1e-6)


def test_eight_terms_keep_the_plain_type(tmp_path):
    path = tmp_path / "out.zmx"
    save_zemax_file(_lens(ODD[:8] + [0.0, 0.0]), str(path))
    lines = _lines(path)
    assert ["TYPE", "ODDASPHE"] in lines
    assert not any(line and line[0] == "XDAT" for line in lines)


def _read(tmp_path, surface: str) -> Optic:
    path = tmp_path / "in.zmx"
    path.write_text(
        "MODE SEQ\nENPD 4\nFTYP 0 0 1 1 0 0 0\nXFLN 0\nYFLN 0\nWAVM 1 0.55 1\nPWAV 1\n"
        "SURF 0\n  TYPE STANDARD\n  CURV 0.0\n  DISZ INFINITY\n"
        f"SURF 1\n  STOP\n{surface}\n  DISZ 5\n"
        "SURF 2\n  TYPE STANDARD\n  CURV 0.0\n  DISZ 0\n"
    )
    return load_zemax_file(str(path))


def test_normalization_radius_and_term_count(tmp_path, set_test_backend):
    # Terms after the term count, and parameters 1 to 8, have no effect.
    optic = _read(
        tmp_path,
        "  TYPE XOSPHERE\n  CURV 0.02\n  CONI -0.5\n  PARM 3 7.0\n"
        "  XDAT 1 3\n  XDAT 2 2.5\n  XDAT 3 0\n  XDAT 4 0.01\n  XDAT 5 -0.02\n"
        "  XDAT 6 9.0",
    )
    r2 = 1.2**2 + 0.9**2
    rho = r2**0.5 / 2.5
    conic = 0.02 * r2 / (1 + (1 - 0.5 * 0.02**2 * r2) ** 0.5)
    expected = conic + 0.01 * rho**2 - 0.02 * rho**3
    sag = optic.surfaces[1].geometry.sag(be.array([1.2]), be.array([0.9]))
    assert_allclose(sag, [expected], rtol=1e-6)


def test_tilted_system(tmp_path, set_test_backend):
    optic = _lens(ODD)
    optic.surfaces[1].geometry.cs.ry = be.array(0.02)
    path = tmp_path / "out.zmx"
    save_zemax_file(optic, str(path))
    geometry = load_zemax_file(str(path)).surfaces[1].geometry
    assert_array_equal(be.array(geometry.coefficients), be.array(ODD))


def test_missing_normalization_radius_raises(tmp_path):
    with pytest.raises(ValueError, match="normalization radius"):
        _read(tmp_path, "  TYPE XOSPHERE\n  CURV 0.0\n  XDAT 1 2\n  XDAT 3 1.0")


def test_too_many_terms_raise(tmp_path):
    with pytest.raises(NotImplementedError, match="240"):
        save_zemax_file(_lens([0.0] * 240 + [1e-300]), str(tmp_path / "x.zmx"))
