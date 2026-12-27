"""Tests for the Zemax extended polynomial (XPOLYNOM)."""

from __future__ import annotations

import numpy as np
import pytest

import optiland.backend as be
from optiland.fileio import load_zemax_file, save_zemax_file
from optiland.optic import Optic
from tests.utils import assert_allclose, assert_array_equal


def _mirror(terms: dict[tuple[int, int], float], size: int = 5) -> Optic:
    coefficients = np.zeros((size, size))
    for power, value in terms.items():
        coefficients[power] = value
    optic = Optic()
    optic.surfaces.add(index=0, thickness=be.inf)
    optic.surfaces.add(
        index=1,
        surface_type="polynomial",
        radius=-200.0,
        conic=-0.7,
        coefficients=be.array(coefficients),
        thickness=-90.0,
        material="mirror",
        is_stop=True,
    )
    optic.surfaces.add(index=2)
    optic.set_aperture("EPD", 20.0)
    optic.fields.set_type("angle")
    optic.fields.add(y=1.0)
    optic.wavelengths.add(0.55, is_primary=True)
    return optic


def _read(tmp_path, extra_data: str) -> Optic:
    path = tmp_path / "in.zmx"
    path.write_text(
        "MODE SEQ\nENPD 4\nFTYP 0 0 1 1 0 0 0\nXFLN 0\nYFLN 0\nWAVM 1 0.55 1\nPWAV 1\n"
        "SURF 0\n  TYPE STANDARD\n  CURV 0.0\n  DISZ INFINITY\n"
        "SURF 1\n  STOP\n  TYPE XPOLYNOM\n  CURV 0.02\n  CONI -0.5\n"
        f"{extra_data}  DISZ 5\n"
        "SURF 2\n  TYPE STANDARD\n  CURV 0.0\n  DISZ 0\n"
    )
    return load_zemax_file(str(path))


TERMS = {(1, 0): 1e-3, (0, 2): 2e-4, (2, 1): -3e-6, (0, 3): 5e-6, (4, 0): 1e-8}


def test_round_trip(tmp_path, set_test_backend):
    optic = _mirror(TERMS)
    path = tmp_path / "out.zmx"
    save_zemax_file(optic, str(path))
    reloaded = load_zemax_file(str(path))
    assert_array_equal(
        reloaded.surfaces[1].geometry.coefficients,
        optic.surfaces[1].geometry.coefficients,
    )
    rays, reloaded_rays = (
        o.trace_generic(0.0, 1.0, 0.6, -0.8, 0.55) for o in (optic, reloaded)
    )
    assert_allclose(rays.x, reloaded_rays.x, rtol=0.0, atol=1e-8)
    assert_allclose(rays.y, reloaded_rays.y, rtol=0.0, atol=1e-8)


def test_written_term_order(tmp_path, set_test_backend):
    path = tmp_path / "out.zmx"
    save_zemax_file(_mirror(TERMS), str(path))
    lines = [line.split() for line in path.read_text(encoding="utf-16").splitlines()]
    values = {int(t[1]): float(t[2]) for t in lines if t and t[0] == "XDAT"}
    # x, y, x^2, xy, y^2, x^3, x^2 y, x y^2, y^3, x^4: ten terms from number 3 on.
    assert values[1] == 10
    assert values[2] == 1.0
    nonzero = {n: v for n, v in values.items() if n > 2 and v != 0.0}
    assert nonzero == {3: 1e-3, 7: 2e-4, 9: -3e-6, 11: 5e-6, 12: 1e-8}


def test_normalization_radius_and_term_count(tmp_path, set_test_backend):
    # OpticStudio's help gives extra data value 14 as the example x^2 y^2 term.
    optic = _read(
        tmp_path,
        "  XDAT 1 12\n  XDAT 2 2.5\n  XDAT 3 0.1\n  XDAT 6 -0.2\n  XDAT 14 0.3\n"
        "  XDAT 15 9.0\n",
    )
    x, y = 1.2, -0.9
    r2 = x**2 + y**2
    conic = 0.02 * r2 / (1 + (1 - 0.5 * 0.02**2 * r2) ** 0.5)
    u, v = x / 2.5, y / 2.5
    expected = conic + 0.1 * u - 0.2 * u * v + 0.3 * u**2 * v**2
    sag = optic.surfaces[1].geometry.sag(be.array([x]), be.array([y]))
    assert_allclose(sag, [expected], rtol=1e-6)


def test_surface_without_terms(tmp_path, set_test_backend):
    geometry = _read(tmp_path, "").surfaces[1].geometry
    assert_allclose(
        geometry.sag(be.array([1.0]), be.array([0.0])), [0.0100005], atol=1e-8
    )


def test_missing_normalization_radius_raises(tmp_path):
    with pytest.raises(ValueError, match="normalization radius"):
        _read(tmp_path, "  XDAT 1 2\n  XDAT 3 1.0\n")


@pytest.mark.parametrize("power", [(0, 0), (11, 10)])
def test_terms_without_a_zemax_parameter_raise(power, tmp_path):
    optic = _mirror({power: 1e-9}, size=12)
    with pytest.raises(NotImplementedError, match=r"has no x\^"):
        save_zemax_file(optic, str(tmp_path / "out.zmx"))
