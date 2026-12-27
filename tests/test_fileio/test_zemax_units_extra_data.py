"""Lens units of the Zemax surface types that their handlers read.

Each test writes a surface in inches and checks it against values worked out by
hand from the numbers in the file.
"""

from __future__ import annotations

import pytest

import optiland.backend as be
from optiland.fileio import load_zemax_file
from optiland.fileio.zemax import surfaces
from tests.utils import assert_allclose

INCH = 25.4


def _load(tmp_path, surface_type: str, *lines: str, unit: str = "IN"):
    surface = "".join(f"  {line}\n" for line in lines)
    path = tmp_path / "lens.zmx"
    path.write_text(
        f"VERS 1\nMODE SEQ\nUNIT {unit} X W X CM MR CPMM\nENPD 0.5\n"
        "FTYP 0 0 1 1 0 0 0\nXFLN 0\nYFLN 0\nWAVM 1 0.55 1\nPWAV 1\n"
        "SURF 0\n  TYPE STANDARD\n  CURV 0\n  DISZ INFINITY\n"
        f"SURF 1\n  STOP\n  TYPE {surface_type}\n{surface}  DISZ 2\n"
        "SURF 2\n  TYPE STANDARD\n  CURV 0\n  DISZ 1\n"
        "SURF 3\n  TYPE STANDARD\n  CURV 0\n  DISZ 0\n",
        encoding="utf-8",
    )
    return load_zemax_file(str(path))


def _sag(lens, x_inches: float, y_inches: float):
    """Return the sag of surface 1 in inches at a point given in inches."""
    geometry = lens.surfaces[1].geometry
    x, y = be.array([x_inches * INCH]), be.array([y_inches * INCH])
    return geometry.sag(x, y) / INCH


def test_extended_odd_asphere(tmp_path, set_test_backend):
    # Two terms with a normalization radius of 2 in.
    lens = _load(
        tmp_path, "XOSPHERE", "CURV 0", "XDAT 1 2", "XDAT 2 2", "XDAT 3 0.01",
        "XDAT 4 0.03",
    )  # fmt: skip
    assert_allclose(_sag(lens, 0.0, 0.5), [0.01 * 0.25 + 0.03 * 0.25**2])


def test_extended_polynomial(tmp_path, set_test_backend):
    # The terms x, y, x^2, xy with a normalization radius of 2 in.
    lens = _load(
        tmp_path, "XPOLYNOM", "CURV 0", "XDAT 1 4", "XDAT 2 2", "XDAT 3 0.01",
        "XDAT 4 0.02", "XDAT 5 0.03", "XDAT 6 0.04",
    )  # fmt: skip
    expected = 0.01 * 0.2 + 0.02 * 0.3 + 0.03 * 0.2**2 + 0.04 * 0.2 * 0.3
    assert_allclose(_sag(lens, 0.4, 0.6), [expected])


def test_binary_2(tmp_path, set_test_backend):
    lens = _load(
        tmp_path, "BINARY_2", "CURV 0", "PARM 0 -2", "PARM 1 0.01", "PARM 2 0.02",
        "XDAT 1 2", "XDAT 2 2", "XDAT 3 -300", "XDAT 4 50",
    )  # fmt: skip
    assert_allclose(_sag(lens, 0.0, 0.5), [0.01 * 0.5**2 + 0.02 * 0.5**4])
    # The phase is in radians, whatever the lens unit; the order is -2.
    profile = lens.surfaces[1].interaction_model.phase_profile
    phase = profile.get_phase(be.array([0.0]), be.array([0.5 * INCH]))
    assert_allclose(phase, [-2 * (-300 * 0.25**2 + 50 * 0.25**4)])


def test_gradient_3(tmp_path, set_test_backend):
    lens = _load(
        tmp_path, "GRINSUR3", "CURV 0", "PARM 1 0.1", "PARM 2 1.6", "PARM 3 -0.1",
        "PARM 4 0.02", "PARM 5 -0.003", "PARM 6 0.04", "PARM 7 0.05", "PARM 8 -0.006",
    )  # fmt: skip
    medium = lens.surfaces[1].material_post
    assert_allclose(medium.propagation_model.step_size, 0.1 * INCH)
    # At a height of 0.5 in and a depth of 0.8 in; the index has no unit.
    index = medium.n(
        0.55,
        x=be.array([0.3 * INCH]),
        y=be.array([0.4 * INCH]),
        z=be.array([0.8 * INCH]),
    )
    radial = -0.1 * 0.5**2 + 0.02 * 0.5**4 - 0.003 * 0.5**6
    axial = 0.04 * 0.8 + 0.05 * 0.8**2 - 0.006 * 0.8**3
    assert_allclose(index, [1.6 + radial + axial])


GLASS = "GLAS ___BLANK 1 0 1.5 0"


@pytest.mark.parametrize(
    "surface_type, lines",
    [
        ("XOSPHERE", [GLASS, "XDAT 1 2", "XDAT 2 2", "XDAT 3 0.01", "XDAT 4 0.03"]),
        ("XPOLYNOM", [GLASS, "XDAT 1 3", "XDAT 2 2", "XDAT 4 0.02", "XDAT 5 0.03"]),
        ("BINARY_2", [GLASS, "PARM 2 0.02", "XDAT 1 1", "XDAT 2 2", "XDAT 3 -3000"]),
        ("GRINSUR3", ["PARM 1 0.02", "PARM 2 1.6", "PARM 3 -0.1", "PARM 6 0.04"]),
    ],
)
def test_ray_matches_the_same_lens_in_millimetres(
    tmp_path, set_test_backend, surface_type, lines
):
    """A lens in inches is the lens in mm 25.4 times larger.

    The wavelength is 25.4 times shorter relative to the lens, so the phase
    of a diffractive surface needs a factor of 25.4 for the same ray angles.
    """
    inches = _load(tmp_path, surface_type, "CURV 0.2", *lines)
    if surface_type == "BINARY_2":
        lines = [*lines[:-1], f"XDAT 3 {-3000 / INCH!r}"]
    small = _load(tmp_path, surface_type, "CURV 0.2", *lines, unit="MM")
    ray, small_ray = (
        lens.trace_generic(0.0, 0.0, 0.3, 0.8, 0.55) for lens in (inches, small)
    )
    # The surface bends the ray, so its shape matters.
    assert abs(float(small_ray.M[0])) > 1e-3
    assert_allclose(ray.x, small_ray.x * INCH, rtol=1e-6)
    assert_allclose(ray.y, small_ray.y * INCH, rtol=1e-6)
    assert_allclose(ray.M, small_ray.M, rtol=1e-6)


def test_every_type_read_by_its_handler_declares_its_units():
    """A type without declared units would load in inches with a wrong shape."""
    handlers = [h for h in surfaces._REGISTRY.values() if h.parsed_on_read]
    assert len(handlers) >= 4
    for handler in handlers:
        assert "parameter_length_power" in vars(type(handler)), handler.zemax_type
