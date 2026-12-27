"""Tests for the Zemax rotationally symmetric diffractive surface (BINARY_2)."""

from __future__ import annotations

import math

import pytest

import optiland.backend as be
from optiland.fileio import load_zemax_file, save_zemax_file
from optiland.optic import Optic
from optiland.phase import ConstantPhaseProfile, RadialPhaseProfile
from tests.utils import assert_allclose, assert_array_equal

PHASE = [-1.5, 2e-3, -4e-6]
SHAPES = {
    "plane": {"radius": be.inf},
    "conic": {"radius": -60.0, "conic": -0.4},
    "asphere": {
        "surface_type": "even_asphere",
        "radius": -60.0,
        "conic": -0.4,
        "coefficients": [0.0, 1e-6, -2e-9],
    },
}


def _lens(profile, **shape) -> Optic:
    optic = Optic()
    optic.surfaces.add(index=0, thickness=be.inf)
    optic.surfaces.add(
        index=1, radius=80.0, thickness=4.0, material="N-BK7", is_stop=True
    )
    optic.surfaces.add(
        index=2,
        thickness=70.0,
        interaction_type="phase",
        phase_profile=profile,
        **shape,
    )
    optic.surfaces.add(index=3)
    optic.set_aperture("EPD", 10.0)
    optic.fields.set_type("angle")
    optic.fields.add(y=0.0)
    optic.fields.add(y=4.0)
    optic.wavelengths.add(0.55, is_primary=True)
    optic.wavelengths.add(0.65)
    return optic


def _read(tmp_path, surface: str) -> Optic:
    path = tmp_path / "in.zmx"
    path.write_text(
        "MODE SEQ\nENPD 10\nFTYP 0 0 1 1 0 0 0\nXFLN 0\nYFLN 0\nWAVM 1 0.55 1\n"
        "PWAV 1\nSURF 0\n  TYPE STANDARD\n  CURV 0.0\n  DISZ INFINITY\n"
        f"SURF 1\n  STOP\n  TYPE BINARY_2\n  CURV 0.0\n{surface}  DISZ 5\n"
        "SURF 2\n  TYPE STANDARD\n  CURV 0.0\n  DISZ 0\n"
    )
    return load_zemax_file(str(path))


@pytest.mark.parametrize("shape", SHAPES)
def test_round_trip(shape, tmp_path, set_test_backend):
    optic = _lens(RadialPhaseProfile(PHASE), **SHAPES[shape])
    path = tmp_path / "out.zmx"
    save_zemax_file(optic, str(path))
    reloaded = load_zemax_file(str(path))
    coefficients = reloaded.surfaces[2].interaction_model.phase_profile.coefficients
    assert coefficients == PHASE
    for wavelength in (0.55, 0.65):
        rays, reloaded_rays = (
            o.trace_generic(0.0, 1.0, 0.6, -0.8, wavelength) for o in (optic, reloaded)
        )
        for name in ("x", "y", "opd"):
            assert_allclose(
                getattr(rays, name), getattr(reloaded_rays, name), rtol=0.0, atol=1e-8
            )


def test_phase_terms_are_written_in_radians(tmp_path):
    path = tmp_path / "out.zmx"
    save_zemax_file(_lens(RadialPhaseProfile(PHASE), **SHAPES["asphere"]), str(path))
    lines = [line.split() for line in path.read_text(encoding="utf-16").splitlines()]
    records = {
        (t[0], int(t[1])): float(t[2]) for t in lines if t[0] in ("PARM", "XDAT")
    }
    assert records == {
        ("PARM", 0): 1.0,  # diffraction order
        ("PARM", 2): 1e-6,
        ("PARM", 3): -2e-9,
        ("XDAT", 1): 3.0,
        ("XDAT", 2): 1.0,
        ("XDAT", 3): -1.5,
        ("XDAT", 4): 2e-3,
        ("XDAT", 5): -4e-6,
    }


@pytest.mark.parametrize("order", [None, 1, -2])
def test_ray_follows_the_grating_equation(order, tmp_path, set_test_backend):
    # A file without parameter 0 has order 1.
    parameter = "" if order is None else f"  PARM 0 {order}\n"
    optic = _read(
        tmp_path,
        parameter + "  XDAT 1 2\n  XDAT 2 5.0\n  XDAT 3 -2200\n  XDAT 4 150\n"
        "  XDAT 5 99\n",
    )
    y = 4.0
    slope = -2200 * 2 * y / 5.0**2 + 150 * 4 * y**3 / 5.0**4
    phase = -2200 * (y / 5.0) ** 2 + 150 * (y / 5.0) ** 4
    waves_to_mm = 0.55e-3 / (2 * math.pi) * (order or 1)
    rays = optic.trace_generic(0.0, 0.0, 0.0, 0.8, 0.55)
    sine = slope * waves_to_mm
    assert_allclose(rays.M, [sine], rtol=1e-6)
    path = optic.surfaces.opd[2] - optic.surfaces.opd[1]
    # The path after the surface; the phase is part of surface 1.
    assert_allclose(path, [5.0 / math.sqrt(1 - sine**2)], rtol=1e-6)
    launch = _read(tmp_path, "").trace_generic(0.0, 0.0, 0.0, 0.8, 0.55)
    assert_allclose(rays.opd - launch.opd, path - 5.0 + phase * waves_to_mm, atol=1e-5)


@pytest.mark.parametrize(
    "surface", ["", "  PARM 0 0\n  XDAT 1 1\n  XDAT 2 5\n  XDAT 3 9\n"]
)
def test_surface_without_phase_is_refractive(surface, tmp_path, set_test_backend):
    model = _read(tmp_path, surface).surfaces[1].interaction_model
    assert model.interaction_type == "refractive_reflective"


def test_aspheric_shape_is_read(tmp_path, set_test_backend):
    optic = _read(tmp_path, "  PARM 2 1e-5\n  XDAT 1 1\n  XDAT 2 2\n  XDAT 3 9\n")
    geometry = optic.surfaces[1].geometry
    assert_array_equal(be.array(geometry.coefficients)[1], be.array(1e-5))


def test_missing_normalization_radius_raises(tmp_path):
    with pytest.raises(ValueError, match="normalization radius"):
        _read(tmp_path, "  XDAT 1 1\n  XDAT 3 9\n")


@pytest.mark.parametrize(
    "profile, shape, message",
    [
        (ConstantPhaseProfile(1.0), {}, "ConstantPhaseProfile"),
        (
            RadialPhaseProfile(PHASE),
            {"surface_type": "odd_asphere", "radius": 50.0, "coefficients": [1e-4]},
            "Odd Asphere",
        ),
    ],
)
def test_unsupported_phase_surfaces_raise(profile, shape, message, tmp_path):
    with pytest.raises(NotImplementedError, match=message):
        save_zemax_file(_lens(profile, **shape), str(tmp_path / "out.zmx"))
