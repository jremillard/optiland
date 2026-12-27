"""Tests for the Zemax gradient-index surface GRINSUR3."""

from __future__ import annotations

import pytest

import optiland.backend as be
from optiland.fileio import load_zemax_file, save_codev_file, save_zemax_file
from optiland.materials import GradientMaterial
from optiland.optic import Optic
from optiland.physical_apertures import RadialAperture
from optiland.propagation.grin import GRINPropagation
from tests.utils import assert_allclose

INDEX = {
    "n0": 1.72, "nr2": -1.2e-3, "nr4": 1.1e-6, "nr6": -4e-10,
    "nz1": 1e-3, "nz2": -2e-5, "nz3": 3e-7,
}  # fmt: skip


def _lens(**front) -> Optic:
    medium = GradientMaterial(**INDEX, propagation_model=GRINPropagation(0.25))
    optic = Optic()
    optic.surfaces.add(index=0, thickness=be.inf)
    optic.surfaces.add(index=1, thickness=2.0, is_stop=True)
    front = {"radius": 60.0, "conic": -0.3, "material": medium, **front}
    optic.surfaces.add(index=2, thickness=8.0, **front)
    optic.surfaces.add(index=3, radius=-90.0, thickness=30.0)
    optic.surfaces.add(index=4)
    optic.set_aperture("EPD", 10.0)
    optic.fields.set_type("angle")
    optic.fields.add(y=0.0)
    optic.fields.add(y=5.0)
    optic.wavelengths.add(0.5876, is_primary=True)
    return optic


def _read(tmp_path, parameters: str) -> Optic:
    path = tmp_path / "in.zmx"
    path.write_text(
        "MODE SEQ\nENPD 2\nFTYP 0 0 1 1 0 0 0\nXFLN 0\nYFLN 0\nWAVM 1 0.55 1\n"
        "PWAV 1\nSURF 0\n  TYPE STANDARD\n  CURV 0.0\n  DISZ INFINITY\n"
        f"SURF 1\n  STOP\n  TYPE GRINSUR3\n  CURV 0.0\n{parameters}  DISZ 5\n"
        "  DIAM 4 1 0 0 1\n"
        "SURF 2\n  TYPE STANDARD\n  CURV 0.0\n  DISZ 1\n  DIAM 3 1 0 0 1\n"
        "SURF 3\n  TYPE STANDARD\n  CURV 0.0\n  DISZ 0\n"
    )
    return load_zemax_file(str(path))


def test_round_trip(tmp_path, set_test_backend):
    optic = _lens()
    path = tmp_path / "out.zmx"
    save_zemax_file(optic, str(path))
    reloaded = load_zemax_file(str(path))
    medium = reloaded.surfaces[2].material_post
    assert isinstance(medium, GradientMaterial)
    assert {name: float(getattr(medium, name)) for name in INDEX} == INDEX
    assert medium.propagation_model.step_size == 0.25
    rays, reloaded_rays = (
        o.trace_generic(0.0, 1.0, 0.6, -0.8, 0.5876) for o in (optic, reloaded)
    )
    for name in ("x", "y", "opd"):
        assert_allclose(
            getattr(rays, name), getattr(reloaded_rays, name), rtol=0.0, atol=1e-8
        )


def test_written_parameters(tmp_path):
    path = tmp_path / "out.zmx"
    save_zemax_file(_lens(), str(path))
    text = path.read_text(encoding="utf-16")
    surface = text[text.index("SURF 2") : text.index("SURF 3")]
    lines = [line.split() for line in surface.splitlines()]
    assert ["TYPE", "GRINSUR3"] in lines
    # The step, then the index coefficients in the order of OpticStudio's help.
    parameters = {int(t[1]): float(t[2]) for t in lines if t[0] == "PARM"}
    assert parameters == dict(enumerate([0.25, *INDEX.values()], start=1))
    assert not any(t[0] == "GLAS" for t in lines)


def test_medium_is_read(tmp_path, set_test_backend):
    optic = _read(
        tmp_path, "  PARM 1 0.5\n  PARM 2 1.5\n  PARM 3 -0.01\n  PARM 6 0.02\n"
    )
    medium = optic.surfaces[1].material_post
    assert medium.propagation_model.step_size == 0.5
    index = medium.n(0.55, x=be.array([1.0]), y=be.array([2.0]), z=be.array([3.0]))
    assert_allclose(index, [1.5 - 0.01 * 5 + 0.02 * 3])
    assert optic.surfaces[2].material_post.n(0.55) == 1.0


def test_fixed_semi_diameters_clip_at_both_ends_of_the_medium(tmp_path):
    optic = _read(tmp_path, "  PARM 1 0.5\n  PARM 2 1.5\n")
    apertures = [optic.surfaces[i].aperture for i in (1, 2)]
    assert all(isinstance(aperture, RadialAperture) for aperture in apertures)
    assert [aperture.r_max for aperture in apertures] == [4.0, 3.0]


def test_missing_base_index_raises(tmp_path):
    with pytest.raises(ValueError, match="base index"):
        _read(tmp_path, "  PARM 1 0.5\n")


@pytest.mark.parametrize(
    "front",
    [
        {"surface_type": "even_asphere", "coefficients": [1e-4]},
        {"surface_type": "paraxial", "f": 50.0},
    ],
)
def test_other_entrance_surfaces_raise(front, tmp_path):
    with pytest.raises(NotImplementedError, match="refracting plane"):
        save_zemax_file(_lens(**front), str(tmp_path / "out.zmx"))


@pytest.mark.parametrize("index", [2, 3])
def test_tilted_surface_next_to_the_medium_raises(index, tmp_path):
    optic = _lens()
    optic.surfaces[index].geometry.cs.rx = be.array(0.01)
    with pytest.raises(NotImplementedError, match="tilted or decentered"):
        save_zemax_file(optic, str(tmp_path / "out.zmx"))


def test_other_writers_still_reject_the_medium(tmp_path):
    with pytest.raises(NotImplementedError, match="custom propagation"):
        save_codev_file(_lens(), str(tmp_path / "out.seq"))
