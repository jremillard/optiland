"""Tests for the Optiland JSON file handler.

Migrated from tests/test_fileio.py.
"""

from __future__ import annotations

import json
import os
import tempfile

import numpy as np
import pytest

import optiland
import optiland.backend as be
from optiland.fileio import load_optiland_file, save_optiland_file
from optiland.fileio.optiland_handler import load_obj_from_json, save_obj_to_json
from optiland.materials import Material
from optiland.optic import Optic
from optiland.samples.objectives import CookeTriplet, HeliarLens
from tests.utils import assert_allclose


def test_save_load_json_obj():
    mat = Material("SF11")
    with tempfile.NamedTemporaryFile(delete=False, mode="w", suffix=".json") as tmp:
        save_obj_to_json(mat, tmp.name)
    assert os.path.exists(tmp.name)
    mat2 = load_obj_from_json(Material, tmp.name)
    assert mat.to_dict() == mat2.to_dict()


@pytest.mark.parametrize("data", [{"value": object()}, None])
def test_failed_save_keeps_the_existing_file(tmp_path, data):
    """Neither a value without a JSON form nor a failing to_dict empties the file."""

    class Unsaveable:
        def to_dict(self):
            if data is None:
                raise ValueError("no dictionary form")
            return {"first": 1, **data}

    path = tmp_path / "lens.json"
    save_obj_to_json(Material("SF11"), str(path))
    before = path.read_bytes()
    with pytest.raises((TypeError, ValueError)):
        save_obj_to_json(Unsaveable(), str(path))
    assert path.read_bytes() == before


def test_load_invalid_json():
    with pytest.raises(FileNotFoundError):
        load_obj_from_json(Material, "non_existent_file.json")


def test_save_load_optiland_file():
    lens = HeliarLens()
    with tempfile.NamedTemporaryFile(delete=False, mode="w", suffix=".json") as tmp:
        save_optiland_file(lens, tmp.name)
        lens2 = load_optiland_file(tmp.name)
    assert lens.to_dict() == lens2.to_dict()


def test_load_legacy_optiland_file_with_field_type():
    from optiland.fields import AngleField

    lens = HeliarLens()
    lens.fields.set_type("angle")
    modern_dict = lens.to_dict()

    legacy_dict = lens.to_dict()
    legacy_dict["fields"]["field_type"] = "angle"
    del legacy_dict["fields"]["field_definition"]

    with tempfile.NamedTemporaryFile(delete=False, mode="w", suffix=".json") as tmp:
        json.dump(legacy_dict, tmp)
        filepath = tmp.name

    loaded = load_optiland_file(filepath)
    assert isinstance(loaded.fields.field_definition, AngleField)
    assert modern_dict == loaded.to_dict()
    os.remove(filepath)


@pytest.mark.parametrize("value_type", ["numpy", "torch"])
def test_save_load_optiland_file_with_array(set_test_backend, value_type):
    scalar = np.array if value_type == "numpy" else pytest.importorskip("torch").tensor
    lens = HeliarLens()
    lens.surfaces.add(
        index=2,
        surface_type="even_asphere",
        radius=10.0,
        conic=-1.0,
        coefficients=[1.23, 1.23],
    )
    lens.surfaces[1].thickness = scalar(1.23)
    lens.surfaces[1].geometry.radius = scalar(1.23)
    lens.surfaces[2].geometry.coefficients = [scalar(1.23), scalar(1.23)]

    with tempfile.NamedTemporaryFile(delete=False, mode="w", suffix=".json") as tmp:
        save_optiland_file(lens, tmp.name)
        lens2 = load_optiland_file(tmp.name)

    assert abs(lens2.surfaces[1].thickness - 1.23) < 1e-6
    assert abs(lens2.surfaces[1].geometry.radius - 1.23) < 1e-6
    assert abs(lens2.surfaces[2].geometry.coefficients[0] - 1.23) < 1e-6
    os.remove(tmp.name)


def test_remove_surface_after_load(set_test_backend, tmp_path):
    lens = Optic(name="TestLens")
    lens.surfaces.add(index=0, thickness=be.inf, material="Air")
    lens.surfaces.add(
        index=1, surface_type="standard", material="Air", thickness=10, radius=150
    )
    lens.surfaces.add(
        index=2,
        surface_type="standard",
        material="N-BK7",
        thickness=10,
        radius=150,
        is_stop=True,
    )
    lens.surfaces.add(
        index=3, surface_type="standard", material="Air", thickness=20, radius=be.inf
    )
    lens.surfaces.add(index=4)
    lens.set_aperture("float_by_stop_size", 25)

    filepath = tmp_path / "lens.json"
    save_optiland_file(lens, filepath)
    loaded = load_optiland_file(filepath)
    loaded.surfaces.remove(1)

    positions = loaded.surfaces.positions.flatten()
    expected = be.array([0.0, 10.0, 30.0])
    assert_allclose(positions[1:], expected)


def test_zemax_to_optic_converter_shim():
    from optiland.fileio import ZemaxToOpticConverter, _make_deprecated_ztoc

    with pytest.warns(
        DeprecationWarning,
        match="Import ZemaxToOpticConverter from optiland.fileio.zemax",
    ):
        conv = _make_deprecated_ztoc({})
        assert isinstance(conv, ZemaxToOpticConverter)


def test_saved_lens_has_no_database_path(set_test_backend, tmp_path):
    # A saved lens must not contain the location of the glass database of the
    # machine that saved it, and must load back with the same materials.
    lens = CookeTriplet()
    filepath = tmp_path / "lens.json"
    save_optiland_file(lens, filepath)
    text = filepath.read_text(encoding="utf-8")

    package_dir = os.path.dirname(os.path.abspath(optiland.__file__))
    assert json.dumps(package_dir)[1:-1] not in text
    assert '"filename"' not in text

    loaded = load_optiland_file(filepath)
    assert len(loaded.surfaces) == len(lens.surfaces)
    for surf, surf_loaded in zip(lens.surfaces, loaded.surfaces, strict=True):
        mat, mat_loaded = surf.material_post, surf_loaded.material_post
        assert type(mat_loaded) is type(mat)
        assert getattr(mat_loaded, "name", None) == getattr(mat, "name", None)
        assert_allclose(mat_loaded.n(0.55), mat.n(0.55))
    assert_allclose(loaded.paraxial.f2(), lens.paraxial.f2())


def test_load_lens_file_with_legacy_material_filename(set_test_backend, tmp_path):
    # Files written by earlier versions have a "filename" entry in each catalog
    # material. They must still load and give the same lens.
    lens = CookeTriplet()
    data = lens.to_dict()
    n_catalog = 0
    for surf in data["surface_group"]["surfaces"]:
        mat = surf["material_post"]
        if mat["type"] == "Material":
            mat["filename"] = f"some/other/machine/{mat['name']}.yml"
            n_catalog += 1
    assert n_catalog > 0
    filepath = tmp_path / "legacy_lens.json"
    filepath.write_text(json.dumps(data), encoding="utf-8")

    loaded = load_optiland_file(filepath)
    assert len(loaded.surfaces) == len(lens.surfaces)
    for surf, surf_loaded in zip(lens.surfaces, loaded.surfaces, strict=True):
        mat, mat_loaded = surf.material_post, surf_loaded.material_post
        assert getattr(mat_loaded, "name", None) == getattr(mat, "name", None)
        assert_allclose(mat_loaded.n(0.55), mat.n(0.55))
    assert_allclose(loaded.paraxial.f2(), lens.paraxial.f2())


def _biconvex_lens():
    """A lens with radii of 30 mm and a center thickness of 6 mm."""
    lens = Optic()
    lens.surfaces.add(index=0, thickness=be.inf)
    lens.surfaces.add(index=1, radius=30, thickness=6, material="N-BK7", is_stop=True)
    lens.surfaces.add(index=2, radius=-30, thickness=25)
    lens.surfaces.add(index=3)
    lens.set_aperture("EPD", 10)
    lens.fields.set_type("angle")
    lens.fields.add(y=0)
    lens.wavelengths.add(0.55, is_primary=True)
    return lens


@pytest.mark.parametrize("as_array", [False, True])
def test_semi_aperture_set_by_the_user_survives_save_and_load(
    set_test_backend, tmp_path, as_array
):
    from optiland.optimization.operand.lens import LensOperand

    lens = _biconvex_lens()
    for surface in lens.surfaces[1:3]:
        surface.set_semi_aperture(be.array([12.0]) if as_array else 12)
    filepath = tmp_path / "lens.json"
    save_optiland_file(lens, filepath)
    saved = json.loads(filepath.read_text(encoding="utf-8"))["surface_group"]
    assert [s.get("semi_aperture") for s in saved["surfaces"]] == [None, 12, 12, None]

    loaded = load_optiland_file(filepath)
    # Center thickness minus the sag of both circles at a height of 12 mm.
    edge = 6 - 2 * (30 - np.sqrt(30**2 - 12**2))
    assert_allclose(LensOperand.edge_thickness(loaded, 1), edge)
    loaded.updater.update_paraxial()
    assert_allclose(loaded.surfaces[1].semi_aperture, 12)


def test_semi_aperture_from_ray_heights_is_not_fixed_by_save_and_load(
    set_test_backend, tmp_path
):
    lens = _biconvex_lens()
    lens.updater.update_paraxial()
    filepath = tmp_path / "lens.json"
    save_optiland_file(lens, filepath)
    assert "semi_aperture" not in filepath.read_text(encoding="utf-8")

    loaded = load_optiland_file(filepath)
    assert loaded.surfaces[1].semi_aperture is None
    loaded.set_aperture("EPD", 16)
    loaded.updater.update_paraxial()
    assert_allclose(loaded.surfaces[1].semi_aperture, 8)


def test_object_semi_aperture_and_mirror_thickness_survive_save_and_load(
    set_test_backend, tmp_path
):
    lens = Optic()
    lens.surfaces.add(index=0, thickness=100)
    lens.surfaces.add(
        index=1,
        radius=-100,
        thickness=-50,
        material="mirror",
        mirror_thickness=4,
        is_stop=True,
    )
    lens.surfaces.add(index=2)
    lens.surfaces[0].set_semi_aperture(3)
    filepath = tmp_path / "lens.json"
    save_optiland_file(lens, filepath)
    loaded = load_optiland_file(filepath)
    assert loaded.surfaces[0].semi_aperture == 3
    assert [s.mirror_thickness for s in loaded.surfaces] == [None, 4, None]


def _reload(lens, tmp_path, *, older_file=False):
    """Save a lens and load it, optionally as a file of an earlier version."""
    filepath = tmp_path / "lens.json"
    save_optiland_file(lens, filepath)
    if older_file:
        data = json.loads(filepath.read_text(encoding="utf-8"))
        for surface in data["surface_group"]["surfaces"]:
            surface.pop("surface_type", None)
            surface["geometry"].pop("normalization_mode", None)
        filepath.write_text(json.dumps(data), encoding="utf-8")
    return load_optiland_file(filepath)


def _single_surface_lens(**surface):
    """A stop surface of any type, with collimated light and an image plane."""
    lens = Optic()
    lens.surfaces.add(index=0, thickness=be.inf)
    lens.surfaces.add(index=1, thickness=30, is_stop=True, **surface)
    lens.surfaces.add(index=2)
    lens.set_aperture("EPD", 10)
    lens.fields.set_type("angle")
    lens.fields.add(y=0)
    lens.wavelengths.add(0.55, is_primary=True)
    return lens


@pytest.mark.parametrize("older_file", [False, True])
def test_reloaded_thin_lenses_keep_their_paraxial_power(
    set_test_backend, tmp_path, older_file
):
    f1, f2, gap = 100.0, 50.0, 30.0
    lens = Optic()
    lens.surfaces.add(index=0, thickness=be.inf)
    lens.surfaces.add(
        index=1, surface_type="paraxial", f=f1, thickness=gap, is_stop=True
    )
    lens.surfaces.add(index=2, surface_type="paraxial", f=f2, thickness=40)
    lens.surfaces.add(index=3)
    lens.set_aperture("imageFNO", 5)
    lens.fields.set_type("angle")
    lens.fields.add(y=0)
    lens.wavelengths.add(0.55, is_primary=True)

    loaded = _reload(lens, tmp_path, older_file=older_file)

    # Gullstrand's equation for two thin lenses in air.
    focal_length = 1 / (1 / f1 + 1 / f2 - gap / (f1 * f2))
    assert_allclose(loaded.paraxial.f2(), focal_length)
    assert_allclose(loaded.paraxial.EPD(), focal_length / 5)
    matrix = loaded.paraxial.ray_transfer_matrix(1, 2, 0.55)
    assert_allclose(matrix[1, 0], -1 / focal_length)


@pytest.mark.parametrize("older_file", [False, True])
def test_reloaded_thin_mirror_keeps_its_paraxial_power(
    set_test_backend, tmp_path, older_file
):
    lens = _single_surface_lens(surface_type="paraxial", f=-60.0, material="mirror")
    loaded = _reload(lens, tmp_path, older_file=older_file)
    _, slopes = loaded.paraxial.trace_generic(1.0, 0.0, -1.0, 0.55)
    assert_allclose(be.abs(slopes[-1, 0]), 1 / 60)
    assert_allclose(slopes, lens.paraxial.trace_generic(1.0, 0.0, -1.0, 0.55)[1])


@pytest.mark.parametrize("older_file", [False, True])
@pytest.mark.parametrize(
    "surface",
    [
        {"surface_type": "even_asphere", "radius": 50, "coefficients": [0, 1e-6]},
        {"surface_type": "zernike", "radius": 50, "coefficients": [0, 0, 1e-3]},
        {"surface_type": "biconic", "radius_x": 50, "radius_y": 40},
        {"surface_type": "paraxial", "f": 50},
        {"surface_type": "abbe_lens", "f": 50},
    ],
    ids=lambda surface: surface["surface_type"],
)
def test_surface_type_survives_save_and_load(
    set_test_backend, tmp_path, surface, older_file
):
    loaded = _reload(_single_surface_lens(**surface), tmp_path, older_file=older_file)
    assert loaded.surfaces[1].surface_type == surface["surface_type"]


def test_update_keeps_the_shape_of_a_zernike_surface_from_an_older_file(
    set_test_backend, tmp_path
):
    # An older file holds the normalization radius as a number only, so it is a
    # fixed value after loading: the update that the surface asks for must keep it.
    lens = _single_surface_lens(
        surface_type="zernike", radius=50, coefficients=[0, 0, 0, 0, 1e-3]
    )
    lens.updater.update()
    sag = lens.surfaces[1].geometry.sag(3.0, 4.0)
    loaded = _reload(lens, tmp_path, older_file=True)
    loaded.set_aperture("EPD", 20)
    loaded.updater.update()
    assert_allclose(loaded.surfaces[1].geometry.sag(3.0, 4.0), sag)
