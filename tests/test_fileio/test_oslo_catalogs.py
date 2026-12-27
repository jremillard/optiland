"""Material identity must come from catalog context, never inferred aliases."""

from __future__ import annotations

import re

import pytest

from optiland.fileio import load_oslo_file
from optiland.fileio.oslo.reader._materials import _OSLO_GLASS_FALLBACK
from optiland.fileio.oslo.reader.converter import OsloToOpticConverter
from optiland.materials import IdealMaterial, MatchPolicy, Material, DataMaterial
from optiland.optic import Optic
from tests.utils import assert_allclose


def catalog_lens(tmp_path, glass="GLA SAMPLE_A"):
    path = tmp_path / "catalog.len"
    path.write_text(
        'LEN NEW "catalog" 1 2; EBR 1; TH 1e20; NXT; '
        + glass
        + "; RD 30; TH 3; NXT; AIR; END 2"
    )
    return path


def test_explicit_material_definition_retains_dispersion_and_is_isolated(
    tmp_path, set_test_backend
):
    material = DataMaterial.from_samples([0.4, 0.6, 0.8], [1.62, 1.60, 1.58], name="synthetic")
    original = material.to_dict()
    path = catalog_lens(tmp_path)
    optic = load_oslo_file(path, strict=True, material_overrides={"sample_a": material})
    actual = optic.surfaces[1].material_post
    assert actual.n(0.5).item() == pytest.approx(1.61)
    assert actual.n(0.7).item() == pytest.approx(1.59)
    assert actual is not material
    assert material.to_dict() == original
    with pytest.raises(ValueError, match="could not be resolved"):
        load_oslo_file(path, strict=True)


def test_explicit_definition_does_not_replace_direct_index_data(tmp_path):
    optic = load_oslo_file(
        catalog_lens(tmp_path, "GLA SAMPLE_A 1.7"),
        strict=True,
        material_overrides={"SAMPLE_A": IdealMaterial(1.2)},
    )
    assert optic.surfaces[1].material_post.n(0.55).item() == 1.7


@pytest.mark.parametrize(
    "overrides",
    [
        {"A": IdealMaterial(1.5), "a": IdealMaterial(1.6)},
        {"": IdealMaterial(1.5)},
        {"A": "guessed-name"},
    ],
)
def test_invalid_explicit_material_map_fails(overrides):
    with pytest.raises(ValueError, match="material_overrides"):
        OsloToOpticConverter(material_overrides=overrides)


def test_strict_catalog_lookup_does_not_accept_family_or_fuzzy_matches(tmp_path):
    with pytest.raises(ValueError, match="could not be resolved"):
        load_oslo_file(catalog_lens(tmp_path, "GLA Silica"), strict=True)


def test_exact_catalog_identity_does_not_discard_a_name_prefix(tmp_path):
    # Independent public pair: different catalog names are different entries.
    material = Material("N-F2", catalog="schott", match_policy=MatchPolicy.STRICT)
    optic = load_oslo_file(
        catalog_lens(tmp_path, "GLA GLASS_A"),
        strict=True,
        material_overrides={"GLASS_A": material},
    )
    assert optic.surfaces[1].material_post.material_data["filename_no_ext"] == "N-F2"
    restored = Optic.from_dict(optic.to_dict())
    assert restored.surfaces[1].material_post.to_dict() == material.to_dict()


@pytest.mark.parametrize(
    "glass, nd",
    # Catalogue nd of the glasses. SF6 is also a gas and LaF3 a crystal.
    [("SF6", 1.80518), ("sf6", 1.80518), ("LAF3", 1.71700), ("J_SF6", 1.80518)],
)
def test_glass_named_like_a_gas_or_crystal_is_the_glass(
    tmp_path, set_test_backend, glass, nd
):
    optic = load_oslo_file(catalog_lens(tmp_path, f"GLA {glass}"))
    assert_allclose(optic.surfaces[1].material_post.n(0.5875618), nd, atol=2e-5)


def test_baf2_stays_the_infrared_crystal(tmp_path, set_test_backend):
    # nd = 1.4744; the CDGM glass of the same name has 1.5697.
    optic = load_oslo_file(catalog_lens(tmp_path, "GLA BAF2"))
    material = optic.surfaces[1].material_post
    assert material.material_data["category_name"] == "BaF2"


@pytest.mark.parametrize(
    "glass, successor",
    [
        # The lead-free successors have the nd and Vd of the old glass.
        ("KZFSN5", "N-KZFS5"),
        ("SSKN5", "N-SSK5"),
        ("ZKN7", "N-ZK7"),
        ("BAFN10", "N-BAF10"),
        ("LAKN12", "N-LAK12"),
        ("LASFN31", "N-LASF31A"),
    ],
)
def test_historical_glass_matches_its_schott_successor(
    tmp_path, set_test_backend, glass, successor
):
    expected = Material(successor, catalog="schott", match_policy=MatchPolicy.STRICT)
    with pytest.warns(UserWarning, match="approximate historical"):
        optic = load_oslo_file(catalog_lens(tmp_path, f"GLA {glass}"))
    material = optic.surfaces[1].material_post
    assert_allclose(material.n(0.5875618), expected.n(0.5875618), atol=2e-4)
    assert_allclose(material.abbe, expected.abbe(), atol=0.2)


@pytest.mark.parametrize(
    "glass, borrowed",
    [("SF62", "N-BK7"), ("SF16", "F2"), ("LAFN28", "SF6"), ("LASF8", "SF56A")],
)
def test_glass_without_known_data_is_not_replaced_by_another(
    tmp_path, set_test_backend, glass, borrowed
):
    other = Material(borrowed, catalog="schott", match_policy=MatchPolicy.STRICT)
    with pytest.warns(UserWarning, match=f"'{glass}' could not be resolved"):
        optic = load_oslo_file(catalog_lens(tmp_path, f"GLA {glass}"))
    index = optic.surfaces[1].material_post.n(0.5875618)
    assert abs(float(index) - float(other.n(0.5875618))) > 0.1


def test_historical_table_glasses_belong_to_their_glass_type():
    # Ranges of Vd that the glasses of each type have in the material database.
    ranges = {"BALF": (52, 56), "LAK": (50, 61), "LLF": (45, 50), "SF": (20, 35)}
    ranges |= {"SK": (55, 62), "SSK": (49, 56), "LASF": (28, 50), "LAF": (28, 50)}
    for name, (_, vd) in _OSLO_GLASS_FALLBACK.items():
        family = re.match("[A-Z]+?(?=N?[0-9])", name)[0]
        low, high = ranges.get(family, (0, 100))
        assert low < vd < high, name


def test_glass_missing_from_the_database_is_not_another_glass(tmp_path, set_test_backend):
    # SCHOTT data sheet: nd = 1.74000, Vd = 28.20. LASF35 has nd = 2.022.
    with pytest.warns(UserWarning, match="'SF3' uses approximate"):
        optic = load_oslo_file(catalog_lens(tmp_path, "GLA SF3"))
    material = optic.surfaces[1].material_post
    assert_allclose(material.n(0.5875618), 1.74, atol=1e-5)
    assert_allclose(material.abbe, 28.2)


@pytest.mark.parametrize("glass", ["LF1", "F15", "SK1", "K51", "P-SK5", "ZK1", "FDS2"])
def test_glass_without_data_is_reported_and_not_replaced(tmp_path, glass):
    with pytest.warns(UserWarning, match=f"'{glass}' could not be resolved"):
        optic = load_oslo_file(catalog_lens(tmp_path, f"GLA {glass}"))
    assert_allclose(optic.surfaces[1].material_post.n(0.5875618), 1.0)


@pytest.mark.parametrize(
    "glass, newer, nd",
    # nd of the old glasses in the 1980 catalogs (Applied Optics 22, 1198).
    [
        ("SK5", "N-SK5", 1.58913),
        ("FK51", "N-FK51", 1.48656),
        ("BAF51", "N-BAF51", 1.65224),
        ("BK10", "N-BK10", 1.49782),
        ("LAK11", "K-LaK11", 1.65830),
        ("FD6", "FD60", 1.80518),
        ("PBM18", "PBM18Y", 1.59551),
    ],
)
def test_old_glass_name_is_the_same_glass_under_its_newer_name(
    tmp_path, set_test_backend, glass, newer, nd
):
    with pytest.warns(UserWarning, match=f"'{glass}' is not in .* using '{newer}'"):
        optic = load_oslo_file(catalog_lens(tmp_path, f"GLA {glass}"))
    material = optic.surfaces[1].material_post
    assert material.material_data["filename_no_ext"] == newer
    assert_allclose(material.n(0.5875618), nd, atol=2e-4)


def test_name_of_two_different_glasses_warns(tmp_path):
    with pytest.warns(UserWarning, match="'F7' is taken from cdgm"):
        load_oslo_file(catalog_lens(tmp_path, "GLA F7"))


@pytest.mark.parametrize("word, nd", [("SILICA", 1.45846), ("Water", 1.3325)])
def test_material_known_by_a_word_is_still_found(tmp_path, set_test_backend, word, nd):
    optic = load_oslo_file(catalog_lens(tmp_path, f"GLA {word}"))
    assert_allclose(optic.surfaces[1].material_post.n(0.5875618), nd, atol=1e-4)
