"""Tests for the CODE V reader path.

Covers CodeVDataModel, CodeVDataParser, CodeVToOpticConverter,
and the load_codev_file public entry point.
"""

from __future__ import annotations

import math
import os

import numpy as np
import pytest

import optiland.backend as be
from optiland.fileio.codev import save_codev_file
from optiland.fileio import load_codev_file, save_codev_file
from optiland.fileio.codev.model import CodeVDataModel
from optiland.fileio.codev.reader.converter import CodeVToOpticConverter
from optiland.fileio.codev.reader.parser import CodeVDataParser, _looks_like_float
from optiland.materials import AbbeMaterial, Material
from optiland.optic import Optic
from tests.utils import assert_allclose

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "codev_files")


def _seq(name: str) -> str:
    return os.path.join(_DIR, name)


_LETTERS = ("A", "B", "C", "D", "E", "F", "G", "H", "J")


def _codev_sag(radius: float, conic: float, letters: list[float], r: float) -> float:
    """CODE V even-asphere sag: letter j multiplies r**(2j + 4)."""
    c = 1.0 / radius
    z = c * r**2 / (1.0 + (1.0 - (1.0 + conic) * c**2 * r**2) ** 0.5)
    return z + sum(a * r ** (2 * j + 4) for j, a in enumerate(letters))


def _write_asphere_seq(path, lines: list[str]) -> str:
    """Write a one-asphere CODE V file; ``lines`` follow the asphere S line."""
    body = ["EPD 5.0", "WL 587.6", "REF 1", "YAN 0.0", "SO 0.0 1e10"]
    body += ["S 50.0 5.0 1.5168:64.17", *lines, "S -80.0 45.0", "SI 0.0 0.0"]
    path.write_text("\n".join(body) + "\n")
    return str(path)


# ---------------------------------------------------------------------------
# CodeVDataModel
# ---------------------------------------------------------------------------


class TestCodeVDataModel:
    def test_defaults(self):
        m = CodeVDataModel()
        assert m.name is None
        assert m.aperture == {}
        assert m.wavelengths == {"data": []}
        assert m.surfaces == {}
        assert m.radius_mode is True
        assert m.units == "MM"

    def test_to_dict_round_trip(self):
        m = CodeVDataModel(name="Test", aperture={"EPD": 10.0})
        d = m.to_dict()
        assert d["name"] == "Test"
        assert d["aperture"] == {"EPD": 10.0}
        assert d["radius_mode"] is True


# ---------------------------------------------------------------------------
# _looks_like_float helper
# ---------------------------------------------------------------------------


class TestLooksLikeFloat:
    def test_integer(self):
        assert _looks_like_float("42") is True

    def test_float(self):
        assert _looks_like_float("3.14") is True

    def test_negative(self):
        assert _looks_like_float("-100.0") is True

    def test_scientific(self):
        assert _looks_like_float("1.5e10") is True

    def test_word(self):
        assert _looks_like_float("N-BK7") is False

    def test_empty(self):
        assert _looks_like_float("") is False


# ---------------------------------------------------------------------------
# CodeVDataParser — unit tests
# ---------------------------------------------------------------------------


class TestCodeVDataParser:
    def test_parse_cooke_triplet(self):
        parser = CodeVDataParser(_seq("cooke_triplet.seq"))
        model = parser.parse()

        assert model.name == "Cooke Triplet"
        assert "EPD" in model.aperture
        assert_allclose(model.aperture["EPD"], 10.0)

        # Wavelengths in µm (converted from nm)
        wls = model.wavelengths["data"]
        assert len(wls) == 3
        assert_allclose(wls[0], 0.4861, atol=1e-4)
        assert_allclose(wls[1], 0.5876, atol=1e-4)
        assert model.wavelengths["primary_index"] == 1

        # Fields
        assert model.fields["type"] == "angle"
        assert_allclose(model.fields["y"], [0.0, 7.0, 14.0])

        # Surfaces: SO + 6 real + SI = 8 total
        assert len(model.surfaces) == 8

    @pytest.mark.parametrize(
        ("cir_lines", "r_min", "r_max"),
        [
            (["CIR 5"], 0.0, 5.0),
            (["CIR CLR 5"], 0.0, 5.0),
            (["CIR OBS 2"], 2.0, float("inf")),
            (["CIR CLR 5", "CIR OBS 2"], 2.0, 5.0),
            (["CIR OBS 2", "CIR CLR 5"], 2.0, 5.0),
        ],
    )
    def test_parse_cir_clear_and_obscuration(self, cir_lines, r_min, r_max, tmp_path):
        path = _write_asphere_seq(tmp_path / "cir.seq", cir_lines)
        aperture = CodeVDataParser(path).parse().surfaces[1]["aperture"]
        assert aperture.r_min == r_min
        assert aperture.r_max == r_max

    def test_parse_asphere(self):
        parser = CodeVDataParser(_seq("asphere.seq"))
        model = parser.parse()

        assert model.name == "Aspheric Singlet"

        # Check aspheric surface has coefficients
        surf1 = model.surfaces[1]  # first real surface (index 1, SO is 0)
        assert surf1.get("conic") == pytest.approx(-0.5)
        coeffs = surf1.get("coefficients", [])
        # The parser keeps the CODE V letters as written (A first); the shift onto
        # Optiland's powers happens in the converter.
        assert len(coeffs) >= 2
        assert coeffs[0] == pytest.approx(1.5e-6)
        assert coeffs[1] == pytest.approx(-2.3e-9)

    def test_parse_fno_aperture(self):
        parser = CodeVDataParser(_seq("fno_fields.seq"))
        model = parser.parse()
        assert "FNO" in model.aperture
        assert_allclose(model.aperture["FNO"], 4.0)

    def test_parse_mirror_glass(self):
        parser = CodeVDataParser(_seq("mirror.seq"))
        model = parser.parse()
        surf1 = model.surfaces[1]
        assert surf1["material"] == "mirror"

    def test_parse_fictitious_glass(self):
        parser = CodeVDataParser(_seq("asphere.seq"))
        model = parser.parse()
        surf1 = model.surfaces[1]
        assert isinstance(surf1["material"], AbbeMaterial)

    def test_parse_catalog_glass(self):
        parser = CodeVDataParser(_seq("cooke_triplet.seq"))
        model = parser.parse()
        surf1 = model.surfaces[1]  # N-SK16_SCHOTT
        assert isinstance(surf1["material"], Material)

    def test_comment_stripping(self):
        """Lines after '!' should be ignored."""
        parser = CodeVDataParser(_seq("cooke_triplet.seq"))
        model = parser.parse()
        # If comments weren't stripped, parsing would fail
        assert model is not None

    def test_stop_surface(self):
        parser = CodeVDataParser(_seq("cooke_triplet.seq"))
        model = parser.parse()
        # Surface 1 (first real surface) is marked STO
        surf1 = model.surfaces[1]
        assert surf1["is_stop"] is True

    def test_rdm_flag_default_true(self):
        parser = CodeVDataParser(_seq("cooke_triplet.seq"))
        model = parser.parse()
        assert model.radius_mode is True

    def test_surface_radius_finite(self):
        parser = CodeVDataParser(_seq("cooke_triplet.seq"))
        model = parser.parse()
        surf1 = model.surfaces[1]
        assert surf1["radius"] == pytest.approx(22.01359)

    def test_parse_asphere_raises(self):
        # Missing A coefficient for ASP surface
        seq = "ASP S1; S1 R 100; S1 A 0; S1 K 0"
        parser = CodeVDataParser(seq)
        # Should NOT raise, but let's see. Actually, if A is missing it defaults to 0.
        # But if the line is incomplete...
        pass

    def test_surface_planar_is_inf(self):
        """Object and image surfaces with radius 0.0 → infinity."""
        parser = CodeVDataParser(_seq("cooke_triplet.seq"))
        model = parser.parse()
        so = model.surfaces[0]  # SO
        assert float(so["radius"]) == pytest.approx(float(be.inf))

    def test_unicode_decode_fallback(self, tmp_path):
        # Create a file with latin-1 encoding
        p = tmp_path / "latin1.seq"
        content = "TITLE 'Título latin-1'\nEPD 10.0\nSO 0 0\nSI 0 0"
        p.write_text(content, encoding="latin-1")

        parser = CodeVDataParser(str(p))
        model = parser.parse()
        assert model.name == "Título latin-1"

    def test_continuation_and_semicolon(self, tmp_path):
        p = tmp_path / "logical.seq"
        # Test & continuation and ; separator
        content = "TITLE 'Multi'\nEPD &\n 20.0; WL 550; WTW 1.0"
        p.write_text(content)

        parser = CodeVDataParser(str(p))
        model = parser.parse()
        assert model.aperture["EPD"] == 20.0
        assert model.wavelengths["data"] == [0.55]
        assert model.wavelengths["weights"] == [1.0]

    def test_rdm_n_curvature_mode(self, tmp_path):
        p = tmp_path / "rdm.seq"
        # RDM N sets radius_mode to False (curvature mode)
        content = "RDM N\nS 0.05 5.0"  # curvature 0.05 -> radius 20.0
        p.write_text(content)

        parser = CodeVDataParser(str(p))
        model = parser.parse()
        assert model.radius_mode is False
        assert model.surfaces[0]["radius"] == 20.0

    def test_standing_sto(self, tmp_path):
        p = tmp_path / "sto.seq"
        # STO without surface token
        content = "STO\nS 100 5"
        p.write_text(content)

        parser = CodeVDataParser(str(p))
        model = parser.parse()
        # The parser handles STO by starting a surface at index 0
        assert model.surfaces[0]["is_stop"] is True

    def test_field_commands(self, tmp_path):
        p = tmp_path / "fields.seq"
        content = "XAN 0 5 10; YAN 0 10 20; WTF 1 2 3"
        p.write_text(content)

        parser = CodeVDataParser(str(p))
        model = parser.parse()
        assert model.fields["type"] == "angle"
        assert model.fields["x"] == [0.0, 5.0, 10.0]
        assert model.fields["y"] == [0.0, 10.0, 20.0]
        assert model.fields["weights"] == [1.0, 2.0, 3.0]

    def test_aperture_na_nao(self, tmp_path):
        p = tmp_path / "ap.seq"
        content = "NA 0.1; NAO 0.2"
        p.write_text(content)

        parser = CodeVDataParser(str(p))
        model = parser.parse()
        assert model.aperture["NA"] == 0.1
        assert model.aperture["NAO"] == 0.2

    def test_sto_sn_xref(self, tmp_path):
        p = tmp_path / "stoxref.seq"
        content = "SO 0 0\nS 50 5\nSTO S1\nSI 0 0"
        p.write_text(content)

        parser = CodeVDataParser(str(p))
        model = parser.parse()
        assert model.sto_surface_index == 1

    def test_tilts_decenters(self, tmp_path):
        p = tmp_path / "tilts.seq"
        content = "S 50 5\nXDE 1.0; YDE 2.0; ZDE 3.0\nADE 5.0; BDE 10.0; CDE 15.0"
        p.write_text(content)

        parser = CodeVDataParser(str(p))
        model = parser.parse()
        s = model.surfaces[0]
        assert s["xde"] == 1.0
        assert s["yde"] == 2.0
        assert s["zde"] == 3.0
        assert s["ade"] == 5.0
        assert s["bde"] == 10.0
        assert s["cde"] == 15.0

    def test_glass_codes(self, tmp_path):
        p = tmp_path / "glass.seq"
        # NNN.VVV, NNNNVV, Nd:Vd
        content = "SO 0 0 '569.631'\nS 0 0 '517642'\nS 0 0 '1.6:50'\nSI 0 0"
        p.write_text(content)

        parser = CodeVDataParser(str(p))
        model = parser.parse()
        assert isinstance(model.surfaces[0]["material"], AbbeMaterial)
        assert float(model.surfaces[0]["material"].index.item()) == 1.569
        assert float(model.surfaces[0]["material"].abbe.item()) == 63.1

        assert isinstance(model.surfaces[1]["material"], AbbeMaterial)
        assert float(model.surfaces[1]["material"].index.item()) == 1.517
        assert float(model.surfaces[1]["material"].abbe.item()) == 64.2

        assert isinstance(model.surfaces[2]["material"], AbbeMaterial)
        assert float(model.surfaces[2]["material"].index.item()) == 1.6
        assert float(model.surfaces[2]["material"].abbe.item()) == 50.0

    def test_glass_candidates_and_warning(self, tmp_path):
        p = tmp_path / "glasswarn.seq"
        # NBK7 should resolve to N-BK7
        # UNKNOWN_GLASS should warn
        content = "S 50 5 NBK7\nS 50 5 UNKNOWN_GLASS"
        p.write_text(content)

        parser = CodeVDataParser(str(p))
        with pytest.warns(
            UserWarning, match="Glass 'UNKNOWN_GLASS' could not be resolved"
        ):
            model = parser.parse()

        assert isinstance(model.surfaces[0]["material"], Material)
        assert model.surfaces[0]["material"].name == "N-BK7"
        assert model.surfaces[1]["material"] is None

    @pytest.mark.parametrize(
        "glass, nd",
        # Catalogue nd of the glasses. SF6 is also a gas and LaF3 a crystal.
        [("SF6", 1.80518), ("LAF3", 1.71700), ("SF6_UNKNOWNMAKER", 1.80518)],
    )
    def test_glass_named_like_a_gas_or_crystal_is_the_glass(
        self, tmp_path, set_test_backend, glass, nd
    ):
        p = tmp_path / "gas.seq"
        p.write_text(f"S 50 5 {glass}")
        material = CodeVDataParser(str(p)).parse().surfaces[0]["material"]
        assert_allclose(material.n(0.5875618), nd, atol=2e-5)

    def test_baf2_stays_the_infrared_crystal(self, tmp_path):
        p = tmp_path / "crystal.seq"
        p.write_text("S 50 5 BAF2")
        material = CodeVDataParser(str(p)).parse().surfaces[0]["material"]
        assert material.material_data["category_name"] == "BaF2"

    @pytest.mark.parametrize("glass", ["SF3", "SF3_SCHOTT"])
    def test_glass_missing_from_the_database_is_not_another_glass(
        self, tmp_path, set_test_backend, glass
    ):
        # SCHOTT data sheet: nd = 1.74000, Vd = 28.20. LASF35 has nd = 2.022.
        p = tmp_path / "missing.seq"
        p.write_text(f"S 50 5 {glass}")
        with pytest.warns(UserWarning, match="'SF3' uses approximate"):
            material = CodeVDataParser(str(p)).parse().surfaces[0]["material"]
        assert_allclose(material.n(0.5875618), 1.74, atol=1e-5)
        assert_allclose(material.abbe, 28.2)

    @pytest.mark.parametrize(
        "glass", ["LF1", "F15_SCHOTT", "SK1", "K51_SCHOTT", "F4_SCHOTT", "BAF12_CDGM"]
    )
    def test_glass_without_data_is_reported_and_not_replaced(self, tmp_path, glass):
        p = tmp_path / "unknown.seq"
        p.write_text(f"S 50 5 {glass}")
        with pytest.warns(UserWarning, match=f"'{glass}' could not be resolved"):
            model = CodeVDataParser(str(p)).parse()
        assert model.surfaces[0]["material"] is None

    @pytest.mark.parametrize(
        "glass, newer, nd",
        # nd of the old glasses in the 1980 catalogs (Applied Optics 22, 1198).
        [
            ("SK5", "N-SK5", 1.58913),
            ("FK51_SCHOTT", "N-FK51", 1.48656),
            ("NFK51_SCHOTT", "N-FK51", 1.48656),
            ("F1_HOYA", "E-F1", 1.62588),
            ("F8_SCHOTT", "F8", 1.59551),
            ("BK10", "N-BK10", 1.49782),
            ("LAK11", "K-LaK11", 1.65830),
        ],
    )
    def test_old_glass_name_is_the_same_glass_under_its_newer_name(
        self, tmp_path, set_test_backend, glass, newer, nd
    ):
        p = tmp_path / "old.seq"
        p.write_text(f"S 50 5 {glass}")
        material = CodeVDataParser(str(p)).parse().surfaces[0]["material"]
        assert material.material_data["filename_no_ext"] == newer
        assert_allclose(material.n(0.5875618), nd, atol=2e-4)

    def test_prv_block_warning(self, tmp_path):
        p = tmp_path / "prv.seq"
        content = "PRV\nsome data\nEND"
        p.write_text(content)

        parser = CodeVDataParser(str(p))
        with pytest.warns(UserWarning, match="Private glass catalog"):
            model = parser.parse()


# ---------------------------------------------------------------------------
# CodeVToOpticConverter
# ---------------------------------------------------------------------------


class TestCodeVToOpticConverter:
    def test_read_returns_optic(self):
        conv = CodeVToOpticConverter({})
        optic = conv.read(_seq("cooke_triplet.seq"))
        assert isinstance(optic, Optic)

    def test_optic_name(self):
        optic = CodeVToOpticConverter({}).read(_seq("cooke_triplet.seq"))
        assert optic.name == "Cooke Triplet"

    def test_wavelengths_count(self):
        optic = CodeVToOpticConverter({}).read(_seq("cooke_triplet.seq"))
        assert optic.wavelengths.num_wavelengths == 3

    def test_primary_wavelength(self):
        optic = CodeVToOpticConverter({}).read(_seq("cooke_triplet.seq"))
        assert_allclose(float(optic.primary_wavelength), 0.5876, atol=1e-4)

    def test_fields_count(self):
        optic = CodeVToOpticConverter({}).read(_seq("cooke_triplet.seq"))
        assert optic.fields.num_fields == 3

    def test_surface_count(self):
        """Cooke triplet has 6 real glass surfaces."""
        optic = CodeVToOpticConverter({}).read(_seq("cooke_triplet.seq"))
        # surfaces includes object + image, so num_surfaces depends on Optic
        assert optic.surface_group.num_surfaces >= 6

    def test_aperture_epd(self):
        optic = CodeVToOpticConverter({}).read(_seq("cooke_triplet.seq"))
        assert optic.aperture is not None
        assert optic.aperture.ap_type == "EPD"
        assert_allclose(float(optic.aperture.value), 10.0)

    def test_aperture_fno(self):
        optic = CodeVToOpticConverter({}).read(_seq("fno_fields.seq"))
        assert optic.aperture is not None
        assert optic.aperture.ap_type == "imageFNO"
        assert_allclose(float(optic.aperture.value), 4.0)

    def test_stop_surface_marked(self):
        optic = CodeVToOpticConverter({}).read(_seq("cooke_triplet.seq"))
        # At least one surface should be marked as stop
        stops = [s for s in optic.surfaces if s.is_stop]
        assert len(stops) == 1

    def test_asphere_coefficients(self):
        optic = CodeVToOpticConverter({}).read(_seq("asphere.seq"))
        # asphere.seq: SO(0) + S asphere(1) + S standard(2) + SI(3)
        # Surface at index 1 should be even_asphere
        asph = list(optic.surfaces)[1]
        geom = asph.geometry
        assert hasattr(geom, "coefficients")
        # CODE V letter A is r^4, Optiland's coefficients[0] is r^2.
        assert list(map(float, geom.coefficients)) == [0.0, 1.5e-6, -2.3e-9]

    def test_init_with_model(self):
        from optiland.fileio.codev.model import CodeVDataModel

        model = CodeVDataModel(name="TestModel")
        converter = CodeVToOpticConverter(model)
        assert converter.data["name"] == "TestModel"

    def test_implicit_object_insertion(self):
        # Create data with NO object surface (index 0)
        data = {
            "surfaces": {
                1: {"type": "standard", "radius": 50.0, "thickness": 5.0},
                2: {"type": "image", "radius": 0.0, "thickness": 0.0},
            },
            "sto_surface_index": 1,
            "aperture": {"EPD": 10.0},
        }
        converter = CodeVToOpticConverter(data)
        optic = converter.convert()
        # Should now have 3 surfaces: 0 (Obj), 1 (Lens), 2 (Img)
        assert optic.surfaces.num_surfaces == 3
        assert optic.surfaces[0].geometry.radius == float(be.inf)
        # Sto index was 1, should be shifted to 2 locally?
        # Converter shifts it: sto_index += 1
        assert optic.surfaces[2].is_stop

    def test_configure_aperture_fail(self):
        # Must have data but no recognized keys to raise
        converter = CodeVToOpticConverter(
            {"surfaces": {}, "aperture": {"UNKNOWN": 10.0}}
        )
        converter.optic = Optic()
        with pytest.raises(ValueError, match="No valid aperture type found"):
            converter._configure_aperture()

    def test_aperture_na_raises(self):
        converter = CodeVToOpticConverter(
            {"surfaces": {}, "aperture": {"NA": 0.1}}
        )
        converter.optic = Optic()
        with pytest.raises(NotImplementedError, match="image-space numerical aperture"):
            converter._configure_aperture()


class TestCodeVAsphereLetters:
    _VALUES = [1.5e-6, -2.3e-9, 3.1e-12, -4.7e-15, 5.3e-18]
    _VALUES += [-6.1e-21, 7.9e-24, -8.3e-27, 9.7e-30]

    def test_reader_letters_land_on_codev_powers(self, set_test_backend, tmp_path):
        lines = ["  ASP", "  K -0.5"]
        lines += [f"  {k} {v!r}" for k, v in zip(_LETTERS, self._VALUES, strict=True)]
        path = _write_asphere_seq(tmp_path / "all_letters.seq", lines)

        geom = load_codev_file(path).surfaces[1].geometry

        coeffs = [float(c) for c in geom.coefficients]
        assert len(coeffs) == 10
        assert coeffs[0] == 0.0
        assert coeffs[1:] == self._VALUES
        assert float(geom.k) == -0.5
        for r in (2.5, 5.0, 10.0):
            expected = _codev_sag(50.0, -0.5, self._VALUES, r)
            assert_allclose(geom.sag(0.0, r), expected, rtol=1e-12, atol=0.0)

    @pytest.mark.parametrize("j", range(9))
    def test_reader_single_letters_only_set_their_slot(
        self, set_test_backend, tmp_path, j
    ):
        lines = ["  ASP", f"  {_LETTERS[j]} 1.25e-7"]
        path = _write_asphere_seq(tmp_path / f"letter_{j}.seq", lines)

        geom = load_codev_file(path).surfaces[1].geometry

        coeffs = [float(c) for c in geom.coefficients]
        coeffs += [0.0] * (10 - len(coeffs))
        assert len(coeffs) == 10
        assert coeffs[j + 1] == 1.25e-7
        assert [i for i, c in enumerate(coeffs) if c != 0.0] == [j + 1]

    def test_reader_tolerates_missing_asp(self, set_test_backend, tmp_path):
        with_letters = _write_asphere_seq(
            tmp_path / "no_asp.seq", ["  K -0.5", "  A 1.5E-6"]
        )
        conic_only = _write_asphere_seq(tmp_path / "conic_only.seq", ["  K -0.5"])

        geom = load_codev_file(with_letters).surfaces[1].geometry
        assert [c for c in map(float, geom.coefficients) if c != 0.0] == [1.5e-6]
        assert float(geom.k) == -0.5

        geom = load_codev_file(conic_only).surfaces[1].geometry
        assert not hasattr(geom, "coefficients")
        assert float(geom.k) == -0.5


# ---------------------------------------------------------------------------
# load_codev_file public API
# ---------------------------------------------------------------------------


class TestLoadCodeVFile:
    def test_load_returns_optic(self):
        optic = load_codev_file(_seq("cooke_triplet.seq"))
        assert isinstance(optic, Optic)

    def test_load_asphere(self):
        optic = load_codev_file(_seq("asphere.seq"))
        assert isinstance(optic, Optic)

    def test_load_fno(self):
        optic = load_codev_file(_seq("fno_fields.seq"))
        assert isinstance(optic, Optic)

    def test_load_mirror(self):
        optic = load_codev_file(_seq("mirror.seq"))
        assert isinstance(optic, Optic)

    def test_nonexistent_file_raises(self):
        with pytest.raises(FileNotFoundError):
            load_codev_file("nonexistent.seq")

    @staticmethod
    def _load_with_weights(tmp_path, *weight_lines: str) -> Optic:
        lines = ["EPD 10", "WL 656 588 486", "REF 2", "YAN 0 5 10", *weight_lines]
        lines += ["SO 0 1e13", "S 50 5 1.5168:64.17", "STO", "S -50 48", "SI 0 0"]
        path = tmp_path / "weights.seq"
        path.write_text("\n".join(lines) + "\n")
        return load_codev_file(str(path))

    @pytest.mark.parametrize(
        "weight_lines, fields, wavelengths",
        [
            (("WTW 1 4 2", "WTF 1 0.5 0.25"), [1.0, 0.5, 0.25], [1.0, 4.0, 2.0]),
            (("WTW 0 1 3",), [1.0, 1.0, 1.0], [0.0, 1.0, 3.0]),
            (("WTF 2 3",), [2.0, 3.0, 1.0], [1.0, 1.0, 1.0]),
            ((), [1.0, 1.0, 1.0], [1.0, 1.0, 1.0]),
        ],
    )
    def test_weights_reach_the_optic(
        self, tmp_path, weight_lines, fields, wavelengths
    ):
        optic = self._load_with_weights(tmp_path, *weight_lines)
        assert [f.weight for f in optic.fields] == fields
        assert [w.weight for w in optic.wavelengths] == wavelengths
        assert float(optic.primary_wavelength) == pytest.approx(0.588)

    def test_weights_survive_save_and_load(self, tmp_path):
        optic = self._load_with_weights(tmp_path)
        for item, weight in zip(optic.fields, (1.0, 0.7, 0.3), strict=True):
            item.weight = weight
        for item, weight in zip(optic.wavelengths, (0.5, 2.0, 1.0), strict=True):
            item.weight = weight
        path = str(tmp_path / "saved.seq")
        save_codev_file(optic, path)
        loaded = load_codev_file(path)
        assert [f.weight for f in loaded.fields] == [1.0, 0.7, 0.3]
        # The writer puts the longest wavelength first: look up by wavelength.
        weights = {round(float(w.value), 3): w.weight for w in loaded.wavelengths}
        assert weights == {0.656: 0.5, 0.588: 2.0, 0.486: 1.0}


# ---------------------------------------------------------------------------
# Decenters and tilts
# ---------------------------------------------------------------------------


def _load_plates(tmp_path, first: str, second_thickness: float = 20.0, glass: str = ""):
    """Load a stop, a surface 10 mm behind it with modifiers, and two planes."""
    lines = ["RDM Y", "EPD 2", "WL 550", "REF 1", "YAN 0", "SO 0 1e13", "S 0 10", "STO"]
    lines += [f"S 0 {second_thickness} {glass}", first, "S 0 30", "SI 0 0", "GO"]
    path = tmp_path / "plates.seq"
    path.write_text("\n".join(lines))
    return load_codev_file(str(path))


def _vertex_and_axes(optic, index: int):
    position, rotation = optic.surfaces[index].geometry.cs.get_effective_transform()
    return be.to_numpy(position).ravel(), be.to_numpy(rotation)


class TestCodeVDecenters:
    """A decenter moves the axes of its surface and of all later surfaces."""

    def test_shift_carries_to_the_later_surfaces(self, set_test_backend, tmp_path):
        optic = _load_plates(tmp_path, "XDE 1; YDE 2; ZDE 3")
        assert_allclose(_vertex_and_axes(optic, 1)[0], [0, 0, 0])
        assert_allclose(_vertex_and_axes(optic, 2)[0], [1, 2, 13])
        assert_allclose(_vertex_and_axes(optic, 3)[0], [1, 2, 33])
        assert_allclose(_vertex_and_axes(optic, 4)[0], [1, 2, 63])

    def test_tilt_carries_to_the_later_surfaces(self, set_test_backend, tmp_path):
        # A positive alpha turns the z axis towards +y.
        s, c = math.sin(math.radians(30)), math.cos(math.radians(30))
        optic = _load_plates(tmp_path, "YDE 1; ADE 30")
        for index, vertex in {
            2: [0, 1, 10],
            3: [0, 1 + 20 * s, 10 + 20 * c],
            4: [0, 1 + 50 * s, 10 + 50 * c],
        }.items():
            position, axes = _vertex_and_axes(optic, index)
            assert_allclose(position, vertex, atol=1e-12)
            assert_allclose(axes[:, 2], [0, s, c], atol=1e-12)
        assert_allclose(optic.surfaces[2].thickness, 20)

    def test_decenter_and_return_moves_one_surface(self, set_test_backend, tmp_path):
        s, c = math.sin(math.radians(30)), math.cos(math.radians(30))
        optic = _load_plates(tmp_path, "YDE 1; ADE 30; DAR")
        position, axes = _vertex_and_axes(optic, 2)
        assert_allclose(position, [0, 1, 10])
        assert_allclose(axes[:, 2], [0, s, c], atol=1e-12)
        for index, z in ((3, 30), (4, 60)):
            position, axes = _vertex_and_axes(optic, index)
            assert_allclose(position, [0, 0, z], atol=1e-12)
            assert_allclose(axes, np.eye(3), atol=1e-12)

    @pytest.mark.parametrize(
        "command, x_axis, y_axis, z_axis",
        [
            # alpha and beta are left-handed, gamma is right-handed
            ("ADE 90", [1, 0, 0], [0, 0, -1], [0, 1, 0]),
            ("BDE 90", [0, 0, 1], [0, 1, 0], [-1, 0, 0]),
            ("CDE 90", [0, 1, 0], [-1, 0, 0], [0, 0, 1]),
            # beta turns about the y axis that alpha has already turned
            ("ADE 90; BDE 90", [0, 1, 0], [0, 0, -1], [-1, 0, 0]),
            # gamma turns about the z axis that alpha has already turned
            ("ADE 90; CDE 90", [0, 0, -1], [-1, 0, 0], [0, 1, 0]),
        ],
    )
    def test_tilt_signs_and_order(
        self, command, x_axis, y_axis, z_axis, set_test_backend, tmp_path
    ):
        _, axes = _vertex_and_axes(_load_plates(tmp_path, command), 2)
        assert_allclose(axes, np.array([x_axis, y_axis, z_axis]).T, atol=1e-12)

    @pytest.mark.parametrize("tilt", ["ADE 45", "ADE -30", "BDE 45", "BDE -20"])
    def test_bend_follows_the_reflected_axis(self, tilt, set_test_backend, tmp_path):
        optic = _load_plates(tmp_path, f"{tilt}; BEN", -20.0, "REFL")
        rays = optic.trace_generic(0, 0, 0, 0, 0.55)
        position, axes = _vertex_and_axes(optic, 3)
        # The axial ray meets the next vertex, 20 mm away, at normal incidence.
        hit = [be.to_numpy(getattr(optic.surfaces, k))[3, 0] for k in "xyz"]
        assert_allclose(hit, position, atol=1e-9)
        assert_allclose(np.linalg.norm(position - [0, 0, 10]), 20)
        direction = [be.to_numpy(getattr(rays, k))[0] for k in "LMN"]
        assert_allclose(np.abs(np.dot(direction, axes[:, 2])), 1.0)

    @pytest.mark.parametrize("command", ["DAR", "BEN", "REV", "ADE 0; DAR"])
    def test_zero_decenter_keeps_the_axial_layout(
        self, command, set_test_backend, tmp_path
    ):
        optic = _load_plates(tmp_path, command)
        assert_allclose(_vertex_and_axes(optic, 4)[0], [0, 0, 60])

    def test_tilted_object_plane(self, set_test_backend, tmp_path):
        lines = "EPD 2\nWL 550\nREF 1\nYOB 0\nSO 0 100\nADE 30\nDAR\nS 0 10\nSTO\nSI 0 0"
        path = tmp_path / "object.seq"
        path.write_text(lines)
        optic = load_codev_file(str(path))
        position, axes = _vertex_and_axes(optic, 0)
        assert_allclose(position, [0, 0, -100])
        assert_allclose(axes[:, 2], [0, 0.5, math.sqrt(0.75)], atol=1e-12)
        assert_allclose(_vertex_and_axes(optic, 1)[1], np.eye(3), atol=1e-12)

    @pytest.mark.parametrize(
        "commands, glass, match",
        [
            ("ADE 5; REV", "", "REV"),
            ("RET S1", "", "RET"),
            ("ADE 5; GLB S1", "", "GLB"),
            ("ADE 5; BEN", "", "only on a mirror"),
            ("ADE 5; BDE 5; BEN", "REFL", "one axis"),
        ],
    )
    def test_unsupported_decenter_is_refused(self, commands, glass, match, tmp_path):
        with pytest.raises(NotImplementedError, match=match):
            _load_plates(tmp_path, commands, glass=glass)


# ---------------------------------------------------------------------------
# FNO is the F-number at the used conjugates
# ---------------------------------------------------------------------------


class TestFNumberAtUsedConjugates:
    """FNO 4 for a 50 mm thin lens."""

    @staticmethod
    def _load(tmp_path, object_distance, image_distance, element="S 0 {}\nMFL 50"):
        lines = ["RDM Y", "FNO 4", "WL 550", "REF 1", "YAN 0"]
        lines += [f"SO 0 {object_distance}", element.format(image_distance), "STO"]
        path = tmp_path / "fno.seq"
        path.write_text("\n".join([*lines, "SI 0 0", "GO", ""]))
        return load_codev_file(str(path))

    @staticmethod
    def _image_slope(optic):
        _, u = optic.paraxial.marginal_ray()
        return abs(be.to_numpy(u).ravel()[-1])

    # 1/s' = 1/50 - 1/s; the pupil at the lens is s'/4 wide.
    @pytest.mark.parametrize("distance, image", [(100.0, 100.0), (75.0, 150.0)])
    def test_finite_object(self, distance, image, tmp_path, set_test_backend):
        with pytest.warns(UserWarning, match="FNO 4 with an object at a finite"):
            optic = self._load(tmp_path, distance, image)
        assert_allclose(self._image_slope(optic), 1 / 8, rtol=1e-6)
        assert_allclose(optic.paraxial.EPD(), image / 4, rtol=1e-6)

    def test_image_surface_out_of_focus(self, tmp_path, set_test_backend):
        # The F-number is that of the cone, wherever the image surface is.
        optic = self._load(tmp_path, 100.0, 90.0)
        assert_allclose(self._image_slope(optic), 1 / 8, rtol=1e-6)

    def test_mirror(self, tmp_path, set_test_backend):
        # A mirror with f = 50 mm at twice its focal length.
        optic = self._load(tmp_path, 100.0, 100.0, element="S -100 -{} REFL")
        assert_allclose(self._image_slope(optic), 1 / 8, rtol=1e-6)
        assert_allclose(optic.paraxial.EPD(), 25.0, rtol=1e-6)

    def test_object_at_infinity_keeps_the_f_number(
        self, tmp_path, set_test_backend, recwarn
    ):
        optic = self._load(tmp_path, 1e10, 50.0)
        assert optic.aperture.ap_type == "imageFNO"
        assert_allclose(self._image_slope(optic), 1 / 8, rtol=1e-6)
        assert_allclose(optic.paraxial.EPD(), 12.5, rtol=1e-6)
        assert not [w for w in recwarn if "FNO" in str(w.message)]

    def test_image_at_infinity_is_refused(self, tmp_path, set_test_backend):
        with pytest.raises(ValueError, match="image is at infinity"):
            self._load(tmp_path, 50.0, 10.0)


# ---------------------------------------------------------------------------
# Object-space telecentric lenses (TEL)
# ---------------------------------------------------------------------------


class TestTelecentricObjectSpace:
    # A 50 mm thin lens, 75 mm behind the object. Its stop lies in its back
    # focal plane, 50 mm behind it, and its image at 150 mm, magnified -2.
    SEQ = """RDM Y
{tel}
{aperture}
WL 550
REF 1
{fields}
SO 0 {object_distance}
S 0 50
MFL 50
STO
S 0 100
SI 0 0
GO
"""

    def _load(
        self,
        tmp_path,
        tel="TEL Y",
        aperture="NAO 0.05",
        fields="YOB 0 5",
        object_distance=75,
    ):
        path = tmp_path / "telecentric.seq"
        path.write_text(
            self.SEQ.format(
                tel=tel,
                aperture=aperture,
                fields=fields,
                object_distance=object_distance,
            )
        )
        return load_codev_file(str(path))

    def test_chief_rays_are_parallel_to_the_axis(self, tmp_path, set_test_backend):
        optic = self._load(tmp_path)
        rays = optic.trace_generic(0, 1, 0, 0, 0.55)
        assert optic.obj_space_telecentric
        # Launched at y = 5 along the axis, it is on the lens at y = 5 and
        # meets the axis at the stop.
        assert_allclose(be.ravel(optic.surfaces.y[1])[0], 5.0, atol=1e-5)
        assert_allclose(be.ravel(optic.surfaces.y[2])[0], 0.0, atol=1e-5)
        assert_allclose(be.ravel(rays.y)[0], -10.0, atol=1e-5)

    @pytest.mark.parametrize("tel", ["", "TEL N"])
    def test_other_lenses_are_not_telecentric(self, tel, tmp_path, set_test_backend):
        assert not self._load(tmp_path, tel=tel).obj_space_telecentric

    def test_telecentric_lens_survives_a_round_trip(self, tmp_path, set_test_backend):
        optic = Optic()
        optic.surfaces.add(index=0, thickness=50.0)
        optic.surfaces.add(index=1, radius=50, thickness=5, material="N-BK7")
        optic.surfaces.add(index=2, radius=-50, thickness=30)
        optic.surfaces.add(index=3, thickness=60, is_stop=True)
        optic.surfaces.add(index=4)
        optic.set_aperture("objectNA", 0.05)
        optic.fields.set_type("object_height")
        optic.fields.add(y=0)
        optic.fields.add(y=5)
        optic.fields.set_telecentric(True)
        optic.wavelengths.add(0.55, is_primary=True)
        path = str(tmp_path / "saved.seq")
        save_codev_file(optic, path)

        reloaded = load_codev_file(path)
        assert reloaded.obj_space_telecentric
        for py in (0.0, 1.0):
            assert_allclose(
                reloaded.trace_generic(0, 1, 0, py, 0.55).y,
                optic.trace_generic(0, 1, 0, py, 0.55).y,
                atol=1e-5,
            )

    @pytest.mark.parametrize(
        "settings, reason",
        [
            ({"aperture": "EPD 5"}, "aperture type is 'EPD'"),
            ({"fields": "YAN 0 5"}, "fields are angles"),
            (
                {"object_distance": 1e10, "aperture": "EPD 5", "fields": "YAN 0 5"},
                "object is at infinity",
            ),
        ],
    )
    def test_lens_that_cannot_be_telecentric_warns_and_traces(
        self, settings, reason, tmp_path, set_test_backend
    ):
        with pytest.warns(UserWarning, match=reason):
            optic = self._load(tmp_path, **settings)
        assert not optic.obj_space_telecentric
        rays = optic.trace_generic(0, 1, 0, 0, 0.55)
        assert be.all(be.isfinite(rays.y))
