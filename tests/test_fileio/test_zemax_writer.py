"""Tests for the Zemax writer path (.zmx export).

Covers:
- Round-trip tests (load → save → reload → compare)
- Warning assertions for MODEL glass and pickups/solves
- NotImplementedError for unsupported surface types
- Backend parametrization via set_test_backend fixture
"""

from __future__ import annotations

import math
import os

import pytest

import optiland.backend as be
from optiland.fileio import load_zemax_file, save_zemax_file
from optiland.fileio.zemax.writer.formatter import OpticToZemaxConverter
from optiland.optic import Optic
from optiland.physical_apertures import OffsetRadialAperture
from tests.utils import assert_allclose

_ZEMAX_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "zemax_files"
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _zemax(filename: str) -> str:
    return os.path.join(_ZEMAX_DIR, filename)


def _round_trip(filename: str, tmp_path) -> tuple[Optic, Optic]:
    """Load a zmx, save it, reload it, return (original, reloaded)."""
    original = load_zemax_file(_zemax(filename))
    out = tmp_path / "out.zmx"
    save_zemax_file(original, str(out))
    reloaded = load_zemax_file(str(out))
    return original, reloaded


def _records(lines: list[list[str]], operand: str) -> list[list[str]]:
    """The split lines of a file that start with an operand."""
    return [line for line in lines if line and line[0] == operand]


def _surfaces_match(orig: Optic, reloaded: Optic, rtol: float = 1e-5) -> None:
    """Assert that surface radii and thicknesses match within rtol."""
    assert orig.surfaces.num_surfaces == reloaded.surfaces.num_surfaces
    for i in range(orig.surfaces.num_surfaces):
        s1 = orig.surfaces[i]
        s2 = reloaded.surfaces[i]
        r1 = float(s1.geometry.radius)
        r2 = float(s2.geometry.radius)
        if math.isinf(r1):
            assert math.isinf(r2), f"Surface {i}: radius {r1} vs {r2}"
        else:
            assert_allclose(r1, r2, rtol=rtol)

        t1 = float(s1.thickness)
        t2 = float(s2.thickness)
        if math.isinf(t1):
            assert math.isinf(t2), f"Surface {i}: thickness {t1} vs {t2}"
        else:
            assert_allclose(t1, t2, rtol=rtol)


# ---------------------------------------------------------------------------
# Round-trip: standard spherical lens (Cooke-style triplet)
# ---------------------------------------------------------------------------


class TestRoundTripStandard:
    def test_surfaces(self, tmp_path, set_test_backend):
        orig, reloaded = _round_trip("lens1.zmx", tmp_path)
        _surfaces_match(orig, reloaded)

    def test_aperture(self, tmp_path, set_test_backend):
        orig, reloaded = _round_trip("lens1.zmx", tmp_path)
        assert orig.aperture.ap_type == reloaded.aperture.ap_type
        assert_allclose(orig.aperture.value, reloaded.aperture.value, rtol=1e-5)

    def test_fields(self, tmp_path, set_test_backend):
        orig, reloaded = _round_trip("lens1.zmx", tmp_path)
        assert orig.fields.num_fields == reloaded.fields.num_fields

    def test_wavelengths(self, tmp_path, set_test_backend):
        orig, reloaded = _round_trip("lens1.zmx", tmp_path)
        assert orig.wavelengths.num_wavelengths == reloaded.wavelengths.num_wavelengths
        for w1, w2 in zip(orig.wavelengths, reloaded.wavelengths, strict=False):
            assert_allclose(w1.value, w2.value, rtol=1e-6)

    def test_stop_surface(self, tmp_path, set_test_backend):
        orig, reloaded = _round_trip("lens1.zmx", tmp_path)
        orig_stops = [i for i, s in enumerate(orig.surfaces) if s.is_stop]
        new_stops = [i for i, s in enumerate(reloaded.surfaces) if s.is_stop]
        assert orig_stops == new_stops


# ---------------------------------------------------------------------------
# Round-trip: even asphere
# ---------------------------------------------------------------------------


class TestRoundTripAsphere:
    def test_roundtrip(self, tmp_path, set_test_backend):
        orig, reloaded = _round_trip("lens2.zmx", tmp_path)
        _surfaces_match(orig, reloaded)

    def test_aspheric_coefficients(self, tmp_path, set_test_backend):
        orig, reloaded = _round_trip("lens2.zmx", tmp_path)
        # Find the first even_asphere surface and compare coefficients
        from optiland.geometries import EvenAsphere

        for i in range(orig.surfaces.num_surfaces):
            s1 = orig.surfaces[i]
            s2 = reloaded.surfaces[i]
            if isinstance(s1.geometry, EvenAsphere):
                c1 = list(s1.geometry.coefficients)
                c2 = list(s2.geometry.coefficients)
                for a, b in zip(c1, c2, strict=False):
                    assert_allclose(float(a), float(b), rtol=1e-5)
                break


# ---------------------------------------------------------------------------
# Round-trip: toroidal surface
# ---------------------------------------------------------------------------


class TestRoundTripToroidal:
    def test_roundtrip(self, tmp_path, set_test_backend):
        orig, reloaded = _round_trip("thorlabs_lj1598l1.zmx", tmp_path)
        _surfaces_match(orig, reloaded)

    def test_toroidal_radii(self, tmp_path, set_test_backend):
        orig, reloaded = _round_trip("thorlabs_lj1598l1.zmx", tmp_path)
        from optiland.geometries import ToroidalGeometry

        for i in range(orig.surfaces.num_surfaces):
            s1 = orig.surfaces[i]
            s2 = reloaded.surfaces[i]
            if isinstance(s1.geometry, ToroidalGeometry):
                assert_allclose(s1.geometry.R_yz, s2.geometry.R_yz, rtol=1e-5)


    @staticmethod
    def _toroid_optic() -> Optic:
        optic = Optic()
        optic.surfaces.add(index=0, thickness=be.inf)
        optic.surfaces.add(
            index=1,
            surface_type="toroidal",
            radius_y=20.0,
            radius_x=50.0,
            toroidal_coeffs_poly_y=[1e-3, 2e-5],
            thickness=4.0,
            material="N-BK7",
            is_stop=True,
        )
        optic.surfaces.add(index=2, thickness=30.0)
        optic.surfaces.add(index=3)
        optic.set_aperture(aperture_type="EPD", value=5.0)
        optic.fields.set_type("angle")
        optic.fields.add(y=0.0)
        optic.wavelengths.add(0.55, is_primary=True)
        return optic

    def test_writes_radius_of_rotation(self):
        # PARM 1 of a TOROIDAL surface is the radius of rotation, not its
        # curvature; PARM 2 onward are the coefficients on y^2, y^4, ...
        model = OpticToZemaxConverter(self._toroid_optic()).convert()
        toroid = next(
            s for s in model.surfaces.values() if s.get("TYPE") == "TOROIDAL"
        )
        assert_allclose(toroid["PARM_1"], 50.0)
        assert_allclose(toroid["PARM_2"], 1e-3)
        assert_allclose(toroid["PARM_3"], 2e-5)

    def test_radius_of_rotation_round_trip(self, tmp_path, set_test_backend):
        optic = self._toroid_optic()
        out = tmp_path / "toroid.zmx"
        save_zemax_file(optic, str(out))
        reloaded = load_zemax_file(str(out))
        geometry = reloaded.surfaces[1].geometry
        assert_allclose(geometry.R_yz, 20.0)
        assert_allclose(geometry.R_rot, 50.0)
        assert_allclose(geometry.coeffs_poly_y[:2], [1e-3, 2e-5])


# ---------------------------------------------------------------------------
# Paraxial surface
# ---------------------------------------------------------------------------


class TestParaxialSurface:
    @staticmethod
    def _paraxial_optic() -> Optic:
        optic = Optic()
        optic.surfaces.add(index=0, thickness=be.inf)
        optic.surfaces.add(
            index=1, surface_type="paraxial", f=50.0, thickness=50.0, is_stop=True
        )
        optic.surfaces.add(index=2)
        optic.set_aperture(aperture_type="EPD", value=5.0)
        optic.fields.set_type("angle")
        optic.fields.add(y=0.0)
        optic.wavelengths.add(0.55, is_primary=True)
        return optic

    def test_writes_focal_length_and_opd_mode(self):
        # PARM 1 is the focal length and PARM 2 the OPD mode, which
        # OpticStudio writes as 1 in its own files.
        model = OpticToZemaxConverter(self._paraxial_optic()).convert()
        paraxial = next(
            s for s in model.surfaces.values() if s.get("TYPE") == "PARAXIAL"
        )
        assert_allclose(paraxial["PARM_1"], 50.0)
        assert_allclose(paraxial["PARM_2"], 1.0)

    def test_focal_length_round_trip(self, tmp_path, set_test_backend):
        out = tmp_path / "paraxial.zmx"
        save_zemax_file(self._paraxial_optic(), str(out))
        reloaded = load_zemax_file(str(out))
        assert_allclose(float(reloaded.surfaces[1].interaction_model.f), 50.0)


# ---------------------------------------------------------------------------
# Round-trip: floating stop aperture
# ---------------------------------------------------------------------------


class TestRoundTripFloaAperture:
    def test_aperture_type(self, tmp_path, set_test_backend):
        orig, reloaded = _round_trip("lens_floa.zmx", tmp_path)
        assert reloaded.aperture.ap_type == "float_by_stop_size"

    def test_aperture_value(self, tmp_path, set_test_backend):
        orig, reloaded = _round_trip("lens_floa.zmx", tmp_path)
        assert_allclose(orig.aperture.value, reloaded.aperture.value, rtol=1e-5)


# ---------------------------------------------------------------------------
# Round-trip: decentered circular surface aperture
# ---------------------------------------------------------------------------


class TestRoundTripOffsetAperture:
    def test_offset_survives_round_trip(self, tmp_path, set_test_backend):
        original, reloaded = _round_trip("lens_offset_aperture.zmx", tmp_path)

        original_aperture = original.surfaces[1].aperture
        reloaded_aperture = reloaded.surfaces[1].aperture
        assert isinstance(original_aperture, OffsetRadialAperture)
        assert isinstance(reloaded_aperture, OffsetRadialAperture)
        assert reloaded_aperture.r_min == original_aperture.r_min
        assert reloaded_aperture.r_max == original_aperture.r_max
        assert reloaded_aperture.offset_x == original_aperture.offset_x
        assert reloaded_aperture.offset_y == original_aperture.offset_y

    def test_writer_places_obdc_after_clap(self, tmp_path, set_test_backend):
        optic = load_zemax_file(_zemax("lens_offset_aperture.zmx"))
        out = tmp_path / "offset.zmx"
        save_zemax_file(optic, str(out))
        surface_lines = [line.strip() for line in out.read_text(encoding="utf-16").splitlines()]

        clap_index = next(
            index
            for index, line in enumerate(surface_lines)
            if line.startswith("CLAP ")
        )
        assert surface_lines[clap_index + 1].startswith("OBDC ")
        obdc_tokens = surface_lines[clap_index + 1].split()
        assert float(obdc_tokens[1]) == 2.25
        assert float(obdc_tokens[2]) == -3.5

    def test_writer_omits_zero_obdc(self):
        from optiland.fileio.zemax.model import ZemaxDataModel
        from optiland.fileio.zemax.writer.encoder import ZemaxFileEncoder

        encoder = ZemaxFileEncoder(ZemaxDataModel())
        lines = []
        encoder._encode_physical_aperture(
            lines,
            {"CLAP": OffsetRadialAperture(r_min=0, r_max=5)},
            idx=1,
        )

        assert len(lines) == 1
        assert lines[0].strip().startswith("CLAP ")


# ---------------------------------------------------------------------------
# Round-trip: reflective (mirror) surfaces
# ---------------------------------------------------------------------------


class TestRoundTripMirror:
    """Reflective surfaces must be written as ``GLAS MIRROR``.

    Regression: mirrors were previously detected only by comparing the material
    against the string ``"mirror"``, which never matched because the material has
    already been resolved to an object by then. The mirrors were silently dropped
    and the reloaded system was not an imaging system at all.
    """

    def test_mirror_surfaces_written(self, set_test_backend):
        from optiland.samples.telescopes import HubbleTelescope

        model = OpticToZemaxConverter(HubbleTelescope()).convert()
        mirrors = [
            s
            for s in model.surfaces.values()
            if s.get("GLAS", {}).get("name") == "MIRROR"
        ]
        assert len(mirrors) == 2

    def test_roundtrip_preserves_focal_length(self, tmp_path, set_test_backend):
        from optiland.samples.telescopes import HubbleTelescope

        original = HubbleTelescope()
        out = tmp_path / "hubble.zmx"
        save_zemax_file(original, str(out))
        reloaded = load_zemax_file(str(out))

        assert_allclose(original.paraxial.f2(), reloaded.paraxial.f2(), rtol=1e-6)

    def test_roundtrip_preserves_surfaces(self, tmp_path, set_test_backend):
        from optiland.samples.telescopes import HubbleTelescope

        original = HubbleTelescope()
        out = tmp_path / "hubble.zmx"
        save_zemax_file(original, str(out))
        reloaded = load_zemax_file(str(out))
        _surfaces_match(original, reloaded)


# ---------------------------------------------------------------------------
# Warning: MODEL glass
# ---------------------------------------------------------------------------


class TestModelGlassWarning:
    def test_abbe_material_warns(self, tmp_path, set_test_backend):
        """An AbbeMaterial has no catalog; it must trigger a MODEL glass warning."""
        from optiland.materials import AbbeMaterial

        optic = Optic(name="test")
        optic.surfaces.add(index=0, thickness=be.inf, material="Air")
        optic.surfaces.add(
            index=1,
            surface_type="standard",
            radius=50.0,
            thickness=5.0,
            material=AbbeMaterial(n=1.5, abbe=50.0),
        )
        optic.surfaces.add(
            index=2,
            surface_type="standard",
            radius=be.inf,
            thickness=0.0,
            is_stop=True,
        )
        optic.surfaces.add(index=3)
        optic.set_aperture("EPD", 10.0)
        optic.fields.set_type("angle")
        optic.fields.add(x=0, y=0)
        optic.wavelengths.add(value=0.5876, is_primary=True)

        out = tmp_path / "model_glass.zmx"
        with pytest.warns(UserWarning, match="MODEL glass"):
            save_zemax_file(optic, str(out))


# ---------------------------------------------------------------------------
# Warning: pickups
# ---------------------------------------------------------------------------


class TestPickupWarning:
    def test_pickup_warns(self, tmp_path, set_test_backend):
        """A pickup on the optic must trigger a warning during export."""
        orig = load_zemax_file(_zemax("lens1.zmx"))

        # Add a pickup: link surface 1 thickness to surface 3
        orig.pickups.add(
            source_surface_idx=1,
            attr_type="thickness",
            target_surface_idx=3,
            scale=1.0,
            offset=0.0,
        )

        out = tmp_path / "pickup.zmx"
        with pytest.warns(UserWarning, match="pickup"):
            save_zemax_file(orig, str(out))


# ---------------------------------------------------------------------------
# NotImplementedError: unsupported surface type
# ---------------------------------------------------------------------------


class TestUnsupportedSurface:
    def test_unsupported_geometry_raises(self, tmp_path, set_test_backend):
        """A surface with a Zernike or NURBS geometry must raise NotImplementedError."""

        optic = Optic(name="test_unsupported")
        optic.surfaces.add(index=0, thickness=be.inf, material="Air")
        optic.surfaces.add(
            index=1,
            surface_type="zernike",
            radius=50.0,
            thickness=5.0,
        )
        optic.surfaces.add(index=2)
        optic.set_aperture("EPD", 10.0)
        optic.fields.set_type("angle")
        optic.fields.add(x=0, y=0)
        optic.wavelengths.add(value=0.5876, is_primary=True)

        with pytest.raises(NotImplementedError):
            save_zemax_file(optic, str(tmp_path / "unsupported.zmx"))


# ---------------------------------------------------------------------------
# OpticToZemaxConverter Extended
# ---------------------------------------------------------------------------


class TestOpticToZemaxConverterExtended:
    def test_field_type_string_none(self):
        from optiland.fileio.common import field_type_string

        optic = Optic()
        # No fields added
        assert field_type_string(optic) == "angle"

    def test_warn_unknown_aperture(self):
        optic = Optic()

        # Mock an unknown aperture type
        class UnknownAp:
            ap_type = "unknown"
            value = 0.0

        optic.aperture = UnknownAp()
        conv = OpticToZemaxConverter(optic)
        with pytest.warns(UserWarning, match="Unknown aperture type"):
            conv.convert()

    def test_coordinate_break_insertion(self):
        optic = Optic()
        optic.surfaces.add(index=0, thickness=0.0)
        optic.surfaces.add(index=1, radius=50.0, thickness=5.0, dx=1.0)
        optic.surfaces.add(index=2, thickness=0.0)
        conv = OpticToZemaxConverter(optic)
        model = conv.convert()
        # Obj(0) + CB(1) + Surf(2) + Img(3) = 4 surfaces?
        # Actually OpticToZemaxConverter adds a CB AFTER to return to original CS if needed?
        # Let's check the length and that at least one CB exists.
        assert any(s.get("TYPE") == "COORDBRK" for s in model.surfaces.values())
        # Find the CB
        cb = next(s for s in model.surfaces.values() if s.get("TYPE") == "COORDBRK")
        assert cb["PARM_1"] == 1.0  # dx

    def test_format_glass_model(self):
        from optiland.materials import IdealMaterial

        optic = Optic()
        optic.surfaces.add(index=0, thickness=0.0)
        # Use an IdealMaterial to trigger the MODEL glass branch
        optic.surfaces.add(
            index=1, radius=50.0, thickness=5.0, material=IdealMaterial(1.6)
        )
        optic.surfaces.add(index=2, thickness=0.0)
        optic.add_wavelength(0.5876, is_primary=True)
        conv = OpticToZemaxConverter(optic)
        with pytest.warns(UserWarning, match="writing as MODEL glass"):
            model = conv.convert()
        assert model.surfaces[1]["GLAS"]["name"] == "MODEL"

    def test_is_air_ideal(self):
        from optiland.fileio.common import is_air
        from optiland.materials import IdealMaterial

        assert is_air(IdealMaterial(1.0)) is True
        assert is_air(IdealMaterial(1.5)) is False


# ---------------------------------------------------------------------------
# GLAS encoding
# ---------------------------------------------------------------------------


class TestGlasEncoding:
    def test_encode_catalog_glass(self):
        from optiland.fileio.zemax.writer.encoder import ZemaxFileEncoder
        from optiland.fileio.zemax.model import ZemaxDataModel

        encoder = ZemaxFileEncoder(ZemaxDataModel())
        glas = {"name": "N-BK7"}
        res = encoder._encode_glas(glas)
        assert res == "  GLAS N-BK7 0 0 0 0 0 0 0 0 0 0"

    def test_encode_mirror(self):
        from optiland.fileio.zemax.writer.encoder import ZemaxFileEncoder
        from optiland.fileio.zemax.model import ZemaxDataModel

        encoder = ZemaxFileEncoder(ZemaxDataModel())
        glas = {"name": "MIRROR"}
        res = encoder._encode_glas(glas)
        assert res == "  GLAS MIRROR 0 0 0 0 0 0 0 0 0 0"

    def test_encode_model_glass(self):
        from optiland.fileio.zemax.writer.encoder import ZemaxFileEncoder
        from optiland.fileio.zemax.model import ZemaxDataModel

        encoder = ZemaxFileEncoder(ZemaxDataModel())
        glas = {"name": "MODEL", "n": 1.5, "V": 50.0}
        res = encoder._encode_glas(glas)
        # Compare parsed values rather than the rendered text, so the assertion
        # survives a change to the formatter's digit count.
        tokens = res.split()
        assert tokens[:4] == ["GLAS", "MODEL", "1", "0"]
        assert float(tokens[4]) == 1.5
        assert float(tokens[5]) == 50.0
        assert tokens[6:] == ["0"] * 6


# ---------------------------------------------------------------------------
# Glass catalog disambiguation (#713)
# ---------------------------------------------------------------------------


class TestGlassCatalogDisambiguation:
    """A name present in several declared catalogs must round-trip to the
    catalog it was originally declared in, not whichever one a bare,
    catalog-unaware lookup happens to prefer.

    Regression: the writer recorded catalogs only at file level (``GCAT``),
    so on reload a name like "F2" (present in ``cdgm``, ``hikari`` and
    ``schott``) resolved to whichever catalog a global fuzzy-match landed on,
    silently swapping the glass and shifting EFL by ~1.2e-05 relative on
    ``CookeTriplet``.
    """

    def test_cooke_triplet_preserves_per_surface_catalog(
        self, tmp_path, set_test_backend
    ):
        from optiland.samples.objectives import CookeTriplet

        original = CookeTriplet()
        out = tmp_path / "cooke.zmx"
        save_zemax_file(original, str(out))
        reloaded = load_zemax_file(str(out))

        for i in range(original.surfaces.num_surfaces):
            mat = original.surfaces[i].material_post
            catalog = getattr(mat, "reference", None)
            if not catalog:
                continue
            reloaded_mat = reloaded.surfaces[i].material_post
            assert getattr(reloaded_mat, "reference", None) == catalog, (
                f"Surface {i}: catalog {catalog!r} did not survive round trip"
            )

        assert_allclose(original.paraxial.f2(), reloaded.paraxial.f2(), rtol=1e-12)


# ---------------------------------------------------------------------------
# Writer precision
# ---------------------------------------------------------------------------


def _precision_sample(name: str) -> Optic:
    """Build a sample system in memory (never via a file)."""
    if name == "hubble":
        from optiland.samples.telescopes import HubbleTelescope

        return HubbleTelescope()
    if name == "cooke":
        from optiland.samples.objectives import CookeTriplet

        return CookeTriplet()
    from optiland.samples.objectives import DoubleGauss

    return DoubleGauss()


def _image_intercept(optic: Optic, Hx, Hy, Px, Py, wavelength):
    """Trace one ray and return its (x, y, L, M) at the image surface."""
    rays = optic.trace_generic(Hx, Hy, Px, Py, wavelength)
    return tuple(
        float(be.to_numpy(getattr(rays, attr)).reshape(-1)[-1]) for attr in "xyLM"
    )


_PRECISION_SAMPLES = ["hubble", "double_gauss", "cooke"]

# (Hx, Hy, Px, Py) — on-axis marginal, full-field chief, and a skew ray.
_PRECISION_RAYS = [(0.0, 0.0, 0.0, 0.7), (0.0, 1.0, 0.0, 0.0), (0.0, 0.7, 0.7, 0.0)]


class TestWriterPrecision:
    """A saved .zmx must reproduce the system it was written from.

    The other round-trip tests in this module start from a .zmx on disk, so both
    sides of the comparison have already been through the writer's float
    formatting once and any precision loss cancels out. These start from an
    in-memory sample instead, which is what actually exercises the formatter.

    Regression: ``_fmt`` used ``%.8E`` (9 significant digits). On
    ``HubbleTelescope`` (EFL ~5.76e4, R = -11040.02286 so CURV =
    9.05795225862422e-05 written as ``-9.05795226E-05``) one save/load shifted
    EFL by 1.1e-03 mm and real-ray image-surface intercepts by 1.8e-06 mm. That
    exceeds the 1e-06 mm threshold used when validating Optiland against
    OpticStudio and CODE V, so the writer was manufacturing apparent
    disagreements that had nothing to do with the tracing.
    """

    def _reload(self, optic: Optic, tmp_path) -> Optic:
        out = tmp_path / "precision.zmx"
        save_zemax_file(optic, str(out))
        return load_zemax_file(str(out))

    @pytest.mark.parametrize("sample_name", _PRECISION_SAMPLES)
    def test_paraxial_survives_round_trip(
        self, sample_name, tmp_path, set_test_backend
    ):
        original = _precision_sample(sample_name)
        reloaded = self._reload(original, tmp_path)
        for quantity in ("f2", "EPD", "FNO", "EPL", "XPD"):
            assert_allclose(
                getattr(original.paraxial, quantity)(),
                getattr(reloaded.paraxial, quantity)(),
                rtol=1e-12,
            )

    @pytest.mark.parametrize("sample_name", _PRECISION_SAMPLES)
    def test_real_rays_survive_round_trip(
        self, sample_name, tmp_path, set_test_backend
    ):
        original = _precision_sample(sample_name)
        reloaded = self._reload(original, tmp_path)
        wavelength = original.primary_wavelength
        for Hx, Hy, Px, Py in _PRECISION_RAYS:
            before = _image_intercept(original, Hx, Hy, Px, Py, wavelength)
            after = _image_intercept(reloaded, Hx, Hy, Px, Py, wavelength)
            for a, b in zip(before, after, strict=True):
                assert math.isclose(a, b, rel_tol=0.0, abs_tol=1e-9), (
                    f"{sample_name} H=({Hx},{Hy}) P=({Px},{Py}): "
                    f"{a!r} != {b!r} after save/load"
                )

    def test_formatter_round_trips_a_hard_value(self):
        """The formatter itself must not lose bits."""
        from optiland.fileio.zemax.writer.encoder import _fmt

        for value in (9.05795225862422e-05, -11040.02286, 1.0 / 3.0, 6365.20955):
            assert float(_fmt(value)) == value


# ---------------------------------------------------------------------------
# Thickness (DISZ) from the vertex positions
# ---------------------------------------------------------------------------


def _finish(optic: Optic) -> Optic:
    optic.set_aperture("EPD", 5.0)
    optic.fields.set_type("angle")
    optic.fields.add(y=0.0)
    optic.wavelengths.add(0.55, is_primary=True)
    return optic


def _written_thicknesses(optic: Optic) -> list[float]:
    surfaces = OpticToZemaxConverter(optic).convert().surfaces
    return [float(surfaces[i]["DISZ"]) for i in sorted(surfaces)]


class TestThicknessFromPositions:
    """The gaps in the file are those between the surfaces of the lens."""

    @staticmethod
    def _lens(absolute: bool, first_z: float = 0.0) -> Optic:
        """A biconvex lens with gaps of 10, 6 and 40 mm."""
        optic = Optic()
        shapes = [
            {"is_stop": True},
            {"radius": 50.0, "material": "N-BK7"},
            {"radius": -40.0},
            {},
        ]
        if absolute:
            optic.surfaces.add(index=0, z=-math.inf)
            places = [{"z": first_z + z} for z in (0.0, 10.0, 16.0, 56.0)]
        else:
            optic.surfaces.add(index=0, thickness=math.inf)
            places = [{"thickness": t} for t in (10.0, 6.0, 40.0, 0.0)]
        for i, (shape, place) in enumerate(zip(shapes, places, strict=True), start=1):
            optic.surfaces.add(index=i, **shape, **place)
        return _finish(optic)

    @pytest.mark.parametrize("first_z", [0.0, 7.0])
    def test_lens_placed_by_z(self, first_z, set_test_backend):
        optic = self._lens(absolute=True, first_z=first_z)
        expected = [math.inf, 10.0, 6.0, 40.0, 0.0]
        assert_allclose(_written_thicknesses(optic), expected, atol=1e-5)

    def test_lens_placed_by_z_reloads_as_the_same_lens(
        self, tmp_path, set_test_backend
    ):
        path = str(tmp_path / "absolute.zmx")
        save_zemax_file(self._lens(absolute=True), path)
        reloaded = load_zemax_file(path)
        same_lens = self._lens(absolute=False)
        assert_allclose(reloaded.paraxial.f2(), same_lens.paraxial.f2(), rtol=1e-6)
        assert_allclose(
            _image_intercept(reloaded, 0, 0, 0, 1, 0.55),
            _image_intercept(same_lens, 0, 0, 0, 1, 0.55),
            atol=1e-5,
        )

    def test_finite_object_and_mirror_placed_by_z(self, set_test_backend):
        optic = Optic()
        optic.surfaces.add(index=0, z=-100.0)
        optic.surfaces.add(index=1, z=5.0, radius=-80.0, material="mirror")
        optic.surfaces.add(index=2, z=-25.0, is_stop=True)
        assert_allclose(_written_thicknesses(optic), [105.0, -30.0, 0.0], atol=1e-5)

    def test_moved_surface_is_written_where_it_is(self, set_test_backend):
        optic = self._lens(absolute=False)
        optic.surfaces[3].geometry.cs.z = optic.surfaces[3].geometry.cs.z + 0.5
        expected = [math.inf, 10.0, 6.5, 39.5, 0.0]
        assert_allclose(_written_thicknesses(optic), expected, atol=1e-5)

    def test_thickness_of_a_relative_lens_is_written_unchanged(self, set_test_backend):
        optic = self._lens(absolute=False)
        assert _written_thicknesses(optic) == [math.inf, 10.0, 6.0, 40.0, 0.0]


# ---------------------------------------------------------------------------
# Number of polynomial coefficients
# ---------------------------------------------------------------------------


class TestPolynomialTermLimit:
    """EVENASPH, ODDASPHE and TOROIDAL surfaces hold 8 coefficients."""

    # Surface type, coefficient argument, and the powers of the coefficients.
    CASES = (
        ("even_asphere", "coefficients", range(2, 18, 2)),
        ("odd_asphere", "coefficients", range(1, 9)),
        ("toroidal", "toroidal_coeffs_poly_y", range(2, 18, 2)),
    )

    @staticmethod
    def _optic(surface_type: str, argument: str, coefficients) -> Optic:
        radius = (
            {"radius_x": 40.0, "radius_y": 50.0}
            if surface_type == "toroidal"
            else {"radius": 50.0}
        )
        optic = Optic()
        optic.surfaces.add(index=0, thickness=be.inf)
        optic.surfaces.add(
            index=1,
            surface_type=surface_type,
            thickness=48,
            is_stop=True,
            **radius,
            **{argument: coefficients},
        )
        optic.surfaces.add(index=2)
        optic.set_aperture("EPD", 20)
        optic.fields.set_type("angle")
        optic.fields.add(y=0)
        optic.wavelengths.add(0.55, is_primary=True)
        return optic

    @pytest.mark.parametrize("surface_type, argument, powers", CASES)
    def test_ninth_coefficient_is_refused(
        self, surface_type, argument, powers, tmp_path, set_test_backend
    ):
        optic = self._optic(surface_type, argument, [0.0] * 8 + [1e-20])
        path = tmp_path / "nine.zmx"
        with pytest.raises(NotImplementedError, match="Surface 1: .*8 polynomial"):
            save_zemax_file(optic, str(path))
        assert not path.exists()

    @pytest.mark.parametrize("surface_type, argument, powers", CASES)
    @pytest.mark.parametrize("padding", [0, 2])
    def test_eight_coefficients_keep_the_sag(
        self, surface_type, argument, powers, padding, tmp_path, set_test_backend
    ):
        # Every term adds 0.01 mm at y = 10; zeros after the 8th add nothing.
        y = 10.0
        coefficients = [0.01 / y**p for p in powers] + [0.0] * padding
        path = str(tmp_path / "eight.zmx")
        save_zemax_file(self._optic(surface_type, argument, coefficients), path)
        geometry = load_zemax_file(path).surfaces[1].geometry
        expected = 50.0 - math.sqrt(50.0**2 - y**2) + 8 * 0.01
        sag = geometry.sag(be.array([0.0]), be.array([y]))
        assert_allclose(sag, [expected], atol=1e-9)


# ---------------------------------------------------------------------------
# Constant-index materials
# ---------------------------------------------------------------------------


class TestConstantIndex:
    """A material without dispersion is a MODEL glass with vd = 0."""

    @pytest.mark.parametrize(
        "index, wavelength", [(1.5, 0.55), (1.5084, 0.248), (4.002, 10.6)]
    )
    def test_index_does_not_become_dispersive(
        self, index, wavelength, tmp_path, set_test_backend
    ):
        from optiland.materials import IdealMaterial

        optic = Optic()
        optic.surfaces.add(index=0, thickness=be.inf)
        optic.surfaces.add(
            index=1,
            radius=50,
            thickness=5,
            material=IdealMaterial(index),
            is_stop=True,
        )
        optic.surfaces.add(index=2, thickness=90)
        optic.surfaces.add(index=3)
        optic.set_aperture("EPD", 5)
        optic.fields.set_type("angle")
        optic.fields.add(y=0)
        optic.wavelengths.add(wavelength, is_primary=True)
        path = str(tmp_path / "constant.zmx")
        with pytest.warns(UserWarning, match="MODEL glass"):
            save_zemax_file(optic, path)

        reloaded = load_zemax_file(path)
        glass = reloaded.surfaces[1].material_post
        for w in (0.2, wavelength, 12.0):
            assert_allclose(be.ravel(glass.n(w))[0], index, rtol=1e-7)
        # Plano-convex lens: f = R / (n - 1).
        assert_allclose(reloaded.paraxial.f2(), 50 / (index - 1), rtol=1e-6)

    def test_dispersive_material_keeps_its_abbe_number(self, set_test_backend):
        from optiland.fileio.common import WL_D, compute_abbe_number
        from optiland.materials import AbbeMaterial

        glass = AbbeMaterial(1.7, 30.0, model="buchdahl")
        _, v_d = compute_abbe_number(glass, WL_D)
        assert_allclose(v_d, 30.0, atol=0.02)


# ---------------------------------------------------------------------------
# Index and Abbe number of a MODEL glass
# ---------------------------------------------------------------------------


class TestModelGlassIndex:
    """GLAS MODEL holds nd (587.6 nm) and vd, whatever the primary wavelength."""

    @staticmethod
    def _optic(glass, wavelength: float) -> Optic:
        optic = Optic()
        optic.surfaces.add(index=0, thickness=be.inf)
        optic.surfaces.add(
            index=1, radius=50, thickness=5, material=glass, is_stop=True
        )
        optic.surfaces.add(index=2, thickness=90)
        optic.surfaces.add(index=3)
        optic.set_aperture("EPD", 5)
        optic.fields.set_type("angle")
        optic.fields.add(y=0)
        optic.wavelengths.add(wavelength, is_primary=True)
        return optic

    @pytest.mark.filterwarnings("ignore:Surface 1. glass")
    @pytest.mark.parametrize("wavelength", [0.4861, 0.5876, 0.78, 1.064])
    @pytest.mark.parametrize("n_d, v_d", [(1.51633, 64.1), (1.7, 30.0)])
    def test_model_glass_does_not_depend_on_primary_wavelength(
        self, n_d, v_d, wavelength, tmp_path, set_test_backend
    ):
        from optiland.materials import AbbeMaterial

        glass = AbbeMaterial(n_d, v_d, model="buchdahl")
        optic = self._optic(glass, wavelength)
        path = str(tmp_path / "model.zmx")
        save_zemax_file(optic, path)

        with open(path, encoding="utf-16") as fh:
            glas = _records([line.split() for line in fh], "GLAS")[0]
        assert glas[1] == "MODEL"
        assert_allclose(float(glas[4]), n_d, atol=1e-5)
        assert_allclose(float(glas[5]), v_d, rtol=3e-3)

        reloaded = load_zemax_file(path)
        n = be.ravel(reloaded.surfaces[1].material_post.n(wavelength))[0]
        assert_allclose(n, be.ravel(glass.n(wavelength))[0], atol=3e-5)
        # Plano-convex lens: f = R / (n - 1).
        assert_allclose(reloaded.paraxial.f2(), 50 / (n - 1), rtol=1e-6)

    def test_glass_without_visible_index_is_refused(self, tmp_path, set_test_backend):
        from optiland.materials import Material, MaterialAtConditions

        # Tabulated from 2.5 um up: there is no nd or vd to write.
        germanium = MaterialAtConditions(Material("Ge", reference="Icenogle"), 20.0)
        path = tmp_path / "infrared.zmx"
        with pytest.raises(NotImplementedError, match="Surface 1: .*d, F and C"):
            save_zemax_file(self._optic(germanium, 10.6), str(path))
        assert not path.exists()


# ---------------------------------------------------------------------------
# Surfaces that do more than refract or reflect
# ---------------------------------------------------------------------------


class TestInteractionModels:
    """A surface is never saved as its base shape without its optical power."""

    @staticmethod
    def _optic(**surface) -> Optic:
        optic = Optic()
        optic.surfaces.add(index=0, thickness=be.inf)
        optic.surfaces.add(index=1, thickness=100, is_stop=True, **surface)
        optic.surfaces.add(index=2)
        optic.set_aperture("EPD", 4)
        optic.fields.set_type("angle")
        optic.fields.add(y=0)
        optic.wavelengths.add(0.55, is_primary=True)
        return optic

    @staticmethod
    def _marginal_height(optic: Optic):
        return optic.trace_generic(0, 0, 0, 1, 0.55).y[0]

    def _assert_refused(self, optic: Optic, tmp_path, match: str) -> None:
        path = tmp_path / "refused.zmx"
        with pytest.raises(NotImplementedError, match=match):
            save_zemax_file(optic, str(path))
        assert not path.exists()

    @pytest.mark.parametrize("material", ["air", "mirror"])
    def test_phase_lens_is_refused(self, material, tmp_path, set_test_backend):
        from optiland.phase import RadialPhaseProfile

        # Phase of a thin lens with f = 100 mm: -pi r^2 / (wavelength f).
        profile = RadialPhaseProfile([-math.pi / (0.55e-3 * 100)])
        optic = self._optic(phase_profile=profile, material=material)
        if material == "air":
            # A plane without power would leave this ray at y = 2 mm.
            assert_allclose(self._marginal_height(optic), 0.0, atol=1e-3)
        self._assert_refused(optic, tmp_path, "Surface 1: interaction type 'phase'")

    def test_abbe_lens_is_refused(self, tmp_path, set_test_backend):
        optic = self._optic(surface_type="abbe_lens", f=100)
        self._assert_refused(
            optic, tmp_path, "Surface 1: interaction type 'abbe_lens'"
        )

    def test_grating_is_refused(self, tmp_path, set_test_backend):
        optic = self._optic(
            surface_type="grating",
            grating_order=1,
            grating_period=10.0,
            groove_orientation_angle=0.0,
        )
        self._assert_refused(optic, tmp_path, "Surface 1: .*[Gg]rating")

    def test_thin_lens_is_still_written(self, tmp_path, set_test_backend):
        path = str(tmp_path / "thin.zmx")
        save_zemax_file(self._optic(surface_type="paraxial", f=100), path)
        assert_allclose(self._marginal_height(load_zemax_file(path)), 0.0, atol=1e-9)


# ---------------------------------------------------------------------------
# Field and wavelength weights
# ---------------------------------------------------------------------------


class TestWeights:
    """Each field (FWGN) and wavelength (WAVM) keeps its own weight."""

    _FIELDS = {0.0: 1.0, 5.0: 0.5, 10.0: 0.25}
    _WAVES = {0.656: 1.0, 0.588: 4.0, 0.486: 2.0}

    def _save(self, tmp_path) -> str:
        optic = Optic()
        optic.surfaces.add(index=0, thickness=be.inf)
        optic.surfaces.add(index=1, radius=50, thickness=48, is_stop=True)
        optic.surfaces.add(index=2)
        optic.set_aperture("EPD", 10)
        optic.fields.set_type("angle")
        for y, weight in self._FIELDS.items():
            optic.fields.add(y=y, weight=weight)
        for value, weight in self._WAVES.items():
            optic.wavelengths.add(value, is_primary=value == 0.588, weight=weight)
        path = str(tmp_path / "weights.zmx")
        save_zemax_file(optic, path)
        return path

    def test_weights_are_written(self, tmp_path, set_test_backend):
        with open(self._save(tmp_path), encoding="utf-16") as fh:
            lines = [line.split() for line in fh]
        weights = next(line[1:] for line in lines if line[0] == "FWGN")
        assert [float(w) for w in weights] == [1.0, 0.5, 0.25]
        waves = [(float(w), float(k)) for _, _, w, k in _records(lines, "WAVM")]
        assert waves == [(0.656, 1.0), (0.588, 4.0), (0.486, 2.0)]

    def test_weights_survive_round_trip(self, tmp_path, set_test_backend):
        reloaded = load_zemax_file(self._save(tmp_path))
        assert {float(f.y): float(f.weight) for f in reloaded.fields} == self._FIELDS
        waves = {float(w.value): float(w.weight) for w in reloaded.wavelengths}
        assert waves == self._WAVES
        assert_allclose(reloaded.primary_wavelength, 0.588)

    def test_model_without_weights_is_written_with_unit_weights(self):
        from optiland.fileio.zemax.model import ZemaxDataModel
        from optiland.fileio.zemax.writer.encoder import ZemaxFileEncoder

        model = ZemaxDataModel(wavelengths={"data": [0.5, 0.6], "primary_index": 0})
        lines = [line.split() for line in ZemaxFileEncoder(model).encode()]
        assert [float(line[3]) for line in _records(lines, "WAVM")] == [1.0, 1.0]
