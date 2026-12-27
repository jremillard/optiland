"""Tests of the manufacturability checks.

The expected values are worked out here from the prescription, without the code
under test, so each measure is checked against geometry that can be done by hand.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

import optiland.backend as be
from optiland.coatings import SimpleCoating
from optiland.dfm import (
    Level,
    available_rule_sets,
    available_rules,
    check_dfm,
    load_rules,
)
from optiland.dfm._shape import Shape
from optiland.materials import IdealMaterial, Material
from optiland.materials.data import DataMaterial
from optiland.multiconfig import MultiConfiguration
from optiland.optic import Optic
from optiland.phase.radial import RadialPhaseProfile
from optiland.physical_apertures import RadialAperture
from optiland.samples.objectives import CookeTriplet
from optiland.samples.telescopes import HubbleTelescope
from optiland.tolerancing import Tolerancing
from optiland.tolerancing.perturbation import ScalarSampler

AIR = "air"


def system(*surfaces: dict, epd: float = 10.0) -> Optic:
    """Return an optic on axis at infinity; the first surface is the stop."""
    optic = Optic()
    optic.surfaces.add(index=0, thickness=be.inf)
    for k, surface in enumerate(surfaces, start=1):
        optic.surfaces.add(index=k, is_stop=k == 1, **surface)
    optic.surfaces.add(index=len(surfaces) + 1)
    optic.set_aperture("EPD", epd)
    optic.fields.set_type("angle")
    optic.fields.add(y=0)
    optic.wavelengths.add(0.5876, is_primary=True)
    return optic


def singlet(r1, r2, thickness, material="N-BK7", epd=10.0, **front) -> Optic:
    """Return a single lens."""
    return system(
        {"radius": r1, "thickness": thickness, "material": material, **front},
        {"radius": r2, "thickness": 50.0, "material": AIR},
        epd=epd,
    )


def only(report, rule, **match):
    """Return the one finding of a rule."""
    found = [
        f
        for f in report
        if f.rule == rule and all(getattr(f, k) == v for k, v in match.items())
    ]
    assert len(found) == 1, str(report)
    return found[0]


def rules_of(report) -> set[str]:
    return {f.rule for f in report}


def sphere_sag(radius, r):
    return radius - math.copysign(math.sqrt(radius**2 - r**2), radius)


def rule_file(tmp_path, rules: str, extra: str = "") -> str:
    path = tmp_path / "shop.yaml"
    path.write_text(
        "name: shop\n"
        f"{extra}"
        "sources:\n  shop: {organization: Shop, title: List}\n"
        f"rules:\n  {rules}\n",
        encoding="utf-8",
    )
    return str(path)


class TestGoodLens:
    def test_a_sensible_lens_has_no_findings(self, set_test_backend):
        report = check_dfm(singlet(60.0, -60.0, 5.0, epd=20.0), diameters={1: 25.0})
        assert report.ok
        assert len(report) == 0, str(report)
        assert report.not_checked == []

    def test_the_system_is_not_changed(self, set_test_backend):
        optic = CookeTriplet()
        before = json.dumps(optic.to_dict(), default=str)
        check_dfm(optic)
        assert json.dumps(optic.to_dict(), default=str) == before


class TestThickness:
    def test_edge_thickness(self, set_test_backend):
        # 25 mm across, radii of 30 mm
        report = check_dfm(singlet(30.0, -30.0, 6.0, epd=20.0), diameters={1: 25.0})
        expected = 6.0 - 2 * sphere_sag(30.0, 12.5)
        finding = only(report, "edge_thickness")
        assert finding.value == pytest.approx(expected, abs=1e-4)
        assert finding.level is Level.WARNING
        assert finding.requirement == ">= 1"
        assert finding.source.organization == "Optimax Systems"
        blank = only(report, "edge_thickness_oversized")
        assert blank.value == pytest.approx(6.0 - 2 * sphere_sag(30.0, 13.0), abs=1e-4)

    def test_faces_that_cross_are_an_error(self, set_test_backend):
        report = check_dfm(singlet(30.0, -30.0, 5.0, epd=20.0), diameters={1: 25.0})
        finding = only(report, "edge_thickness")
        assert finding.level is Level.ERROR
        assert finding.value < 0
        assert not report.ok

    def test_an_assumed_margin_alone_is_not_an_error(self, set_test_backend):
        # sound over the beam of 24 mm, crossed at the assumed 26 mm
        thickness = 2 * sphere_sag(30.0, 12.5)
        report = check_dfm(singlet(30.0, -30.0, thickness, epd=24.0))
        finding = only(report, "edge_thickness")
        assert finding.value < 0
        assert finding.level is Level.WARNING
        assert report.parts[0].diameter == pytest.approx(26.0, abs=1e-3)
        assert report.parts[0].diameter_from == "traced rays plus margin"

    def test_faces_that_cross_inside_the_beam_are_an_error(self, set_test_backend):
        thickness = 2 * sphere_sag(30.0, 11.0)
        report = check_dfm(singlet(30.0, -30.0, thickness, epd=24.0))
        assert only(report, "edge_thickness").level is Level.ERROR

    @pytest.mark.parametrize(
        ("thickness", "level"),
        [(5.0, None), (3.0, Level.NOTE), (2.0, Level.WARNING), (0.7, Level.ERROR)],
    )
    def test_aspect_ratio_levels(self, set_test_backend, thickness, level):
        optic = singlet(200.0, 100.0, thickness, epd=20.0)
        report = check_dfm(optic, diameters={1: 25.0})
        if level is None:
            assert "aspect_ratio" not in rules_of(report)
        else:
            finding = only(report, "aspect_ratio")
            assert finding.level is level
            assert finding.value == pytest.approx(25.0 / thickness, rel=1e-5)

    def test_thickness_ratio_of_a_molded_lens(self, set_test_backend):
        optic = singlet(12.0, -12.0, 5.0, epd=12.0)
        report = check_dfm(optic, "molded_glass", diameters={1: 14.0})
        edge = 5.0 - 2 * sphere_sag(12.0, 7.0)
        assert only(report, "thickness_ratio").value == pytest.approx(
            5.0 / edge, rel=1e-4
        )

    def test_negative_thickness(self, set_test_backend):
        report = check_dfm(singlet(60.0, 60.0, -2.0), diameters={1: 15.0})
        assert only(report, "center_thickness").level is Level.ERROR


class TestCentering:
    def test_centering_factor(self, set_test_backend):
        # collimated light, so the beam on the front is the pupil diameter
        optic = singlet(100.0, 110.0, 5.0, epd=20.0)
        report = check_dfm(optic, diameters={1: 25.0})
        clear_back = report_clear(optic, 2)
        expected = abs(20.0 / 100.0 - clear_back / 110.0)
        finding = only(report, "centering_factor")
        assert finding.value == pytest.approx(expected, rel=1e-4)

    def test_concentric_meniscus(self, set_test_backend):
        # centers of curvature at 40 and 5 + 36 mm
        report = check_dfm(singlet(40.0, 36.0, 5.0), diameters={1: 15.0})
        assert only(report, "concentricity").value == pytest.approx(1.0, abs=1e-4)

    def test_concentric_the_other_way_round(self, set_test_backend):
        report = check_dfm(singlet(-36.0, -40.0, 5.0), diameters={1: 15.0})
        assert only(report, "concentricity").value == pytest.approx(1.0, abs=1e-4)

    def test_a_window_needs_no_centering(self, set_test_backend):
        report = check_dfm(singlet(be.inf, be.inf, 5.0), diameters={1: 15.0})
        assert len(report) == 0, str(report)


def report_clear(optic, index):
    """Return the clear diameter of a surface from a marginal ray."""
    optic.trace_generic(0.0, 0.0, 0.0, 1.0, 0.5876)
    return 2 * abs(float(be.to_numpy(optic.surfaces.y)[index].item()))


class TestFaces:
    def test_shallow_sag(self, set_test_backend):
        report = check_dfm(singlet(500.0, -60.0, 5.0), diameters={1: 15.0})
        finding = only(report, "shallow_sag")
        assert finding.value == pytest.approx(sphere_sag(500.0, 5.0), rel=1e-3)
        assert finding.surfaces == (1,)

    def test_close_to_a_hemisphere(self, set_test_backend):
        report = check_dfm(singlet(8.0, be.inf, 6.0), diameters={1: 12.0})
        finding = only(report, "radius_to_diameter")
        assert finding.value == pytest.approx(8.0 / 12.0)

    def test_radius_that_is_hard_to_measure(self, set_test_backend):
        optic = singlet(5000.0, -100.0, 6.0, epd=80.0)
        finding = only(check_dfm(optic, diameters={1: 85.0}), "radius")
        assert finding.requirement == "outside 3000 to 1e+04"

    def test_slope(self, set_test_backend):
        optic = singlet(6.0, be.inf, 4.0, epd=9.5)
        report = check_dfm(optic, "molded_glass", diameters={1: 9.8})
        finding = only(report, "slope")
        # the slope of a sphere is asin(r / R); a finite difference at the edge
        expected = math.degrees(math.asin(4.75 / 6.0))
        assert finding.value == pytest.approx(expected, abs=0.1)
        assert finding.level is Level.WARNING

    def test_clear_aperture_margin(self, set_test_backend):
        optic = singlet(100.0, -100.0, 8.0, epd=50.0)
        finding = only(check_dfm(optic, diameters={1: 52.2}), "clear_aperture_margin")
        # 5 % of 50 mm is more than 2 mm
        assert finding.value == pytest.approx(2.2, abs=1e-3)
        assert finding.requirement == ">= 2.5"

    def test_concave_radius_knows_the_side_of_the_glass(self, set_test_backend):
        rules = load_rules("diamond_turned")
        # hollow front of 0.9 mm; the bulging rear of 0.9 mm does not matter
        optic = singlet(-0.9, -0.9, 2.0, material="ZnSe", epd=0.6)
        report = check_dfm(optic, rules, diameters={1: 5.0})
        finding = only(report, "concave_radius")
        assert finding.surfaces == (1,)
        assert finding.value == pytest.approx(0.9, rel=1e-3)

    def test_face_that_ends_inside_its_aperture(self, set_test_backend):
        shape = Shape(singlet(5.0, be.inf, 6.0).surfaces[1].geometry, 6.0)
        assert not shape.is_defined


class TestAspheres:
    def test_departure_of_a_fourth_order_term(self, set_test_backend):
        # The best sphere takes the r² part out of a4 r⁴. With weight r the least
        # squares fit of c0 + c2 r² to r⁴ on 0..1 is r² - 1/6, so the departure
        # a4 (r⁴ - r² + 1/6) runs from -1/12 to 1/6: 1/4 of a4 h⁴.
        a4, h = 1e-6, 10.0
        optic = singlet(
            1e4,
            be.inf,
            8.0,
            surface_type="even_asphere",
            coefficients=[0.0, a4],
            epd=2 * h,
        )
        shape = Shape(optic.surfaces[1].geometry, h)
        assert shape.is_aspheric
        assert shape.departure == pytest.approx(1000 * a4 * h**4 / 4, rel=0.01)
        # its slope a4 (4 r³ - 2 r) is largest at the edge, 2 a4 h³
        assert shape.departure_slope == pytest.approx(1000 * 2 * a4 * h**3, rel=0.02)

    def test_a_sphere_is_not_an_asphere(self, set_test_backend):
        shape = Shape(singlet(20.0, be.inf, 8.0).surfaces[1].geometry, 15.0)
        assert not shape.is_aspheric
        assert shape.inflections == 0

    def test_a_shallow_conic_with_no_departure_is_a_sphere(self, set_test_backend):
        optic = singlet(500.0, -50.0, 5.0, conic=-1.0)
        assert not Shape(optic.surfaces[1].geometry, 5.0).is_aspheric

    def test_inflection(self, set_test_backend):
        # z = r² / 2R + a r⁴ with a < 0 turns at r = sqrt(-1 / (12 R a))
        optic = singlet(
            50.0,
            be.inf,
            6.0,
            conic=-1.0,
            surface_type="even_asphere",
            coefficients=[0.0, -1e-4],
            epd=14.0,
        )
        assert math.sqrt(1 / (12 * 50.0 * 1e-4)) < 7.0
        report = check_dfm(optic, diameters={1: 18.0})
        assert only(report, "asphere_inflections").value == 1
        assert Shape(optic.surfaces[1].geometry, 3.0).inflections == 0

    def test_r2_term(self, set_test_backend):
        optic = singlet(
            50.0,
            -50.0,
            5.0,
            surface_type="even_asphere",
            coefficients=[1e-3, 1e-5],
        )
        finding = only(check_dfm(optic, diameters={1: 15.0}), "asphere_r2_term")
        assert finding.value == pytest.approx(1e-3)

    def test_concave_asphere_and_the_polishing_wheel(self, set_test_backend):
        def level(radius):
            optic = singlet(radius, be.inf, 6.0, conic=-1.0, epd=12.0)
            report = check_dfm(optic, diameters={1: 16.0})
            found = [f.level for f in report if f.rule == "asphere_concave_radius"]
            return found[0] if found else None

        assert level(20.0) is None  # convex
        assert level(-9.0) is Level.ERROR
        assert level(-20.0) is Level.WARNING
        assert level(-36.0) is None

    def test_toroid_is_not_a_sphere(self, set_test_backend):
        optic = singlet(
            50.0,
            be.inf,
            5.0,
            surface_type="toroidal",
            radius_y=50.0,
            radius_x=80.0,
            toroidal_coeffs_poly_y=[0.0],
        )
        shape = Shape(optic.surfaces[1].geometry, 5.0)
        # half the difference in sag is above and half below the best sphere
        difference = abs(sphere_sag(50.0, 5.0) - sphere_sag(80.0, 5.0))
        assert shape.departure == pytest.approx(1000 * difference, rel=0.02)


class TestDiffractive:
    def test_zone_width(self, set_test_backend):
        # phase a r² has the local period 2 pi / (2 a r), here at r = 5 mm
        a = 30.0
        optic = system(
            {
                "surface_type": "standard",
                "thickness": 3.0,
                "material": "PMMA",
                "interaction_type": "phase",
                "phase_profile": RadialPhaseProfile([a]),
            },
            {"thickness": 20.0, "radius": -40.0, "material": AIR},
        )
        report = check_dfm(optic, "molded_plastic", diameters={1: 12.0})
        finding = only(report, "zone_width")
        assert finding.value == pytest.approx(1000 * math.pi / (a * 5.0), rel=0.01)
        assert finding.level is Level.WARNING

    def test_grating_period(self, set_test_backend):
        optic = system(
            {
                "surface_type": "grating",
                "interaction_type": "diffractive",
                "thickness": 3.0,
                "material": "PMMA",
                "grating_order": 1,
                "grating_period": 8.0,
                "groove_orientation_angle": 0.0,
            },
            {"thickness": 20.0, "radius": -40.0, "material": AIR},
        )
        report = check_dfm(optic, "molded_plastic", diameters={1: 12.0})
        finding = only(report, "zone_width")
        assert finding.value == pytest.approx(8.0)
        assert finding.level is Level.ERROR


class TestMaterials:
    def test_glass_that_stains_and_expands(self, set_test_backend):
        optic = singlet(60.0, -60.0, 5.0, material=Material("S-FPL53"))
        report = check_dfm(optic, diameters={1: 15.0})
        assert only(report, "acid_class").value == pytest.approx(52.3)
        assert only(report, "thermal_expansion").value == pytest.approx(14.5)

    def test_model_glass_is_reported_as_not_checked(self, set_test_backend):
        optic = singlet(60.0, -60.0, 5.0, material=IdealMaterial(1.5), epd=20.0)
        report = check_dfm(optic, diameters={1: 25.0})
        assert len(report) == 0
        skipped = {entry.rule for entry in report.not_checked}
        assert {"stain_class", "acid_class", "thermal_expansion"} <= skipped

    @pytest.mark.parametrize(
        ("material", "expected"),
        [
            ("N-BK7", "polished_glass"),
            ("PMMA", "molded_plastic"),
            ("Ge", "diamond_turned"),
            ("ZnSe", "diamond_turned"),
        ],
    )
    def test_process_follows_the_material(self, set_test_backend, material, expected):
        optic = singlet(60.0, -60.0, 5.0, material=material)
        if material in ("Ge", "ZnSe"):
            optic.wavelengths.wavelengths.clear()
            optic.wavelengths.add(4.0, is_primary=True)
        assert check_dfm(optic).parts[0].rule_set == expected

    def test_material_without_an_index_in_the_visible(self, set_test_backend):
        infrared = DataMaterial.from_samples([8.0, 12.0], [2.41, 2.40])
        optic = singlet(60.0, -60.0, 5.0, material=infrared)
        optic.wavelengths.wavelengths.clear()
        optic.wavelengths.add(10.0, is_primary=True)
        report = check_dfm(optic)
        assert ("coating_index_groups", "a material has no index at 0.5876 µm") in {
            (entry.rule, entry.reason) for entry in report.not_checked
        }

    def test_wrong_material_for_the_process(self, set_test_backend):
        report = check_dfm(singlet(60.0, -60.0, 5.0), "molded_plastic")
        assert only(report, "material_class").level is Level.ERROR


class TestCement:
    def doublet(self, first, second):
        return system(
            {"radius": 60.0, "thickness": 6.0, "material": first},
            {"radius": -45.0, "thickness": 3.0, "material": second},
            {"radius": -150.0, "thickness": 90.0, "material": AIR},
            epd=20.0,
        )

    def test_thermal_strain(self, set_test_backend):
        optic = self.doublet(Material("S-FPL53"), "N-BK7")
        finding = only(check_dfm(optic), "cement_thermal_strain")
        assert finding.value == pytest.approx((14.5 - 7.1) * 65.0)
        assert finding.surfaces == (2,)

    def test_matched_pair(self, set_test_backend):
        report = check_dfm(self.doublet("N-BK7", "N-SF5"))
        assert "cement_thermal_strain" not in rules_of(report)
        assert "air_gap" not in rules_of(report)


class TestSystems:
    def test_bulging_faces_do_not_collide(self, set_test_backend):
        optic = system(
            {"radius": be.inf, "thickness": 5.0, "material": "N-BK7"},
            {"radius": -30.0, "thickness": 0.5, "material": AIR},
            {"radius": 30.0, "thickness": 5.0, "material": "N-BK7"},
            {"radius": be.inf, "thickness": 50.0, "material": AIR},
        )
        # convex towards each other: they only come apart towards the edge
        assert "air_gap" not in rules_of(check_dfm(optic))

    def test_hollow_faces_that_collide(self, set_test_backend):
        optic = system(
            {"radius": be.inf, "thickness": 5.0, "material": "N-BK7"},
            {"radius": 30.0, "thickness": 0.5, "material": AIR},
            {"radius": -30.0, "thickness": 5.0, "material": "N-BK7"},
            {"radius": be.inf, "thickness": 50.0, "material": AIR},
        )
        finding = only(check_dfm(optic), "air_gap")
        # both reach towards each other, up to the edge of the smaller beam
        r = min(report_clear(optic, 2), report_clear(optic, 3)) / 2
        assert finding.value == pytest.approx(0.5 - 2 * sphere_sag(30.0, r), abs=1e-4)
        assert finding.level is Level.ERROR

    def test_hollow_and_flat_face_collide(self, set_test_backend):
        optic = system(
            {"radius": be.inf, "thickness": 5.0, "material": "N-BK7"},
            {"radius": be.inf, "thickness": 0.1, "material": AIR},
            {"radius": -30.0, "thickness": 5.0, "material": "N-BK7"},
            {"radius": be.inf, "thickness": 50.0, "material": AIR},
        )
        finding = only(check_dfm(optic), "air_gap")
        assert finding.level is Level.ERROR
        # a -30 mm face bends back towards the flat one: 0.1 mm minus its sag
        # at the edge of the 10 mm beam
        assert finding.value == pytest.approx(0.1 + sphere_sag(-30.0, 5.0), abs=2e-3)

    def test_zoom_uses_the_largest_beam(self, set_test_backend):
        zoom = MultiConfiguration(singlet(60.0, -60.0, 5.0, epd=10.0))
        zoom.add_configuration()
        zoom.configurations[1].set_aperture("EPD", 20.0)
        report = check_dfm(zoom)
        assert report.parts[0].clear_aperture == pytest.approx(20.0, abs=1e-3)

    def test_mirrors(self, set_test_backend):
        report = check_dfm(HubbleTelescope())
        assert [p.surfaces for p in report.parts] == [(2,), (3,)]
        assert only(report, "diameter", surfaces=(2,)).level is Level.ERROR
        assert "edge_thickness" not in rules_of(report)

    def test_marker_inside_the_glass_is_not_a_joint(self, set_test_backend):
        optic = system(
            {"radius": 60.0, "thickness": 2.0, "material": "N-BK7"},
            {"radius": be.inf, "thickness": 3.0, "material": "N-BK7"},
            {"radius": -60.0, "thickness": 50.0, "material": AIR},
        )
        parts = check_dfm(optic).parts
        assert [p.surfaces for p in parts] == [(1, 3)]

    def test_mirror_on_the_back_of_a_lens_is_one_part(self, set_test_backend):
        optic = system(
            {"radius": -100.0, "thickness": 6.0, "material": "N-BK7"},
            {"radius": -150.0, "thickness": -6.0, "material": "mirror"},
            {"radius": -100.0, "thickness": -80.0, "material": AIR},
        )
        parts = check_dfm(optic).parts
        assert [p.surfaces for p in parts] == [(1, 2)]

    def test_wedge_is_not_measured_as_a_lens(self, set_test_backend):
        optic = singlet(be.inf, be.inf, 5.0)
        optic.surfaces[2].geometry.cs.rx = be.array(0.1)
        report = check_dfm(optic)
        assert "edge_thickness" not in rules_of(report)
        assert any("prism or wedge" in entry.reason for entry in report.not_checked)

    def test_coating_is_reported_as_not_checked(self, set_test_backend):
        optic = singlet(60.0, -60.0, 5.0, coating=SimpleCoating(0.98, 0.02))
        report = check_dfm(optic)
        assert ("coating", "surface 1") in {
            (entry.rule, entry.where) for entry in report.not_checked
        }

    def test_nothing_to_trace(self, set_test_backend):
        with pytest.raises(ValueError, match="no surface between"):
            check_dfm(Optic())


class TestDiameters:
    def lens(self):
        optic = singlet(60.0, -60.0, 5.0, epd=20.0)
        optic.surfaces[2].aperture = RadialAperture(r_max=11.5)
        return optic

    def test_aperture_as_edge(self, set_test_backend):
        part = check_dfm(self.lens()).parts[0]
        assert part.diameter == pytest.approx(23.0)
        assert part.diameter_from == "physical aperture"

    def test_aperture_as_clear_aperture(self, set_test_backend):
        part = check_dfm(self.lens(), apertures_are_edges=False).parts[0]
        assert part.diameter == pytest.approx(25.0)

    def test_wrong_surface(self, set_test_backend):
        with pytest.raises(ValueError, match="parts start at surfaces"):
            check_dfm(self.lens(), diameters={2: 25.0})


class TestTolerances:
    def report(self, *tolerances):
        optic = singlet(60.0, -60.0, 5.0, epd=20.0)
        tolerancing = Tolerancing(optic)
        for kind, limit, arguments in tolerances:
            tolerancing.add_tolerance(kind, limit, **arguments)
        return check_dfm(optic, diameters={1: 25.0}, tolerancing=tolerancing)

    @pytest.mark.parametrize(
        ("kind", "limit", "arguments", "rule", "value", "level"),
        [
            # 0.03 mm of 60 mm is 0.05 %
            ("radius", 0.03, {}, "tolerance_radius", 0.05, Level.WARNING),
            ("radius", 0.006, {}, "tolerance_radius", 0.01, Level.ERROR),
            ("thickness", 0.02, {}, "tolerance_thickness", 0.02, Level.WARNING),
            ("fringes", 0.5, {}, "tolerance_power", 0.5, Level.ERROR),
            ("irregularity", 0.2, {}, "tolerance_irregularity", 0.2, Level.WARNING),
            ("index", 0.0002, {}, "tolerance_index", 0.0002, Level.WARNING),
            # 25 mm times tan(0.01°)
            (
                "surface_tilt",
                0.01,
                {"axis": "x"},
                "tolerance_wedge",
                25 * math.tan(math.radians(0.01)),
                Level.ERROR,
            ),
        ],
    )
    def test_tight_tolerance(
        self, set_test_backend, kind, limit, arguments, rule, value, level
    ):
        arguments = {"surface_number": 1, **arguments}
        finding = only(self.report((kind, limit, arguments)), rule)
        assert finding.value == pytest.approx(value, rel=1e-4)
        assert finding.level is level

    def test_loose_tolerances(self, set_test_backend):
        on_front = {"surface_number": 1}
        report = self.report(("radius", 0.2, on_front), ("thickness", 0.1, on_front))
        assert len(report) == 0, str(report)

    def test_air_spaces_and_positions_belong_to_the_mount(self, set_test_backend):
        report = self.report(
            ("thickness", 0.0001, {"surface_number": 2}),
            ("element_decenter", 0.0001, {"first": 1, "last": 2, "axis": "x"}),
        )
        assert len(report) == 0
        assert [entry.reason for entry in report.not_checked] == [
            "position in the mount, or no published limit"
        ]

    def test_perturbation(self, set_test_backend):
        optic = singlet(60.0, -60.0, 5.0, epd=20.0)
        tolerancing = Tolerancing(optic)
        tolerancing.add_perturbation("radius", ScalarSampler(61.0), surface_number=1)
        report = check_dfm(optic, diameters={1: 25.0}, tolerancing=tolerancing)
        assert report.not_checked[0].reason == "a perturbation has no limits"


class TestReport:
    def test_to_dict_is_plain(self, set_test_backend):
        report = check_dfm(CookeTriplet())
        data = json.loads(json.dumps(report.to_dict()))
        assert data["ok"] is True
        assert len(data["findings"]) == len(report)
        assert all(entry["source"] for entry in data["findings"])

    def test_text(self, set_test_backend):
        text = str(check_dfm(CookeTriplet()))
        assert text.startswith("Manufacturability: ")
        assert "[Optimax Systems]" in text
        assert "Not checked:" in text


class TestRuleFiles:
    @pytest.mark.parametrize("name", [*available_rule_sets(), "geometry"])
    def test_built_in_files(self, name):
        rules = load_rules(name)
        assert set(rules.rules) <= set(available_rules())
        assert rules.name == name
        for bounds in rules.rules.values():
            assert all(bound.source.organization for bound in bounds)
        used = {b.source for bounds in rules.rules.values() for b in bounds}
        assert set(rules.sources.values()) == used

    def test_every_rule_is_in_a_file(self):
        names = [*available_rule_sets(), "geometry"]
        used = {rule for name in names for rule in load_rules(name).rules}
        assert used == set(available_rules())

    def test_own_file_extends_a_built_in_one(self, set_test_backend, tmp_path):
        path = rule_file(
            tmp_path,
            "center_thickness: {prefer: {min: 8.0, source: shop}}\n  shallow_sag:",
            "extends: polished_glass\n",
        )
        rules = load_rules(path)
        assert "shallow_sag" not in rules.rules
        assert "aspect_ratio" in rules.rules
        optic = singlet(500.0, -60.0, 5.0)
        report = check_dfm(optic, {1: path})
        assert only(report, "center_thickness").source.organization == "Shop"
        assert "shallow_sag" not in rules_of(report)

    @pytest.mark.parametrize(
        ("rules", "message"),
        [
            ("diameter: {prefer: {min: 1.0, source: other}}", "one of the sources"),
            ("diameter: {prefer: {least: 1.0, source: shop}}", "unknown keys: least"),
            ("diameter: {maybe: {min: 1.0, source: shop}}", "one or more of"),
            ("diameter: {prefer: {source: shop}}", "without a bound"),
        ],
    )
    def test_mistakes_in_a_file(self, tmp_path, rules, message):
        with pytest.raises(ValueError, match=message):
            load_rules(rule_file(tmp_path, rules))

    def test_unknown_rule(self, set_test_backend, tmp_path):
        path = rule_file(tmp_path, "diametre: {prefer: {min: 1.0, source: shop}}")
        with pytest.raises(ValueError, match="unknown rules: diametre"):
            check_dfm(CookeTriplet(), path)

    def test_unknown_name(self):
        with pytest.raises(ValueError, match="polished_glass"):
            load_rules("polished_glas")


def test_shape_works_on_values_of_either_backend(set_test_backend):
    shape = Shape(CookeTriplet().surfaces[1].geometry, 5.0)
    assert isinstance(shape.z, np.ndarray)
