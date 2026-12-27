"""Structural unit tests for sequential_to_nonsequential converter.

Kramer Harrison, 2026
"""

from __future__ import annotations

import numpy as np
import pytest

import optiland.backend as be
from optiland.nonsequential.convert import (
    ConversionError,
    ConversionReport,
    sequential_to_nonsequential,
)

# ---------------------------------------------------------------------------
# Helpers — build sequential optics
# ---------------------------------------------------------------------------


def _singlet_optic():
    """Build a simple BK7 singlet with one angle field."""
    from optiland.optic import Optic

    optic = Optic()
    optic.add_surface(index=0, thickness=float("inf"))
    optic.add_surface(
        index=1, radius=50.0, thickness=5.0, material="N-BK7", is_stop=True
    )
    optic.add_surface(index=2, radius=-50.0, thickness=50.0)
    optic.add_surface(index=3)
    optic.set_aperture(aperture_type="EPD", value=10.0)
    optic.set_field_type(field_type="angle")
    optic.add_field(y=0.0)
    optic.add_wavelength(value=0.55, is_primary=True)
    return optic


def _doublet_optic():
    """Build a simple cemented doublet."""
    from optiland.optic import Optic

    optic = Optic()
    optic.add_surface(index=0, thickness=float("inf"))
    optic.add_surface(
        index=1, radius=60.0, thickness=6.0, material="N-BK7", is_stop=True
    )
    optic.add_surface(index=2, radius=-30.0, thickness=2.0, material="N-F2")
    optic.add_surface(index=3, radius=-80.0, thickness=50.0)
    optic.add_surface(index=4)
    optic.set_aperture(aperture_type="EPD", value=10.0)
    optic.set_field_type(field_type="angle")
    optic.add_field(y=0.0)
    optic.add_wavelength(value=0.55, is_primary=True)
    return optic


def _multi_field_optic():
    """Build a singlet with three angle fields."""
    from optiland.optic import Optic

    optic = Optic()
    optic.add_surface(index=0, thickness=float("inf"))
    optic.add_surface(
        index=1, radius=50.0, thickness=5.0, material="N-BK7", is_stop=True
    )
    optic.add_surface(index=2, radius=-50.0, thickness=50.0)
    optic.add_surface(index=3)
    optic.set_aperture(aperture_type="EPD", value=10.0)
    optic.set_field_type(field_type="angle")
    optic.add_field(y=0.0)
    optic.add_field(y=5.0)
    optic.add_field(y=10.0)
    optic.add_wavelength(value=0.55, is_primary=True)
    return optic


# ---------------------------------------------------------------------------
# Converter import / type tests
# ---------------------------------------------------------------------------


def test_singlet_scene_structure():
    """Converting a singlet should yield: 1 compound, 1 source, 1 detector."""
    from optiland.nonsequential.components.lens import Lens
    from optiland.nonsequential.detectors.irradiance import IrradianceDetector
    from optiland.nonsequential.scene import NSQScene

    optic = _singlet_optic()
    with pytest.warns(UserWarning, match="Fresnel"):
        scene = sequential_to_nonsequential(optic)

    assert isinstance(scene, NSQScene)
    compounds = scene.component_registry.compounds
    assert len(compounds) == 1
    assert isinstance(compounds[0], Lens)
    assert len(scene.sources) == 1
    assert len(scene.detectors) == 1
    assert isinstance(scene.detectors[0], IrradianceDetector)


def test_doublet_scene_structure():
    """Converting a doublet should yield a Doublet compound component."""
    from optiland.nonsequential.components.doublet import Doublet

    optic = _doublet_optic()
    with pytest.warns(UserWarning, match="Fresnel"):
        scene = sequential_to_nonsequential(optic)

    compounds = scene.component_registry.compounds
    assert len(compounds) == 1
    assert isinstance(compounds[0], Doublet)


def test_multi_field_sources():
    """Three angle fields should produce three CollimatedSource objects."""
    from optiland.nonsequential.sources.collimated import CollimatedSource

    optic = _multi_field_optic()
    with pytest.warns(UserWarning, match="Fresnel"):
        scene = sequential_to_nonsequential(optic)

    assert len(scene.sources) == 3
    for src in scene.sources:
        assert isinstance(src, CollimatedSource)


def test_angle_field_creates_collimated_source():
    """An angle-field optic must produce CollimatedSource objects."""
    from optiland.nonsequential.sources.collimated import CollimatedSource

    optic = _singlet_optic()
    with pytest.warns(UserWarning, match="Fresnel"):
        scene = sequential_to_nonsequential(optic)

    assert isinstance(scene.sources[0], CollimatedSource)


def test_height_field_creates_point_source():
    """An object-height-field optic must produce PointSource objects."""
    from optiland.nonsequential.sources.point import PointSource
    from optiland.optic import Optic

    optic = Optic()
    optic.add_surface(index=0, thickness=100.0)
    optic.add_surface(
        index=1, radius=50.0, thickness=5.0, material="N-BK7", is_stop=True
    )
    optic.add_surface(index=2, radius=-50.0, thickness=50.0)
    optic.add_surface(index=3)
    optic.set_aperture(aperture_type="EPD", value=10.0)
    optic.set_field_type(field_type="object_height")
    optic.add_field(y=0.0)
    optic.add_wavelength(value=0.55, is_primary=True)

    with pytest.warns(UserWarning, match="Fresnel"):
        scene = sequential_to_nonsequential(optic)

    assert isinstance(scene.sources[0], PointSource)


def _thin_lens_at_2f(height):
    """A thin lens of focal length 100 mm imaging one point at -1x."""
    from optiland.materials import Material
    from optiland.optic import Optic

    index = be.to_numpy(Material("N-BK7").n(0.55)).item()
    optic = Optic()
    optic.add_surface(index=0, thickness=200.0)
    optic.add_surface(
        index=1,
        radius=100.0 * (index - 1.0),
        thickness=0.5,
        material="N-BK7",
        is_stop=True,
    )
    optic.add_surface(index=2, thickness=200.0)
    optic.add_surface(index=3)
    optic.set_aperture(aperture_type="EPD", value=4.0)
    optic.set_field_type(field_type="object_height")
    optic.add_field(x=height[0], y=height[1])
    optic.add_wavelength(value=0.55, is_primary=True)
    return optic


@pytest.mark.parametrize("height", [(0.0, 0.0), (5.0, 0.0), (0.0, 5.0), (30.0, 40.0)])
def test_point_source_sits_at_the_object_and_aims_at_the_pupil(
    set_test_backend, height
):
    """The source of an object height is at that (x, y), aimed at the stop."""
    with pytest.warns(UserWarning, match="Fresnel"):
        scene = sequential_to_nonsequential(_thin_lens_at_2f(height))
    cs = scene.sources[0].cs
    position, axis = (
        [be.to_numpy(v).item() for v in vector] for vector in cs.frame_in_gcs
    )
    assert position == pytest.approx([*height, -200.0])
    # From the object point to the stop at the origin.
    distance = np.hypot(np.hypot(*height), 200.0)
    expected = [-height[0] / distance, -height[1] / distance, 200.0 / distance]
    assert axis == pytest.approx(expected, abs=1e-9)


def test_telecentric_point_source_stays_parallel_to_the_axis():
    """In object-space telecentric systems every chief ray is along z."""
    optic = _thin_lens_at_2f((3.0, 4.0))
    optic.fields.set_telecentric(True)
    with pytest.warns(UserWarning, match="Fresnel"):
        scene = sequential_to_nonsequential(optic, half_angle_deg=0.5)
    cs = scene.sources[0].cs
    assert [float(v) for v in (cs.x, cs.y, cs.rx, cs.ry)] == [3.0, 4.0, 0.0, 0.0]


@pytest.mark.parametrize("height", [(5.0, 0.0), (0.0, 5.0), (3.0, 4.0)])
def test_image_of_object_height_is_inverted_in_x_and_y(set_test_backend, height):
    """A thin lens at 2f images the point (x, y) to (-x, -y)."""
    with pytest.warns(UserWarning, match="Fresnel"):
        scene = sequential_to_nonsequential(
            _thin_lens_at_2f(height), detector_width=20.0, detector_pixels=(101, 101)
        )
    irradiance = scene.trace(num_rays=5000, seed=1).detectors["D1"]
    weights = be.to_numpy(irradiance.irradiance)
    xx, yy = np.meshgrid(irradiance.x_coords, irradiance.y_coords)
    centroid = [(v * weights).sum() / weights.sum() for v in (xx, yy)]
    assert centroid == pytest.approx([-height[0], -height[1]], abs=0.15)
    # The cone fills the stop, so only Fresnel losses keep light off the image.
    assert irradiance.total_flux > 0.85


def _use_angle_field(optic, x_deg, y_deg):
    """Replace the fields of ``optic`` by one angle field."""
    optic.fields.fields.clear()
    optic.fields.set_type("angle")
    optic.fields.add(x=x_deg, y=y_deg)
    return optic


@pytest.mark.parametrize("angles", [(0.0, 0.0), (0.0, 3.0), (-2.0, 0.0), (2.0, 3.0)])
def test_angle_field_with_finite_object_is_a_point_source(set_test_backend, angles):
    """The source is where the chief ray of that angle leaves the object plane.

    The stop is the first surface, at the origin, so an angle ``a`` belongs to the
    height ``-200 tan(a)`` in the object plane at z = -200 mm.
    """
    from optiland.nonsequential.sources.point import PointSource

    optic = _use_angle_field(_thin_lens_at_2f((0.0, 0.0)), *angles)
    with pytest.warns(UserWarning, match="Fresnel"):
        scene = sequential_to_nonsequential(optic)
    source = scene.sources[0]
    assert isinstance(source, PointSource)
    position, axis = (
        [be.to_numpy(v).item() for v in vector] for vector in source.cs.frame_in_gcs
    )
    slopes = np.tan(np.radians(angles))
    assert position == pytest.approx([*(-200.0 * slopes), -200.0])
    expected = np.array([*slopes, 1.0]) / np.sqrt(1.0 + np.sum(slopes**2))
    assert axis == pytest.approx(expected, abs=1e-9)


def test_angle_field_with_finite_object_is_imaged_to_a_point(set_test_backend):
    """A thin lens at 2f images the object point at -1x, in focus."""
    optic = _use_angle_field(_thin_lens_at_2f((0.0, 0.0)), 1.0, 2.0)
    with pytest.warns(UserWarning, match="Fresnel"):
        scene = sequential_to_nonsequential(
            optic, detector_width=20.0, detector_pixels=(101, 101)
        )
    irradiance = scene.trace(num_rays=5000, seed=1).detectors["D1"]
    weights = be.to_numpy(irradiance.irradiance)
    centroid, spread = [], []
    for v in np.meshgrid(irradiance.x_coords, irradiance.y_coords):
        centroid.append((v * weights).sum() / weights.sum())
        spread.append(
            np.sqrt(((v - centroid[-1]) ** 2 * weights).sum() / weights.sum())
        )
    expected = 200.0 * np.tan(np.radians([1.0, 2.0]))
    assert centroid == pytest.approx(list(expected), abs=0.15)
    # Collimated light would cover the 4 mm pupil here: 1 mm rms in x and y.
    assert max(spread) < 0.3


def test_angle_field_with_a_telecentric_object_is_refused():
    """There is no chief-ray angle to place the object point with."""
    optic = _use_angle_field(_thin_lens_at_2f((0.0, 0.0)), 0.0, 2.0)
    optic.fields.set_telecentric(True)
    with pytest.raises(ConversionError, match="telecentric"):
        sequential_to_nonsequential(optic, half_angle_deg=0.5)


def test_angle_field_with_finite_object_and_tilted_mirror_still_converts():
    """The paraxial pupil only seeds the source, as in the sequential trace."""
    from optiland.optic import Optic
    from optiland.paraxial_path import ParaxialDomainWarning

    optic = Optic()
    optic.surfaces.add(index=0, thickness=100.0)
    optic.surfaces.add(
        index=1, radius=-100.0, rx=0.2, material="mirror", is_stop=True, thickness=0
    )
    optic.surfaces.add(index=2, z=-50.0)
    optic.set_aperture("EPD", 4.0)
    optic.fields.set_type("angle")
    optic.fields.add(y=1.0)
    optic.wavelengths.add(0.55, is_primary=True)
    with pytest.warns(ParaxialDomainWarning):
        scene = sequential_to_nonsequential(optic)
    y = be.to_numpy(scene.sources[0].cs.y).item()
    assert y == pytest.approx(-100.0 * np.tan(np.radians(1.0)))


def test_beam_diameter_override():
    """Passing beam_diameter=5.0 must set aperture_radius = 2.5 on CollimatedSource."""
    optic = _singlet_optic()
    with pytest.warns(UserWarning, match="Fresnel"):
        scene = sequential_to_nonsequential(optic, beam_diameter=5.0)

    src = scene.sources[0]
    assert abs(src.aperture_radius - 2.5) < 1e-9


def test_detector_at_image_plane():
    """Detector CS z-coordinate must match the image surface z-position."""
    from optiland.nonsequential.convert import _surface_z

    optic = _singlet_optic()
    with pytest.warns(UserWarning, match="Fresnel"):
        scene = sequential_to_nonsequential(optic)

    img_surf = optic.image_surface
    expected_z = _surface_z(img_surf)

    det = scene.detectors[0]
    det_z = float(det.cs.z)
    assert abs(det_z - expected_z) < 1e-6


def test_material_name_preserved():
    """LensConfig material must equal 'N-BK7' after converting an N-BK7 singlet."""
    optic = _singlet_optic()
    with pytest.warns(UserWarning, match="Fresnel"):
        scene = sequential_to_nonsequential(optic)

    compound = scene.component_registry.compounds[0]
    # LensConfig is stored as _config on the compound
    assert compound._config.material == "N-BK7"


def test_unsupported_geometry_raises():
    """A surface with an unsupported geometry must raise ConversionError."""
    from optiland.optic import Optic

    optic = Optic()
    optic.add_surface(index=0, thickness=float("inf"))
    optic.add_surface(
        index=1,
        radius=50.0,
        thickness=5.0,
        material="N-BK7",
        is_stop=True,
        surface_type="even_asphere",
    )
    optic.add_surface(index=2, radius=-50.0, thickness=50.0)
    optic.add_surface(index=3)
    optic.set_aperture(aperture_type="EPD", value=10.0)
    optic.set_field_type(field_type="angle")
    optic.add_field(y=0.0)
    optic.add_wavelength(value=0.55, is_primary=True)

    # EvenAsphere is in the unsupported set — it may or may not be supported
    # depending on implementation; test that *if* unsupported it raises.
    # We test with a known-unsupported type by patching geometry name.
    from unittest.mock import MagicMock

    from optiland.nonsequential.convert import _check_geometry

    surf = MagicMock()
    surf.geometry = MagicMock()
    type(surf.geometry).__name__ = "CoordinateBreak"

    with pytest.raises(ConversionError, match="CoordinateBreak"):
        _check_geometry(surf, index=1)


def test_fresnel_warning_issued():
    """sequential_to_nonsequential must emit a UserWarning about Fresnel."""
    optic = _singlet_optic()
    with pytest.warns(UserWarning, match="Fresnel"):
        sequential_to_nonsequential(optic)


def test_has_polarization_no_deprecation_warning():
    """_has_polarization_surfaces must not trigger a DeprecationWarning.

    Previously the function used the deprecated ``surf.coating`` property.
    It must now use ``surf.interaction_model.coating`` exclusively.
    """
    import warnings

    from optiland.nonsequential.convert import _has_polarization_surfaces

    optic = _singlet_optic()
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        # Must not raise DeprecationWarning
        result = _has_polarization_surfaces(optic)
    assert result is False  # plain singlet has no polarization coatings


# ---------------------------------------------------------------------------
# ConversionReport
# ---------------------------------------------------------------------------


def test_conversion_report_attached_to_scene():
    optic = _singlet_optic()
    with pytest.warns(UserWarning, match="Fresnel"):
        scene = sequential_to_nonsequential(optic)

    assert isinstance(scene.conversion_report, ConversionReport)


def test_uncoated_surfaces_reported_for_plain_optic():
    """A plain (uncoated) singlet's surfaces must show up as uncoated."""
    optic = _singlet_optic()
    with pytest.warns(UserWarning, match="Fresnel"):
        scene = sequential_to_nonsequential(optic)

    report = scene.conversion_report
    assert "L1.front" in report.uncoated_surfaces
    assert "L1.back" in report.uncoated_surfaces
    assert report.coated_surfaces == []


def test_coated_surface_carried_over():
    """An AR-coated sequential surface's coating must reach SurfaceConfig."""
    from optiland.coatings import SimpleCoating
    from optiland.optic import Optic

    optic = Optic()
    optic.add_surface(index=0, thickness=float("inf"))
    optic.add_surface(
        index=1,
        radius=50.0,
        thickness=5.0,
        material="N-BK7",
        is_stop=True,
        coating=SimpleCoating(reflectance=0.005, transmittance=0.995),
    )
    optic.add_surface(index=2, radius=-50.0, thickness=50.0)
    optic.add_surface(index=3)
    optic.set_aperture(aperture_type="EPD", value=10.0)
    optic.set_field_type(field_type="angle")
    optic.add_field(y=0.0)
    optic.add_wavelength(value=0.55, is_primary=True)

    with pytest.warns(UserWarning, match="Fresnel"):
        scene = sequential_to_nonsequential(optic)

    report = scene.conversion_report
    assert report.coated_surfaces == ["L1.front"]
    assert "L1.back" in report.uncoated_surfaces

    compound = scene.component_registry.compounds[0]
    front_cfg = compound._config.front
    assert front_cfg is not None
    assert front_cfg.coating.reflectance == pytest.approx(0.005)
    assert compound._config.back is None


def test_estimated_apertures_reported_when_not_set_explicitly():
    """Neither aperture nor semi_aperture is set on this optic's surfaces,
    so both lens faces must be flagged as estimated.
    """
    optic = _singlet_optic()
    with pytest.warns(UserWarning, match="Fresnel"):
        scene = sequential_to_nonsequential(optic)

    report = scene.conversion_report
    assert "L1.front" in report.estimated_apertures
    assert "L1.back" in report.estimated_apertures


def test_mirror_reflectance_defaulted_reported():
    from optiland.optic import Optic

    optic = Optic()
    optic.add_surface(index=0, thickness=float("inf"))
    optic.add_surface(
        index=1,
        radius=-100.0,
        thickness=-50.0,
        is_stop=True,
        material="mirror",
    )
    optic.add_surface(index=2)
    optic.set_aperture(aperture_type="EPD", value=10.0)
    optic.set_field_type(field_type="angle")
    optic.add_field(y=0.0)
    optic.add_wavelength(value=0.55, is_primary=True)

    with pytest.warns(UserWarning, match="perfect reflector"):
        scene = sequential_to_nonsequential(optic)

    report = scene.conversion_report
    assert "M1" in report.mirror_reflectance_defaulted


def test_report_summary_lists_everything():
    optic = _singlet_optic()
    with pytest.warns(UserWarning, match="Fresnel"):
        scene = sequential_to_nonsequential(optic)

    summary = scene.conversion_report.summary()
    assert "L1.front" in summary
    assert "L1.back" in summary


def test_report_summary_clean_when_nothing_dropped():
    report = ConversionReport()
    assert "fully faithful" in report.summary()


def test_fresnel_warning_mentions_uncoated_count():
    optic = _singlet_optic()
    with pytest.warns(UserWarning, match=r"2 refractive surface\(s\)"):
        sequential_to_nonsequential(optic)


def test_image_height_field_raises():
    """Fields of type 'paraxial_image_height' must raise ConversionError."""
    from optiland.optic import Optic

    optic = Optic()
    optic.add_surface(index=0, thickness=float("inf"))
    optic.add_surface(
        index=1, radius=50.0, thickness=5.0, material="N-BK7", is_stop=True
    )
    optic.add_surface(index=2, radius=-50.0, thickness=50.0)
    optic.add_surface(index=3)
    optic.set_aperture(aperture_type="EPD", value=10.0)
    optic.set_field_type(field_type="paraxial_image_height")
    optic.add_field(y=0.0)
    optic.add_wavelength(value=0.55, is_primary=True)

    with pytest.raises(ConversionError, match="paraxial_image_height"):
        sequential_to_nonsequential(optic)
