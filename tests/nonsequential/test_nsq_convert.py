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
from optiland.nonsequential.rng import NSQRng
from optiland.samples.objectives import CookeTriplet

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


def _beam_in_plane(source, z):
    """Trace a source's rays to the plane ``z``: positions and slopes in x, y."""
    rays = source.generate(np.arange(4000), NSQRng(1))
    slopes = np.stack([rays.L / rays.N, rays.M / rays.N])
    return np.stack([rays.x, rays.y]) + (z - rays.z) * slopes, slopes, rays.z


@pytest.mark.parametrize("angle", [(0.0, 0.0), (0.0, 20.0), (14.0, 0.0), (15.0, -10.0)])
def test_beam_of_angle_field_fills_the_entrance_pupil(set_test_backend, angle):
    """The beam is centred on the pupil and travels along the chief ray."""
    optic = CookeTriplet()  # entrance pupil 11.51 mm behind the first surface
    optic.fields.fields.clear()
    optic.add_field(x=angle[0], y=angle[1])
    with pytest.warns(UserWarning, match="Fresnel"):
        scene = sequential_to_nonsequential(optic)

    pupil_z = be.to_numpy(optic.paraxial.EPL()).item()
    assert pupil_z == pytest.approx(11.512, abs=1e-2)
    at_pupil, slopes, launch_z = _beam_in_plane(scene.sources[0], pupil_z)
    slope = np.tan(np.radians(angle))
    assert slopes.mean(axis=1) == pytest.approx(slope, abs=1e-9)
    # Pupil radius 5 mm: the centroid of 4000 rays is good to about 0.04 mm.
    assert at_pupil.mean(axis=1) == pytest.approx([0.0, 0.0], abs=0.15)

    at_vertex, _, _ = _beam_in_plane(scene.sources[0], 0.0)
    assert at_vertex.mean(axis=1) == pytest.approx(-pupil_z * slope, abs=0.15)
    assert launch_z.max() < 0.0  # in front of the lens


def test_beam_starts_in_front_of_a_shifted_first_surface():
    """The launch plane follows the first surface; the origin means nothing."""
    from optiland.optic import Optic

    optic = Optic()
    optic.add_surface(index=0, z=-float("inf"))
    optic.add_surface(index=1, z=-70.0, radius=50.0, material="N-BK7", is_stop=True)
    optic.add_surface(index=2, z=-65.0, radius=-50.0)
    optic.add_surface(index=3, z=-20.0)
    optic.set_aperture(aperture_type="EPD", value=10.0)
    optic.set_field_type(field_type="angle")
    optic.add_field(y=0.0)
    optic.add_wavelength(value=0.55, is_primary=True)
    with pytest.warns(UserWarning, match="Fresnel"):
        scene = sequential_to_nonsequential(optic)
    assert float(scene.sources[0].cs.z) == pytest.approx(-80.0)


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_system_outside_the_paraxial_domain_still_converts():
    """A tilted powered mirror before the stop has only an approximate pupil."""
    from optiland.optic import Optic

    optic = Optic()
    optic.surfaces.add(index=0, thickness=float("inf"))
    optic.surfaces.add(index=1, z=20.0, rx=-0.5, radius=-400.0, material="mirror")
    optic.surfaces.add(index=2, z=-5.0, y=-40.0, material="mirror", is_stop=True)
    optic.surfaces.add(index=3, z=60.0, y=-80.0)
    optic.set_aperture("EPD", 10.0)
    optic.fields.set_type("angle")
    optic.fields.add(y=0.0)
    optic.wavelengths.add(0.55, is_primary=True)
    scene = sequential_to_nonsequential(optic)
    source = scene.sources[0].cs
    assert [float(v) for v in (source.x, source.y, source.rx)] == [0.0] * 3


def _system(*surfaces):
    """Optic with an on-axis collimated beam; the last surface is the image."""
    from optiland.optic import Optic

    optic = Optic()
    optic.surfaces.add(index=0, thickness=float("inf"))
    for i, surface in enumerate(surfaces, start=1):
        optic.surfaces.add(index=i, is_stop=i == 1, **surface)
    optic.set_aperture("EPD", 10.0)
    optic.fields.set_type("angle")
    optic.fields.add(y=0.0)
    optic.wavelengths.add(0.55, is_primary=True)
    return optic


def _on_axis(rx, distance, y=0.0, z=0.0):
    """Pose ``distance`` along an axis through (0, y, z) tilted by ``rx``."""
    return {"y": y - distance * np.sin(rx), "z": z + distance * np.cos(rx), "rx": rx}


def _landing_point(scene):
    """Median x, y of the light on the detector (ghosts do not move it)."""
    image = scene.trace(num_rays=4000, seed=1).detectors["D1"]
    point = []
    for coords, axis in ((image.x_coords, 0), (image.y_coords, 1)):
        share = np.cumsum(image.irradiance.sum(axis=axis))
        point.append(coords[np.searchsorted(share, 0.5 * share[-1])])
    return point


_FRONT = {"radius": 50.0, "material": "N-BK7"}
_MOVED_SYSTEMS = {
    "lens moved in x and y": (
        {**_FRONT, "x": 2.0, "y": 3.0, "z": 0.0},
        {"x": 2.0, "y": 3.0, "z": 5.0},
        {"z": 85.0},
    ),
    "lens tilted as a whole": (
        {**_FRONT, **_on_axis(0.3, 0.0)},
        {**_on_axis(0.3, 5.0)},
        {"z": 60.0},
    ),
    "second lens moved": (
        {**_FRONT, "z": 0.0},
        {"z": 5.0},
        {**_FRONT, "y": 2.0, "z": 20.0},
        {"y": 2.0, "z": 25.0},
        {"z": 45.0},
    ),
    "doublet tilted as a whole": (
        {**_FRONT, **_on_axis(-0.2, 0.0)},
        {"radius": -50.0, "material": "SF5", **_on_axis(-0.2, 6.0)},
        {"radius": 400.0, **_on_axis(-0.2, 8.0)},
        {"z": 70.0},
    ),
    "tilted image plane": (
        {**_FRONT, "x": 2.0, "z": 0.0},
        {"x": 2.0, "z": 5.0},
        {"z": 60.0, "ry": 0.5},
    ),
    "fold mirror": (
        {"z": 20.0, "rx": -np.pi / 4, "material": "mirror"},
        {"y": -30.0, "z": 18.0, "rx": np.pi / 2},
    ),
}


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("name", _MOVED_SYSTEMS)
def test_decenter_and_tilt_are_kept(set_test_backend, name):
    """The beam lands where the sequential trace puts it."""
    optic = _system(*_MOVED_SYSTEMS[name])
    rays = optic.trace(0, 0, 0.55, num_rays=8, distribution="hexapolar")
    x, y, z = (be.to_numpy(v) for v in (rays.x, rays.y, rays.z))
    pose = optic.image_surface.geometry.cs
    origin, axes = (be.to_numpy(v) for v in pose.get_effective_transform())
    expected = np.median((np.stack([x, y, z], axis=1) - origin) @ axes, axis=0)

    scene = sequential_to_nonsequential(
        optic, detector_width=16.0, detector_pixels=(161, 161)
    )
    assert _landing_point(scene) == pytest.approx(expected[:2], abs=0.2)


def test_untilted_elements_stay_on_the_axis():
    """A centered system keeps its vertex positions and thickness exactly."""
    scene = sequential_to_nonsequential(_singlet_optic())
    lens = scene.component_registry.get("L1")
    cs = lens.coordinate_system
    assert [float(v) for v in (cs.x, cs.y, cs.z, cs.rx, cs.ry, cs.rz)] == [0.0] * 6
    assert lens._config.thickness == 5.0


@pytest.mark.parametrize("back", [{"rx": 0.05}, {"y": 0.5}, {"x": -0.5}])
def test_faces_without_a_common_axis_are_refused(back):
    """One Lens cannot hold a wedge or a relative decenter: say so."""
    optic = _system({**_FRONT, "z": 0.0}, {"z": 5.0, **back}, {"z": 85.0})
    with pytest.raises(ConversionError, match="Surface 2 is tilted or decentered"):
        sequential_to_nonsequential(optic)


def test_roll_of_a_round_face_is_accepted():
    """Turning a rotationally symmetric face about its axis changes nothing."""
    optic = _system({**_FRONT, "z": 0.0}, {"z": 5.0, "rz": 0.7}, {"z": 85.0})
    scene = sequential_to_nonsequential(optic)
    assert scene.component_registry.get("L1")._config.thickness == 5.0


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


def _schott_sf6_index(wl: float) -> float:
    """Index of SCHOTT SF6 from the Sellmeier coefficients of its data sheet."""
    terms = (
        (1.72448482, 0.0134871947),
        (0.390104889, 0.0569318095),
        (1.04572858, 118.557185),
    )
    return (1.0 + sum(b * wl**2 / (wl**2 - c) for b, c in terms)) ** 0.5


def _interior_indices(scene, wavelength: float) -> list[float]:
    """Index of the medium behind every face that has glass behind it."""
    return [
        be.to_numpy(surface.material_back.n(wavelength)).item()
        for surface in scene.surfaces
        if surface.material_back.optiland_material is not None
    ]


@pytest.mark.parametrize("lookup", [{"catalog": "schott"}, {"reference": "schott"}])
def test_glass_keeps_the_catalog_it_was_chosen_from(set_test_backend, lookup):
    """SF6 names a glass and a gas; the converted lens must stay glass."""
    from optiland.materials import Material

    optic = _singlet_optic()
    optic.surfaces[1].material_post = Material("SF6", **lookup)
    with pytest.warns(UserWarning, match="Fresnel"):
        scene = sequential_to_nonsequential(optic)

    assert _interior_indices(scene, 0.55) == pytest.approx(
        [_schott_sf6_index(0.55)], abs=1e-4
    )


def test_both_doublet_glasses_keep_their_catalog(set_test_backend):
    """The crown and the flint are each taken from the optic's own material."""
    from optiland.materials import DataMaterial, Material

    optic = _doublet_optic()
    # Same name as a catalog glass, different index.
    optic.surfaces[1].material_post = DataMaterial.from_samples(
        [0.4, 0.7], [1.6, 1.6], name="N-BK7"
    )
    optic.surfaces[2].material_post = Material("SF6", catalog="schott")
    with pytest.warns(UserWarning, match="Fresnel"):
        scene = sequential_to_nonsequential(optic)

    assert _interior_indices(scene, 0.55) == pytest.approx(
        [1.6, _schott_sf6_index(0.55)], abs=1e-4
    )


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
