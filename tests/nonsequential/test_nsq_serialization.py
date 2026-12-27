"""Tests for NSQ scene round-trip serialization (PR10).

Covers:
- Lens + CollimatedSource + IrradianceDetector round-trip with trace comparison
- Mirror + PointSource + FarFieldDetector round-trip structural check
- Schema version written to JSON
- Tensors stored as plain floats (no requires_grad)
- Unknown schema version raises ValueError with actionable message
- Missing schema version key raises ValueError

Kramer Harrison, 2026
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from optiland.coatings import SimpleCoating

from optiland.coordinate_system import CoordinateSystem
from optiland.nonsequential import (
    CollimatedSourceConfig,
    DoubletConfig,
    FarFieldDetectorConfig,
    IrradianceDetectorConfig,
    LensConfig,
    MirrorConfig,
    NSQMaterial,
    NSQScene,
    PointSourceConfig,
    Spectrum,
)
from optiland.nonsequential.bsdf.lambertian import LambertianBSDF
from optiland.nonsequential.components.configs import InteractionType, SurfaceConfig
from optiland.nonsequential.components.geometry.analytic.conic import ConicGeometry
from optiland.materials import AbbeMaterial, DataMaterial, Material
from optiland.nonsequential.components.geometry.analytic.plane import (
    FinitePlaneGeometry,
)
from optiland.nonsequential.components.geometry.analytic.sphere import SphereGeometry
from optiland.nonsequential.detectors.far_field import FarFieldDetector
from optiland.nonsequential.detectors.ray_database import RayDatabaseDetector
from optiland.nonsequential.detectors.spectral import SpectralDetector
from optiland.nonsequential.serialization import (
    NSQ_SCHEMA_VERSION,
    scene_from_dict,
    scene_to_dict,
)
from tests.utils import assert_allclose

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_lens_scene() -> NSQScene:
    """Build a minimal scene: collimated source -> plano-convex lens -> detector."""
    scene = NSQScene()

    # Collimated source along +z, 5 mm aperture, 550 nm monochromatic
    src_cs = CoordinateSystem(x=0, y=0, z=0)
    spec = Spectrum.monochromatic(0.55)
    scene.add_source(
        "S1",
        src_cs,
        CollimatedSourceConfig(spectrum=spec, total_flux=1.0, aperture_radius=5.0),
    )

    # Plano-convex N-BK7 lens at z=20 mm, r1=50 mm, plano back, 5 mm thick
    lens_cs = CoordinateSystem(x=0, y=0, z=20.0)
    scene.add_lens(
        "L1",
        lens_cs,
        LensConfig(
            r1=50.0,
            r2=0.0,
            thickness=5.0,
            material="N-BK7",
            front_aperture_radius=6.0,
        ),
    )

    # Irradiance detector at z=120 mm (near focus)
    det_cs = CoordinateSystem(x=0, y=0, z=120.0)
    scene.add_detector(
        "D1",
        det_cs,
        IrradianceDetectorConfig(
            width=20.0,
            height=20.0,
            num_pixels_x=64,
            num_pixels_y=64,
            splat="hard",
        ),
    )
    return scene


def _make_mirror_scene() -> NSQScene:
    """Build a scene: point source -> concave mirror -> far-field detector."""
    scene = NSQScene()

    src_cs = CoordinateSystem(x=0, y=0, z=0)
    spec = Spectrum.monochromatic(0.55)
    scene.add_source(
        "PS1",
        src_cs,
        PointSourceConfig(spectrum=spec, total_flux=1.0, half_angle_deg=10.0),
    )

    mirror_cs = CoordinateSystem(x=0, y=0, z=50.0)
    scene.add_mirror(
        "M1",
        mirror_cs,
        MirrorConfig(radius=-100.0, reflectance=1.0, conic=-1.0, aperture_radius=20.0),
    )

    ff_cs = CoordinateSystem(x=0, y=0, z=0)
    scene.add_detector(
        "FF1",
        ff_cs,
        FarFieldDetectorConfig(num_theta=45, num_phi=180),
    )
    return scene


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestSchemaVersion:
    def test_schema_version_in_json(self, tmp_path):
        """nsq_schema_version must be present and equal to NSQ_SCHEMA_VERSION."""
        scene = _make_lens_scene()
        path = tmp_path / "scene.json"
        scene.to_json(path)

        with path.open() as f:
            d = json.load(f)

        assert "nsq_schema_version" in d
        assert d["nsq_schema_version"] == NSQ_SCHEMA_VERSION

    def test_unknown_schema_version_raises(self):
        """Loading a dict with a future schema version must raise ValueError."""
        d = scene_to_dict(_make_lens_scene())
        d["nsq_schema_version"] = NSQ_SCHEMA_VERSION + 99

        with pytest.raises(ValueError, match="schema version"):
            scene_from_dict(d)

    def test_missing_schema_version_raises(self):
        """Loading a dict without nsq_schema_version must raise ValueError."""
        d = scene_to_dict(_make_lens_scene())
        del d["nsq_schema_version"]

        with pytest.raises(ValueError, match="nsq_schema_version"):
            scene_from_dict(d)

    def test_file_not_found_raises(self, tmp_path):
        """from_json on a non-existent path must raise FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            NSQScene.from_json(tmp_path / "does_not_exist.json")


class TestTensorSerialization:
    def test_values_stored_as_plain_floats(self, tmp_path):
        """All numeric values in the JSON must be plain floats, not tensors."""
        scene = _make_lens_scene()
        path = tmp_path / "scene.json"
        scene.to_json(path)

        with path.open() as f:
            raw = f.read()

        # Sanity: the JSON should not contain tensor-specific strings
        assert "requires_grad" not in raw
        assert "torch" not in raw

        d = json.load(path.open())
        # Check a component config value is a plain float
        lens_cfg = d["components"][0]["config"]
        assert isinstance(lens_cfg["r1"], float)
        assert isinstance(lens_cfg["thickness"], float)

        # Check source total_flux is a plain float
        src = d["sources"][0]
        assert isinstance(src["total_flux"], float)


class TestLensSceneRoundTrip:
    def test_structure_preserved(self, tmp_path):
        """Registry names and counts must be preserved after round-trip."""
        scene = _make_lens_scene()
        path = tmp_path / "lens_scene.json"
        scene.to_json(path)
        loaded = NSQScene.from_json(path)

        assert "L1" in loaded.component_registry
        assert "S1" in loaded.source_registry
        assert "D1" in loaded.detector_registry

        assert len(loaded.component_registry.compounds) == 1
        assert len(loaded.source_registry.sources) == 1
        assert len(loaded.detector_registry.detectors) == 1

    def test_component_config_values(self, tmp_path):
        """Lens config values must survive round-trip with float precision."""
        scene = _make_lens_scene()
        path = tmp_path / "lens_scene.json"
        scene.to_json(path)
        loaded = NSQScene.from_json(path)

        orig_comp = scene.component_registry.get("L1")
        load_comp = loaded.component_registry.get("L1")

        assert math.isclose(orig_comp._config.r1, load_comp._config.r1)
        assert math.isclose(orig_comp._config.thickness, load_comp._config.thickness)
        assert orig_comp._config.material == load_comp._config.material

    def test_coordinate_system_values(self, tmp_path):
        """Coordinate system values must survive round-trip."""
        scene = _make_lens_scene()
        path = tmp_path / "lens_scene.json"
        scene.to_json(path)
        loaded = NSQScene.from_json(path)

        orig_cs = scene.component_registry.get("L1")._cs
        load_cs = loaded.component_registry.get("L1")._cs

        assert math.isclose(float(orig_cs.z), float(load_cs.z))

    def test_detector_config_values(self, tmp_path):
        """Detector pixel counts and dimensions must survive round-trip."""
        scene = _make_lens_scene()
        path = tmp_path / "lens_scene.json"
        scene.to_json(path)
        loaded = NSQScene.from_json(path)

        from optiland.nonsequential.detectors.irradiance import (  # noqa: PLC0415
            IrradianceDetector,
        )

        det = loaded.detector_registry.get("D1")
        assert isinstance(det, IrradianceDetector)
        assert det.num_pixels_x == 64
        assert det.num_pixels_y == 64
        assert math.isclose(det.width, 20.0)

    def test_trace_flux_close_after_roundtrip(self, tmp_path):
        """Total detected flux must agree within 5% relative after round-trip.

        Uses seed=42 for reproducibility.  Monte Carlo noise is bounded by
        sqrt(N)/N ~ 1/sqrt(N), which for N=50_000 is ~0.45%, well within 5%.
        """
        scene = _make_lens_scene()

        result_orig = scene.trace(num_rays=50_000, seed=42)

        path = tmp_path / "lens_scene.json"
        scene.to_json(path)
        loaded = NSQScene.from_json(path)

        result_loaded = loaded.trace(num_rays=50_000, seed=42)

        flux_orig = result_orig.detectors["D1"].total_flux
        flux_loaded = result_loaded.detectors["D1"].total_flux

        if flux_orig > 0:
            rel_diff = abs(flux_orig - flux_loaded) / flux_orig
            assert rel_diff < 0.05, (
                f"Relative flux difference {rel_diff:.3%} exceeds 5% tolerance. "
                f"orig={flux_orig:.4f}, loaded={flux_loaded:.4f}"
            )


class TestMirrorSceneRoundTrip:
    def test_structure_preserved(self, tmp_path):
        """Mirror + PointSource + FarFieldDetector must round-trip correctly."""
        scene = _make_mirror_scene()
        path = tmp_path / "mirror_scene.json"
        scene.to_json(path)
        loaded = NSQScene.from_json(path)

        assert "M1" in loaded.component_registry
        assert "PS1" in loaded.source_registry
        assert "FF1" in loaded.detector_registry

    def test_mirror_config_values(self, tmp_path):
        """Mirror radius and conic must survive round-trip."""
        scene = _make_mirror_scene()
        path = tmp_path / "mirror_scene.json"
        scene.to_json(path)
        loaded = NSQScene.from_json(path)

        orig_cfg = scene.component_registry.get("M1")._config
        load_cfg = loaded.component_registry.get("M1")._config

        assert math.isclose(orig_cfg.radius, load_cfg.radius)
        assert math.isclose(orig_cfg.conic, load_cfg.conic)
        assert math.isclose(orig_cfg.aperture_radius, load_cfg.aperture_radius)

    def test_source_config_values(self, tmp_path):
        """PointSource half_angle_deg must survive round-trip."""
        scene = _make_mirror_scene()
        path = tmp_path / "mirror_scene.json"
        scene.to_json(path)
        loaded = NSQScene.from_json(path)

        from optiland.nonsequential.sources.point import PointSource  # noqa: PLC0415

        src = loaded.source_registry.get("PS1")
        assert isinstance(src, PointSource)
        assert math.isclose(src.half_angle_deg, 10.0)

    def test_far_field_detector_bins(self, tmp_path):
        """FarFieldDetector bin counts must survive round-trip."""
        scene = _make_mirror_scene()
        path = tmp_path / "mirror_scene.json"
        scene.to_json(path)
        loaded = NSQScene.from_json(path)

        from optiland.nonsequential.detectors.far_field import (  # noqa: PLC0415
            FarFieldDetector,
        )

        det = loaded.detector_registry.get("FF1")
        assert isinstance(det, FarFieldDetector)
        assert det.num_bins_theta == 45
        assert det.num_bins_phi == 180


class TestSceneToDictFromDict:
    def test_roundtrip_via_dict(self):
        """scene_to_dict -> scene_from_dict must reconstruct correctly."""
        scene = _make_lens_scene()
        d = scene_to_dict(scene)
        loaded = scene_from_dict(d)

        assert "L1" in loaded.component_registry
        assert "S1" in loaded.source_registry
        assert "D1" in loaded.detector_registry

    def test_dict_has_expected_keys(self):
        """scene_to_dict output must have top-level structure keys."""
        d = scene_to_dict(_make_lens_scene())
        assert "nsq_schema_version" in d
        assert "components" in d
        assert "sources" in d
        assert "detectors" in d

    def test_spectrum_wavelengths_match(self):
        """Spectrum wavelengths must survive the dict round-trip."""
        scene = _make_lens_scene()
        d = scene_to_dict(scene)
        loaded = scene_from_dict(d)

        orig_wls = scene.source_registry.get("S1").spectrum.wavelengths
        load_wls = loaded.source_registry.get("S1").spectrum.wavelengths

        np.testing.assert_allclose(orig_wls, load_wls)

    def test_empty_components_scene(self, tmp_path):
        """A scene with no components but sources+detectors must round-trip."""
        scene = NSQScene()
        src_cs = CoordinateSystem()
        spec = Spectrum.monochromatic(0.55)
        scene.add_source("S1", src_cs, PointSourceConfig(spectrum=spec))
        det_cs = CoordinateSystem(z=100.0)
        scene.add_detector(
            "D1",
            det_cs,
            IrradianceDetectorConfig(width=10.0, height=10.0),
        )

        path = tmp_path / "min_scene.json"
        scene.to_json(path)
        loaded = NSQScene.from_json(path)

        assert len(loaded.component_registry.compounds) == 0
        assert "S1" in loaded.source_registry
        assert "D1" in loaded.detector_registry


class TestUnsupportedComponentRaisesTypeError:
    """A component the serializer cannot handle must raise what it documents.

    ``_serialize_component`` and ``scene_to_dict`` both document ``TypeError``
    for an unsupported component. The attribute reads that fetch ``_cs`` and
    ``_config`` used to run before the dispatch, so the anonymous wrapper
    ``NSQScene.add_component`` builds around a raw component raised
    ``AttributeError: '_SingleSurface' object has no attribute '_cs'``
    instead.
    """

    @staticmethod
    def _raw_component_scene() -> NSQScene:
        from optiland.nonsequential import VACUUM, NSQMaterial, RefractiveComponent
        from optiland.nonsequential.components.geometry.analytic.plane import (
            PlaneGeometry,
        )

        scene = NSQScene()
        scene.add_source(
            "S1",
            CoordinateSystem(z=-5.0),
            CollimatedSourceConfig(
                spectrum=Spectrum.monochromatic(0.55),
                total_flux=1.0,
                aperture_radius=1.0,
            ),
        )
        scene.add_component(
            "I",
            RefractiveComponent(
                cs=CoordinateSystem(z=0.0),
                geometry=PlaneGeometry(),
                material_front=VACUUM,
                material_back=NSQMaterial.from_glass("N-BK7"),
                name="I",
            ),
        )
        scene.add_detector(
            "D1",
            CoordinateSystem(z=15.0),
            IrradianceDetectorConfig(width=10.0, height=10.0),
        )
        return scene

    def test_scene_to_dict_raises_type_error(self):
        scene = self._raw_component_scene()
        with pytest.raises(TypeError, match="Cannot serialize component 'I'"):
            scene_to_dict(scene)

    def test_to_json_raises_type_error(self, tmp_path):
        scene = self._raw_component_scene()
        with pytest.raises(TypeError, match="Cannot serialize component 'I'"):
            scene.to_json(tmp_path / "scene.json")

    def test_message_names_the_offending_type(self):
        scene = self._raw_component_scene()
        with pytest.raises(TypeError) as excinfo:
            scene_to_dict(scene)
        assert "Only Lens, Mirror, and Doublet are supported" in str(excinfo.value)


class TestDetectorSettingsRoundTrip:
    """Every setting of a detector survives, and older files keep the defaults."""

    @staticmethod
    def _reload(detector, tmp_path, *, drop=()):
        """Save a scene with a 20 deg point source and one detector, and load it."""
        scene = NSQScene()
        scene.add_source(
            "source",
            CoordinateSystem(),
            PointSourceConfig(
                spectrum=Spectrum.monochromatic(0.55), half_angle_deg=20.0
            ),
        )
        scene.detector_registry.add("detector", detector)
        path = tmp_path / "scene.json"
        scene.to_json(path)
        data = json.loads(path.read_text(encoding="utf-8"))
        for key in drop:
            del data["detectors"][0][key]
        path.write_text(json.dumps(data), encoding="utf-8")
        return NSQScene.from_json(path)

    def test_far_field_limit_survives(self, tmp_path):
        detector = FarFieldDetector(CoordinateSystem(z=10), 30.0, 30, 12)
        loaded = self._reload(detector, tmp_path)
        pattern = loaded.trace(num_rays=2000, seed=1).detectors["detector"]
        # Bins of 1 deg up to 30 deg, of which the light of 20 deg fills 20.
        np.testing.assert_allclose(pattern.theta, np.arange(30) + 0.5)
        assert np.count_nonzero(np.asarray(pattern.flux).sum(axis=1)) == 20

    def test_far_field_aperture_survives(self, tmp_path):
        distance, radius = 10.0, 1.0
        detector = FarFieldDetector(
            CoordinateSystem(z=distance), 90.0, 90, 12, aperture_radius=radius
        )
        loaded = self._reload(detector, tmp_path)
        pattern = loaded.trace(num_rays=2000, seed=1).detectors["detector"]
        filled = np.asarray(pattern.flux).sum(axis=1) > 0
        limit = math.degrees(math.atan(radius / distance))
        assert pattern.num_rays_hit > 0
        assert pattern.theta[filled].max() < limit + 0.5

    def test_uneven_wavelength_bins_survive(self, tmp_path):
        edges = [0.4, 0.5, 0.52, 0.7]
        detector = SpectralDetector(CoordinateSystem(z=10), 5, 5, 4, 4, edges)
        loaded = self._reload(detector, tmp_path)
        bins = loaded.detector_registry.get("detector").wavelength_bins
        np.testing.assert_array_equal(bins, edges)

    @pytest.mark.parametrize(
        ("store_rays", "max_rays", "stored"), [(True, 100, 100), (False, None, 0)]
    )
    def test_ray_database_storage_survives(
        self, tmp_path, store_rays, max_rays, stored
    ):
        detector = RayDatabaseDetector(
            CoordinateSystem(z=10),
            FinitePlaneGeometry(width=50, height=50),
            store_rays=store_rays,
            max_rays=max_rays,
        )
        loaded = self._reload(detector, tmp_path)
        database = loaded.trace(num_rays=2000, seed=1).detectors["detector"]
        assert len(database.x) == stored

    def test_round_ray_database_survives(self, tmp_path):
        detector = RayDatabaseDetector(
            CoordinateSystem(z=10), FinitePlaneGeometry(aperture_radius=2.0)
        )
        loaded = self._reload(detector, tmp_path)
        database = loaded.trace(num_rays=2000, seed=1).detectors["detector"]
        assert len(database.x) > 0
        assert np.hypot(database.x, database.y).max() <= 2.0

    def test_ray_database_on_another_geometry_is_refused(self, tmp_path):
        detector = RayDatabaseDetector(CoordinateSystem(z=10), SphereGeometry(5.0))
        with pytest.raises(TypeError, match="'detector'.*SphereGeometry"):
            self._reload(detector, tmp_path)

    def test_older_files_load_with_the_defaults(self, tmp_path):
        far_field = self._reload(
            FarFieldDetector(CoordinateSystem(z=10), 30.0, 30, 12),
            tmp_path,
            drop=("theta_max_deg", "aperture_radius"),
        ).detector_registry.get("detector")
        assert far_field.theta_max_deg == 90.0
        assert far_field.geometry.aperture_radius == 1e6

        spectral = self._reload(
            SpectralDetector(CoordinateSystem(), 5, 5, 4, 4, [0.4, 0.5, 0.6]),
            tmp_path,
            drop=("wavelength_bins",),
        ).detector_registry.get("detector")
        np.testing.assert_allclose(spectral.wavelength_bins, [0.4, 0.5, 0.6])

        database = self._reload(
            RayDatabaseDetector(CoordinateSystem(), FinitePlaneGeometry(5, 6)),
            tmp_path,
            drop=("aperture_radius", "store_rays", "max_rays"),
        ).detector_registry.get("detector")
        assert database.store_rays
        assert database.max_rays is None
        assert (database.geometry.width, database.geometry.height) == (5, 6)


def _reload_with_glass(material) -> NSQScene:
    """Reload, through JSON text, a scene with a lens and a source in a glass."""
    scene = NSQScene()
    scene.add_source(
        "S1",
        CoordinateSystem(z=-10.0),
        CollimatedSourceConfig(
            spectrum=Spectrum.monochromatic(0.55),
            medium=None if isinstance(material, str) else material,
        ),
    )
    scene.add_lens(
        "L1",
        CoordinateSystem(),
        LensConfig(
            r1=50.0,
            r2=-50.0,
            thickness=5.0,
            material=material,
            front_aperture_radius=6.0,
        ),
    )
    return scene_from_dict(json.loads(json.dumps(scene_to_dict(scene))))


def _schott_sf6_index(wl: float) -> float:
    """Index of SCHOTT SF6 from the Sellmeier coefficients of its data sheet."""
    terms = (
        (1.72448482, 0.0134871947),
        (0.390104889, 0.0569318095),
        (1.04572858, 118.557185),
    )
    return math.sqrt(1.0 + sum(b * wl**2 / (wl**2 - c) for b, c in terms))


class TestMaterialRoundTrip:
    """A saved glass is the same glass after loading."""

    @pytest.mark.parametrize("lookup", [{"catalog": "schott"}, {"reference": "schott"}])
    def test_glass_sharing_its_name_with_a_gas_stays_glass(
        self, set_test_backend, lookup
    ):
        glass = NSQMaterial(optiland_material=Material("SF6", **lookup))
        loaded = _reload_with_glass(glass)
        front = loaded.component_registry.get("L1").surfaces[0]
        medium = loaded.source_registry.get("S1").medium
        for material in (front.material_back, medium):
            assert_allclose(material.n(0.55), _schott_sf6_index(0.55), atol=1e-4)

    def test_glass_given_by_name_stays_a_name(self):
        loaded = _reload_with_glass("N-BK7")
        assert loaded.component_registry.get("L1")._config.material == "N-BK7"

    def test_file_with_only_the_glass_name_still_loads(self):
        d = scene_to_dict(_make_lens_scene())
        d["components"][0]["config"]["material"] = {"type": "catalog", "name": "N-BK7"}
        front = scene_from_dict(d).component_registry.get("L1").surfaces[0]
        assert_allclose(front.material_back.n(0.5876), 1.5168, atol=1e-4)

    @pytest.mark.parametrize(
        "material",
        [
            AbbeMaterial(1.6, 50.0),
            # Has a name, but looking it up would give another glass.
            DataMaterial.from_samples([0.4, 0.7], [1.7, 1.7], name="N-BK7"),
        ],
    )
    def test_material_that_is_not_a_catalog_lookup_is_refused(self, material):
        model = NSQMaterial(optiland_material=material)
        with pytest.raises(ValueError, match="Cannot serialize NSQMaterial"):
            _reload_with_glass(model)


def _coated_lens_scene(**faces) -> NSQScene:
    """Collimated beam through a near-plane N-BK7 plate with face overrides."""
    scene = NSQScene()
    scene.add_source(
        "S1",
        CoordinateSystem(z=-10.0),
        CollimatedSourceConfig(
            spectrum=Spectrum.monochromatic(0.55), total_flux=1.0, aperture_radius=3.0
        ),
    )
    scene.add_lens(
        "L1",
        CoordinateSystem(),
        LensConfig(
            r1=1e9,
            r2=1e9,
            thickness=5.0,
            material="N-BK7",
            front_aperture_radius=10.0,
            **faces,
        ),
    )
    scene.add_detector(
        "D1",
        CoordinateSystem(z=30.0),
        IrradianceDetectorConfig(
            width=20.0, height=20.0, num_pixels_x=21, num_pixels_y=21, splat="hard"
        ),
    )
    return scene


def _reload(scene: NSQScene) -> NSQScene:
    """Send a scene through actual JSON text."""
    return scene_from_dict(json.loads(json.dumps(scene_to_dict(scene))))


class TestSurfaceOverridesRoundTrip:
    """Per-face ``SurfaceConfig`` overrides are kept, or refused loudly."""

    def test_lens_coatings_still_attenuate_after_reload(self, set_test_backend):
        def coated():
            return SurfaceConfig(coating=SimpleCoating(0.5, 0.0))

        loaded = _reload(_coated_lens_scene(front=coated(), back=coated()))
        flux = loaded.trace(num_rays=4000, seed=1).detectors["D1"].total_flux
        # Two faces that each pass half the light and reflect none.
        assert float(flux) == pytest.approx(0.25, abs=0.03)

    def test_uncoated_lens_keeps_fresnel_transmission(self, set_test_backend):
        loaded = _reload(_coated_lens_scene())
        flux = loaded.trace(num_rays=4000, seed=1).detectors["D1"].total_flux
        # Incoherent sum over internal reflections: T = 2n / (n^2 + 1).
        n = 1.5185
        assert float(flux) == pytest.approx(2 * n / (n**2 + 1), abs=0.02)

    def test_scalar_overrides_are_kept_on_every_face(self):
        faces = {
            "front": SurfaceConfig(coating=SimpleCoating(0.9, 0.04)),
            "back": SurfaceConfig(aperture_radius=10.0, scatter_fraction=0.25),
            "edge": SurfaceConfig(
                interaction=InteractionType.REFLECTIVE, reflectance=0.7
            ),
        }
        config = _reload(_coated_lens_scene(**faces)).component_registry.get("L1")
        config = config._config
        assert config.front.coating.transmittance == 0.9
        assert config.front.coating.reflectance == 0.04
        assert config.back.aperture_radius == 10.0
        assert config.back.scatter_fraction == 0.25
        assert config.edge.interaction is InteractionType.REFLECTIVE
        assert config.edge.reflectance == 0.7
        assert config.rim is None

    def test_doublet_and_mirror_overrides_are_kept(self):
        scene = NSQScene()
        scene.add_doublet(
            "DB",
            CoordinateSystem(),
            DoubletConfig(
                r1=60.0,
                r2=-40.0,
                r3=-150.0,
                thickness1=6.0,
                thickness2=3.0,
                material1="N-BK7",
                material2="N-SF11",
                aperture_radius=8.0,
                cemented=SurfaceConfig(coating=SimpleCoating(0.8, 0.1)),
            ),
        )
        scene.add_mirror(
            "M",
            CoordinateSystem(z=50.0),
            MirrorConfig(
                radius=-100.0,
                reflectance=1.0,
                surface=SurfaceConfig(reflectance=SimpleCoating(0.0, 0.6)),
            ),
        )
        registry = _reload(scene).component_registry
        assert registry.get("DB")._config.cemented.coating.transmittance == 0.8
        assert registry.get("DB")._config.front is None
        assert registry.get("M")._config.surface.reflectance.reflectance == 0.6

    @pytest.mark.parametrize(
        "override",
        [
            {"bsdf": LambertianBSDF(0.5)},
            {"geometry": ConicGeometry(50.0, 0.0, 10.0)},
            {
                "interaction": InteractionType.REFLECTIVE,
                "reflectance": lambda wavelength: 0.5 * wavelength,
            },
        ],
    )
    def test_override_without_json_form_is_refused(self, override):
        scene = _coated_lens_scene(front=SurfaceConfig(**override))
        with pytest.raises(TypeError, match="'L1.front'"):
            scene_to_dict(scene)

    def test_file_without_stored_faces_still_loads(self):
        d = scene_to_dict(_make_lens_scene())
        d["components"][0]["config"].pop("faces", None)
        config = scene_from_dict(d).component_registry.get("L1")._config
        assert config.front is None
