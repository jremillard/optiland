"""Reports and checks show the thicknesses of a lens placed by absolute z."""

from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import pytest

import optiland.backend as be
from optiland.diagnostics import check_system
from optiland.materials import IdealMaterial
from optiland.multiconfig import MultiConfiguration
from optiland.optic import Optic
from optiland.prescription import SurfaceGeometryTableSection, SystemOverviewSection
from optiland.visualization.info.providers import LensInfoProvider, SurfaceInfoProvider

from .utils import assert_allclose

OBJECT_DISTANCE, IMAGE_DISTANCE = 200.0, 100.0


def _finish(lens: Optic) -> Optic:
    lens.set_aperture("EPD", 5.0)
    lens.fields.set_type("angle")
    lens.fields.add(y=0.0)
    lens.wavelengths.add(0.55, is_primary=True)
    return lens


def _singlet(absolute: bool, center: float = 4.0) -> Optic:
    """A biconvex lens, entered by vertex positions or by thicknesses."""
    thicknesses = [OBJECT_DISTANCE, center, IMAGE_DISTANCE, 0.0]
    positions = [-OBJECT_DISTANCE, 0.0, center, center + IMAGE_DISTANCE]
    shapes = [
        {},
        {"radius": 50, "material": IdealMaterial(1.5), "is_stop": True},
        {"radius": -50},
        {},
    ]
    lens = Optic()
    for index, shape in enumerate(shapes):
        if absolute:
            place = {"z": positions[index]}
        else:
            place = {"thickness": thicknesses[index]}
        lens.surfaces.add(index=index, **place, **shape)
    return _finish(lens)


def _thickness_column(lens: Optic) -> list[str]:
    table = SurfaceGeometryTableSection().build(lens).blocks[0]
    column = table.headers.index("Thickness (mm)")
    return [row[column] for row in table.rows]


def _codes(lens: Optic) -> list[str]:
    return [diagnostic.code for diagnostic in check_system(lens)]


@pytest.mark.parametrize("absolute", [True, False])
class TestSameLensEnteredTwoWays:
    def test_prescription(self, set_test_backend, monkeypatch, absolute):
        # The report cannot format radii that track gradients.
        if be.get_backend() == "torch":
            monkeypatch.setattr(be.grad_mode, "requires_grad", False)
        lens = _singlet(absolute)
        assert _thickness_column(lens) == ["200.0000", "4.0000", "100.0000", "0.0000"]
        overview = dict(SystemOverviewSection().build(lens).blocks[0].rows)
        assert overview["Object Distance"] == "200.0000"
        assert overview["Image Distance"] == "100.0000"

    def test_check_system_finds_nothing(self, set_test_backend, absolute):
        assert _codes(_singlet(absolute)) == []

    def test_configuration_table(self, set_test_backend, absolute):
        lenses = MultiConfiguration(_singlet(absolute))
        lenses.configurations.append(_singlet(absolute, center=8.0))
        frame = lenses.summary()
        rows = [label for label in frame.index if label.endswith("thickness")]
        assert rows == ["Surface 1 thickness"]
        np.testing.assert_allclose(
            frame.loc["Surface 1 thickness"].astype(float), [4.0, 8.0], rtol=1e-6
        )

    def test_hover_text(self, set_test_backend, absolute):
        surfaces = _singlet(absolute).surfaces
        front, back = (
            MagicMock(surf=surfaces[k], extent_source="physical_aperture")
            for k in (1, 2)
        )
        front_text = SurfaceInfoProvider(surfaces).get_info(front)
        assert "Thickness: 4.000" in front_text.splitlines()
        lens_text = LensInfoProvider(surfaces).get_info(
            MagicMock(surfaces=[front, back])
        )
        assert "Center Thickness: 4.000" in lens_text.splitlines()


def test_object_at_infinity_placed_by_z(set_test_backend):
    lens = Optic()
    lens.surfaces.add(index=0, z=-np.inf)
    lens.surfaces.add(index=1, z=0.0, is_stop=True)
    lens.surfaces.add(index=2, z=30.0)
    _finish(lens)
    assert _thickness_column(lens) == ["∞", "30.0000", "0.0000"]
    assert _codes(lens) == []


def test_fold_mirror_placed_by_z(set_test_backend):
    # The mirror turns the beam to +y. The image is 40 mm away at the same z, and
    # a thickness after one mirror is negative.
    lens = Optic()
    lens.surfaces.add(index=0, z=-np.inf)
    lens.surfaces.add(index=1, z=0.0, is_stop=True)
    lens.surfaces.add(index=2, z=30.0, rx=np.pi / 4, material="mirror")
    lens.surfaces.add(index=3, y=40.0, z=30.0, rx=np.pi / 2)
    _finish(lens)
    rays = lens.trace_generic(0.0, 0.0, 0.0, 0.0, 0.55)
    assert_allclose(rays.y, [40.0], atol=1e-4)
    assert_allclose(rays.M, [1.0], atol=1e-6)
    assert _thickness_column(lens) == ["∞", "30.0000", "-40.0000", "0.0000"]
    assert _codes(lens) == []


@pytest.mark.parametrize("absolute", [True, False])
def test_surfaces_in_contact_are_still_reported(set_test_backend, absolute):
    findings = check_system(_singlet(absolute, center=0.0))
    assert [(d.code, d.where) for d in findings] == [("OPT010", 1)]
