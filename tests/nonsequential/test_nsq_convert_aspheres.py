"""Shapes that add terms to a conic keep them in the non-sequential scene."""

from __future__ import annotations

import numpy as np
import pytest

import optiland.backend as be
from optiland.nonsequential import sequential_to_nonsequential
from optiland.nonsequential.components.geometry.adapter import (
    SequentialGeometryAdapter,
)
from optiland.nonsequential.convert import ConversionError
from optiland.optic import Optic
from tests.utils import assert_allclose


_SHAPES = {
    "even_asphere": {"surface_type": "even_asphere", "coefficients": [2e-3, 1e-6]},
    "odd_asphere": {"surface_type": "odd_asphere", "coefficients": [0.0, 2e-3, 1e-5]},
    "biconic": {"surface_type": "biconic", "radius_x": 50.0, "radius_y": 150.0},
}


def _singlet(**front):
    optic = Optic()
    optic.surfaces.add(index=0, thickness=be.inf)
    optic.surfaces.add(
        index=1,
        thickness=5.0,
        is_stop=True,
        **{"material": "N-BK7", "radius": 50.0, **front},
    )
    optic.surfaces.add(index=2, thickness=95.0)
    optic.surfaces.add(index=3)
    optic.set_aperture("EPD", 10.0)
    optic.fields.set_type("angle")
    optic.fields.add(y=0)
    optic.wavelengths.add(0.55, is_primary=True)
    return optic


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("name", list(_SHAPES))
def test_front_face_is_the_sequential_surface(set_test_backend, name):
    optic = _singlet(**_SHAPES[name])
    scene = sequential_to_nonsequential(optic)

    assert scene.conversion_report.freeform_surfaces == ["L1.front"]
    face = {s.name: s for s in scene.surfaces}["L1.front"].geometry
    x, y = np.array([0.0, 3.0, -2.0, 4.0]), np.array([0.0, 0.0, 3.0, -1.0])
    origins = np.stack([x, y, np.full(4, -5.0)], axis=1)
    distance = face.ray_intersect(origins, np.tile([0.0, 0.0, 1.0], (4, 1)))[0]
    sag = optic.surfaces[1].geometry.sag(be.array(x), be.array(y))
    assert_allclose(be.array(distance) - 5.0, sag, atol=1e-5)


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("name", list(_SHAPES))
def test_spot_is_that_of_the_sequential_trace(name):
    be.set_backend("numpy")
    optic = _singlet(**_SHAPES[name])
    rays = optic.trace(0, 0, 0.55, num_rays=30, distribution="hexapolar")
    expected = np.sqrt(np.mean(rays.x**2 + rays.y**2))

    scene = sequential_to_nonsequential(
        optic, detector_width=20.0, detector_pixels=(201, 201)
    )
    spot = scene.trace(num_rays=20_000, seed=1).detectors["D1"]
    x, y = np.meshgrid(spot.x_coords, spot.y_coords)
    # The light that two faces reflect is wide and faint: leave it out.
    core = np.hypot(x, y) < 3 * expected
    weight = spot.irradiance * core
    rms = np.sqrt(np.sum(weight * (x**2 + y**2)) / np.sum(weight))

    assert rms == pytest.approx(expected, rel=0.05)


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_conic_keeps_the_closed_form(set_test_backend):
    scene = sequential_to_nonsequential(_singlet(conic=-0.5))

    assert scene.conversion_report.freeform_surfaces == []
    for surface in scene.surfaces:
        assert not isinstance(surface.geometry, SequentialGeometryAdapter)


def test_nurbs_raises(set_test_backend):
    optic = _singlet()
    nurbs = type("NurbsGeometry", (type(optic.surfaces[1].geometry),), {})
    optic.surfaces[1].geometry.__class__ = nurbs
    with pytest.raises(ConversionError, match="NurbsGeometry"):
        sequential_to_nonsequential(optic)
