"""A NURBS lens keeps its shape when it is saved and loaded."""

from __future__ import annotations

import json

import pytest

import optiland.backend as be
from optiland.coordinate_system import CoordinateSystem
from optiland.fileio import load_optiland_file, save_optiland_file
from optiland.geometries.base import BaseGeometry
from optiland.geometries.nurbs.nurbs_geometry import NurbsGeometry
from optiland.optic import Optic
from tests.utils import assert_allclose


def _lens(**nurbs):
    lens = Optic()
    lens.surfaces.add(index=0, thickness=be.inf)
    lens.surfaces.add(
        index=1,
        surface_type="nurbs",
        radius=50,
        conic=-0.5,
        thickness=5,
        material="N-BK7",
        is_stop=True,
        **nurbs,
    )
    lens.surfaces.add(index=2, thickness=90)
    lens.surfaces.add(index=3)
    lens.set_aperture("EPD", 8)
    lens.fields.set_type("angle")
    lens.fields.add(y=0)
    lens.wavelengths.add(0.55, is_primary=True)
    return lens


def _reload(lens, tmp_path):
    path = tmp_path / "lens.json"
    save_optiland_file(lens, str(path))
    return load_optiland_file(str(path))


def _image_heights(lens):
    points = be.array([-0.9, -0.3, 0.0, 0.5, 1.0])
    rays = lens.trace_generic(0.0, 0.0, be.array([0.1] * 5), points, 0.55)
    return rays.x, rays.y, rays.opd


def test_changed_control_net_survives_a_file(set_test_backend, tmp_path):
    lens = _lens(nurbs_norm_x=10, nurbs_norm_y=10)
    geometry = lens.surfaces[1].geometry
    geometry.fit_surface()
    plain = geometry.sag(3.0, 3.0)
    geometry.P, geometry.W = be.copy(geometry.P), be.copy(geometry.W)
    geometry.P[2, 1, 1] += 0.05
    geometry.W[2, 3] = 1.2

    loaded = _reload(lens, tmp_path)

    assert abs(float(geometry.sag(3.0, 3.0) - plain)) > 1e-3
    assert_allclose(
        loaded.surfaces[1].geometry.sag(3.0, 3.0), geometry.sag(3.0, 3.0), atol=1e-12
    )
    for value, expected in zip(_image_heights(loaded), _image_heights(lens)):
        assert_allclose(value, expected, atol=1e-12)
    assert_allclose(loaded.paraxial.f2(), lens.paraxial.f2())


@pytest.mark.parametrize("weighted", [False, True])
def test_given_control_points_survive_json(set_test_backend, weighted):
    """The net is the plane z = 0.1 x + 0.02 y, whatever its weights are."""
    x = be.array([[-6.0] * 3, [0.0] * 3, [6.0] * 3])
    y = be.transpose(x)
    options = {"weights": be.array([[1.0, 2.0, 1.0]] * 3)} if weighted else {}
    geometry = NurbsGeometry(
        CoordinateSystem(z=2.0),
        control_points=be.stack((x, y, 0.1 * x + 0.02 * y), axis=0),
        u_degree=2,
        v_degree=1,
        tol=1e-11,
        max_iter=40,
        max_stall=7,
        **options,
    )

    text = json.dumps(geometry.to_dict())  # plain numbers, without an encoder
    loaded = BaseGeometry.from_dict(json.loads(text))

    assert isinstance(loaded, NurbsGeometry)
    assert_allclose(
        loaded.sag(be.array([1.0, 4.0]), be.array([2.0, -5.0])), [0.14, 0.3]
    )
    assert_allclose(loaded.W, geometry.W)
    assert float(loaded.cs.z) == 2.0
    assert (loaded.p, loaded.q) == (2, 1)
    assert (loaded.tol, loaded.max_iter, loaded.max_stall) == (1e-11, 40, 7)
    assert not loaded.is_fitted


def test_loaded_automatic_fit_still_follows_the_aperture(set_test_backend, tmp_path):
    lens = _lens()
    lens.update_paraxial()
    loaded = _reload(lens, tmp_path)
    for optic in (lens, loaded):
        optic.set_aperture("EPD", 16)
        optic.update_paraxial()

    # The fitted patch reaches 1.25 times the semi-aperture of 8 mm.
    geometry = loaded.surfaces[1].geometry
    assert_allclose(be.max(geometry.P[0]), 10.0)
    assert_allclose(geometry.P, lens.surfaces[1].geometry.P, atol=1e-12)


def test_given_normalization_stays_fixed_after_loading(set_test_backend, tmp_path):
    lens = _lens(nurbs_norm_x=12, nurbs_norm_y=9)
    lens.surfaces[1].geometry.fit_surface()
    loaded = _reload(lens, tmp_path)
    loaded.set_aperture("EPD", 16)
    loaded.update_paraxial()
    geometry = loaded.surfaces[1].geometry
    assert_allclose(be.max(geometry.P[0]), 12.0)
    assert_allclose(be.max(geometry.P[1]), 9.0)


def test_unfitted_surface_is_fitted_after_loading(set_test_backend):
    geometry = NurbsGeometry(
        CoordinateSystem(), radius=50, nurbs_norm_x=10, nurbs_norm_y=10, n_points_u=6
    )
    loaded = BaseGeometry.from_dict(geometry.to_dict())
    loaded.fit_surface()
    assert loaded.P.shape == (3, 6, 4)
    assert_allclose(loaded.sag(3.0, 4.0), 50 - (50**2 - 5**2) ** 0.5, atol=1e-4)


def test_file_without_the_shape_names_what_is_missing(set_test_backend):
    """Earlier versions wrote only the type and the coordinate system."""
    data = {"type": "NurbsGeometry", "cs": CoordinateSystem().to_dict()}
    with pytest.raises(ValueError, match="control_points"):
        BaseGeometry.from_dict(data)
