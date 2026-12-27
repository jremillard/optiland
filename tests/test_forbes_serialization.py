"""A lens with a Forbes surface keeps its shape when it is saved and loaded."""

from __future__ import annotations

import json

import pytest

import optiland.backend as be
from optiland.coordinate_system import CoordinateSystem
from optiland.fileio import load_optiland_file, save_optiland_file
from optiland.geometries.base import BaseGeometry
from optiland.optic import Optic
from tests.utils import assert_allclose

Q = {"surface_type": "forbes_qbfs", "radial_terms": {0: 0.1, 2: 0.01}}
Q2D = {
    "surface_type": "forbes_q2d",
    "freeform_coeffs": {("a", 0, 0): 0.1, ("a", 2, 1): 0.03, ("b", 1, 1): 0.02},
}


def _lens(surface, radius=50.0, conic=-0.5, norm_radius=10.0):
    lens = Optic()
    lens.surfaces.add(index=0, thickness=be.inf)
    lens.surfaces.add(
        index=1,
        radius=radius,
        conic=conic,
        norm_radius=norm_radius,
        thickness=5,
        material="N-BK7",
        is_stop=True,
        **surface,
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


def _assert_same_rays(lens, expected):
    pupil = be.array([-0.9, -0.3, 0.5, 1.0]), be.array([0.2, 0.0, -0.7, 0.0])
    rays, reference = (
        optic.trace_generic(0.0, 0.0, *pupil, 0.55) for optic in (lens, expected)
    )
    for name in ("x", "y", "opd"):
        assert_allclose(getattr(rays, name), getattr(reference, name), atol=1e-12)


@pytest.mark.parametrize("surface", [Q, Q2D], ids=["q", "q2d"])
def test_forbes_lens_traces_the_same_after_loading(set_test_backend, tmp_path, surface):
    lens = _lens(surface)
    _assert_same_rays(_reload(lens, tmp_path), lens)


@pytest.mark.parametrize(
    "surface",
    [
        {"surface_type": "forbes_qbfs", "radial_terms": {0: 0.1}},
        {"surface_type": "forbes_q2d", "freeform_coeffs": {("a", 0, 0): 0.1}},
    ],
    ids=["q", "q2d"],
)
def test_loaded_first_term_has_its_closed_form_sag(set_test_backend, tmp_path, surface):
    """On a plane, the first term is a u^2 (1 - u^2)."""
    loaded = _reload(_lens(surface, radius=be.inf, conic=0.0), tmp_path)
    geometry = loaded.surfaces[1].geometry
    assert_allclose(geometry.sag(3.0, 4.0), 0.1 * 0.25 * 0.75, atol=1e-12)


@pytest.mark.parametrize("surface", [Q, Q2D], ids=["q", "q2d"])
def test_changes_after_construction_are_saved(set_test_backend, tmp_path, surface):
    """An optimizer and the setters change the geometry, not its configuration."""
    lens = _lens(surface)
    lens.updater.set_radius(70.0, 1)
    lens.updater.set_conic(-2.0, 1)
    lens.updater.set_norm_radius(12.0, 1)
    geometry = lens.surfaces[1].geometry
    if surface is Q:
        geometry.radial_terms[2] = be.array(0.05)
    else:
        geometry.freeform_coeffs["b", 1, 1] = be.array(0.05)

    loaded = _reload(lens, tmp_path)

    _assert_same_rays(loaded, lens)
    restored = loaded.surfaces[1].geometry
    assert float(restored.radius) == 70.0
    assert float(restored.k) == -2.0
    assert float(restored.norm_radius) == 12.0


@pytest.mark.parametrize("surface", [Q, Q2D], ids=["q", "q2d"])
@pytest.mark.parametrize(
    ("given", "after"),
    [(None, 1.25 * 8), (11.0, 11.0)],
    ids=["automatic", "given"],
)
def test_loaded_normalization_follows_the_aperture_only_if_automatic(
    set_test_backend, tmp_path, surface, given, after
):
    """The automatic radius is 1.25 times the semi-aperture."""
    lens = _lens(surface, norm_radius=given)
    lens.updater.update_paraxial()
    loaded = _reload(lens, tmp_path)
    for optic in (lens, loaded):
        optic.set_aperture("EPD", 16)
        optic.updater.update_paraxial()

    assert_allclose(loaded.surfaces[1].geometry.norm_radius, after)
    _assert_same_rays(loaded, lens)


def test_automatic_normalization_survives_before_the_first_update(set_test_backend):
    geometry = _lens(Q, norm_radius=None).surfaces[1].geometry
    loaded = BaseGeometry.from_dict(geometry.to_dict())
    loaded.update_normalization(4.0)
    assert_allclose(loaded.norm_radius, 5.0)


def test_file_of_an_earlier_version_loads(set_test_backend):
    """Q surfaces were saved in this form, but could not be traced."""
    text = json.dumps(
        {
            "type": "ForbesQNormalSlopeGeometry",
            "cs": CoordinateSystem().to_dict(),
            "surface_config": {
                "radius": float("inf"),
                "conic": 0.0,
                "norm_radius": 10.0,
                "terms": {"0": 0.1},
            },
            "solver_config": {"tol": 1e-10, "max_iter": 100},
        }
    )
    geometry = BaseGeometry.from_dict(json.loads(text))
    assert_allclose(geometry.sag(3.0, 4.0), 0.1 * 0.25 * 0.75, atol=1e-12)
    geometry.update_normalization(4.0)
    assert_allclose(geometry.norm_radius, 10.0)  # fixed, as it always was
