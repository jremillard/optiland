from __future__ import annotations

import pytest

from optiland import backend as be
from optiland.coordinate_system import CoordinateSystem
from optiland.geometries.nurbs.nurbs_geometry import NurbsGeometry
from optiland.materials.ideal import IdealMaterial
from optiland.optic.optic import Optic
from optiland.optimization.scaling.linear import LinearScaler
from optiland.optimization.variable.nurbs import (
    NurbsPointsVariable,
    NurbsWeightsVariable,
)
from optiland.optimization.variable.variable import Variable
from optiland.surfaces.standard_surface import Surface
from optiland.surfaces.surface_group import SurfaceGroup
from tests.utils import assert_allclose


@pytest.fixture
def optic(backend):
    be.set_backend(backend)
    cs = CoordinateSystem()
    geo = NurbsGeometry(cs, nurbs_norm_x=1, nurbs_norm_y=1)
    geo.fit_surface()
    air = IdealMaterial(n=1.0)
    surf = Surface(previous_surface=None, geometry=geo, material_post=air)
    sg = SurfaceGroup([surf])
    optic = Optic()
    optic.surfaces = sg
    yield optic
    be.set_backend("numpy")


@pytest.mark.parametrize("backend", be.list_available_backends())
def test_nurbs_points_variable(optic, backend):
    var = NurbsPointsVariable(optic, 0, (0, 0, 0), apply_scaling=False)
    val = var.get_value()
    assert_allclose(val, be.asarray(-1.0, dtype=val.dtype), atol=1e-6)
    var.update_value(1.0)
    val = var.get_value()
    assert_allclose(val, be.asarray(1.0, dtype=val.dtype), atol=1e-6)


@pytest.mark.parametrize("backend", be.list_available_backends())
def test_nurbs_weights_variable(optic, backend):
    var = NurbsWeightsVariable(optic, 0, (0, 0), apply_scaling=False)
    val = var.get_value()
    assert_allclose(val, be.asarray(1.0, dtype=val.dtype), atol=1e-6)
    var.update_value(2.0)
    val = var.get_value()
    assert_allclose(val, be.asarray(2.0, dtype=val.dtype), atol=1e-6)


def _scaled_variable(optic, type_name, coeff_index, **kwargs):
    """A variable with bounds 0 and 2, seen by the optimizer as 10 x + 3."""
    return Variable(
        optic,
        type_name,
        min_val=0.0,
        max_val=2.0,
        scaler=LinearScaler(factor=10.0, offset=3.0),
        surface_number=0,
        coeff_index=coeff_index,
        **kwargs,
    )


@pytest.mark.parametrize("backend", be.list_available_backends())
@pytest.mark.parametrize(
    ("type_name", "coeff_index", "attribute"),
    [("nurbs_control_point", (2, 1, 1), "P"), ("nurbs_weight", (1, 1), "W")],
)
def test_scaler_acts_on_value_and_bounds_alike(
    optic, backend, type_name, coeff_index, attribute
):
    var = _scaled_variable(optic, type_name, coeff_index)
    assert_allclose(var.bounds, (3.0, 23.0))
    # The optimizer at its upper bound puts the surface at the upper bound.
    var.update(var.bounds[1])
    assert_allclose(getattr(optic.surfaces[0].geometry, attribute)[coeff_index], 2.0)
    assert_allclose(var.value, 23.0)


@pytest.mark.parametrize("backend", be.list_available_backends())
def test_scaling_switched_off_leaves_value_and_bounds_alone(optic, backend):
    var = _scaled_variable(optic, "nurbs_weight", (1, 1), apply_scaling=False)
    assert_allclose(var.bounds, (0.0, 2.0))
    var.update(1.5)
    assert_allclose(optic.surfaces[0].geometry.W[1, 1], 1.5)
    assert_allclose(var.value, 1.5)
