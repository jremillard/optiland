from __future__ import annotations

import pytest

from optiland import backend as be
from optiland.coordinate_system import CoordinateSystem
from optiland.geometries.nurbs.nurbs_geometry import NurbsGeometry
from optiland.materials.ideal import IdealMaterial
from optiland.optic.optic import Optic
from optiland.optimization.scaling.linear import LinearScaler
from optiland.optimization import OptimizationProblem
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


def _fitted_lens(radius=60.0):
    """A singlet whose NURBS front is fitted to a sphere at each paraxial update."""
    lens = Optic()
    lens.surfaces.add(index=0, thickness=be.inf)
    lens.surfaces.add(
        index=1,
        surface_type="nurbs",
        radius=radius,
        thickness=5.0,
        material=IdealMaterial(n=1.5),
        is_stop=True,
        n_points_u=5,
        n_points_v=5,
    )
    lens.surfaces.add(index=2, thickness=100.0)
    lens.surfaces.add(index=3)
    lens.set_aperture("EPD", 10.0)
    lens.fields.set_type("angle")
    lens.fields.add(y=0)
    lens.wavelengths.add(0.55, is_primary=True)
    lens.updater.update_paraxial()
    return lens


def _ray_height(lens):
    return be.to_numpy(lens.trace_generic(0.0, 0.0, 0.0, 0.5, 0.55).y).item()


@pytest.mark.parametrize(
    "name, index, value",
    [("nurbs_control_point", (2, 2, 2), 0.1), ("nurbs_weight", (2, 2), 3.0)],
)
def test_paraxial_update_keeps_the_value_of_a_nurbs_variable(
    set_test_backend, name, index, value
):
    lens = _fitted_lens()
    nominal = _ray_height(lens)
    problem = OptimizationProblem()
    problem.add_variable(lens, name, surface_number=1, coeff_index=index)
    problem.variables[0].update(value)
    edited = _ray_height(lens)
    assert abs(edited - nominal) > 1e-3

    lens.updater.update_paraxial()

    geometry = lens.surfaces[1].geometry
    assert_allclose((geometry.P if len(index) == 3 else geometry.W)[index], value)
    assert_allclose(_ray_height(lens), edited)


def test_paraxial_update_still_fits_an_unedited_nurbs(set_test_backend):
    """The fit follows the aperture until a variable changes the net."""
    lens = _fitted_lens()
    problem = OptimizationProblem()
    problem.add_variable(
        lens, "nurbs_control_point", surface_number=1, coeff_index=(2, 2, 2)
    )
    lens.set_aperture("EPD", 20.0)
    lens.updater.update_paraxial()

    geometry = lens.surfaces[1].geometry
    assert_allclose(geometry.P[0, -1, 0], 12.5)  # 1.25 times the semi-aperture
    x, y = 6.0, 3.0
    sphere = 60.0 - (60.0**2 - x**2 - y**2) ** 0.5
    assert_allclose(geometry.sag(be.array([x]), be.array([y])), [sphere], atol=1e-3)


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
