"""updater.scale_system must also scale what the next updater.update() applies."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from optiland.samples.objectives import CookeTriplet

from .utils import assert_allclose


def _radii_and_thicknesses(lens):
    radii = [float(surface.geometry.radius) for surface in lens.surfaces[1:]]
    gaps = [float(lens.surfaces.get_thickness(i)[0]) for i in range(1, 7)]
    return np.array(radii), np.array(gaps)


@pytest.mark.parametrize(
    "add",
    [
        lambda lens: lens.pickups.add(1, "thickness", 3, scale=1, offset=-2.0),
        lambda lens: lens.pickups.add(1, "radius", 3, scale=-1.5, offset=10.0),
        lambda lens: lens.pickups.add(1, "conic", 3, scale=1, offset=-0.5),
        lambda lens: lens.solves.add("marginal_ray_height", 7, 0.5),
        lambda lens: lens.solves.add("chief_ray_height", 7, 15.0),
        lambda lens: lens.solves.add("marginal_ray_angle", 6, -0.1),
        lambda lens: lens.solves.add("quick_focus"),
    ],
    ids=["gap", "radius", "conic", "marginal", "chief", "angle", "focus"],
)
def test_update_after_scale_keeps_the_scaled_lens(set_test_backend, add):
    """Pickups and solves must agree with the lens that is 10 times larger."""
    lens = CookeTriplet()
    add(lens)
    radii, gaps = _radii_and_thicknesses(lens)
    conic = float(lens.surfaces[3].geometry.k)

    lens.updater.scale_system(10.0)
    lens.updater.update()

    new_radii, new_gaps = _radii_and_thicknesses(lens)
    assert_allclose(new_radii, 10.0 * radii)
    assert_allclose(new_gaps, 10.0 * gaps)
    assert_allclose(lens.surfaces[3].geometry.k, conic)


def test_scale_warns_about_a_pickup_offset_of_unknown_unit():
    lens = CookeTriplet()
    path = "surfaces.surfaces[i].geometry.cs.y"
    lens.pickups.add(1, path, 2)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        lens.updater.scale_system(2.0)

    lens.pickups.add(1, path, 3, offset=0.1)
    with pytest.warns(UserWarning, match="on surface 3 was not scaled"):
        lens.updater.scale_system(2.0)
    assert lens.pickups.pickups[1].offset == 0.1


def test_scaled_configurations_keep_their_link():
    """A pickup from another optic holds when both optics are scaled."""
    first, second = CookeTriplet(), CookeTriplet()
    second.pickups.add(1, "thickness", 3, offset=-2.0, source_optic=first)
    expected = 10.0 * _radii_and_thicknesses(second)[1]
    for lens in (first, second):
        lens.updater.scale_system(10.0)
    second.updater.update()
    assert_allclose(_radii_and_thicknesses(second)[1], expected)
