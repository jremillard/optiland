"""Tests for optic_at_temperature on systems with decentered surfaces."""

from __future__ import annotations

import pytest

import optiland.backend as be
from optiland.environment import optic_at_temperature
from optiland.materials import IdealMaterial
from optiland.optic import Optic

from ..utils import assert_allclose

WAVELENGTH = 0.5876
REFERENCE = 20.0
HEATING = 100.0
MOUNT_CTE = 2e-5
GLASS_CTE = 7e-5


def _singlet(front, back, image=(0.0, 0.0)):
    """Singlet (n = 1.5) with the given (dx, dy) of front, back and image."""
    lens = Optic()
    lens.surfaces.add(index=0, thickness=be.inf)
    lens.surfaces.add(
        index=1,
        radius=50.0,
        thickness=5.0,
        material=IdealMaterial(1.5),
        is_stop=True,
        dx=front[0],
        dy=front[1],
    )
    lens.surfaces.add(index=2, radius=-60.0, thickness=40.0, dx=back[0], dy=back[1])
    lens.surfaces.add(index=3, dx=image[0], dy=image[1])
    lens.set_aperture("EPD", 5.0)
    lens.fields.set_type("angle")
    lens.fields.add(y=0.0)
    lens.wavelengths.add(WAVELENGTH, is_primary=True)
    return lens


def _heated(lens, glass_cte, mount_cte):
    return optic_at_temperature(
        lens,
        REFERENCE + HEATING,
        mount_cte=mount_cte,
        medium_cte={1: glass_cte},
    )


def test_uniform_expansion_enlarges_a_decentered_lens(set_test_backend):
    """One CTE everywhere: the hot system is the nominal one, s times larger."""
    lens = _singlet(front=(0.5, 2.0), back=(-0.3, 3.0))
    hot = _heated(lens, GLASS_CTE, GLASS_CTE)
    nominal, expanded = (
        optic.trace_generic(0.0, 0.0, 0.0, 0.0, WAVELENGTH) for optic in (lens, hot)
    )
    s = 1.0 + GLASS_CTE * HEATING
    assert_allclose(expanded.x, nominal.x * s, rtol=1e-10)
    assert_allclose(expanded.y, nominal.y * s, rtol=1e-10)


@pytest.mark.parametrize("axis", ["x", "y"])
def test_mount_carries_the_lens_and_glass_its_own_wedge(set_test_backend, axis):
    decenters = {"front": 2.0, "back": 3.0, "image": 4.0}
    lens = _singlet(
        **{k: (v, 0.0) if axis == "x" else (0.0, v) for k, v in decenters.items()}
    )
    hot = _heated(lens, GLASS_CTE, MOUNT_CTE)
    front = 2.0 * (1.0 + MOUNT_CTE * HEATING)
    expected = [
        front,
        front + 1.0 * (1.0 + GLASS_CTE * HEATING),
        4.0 * (1.0 + MOUNT_CTE * HEATING),
    ]
    actual = [getattr(hot.surfaces[i].geometry.cs, axis) for i in (1, 2, 3)]
    for value, reference in zip(actual, expected, strict=True):
        assert_allclose(value, reference, rtol=1e-12)
    # The nominal lens is not changed.
    assert_allclose(getattr(lens.surfaces[1].geometry.cs, axis), 2.0)


def test_rigid_mount_keeps_a_decentered_lens_in_place(set_test_backend):
    lens = _singlet(front=(0.0, 2.0), back=(0.0, 2.0))
    hot = _heated(lens, GLASS_CTE, 0.0)
    for index in (1, 2):
        assert_allclose(hot.surfaces[index].geometry.cs.y, 2.0, rtol=1e-14)
