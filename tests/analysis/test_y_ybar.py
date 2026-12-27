"""Heights of the Y Y-bar diagram at a wavelength other than the primary one."""

from __future__ import annotations

import numpy as np
import pytest

import optiland.backend as be
from optiland.analysis import YYbar
from optiland.optic import Optic
from tests.utils import assert_allclose

PRIMARY, BLUE = 0.5876, 0.4358
RADIUS, THICKNESS, STOP, IMAGE = 30.0, 5.0, 4.0, 13.0


def _singlet(primary: float, object_distance: float = np.inf) -> Optic:
    """A biconvex lens with the stop 4 mm behind it."""
    optic = Optic()
    optic.surfaces.add(index=0, thickness=object_distance)
    optic.surfaces.add(index=1, radius=RADIUS, thickness=THICKNESS, material="N-SF11")
    optic.surfaces.add(index=2, radius=-RADIUS, thickness=STOP)
    optic.surfaces.add(index=3, thickness=IMAGE, is_stop=True)
    optic.surfaces.add(index=4)
    optic.set_aperture("EPD", 10)
    if np.isinf(object_distance):
        optic.fields.set_type("angle")
    else:
        optic.fields.set_type("object_height")
    optic.fields.add(y=0)
    optic.fields.add(y=5)
    for wavelength in (PRIMARY, BLUE):
        optic.wavelengths.add(wavelength, is_primary=wavelength == primary)
    return optic


def _trace_by_hand(optic: Optic, y: float, u: float, wavelength: float) -> list[float]:
    """Trace a paraxial ray from the first surface and return its heights."""
    n = be.to_numpy(optic.surfaces[1].material_post.n(wavelength)).item()
    heights = [y]
    u = (u - y * (n - 1) / RADIUS) / n
    heights.append(heights[-1] + THICKNESS * u)
    u = n * u - heights[-1] * (1 - n) / -RADIUS
    heights.append(heights[-1] + STOP * u)
    heights.append(heights[-1] + IMAGE * u)
    return heights


@pytest.mark.parametrize("object_distance", [np.inf, 100.0])
@pytest.mark.parametrize("wavelength", ["primary", PRIMARY, BLUE])
def test_heights_follow_the_index_at_the_given_wavelength(
    set_test_backend, wavelength, object_distance
):
    optic = _singlet(PRIMARY, object_distance)
    data = YYbar(optic, wavelength=wavelength).data

    # Both rays enter the lens as at the primary wavelength.
    value = PRIMARY if wavelength == "primary" else wavelength
    for name, ray in (
        ("ya", optic.paraxial.marginal_ray()),
        ("yb", optic.paraxial.chief_ray()),
    ):
        y, u = (be.to_numpy(component).ravel() for component in ray)
        expected = [y[0], *_trace_by_hand(optic, y[1], u[0], value)]
        assert_allclose(data[name], expected, atol=1e-9)


def test_the_marginal_ray_is_that_of_the_same_lens_with_another_primary_wavelength(
    set_test_backend,
):
    # With an object at infinity and a fixed entrance pupil diameter, the
    # marginal ray enters the lens in the same way at each wavelength.
    blue = YYbar(_singlet(PRIMARY), wavelength=BLUE).data["ya"]
    assert_allclose(blue, YYbar(_singlet(BLUE)).data["ya"], atol=1e-9)
    green = YYbar(_singlet(PRIMARY)).data["ya"]
    assert np.abs(be.to_numpy(green - blue))[-1] > 0.1
