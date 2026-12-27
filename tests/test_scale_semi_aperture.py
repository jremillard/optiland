"""updater.scale_system scales the semi-apertures of the surfaces."""

from __future__ import annotations

import numpy as np
import pytest

import optiland.backend as be
from optiland.optic import Optic
from optiland.optimization.operand import LensOperand

from .utils import assert_allclose


def _sphere_sag(radius, height):
    return radius - np.sign(radius) * np.sqrt(radius**2 - height**2)


@pytest.mark.parametrize("derived", [False, True])
def test_scale_semi_aperture(set_test_backend, derived):
    """The edge of the scaled lens is twice as thick, at twice the height."""
    lens = Optic()
    lens.surfaces.add(index=0, thickness=be.inf)
    lens.surfaces.add(index=1, radius=50, thickness=6, material="N-BK7", is_stop=True)
    lens.surfaces.add(index=2, radius=-80, thickness=60)
    lens.surfaces.add(index=3)
    lens.set_aperture("EPD", 24)
    lens.fields.set_type("angle")
    lens.fields.add(y=0)
    lens.wavelengths.add(0.55, is_primary=True)
    if derived:
        # The marginal ray is highest at the first surface: 24 mm / 2.
        lens.updater.update_paraxial()
    else:
        for surface in lens.surfaces[1:3]:
            surface.set_semi_aperture(12.0)

    lens.updater.scale_system(2.0)

    edge = 6 - _sphere_sag(50, 12) + _sphere_sag(-80, 12)
    assert_allclose(LensOperand.edge_thickness(lens, 1), 2 * edge)
    assert_allclose(lens.surfaces[1].semi_aperture, 24.0)

    # A new system aperture replaces a derived value only.
    assert lens.surfaces[1].semi_aperture_is_derived is derived
    lens.set_aperture("EPD", 10)
    lens.updater.update_paraxial()
    assert_allclose(lens.surfaces[1].semi_aperture, 5.0 if derived else 24.0)


def test_scale_without_semi_aperture():
    lens = Optic()
    lens.surfaces.add(index=0, thickness=np.inf)
    lens.surfaces.add(index=1, radius=50, thickness=6)
    lens.updater.scale_system(2.0)
    assert lens.surfaces[1].semi_aperture is None
