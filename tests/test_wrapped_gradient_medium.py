"""A wrapped gradient-index medium flips and scales with its lens."""

from __future__ import annotations

import numpy as np
import pytest

import optiland.backend as be
from optiland.materials import (
    GradientMaterial,
    IdealMaterial,
    MaterialAtConditions,
    OffsetMaterial,
)
from optiland.optic import Optic
from optiland.propagation.grin import GRINPropagation
from optiland.rays import RealRays

from .utils import assert_allclose

N0, NR2, NZ1, NZ2 = 1.6, -0.004, 0.01, 0.0005
DELTA = 0.002

WRAPPERS = pytest.mark.parametrize(
    "wrap,delta",
    [
        (lambda medium: OffsetMaterial(medium, DELTA), DELTA),
        (lambda medium: MaterialAtConditions(medium, 40.0), 0.0),
        (lambda medium: OffsetMaterial(MaterialAtConditions(medium, 40), DELTA), DELTA),
    ],
    ids=["offset", "conditions", "nested"],
)


def _medium(**kwargs):
    return GradientMaterial(n0=N0, nr2=NR2, nz1=NZ1, nz2=NZ2, **kwargs)


def _index(x, y, z):
    return N0 + NR2 * (x**2 + y**2) + NZ1 * z + NZ2 * z**2


def _lens(medium, front, back, thickness):
    optic = Optic()
    optic.surfaces.add(index=0, thickness=np.inf)
    optic.surfaces.add(index=1, radius=front, thickness=thickness, material=medium)
    optic.surfaces.add(index=2, radius=back, thickness=10.0, is_stop=True)
    optic.surfaces.add(index=3)
    optic.set_aperture("EPD", 4.0)
    return optic


def _trace(optic, y, z):
    rays = RealRays(0.0, y, z, 0.0, 0.0, 1.0, 1.0, 0.55)
    optic.surfaces.trace(rays)
    return rays


@WRAPPERS
def test_medium_follows_the_index_law(set_test_backend, wrap, delta):
    medium = wrap(_medium())
    x, y, z = be.array([0.0, 1.0, -2.0]), be.array([0.0, 0.5, 1.5]), be.array([0, 3, 8])

    n, *_, dn_dz = medium.flipped(8.0).index_and_gradient(x, y, z, 0.55)
    assert_allclose(n, _index(x, y, 8.0 - z) + delta)
    assert_allclose(dn_dz, -(NZ1 + 2 * NZ2 * (8.0 - z)))

    n, *_, dn_dz = medium.scaled(2.5).index_and_gradient(x, y, z, 0.55)
    assert_allclose(n, _index(x / 2.5, y / 2.5, z / 2.5) + delta)
    assert_allclose(dn_dz, (NZ1 + 2 * NZ2 * z / 2.5) / 2.5)

    # The original may also be the medium behind another surface.
    assert_allclose(
        medium.index_and_gradient(x, y, z, 0.55)[0], _index(x, y, z) + delta
    )


@WRAPPERS
def test_flipped_lens_traces_as_the_lens_built_turned_around(
    set_test_backend, wrap, delta
):
    thickness = 8.0
    optic = _lens(wrap(_medium()), 40.0, -60.0, thickness)
    optic.updater.flip()

    # n(t - z), expanded by hand.
    turned = GradientMaterial(
        n0=N0 + delta + NZ1 * thickness + NZ2 * thickness**2,
        nr2=NR2,
        nz1=-NZ1 - 2 * NZ2 * thickness,
        nz2=NZ2,
    )
    result = _trace(optic, 2.0, -5.0)
    expected = _trace(_lens(turned, 60.0, -40.0, thickness), 2.0, -5.0)
    # The image may be at another distance: compare the ray as a line.
    assert_allclose(result.M, expected.M)
    assert_allclose(
        result.y - result.z * result.M / result.N,
        expected.y - expected.z * expected.M / expected.N,
    )


@WRAPPERS
def test_scaled_lens_is_similar(set_test_backend, wrap, delta):
    scale = 2.5
    optic = _lens(wrap(_medium()), 40.0, -60.0, 8.0)
    before = _trace(optic, 2.0, -5.0)
    optic.updater.scale_system(scale)
    after = _trace(optic, 2.0 * scale, -5.0 * scale)
    assert_allclose(after.M, before.M)
    assert_allclose(after.y, scale * before.y)
    assert_allclose(after.opd, scale * before.opd)


@WRAPPERS
def test_integrator_settings_are_kept(wrap, delta):
    medium = wrap(_medium(propagation_model=GRINPropagation(0.2, 300)))
    assert medium.flipped(8.0).propagation_model.step_size == 0.2
    model = medium.scaled(2.5).propagation_model
    assert (model.step_size, model.max_steps) == (0.5, 300)


def test_own_propagation_model_of_the_wrapper_is_kept():
    medium = OffsetMaterial(
        _medium(), DELTA, propagation_model=GRINPropagation(0.2, 300)
    )
    assert medium.flipped(8.0).propagation_model.step_size == 0.2
    assert medium.scaled(2.5).propagation_model.step_size == 0.5


@WRAPPERS
def test_wrapped_glass_is_returned_as_is(wrap, delta):
    glass = wrap(IdealMaterial(1.5))
    assert glass.flipped(8.0) is glass
    assert glass.scaled(2.5) is glass
