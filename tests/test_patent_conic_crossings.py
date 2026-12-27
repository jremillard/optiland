"""Rays that start past a sphere or a conic, from fast patent lenses.

The rim of a lens surface can reach over the next surface. A ray between the two
rims has then passed the next surface already, and must travel back to it, t < 0.

- US 8,498,065 B2, "Lens system and optical apparatus" (Nikon), Example 2, Table 2: a
  50 mm F/1.45 lens of spheres. The lower rays of the edge of the field leave surface
  4 up to 2.9 mm behind the vertex of surface 5, and past its sag.
- US 9,164,261 B2, "Super wide angle lens and imaging apparatus" (FUJIFILM),
  Example 4, Table 4: the same between surfaces 4 and 5.
- US 11,372,219 B2, "Zoom lens and image pickup apparatus having the same" (Canon),
  Numerical Example 2, Surface data: behind the fisheye front lens the lower rays run
  slightly backward, and must still stop at the near side of surface 3.
- US 7,920,334 B2, "Zoom lens system, optical apparatus and method for zooming the
  same" (Nikon), Example 2, Table 2: the stop is 0.4 mm behind the vertex of surface 6.
  Only the radius and the conic constant of its asphere are used here.
"""

from __future__ import annotations

import numpy as np
import pytest

import optiland.backend as be
import optiland.surfaces._trace_plan as plan
from optiland.coordinate_system import CoordinateSystem
from optiland.geometries import StandardGeometry
from optiland.materials import IdealMaterial
from optiland.optic import Optic
from optiland.physical_apertures import RadialAperture
from optiland.rays import RealRays

from .utils import assert_allclose

# US 8,498,065 B2, Example 2: r and d in mm, and the index behind it at the d line.
NIKON_50MM = (
    (52.2387, 6.0, 1.834807),
    (565.2751, 0.1, 1.0),
    (28.1185, 4.4, 2.00069),
    (45.6886, 1.5, 1.0),
    (78.8809, 2.0, 1.86074),
    (19.8082, 9.3, 1.0),
    (be.inf, 7.7, 1.0),
    (-19.2024, 1.8, 1.805181),
    (-125.5269, 6.0, 1.788001),
    (-29.9331, 0.2, 1.0),
    (-92.9638, 5.5, 1.834807),
    (-33.8967, 0.1, 1.0),
    (112.4183, 3.3, 1.772499),
    (-161.9377, 38.48743, 1.0),
)
STOP = 7
FOCAL_LENGTH, F_NUMBER, HALF_ANGLE, IMAGE_HEIGHT = 51.61, 1.45, 23.07, 21.6

# r and k of the surface, then y and z of the start and the slope M of the ray, in the
# frame of the surface. The rays are aimed at the stop at the printed half angle.
RAYS = {
    "US8498065_example_2_surface_5": (78.8809, 0.0, -19.5268, 2.8830, 0.9883),
    "US9164261_example_4_surface_5": (5.588599, 0.0, -1.0764, 0.2510, 0.7990),
    "US7920334_example_2_surface_6": (6.0386, -0.9255, 0.0, 0.4, 0.274382),
}


def _lens():
    optic = Optic()
    optic.surfaces.add(index=0, thickness=be.inf)
    for i, (radius, distance, index) in enumerate(NIKON_50MM, start=1):
        optic.surfaces.add(
            index=i,
            radius=radius,
            thickness=distance,
            material=IdealMaterial(index),
            is_stop=i == STOP,
        )
    optic.surfaces.add(index=len(NIKON_50MM) + 1)
    optic.set_aperture("EPD", FOCAL_LENGTH / F_NUMBER)
    optic.fields.set_type("angle")
    optic.fields.add(y=0)
    optic.fields.add(y=HALF_ANGLE)
    optic.wavelengths.add(0.58756, is_primary=True)
    optic.ray_tracer.set_aiming("robust")
    return optic


def _ray(y, z, M, sign=1.0):
    return RealRays(0.0, y, sign * z, 0.0, M, sign * np.sqrt(1 - M**2), 1.0, 0.5876)


def _crossing_behind(radius, conic, y, z, M):
    """Where a ray went into the surface before its start, from a dense scan."""
    t = np.linspace(-3.0, 0.0, 30001)
    height, depth = y + M * t, z + np.sqrt(1 - M**2) * t
    root = np.sqrt(1 - (1 + conic) * height**2 / radius**2)
    gap = height**2 / (radius * (1 + root)) - depth
    (hit,) = np.flatnonzero((gap[:-1] > 0) & (gap[1:] <= 0))
    return t[hit]


def test_all_rays_of_a_fast_lens_reach_the_printed_image_height(set_test_backend):
    optic = _lens()
    assert float(optic.paraxial.f2()) == pytest.approx(FOCAL_LENGTH, rel=1e-3)
    pupil = np.linspace(-1, 0.8, 10)
    zero = np.zeros(10)
    fan = [be.array(v) for v in (zero, zero + 1, zero, pupil)]
    rays = optic.trace_generic(*fan, 0.58756)
    # The lower two were lost at surface 5.
    assert_allclose(rays.y, np.full(10, IMAGE_HEIGHT), rtol=0.01)


@pytest.mark.parametrize("sign", [1.0, -1.0])
@pytest.mark.parametrize("name", RAYS)
def test_ray_that_starts_past_a_surface_goes_back(set_test_backend, name, sign):
    # A sign of -1 is the mirror image: the ray travels toward -z.
    radius, conic, y, z, M = RAYS[name]
    expected = _crossing_behind(radius, conic, y, z, M)
    surface = StandardGeometry(CoordinateSystem(), sign * radius, conic)
    assert_allclose(surface.distance(_ray(y, z, M, sign)), [expected], atol=2e-4)


def test_ray_that_runs_slightly_backward_stops_at_the_first_crossing(set_test_backend):
    # US 11,372,219 B2, Example 2, surface 3, r = 47.796. The second crossing is on the
    # other side of the axis.
    y, z, M = -32.4252, 11.2966, 0.9995
    N = -np.sqrt(1 - M**2)
    surface = StandardGeometry(CoordinateSystem(), 47.796)
    half_b = y * M + (z - 47.796) * N
    near, far = np.sort(np.roots([1, 2 * half_b, y**2 + z**2 - 2 * 47.796 * z]))
    assert near < 5 and far > 50
    ray = RealRays(0.0, y, z, 0.0, M, N, 1.0, 0.5876)
    assert_allclose(surface.distance(ray), [near])


@pytest.mark.parametrize("r_max, ahead", [(None, False), (5.0, False), (40.0, True)])
def test_aperture_keeps_a_deep_mirror_around_its_source(set_test_backend, r_max, ahead):
    # A ray from the focus of a paraboloid, 10 mm from the vertex. The mirror has the
    # crossing ahead, at y = 34.6 mm, only if its aperture says so.
    surface = StandardGeometry(CoordinateSystem(), 20.0, -1.0)
    aperture = None if r_max is None else RadialAperture(r_max=r_max)
    distance = surface.distance(_ray(0.0, 10.0, np.sqrt(3) / 2), aperture=aperture)
    # The polar equation of a parabola: 2 f / (1 -+ cos 60 deg).
    assert_allclose(distance, [40.0 if ahead else -40.0 / 3])


def test_ray_from_before_the_surface_stops_at_the_first_crossing(set_test_backend):
    # t**2 - 12.8 t + 39 = 0 for a sphere r = 5, with the roots 5 and 7.8.
    surface = StandardGeometry(CoordinateSystem(), 5.0)
    assert_allclose(surface.distance(_ray(0.0, -3.0, 0.6)), [5.0])


@pytest.mark.parametrize("r_max", [None, 20.0, 12.0])
def test_compiled_trace_has_the_bits_of_the_generic_trace(monkeypatch, r_max):
    traced = []
    for enabled in (True, False):
        monkeypatch.setattr(plan, "_ENABLED", enabled)
        optic = _lens()
        if r_max is not None:
            optic.surfaces[5].aperture = RadialAperture(r_max=r_max)
        optic.trace(0.0, 1.0, 0.58756, num_rays=24, distribution="uniform")
        traced.append([optic.surfaces.y, optic.surfaces.opd, optic.surfaces.intensity])
    for fast, generic in zip(*traced, strict=True):
        np.testing.assert_array_equal(fast, generic)
