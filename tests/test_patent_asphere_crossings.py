"""The edge of the field of four patent lenses, whose steep aspheres mislead Newton.

The chief ray at the printed half angle of view must land at the printed image
height. In each lens it does so only if the ray stops at the right crossing of one
asphere. The base conic of that asphere, where the Newton-Raphson iteration starts,
sends the iteration to another crossing, or to none.

- US 7,920,334 B2, "Zoom lens system, optical apparatus and method for zooming the
  same" (Nikon), Example 2, Table 2, wide-angle end. The stop is 0.4 mm inside the
  sag of surface 6, so the ray travels back to it. The patent prints K = 1 + k.
- US 11,262,546 B2, "Imaging lens comprising seven lenses ..." (Tokyo Visionary
  Optics), Example 4, Table 4. The ray misses the base conic of surface 13.
- US 11,169,363 B2, "Imaging lens" (Tokyo Visionary Optics), Example 5, Table 5. The
  ray crosses surface 15 three times, and the iteration ended at the third.
- US 12,000,982 B2, "Camera optical lens" (Raytech Optical), Embodiment 4, Tables 13,
  14 and 17. The iteration ended behind the ray at surface R6.

Single surfaces of two more patents:

- US 9,285,573 B2, "Zoom lens system, imaging device and camera" (Panasonic),
  Tables 7 and 8, surface 7.
- US 11,867,883 B2, "Camera optical lens" (Changzhou Raytech Optronics), Embodiment 1,
  Tables 1 and 2, surface R1.
"""

from __future__ import annotations

import numpy as np
import pytest

import optiland.backend as be
import optiland.surfaces._trace_plan as plan
from optiland.backend.numpy_backend import _crossing_check
from optiland.coordinate_system import CoordinateSystem
from optiland.geometries import EvenAsphere, _crossing_search
from optiland.materials import IdealMaterial
from optiland.optic import Optic
from optiland.physical_apertures import RadialAperture
from optiland.rays import RealRays

from .utils import assert_allclose

# Each row is a surface: r and d in mm, the index of the medium behind it at the d
# line, the conic constant k, and A4, A6, A8, ...
ZOOM_LENS = (
    (43.1896, 1.2, 1.864, 0.0, []),
    (4.8257, 2.4, 1.0, -0.8771, [0.00022015, 4.9684e-06, -1.7078e-07, 2.6585e-09]),
    (9.725, 1.7, 1.92286, 0.0, []),
    (21.35, 13.97549, 1.0, 0.0, []),
    (be.inf, -0.4, 1.0, 0.0, []),
    (6.0386, 1.4, 1.79668, -0.9255, [0.00026933, 4.006e-06]),
    (40.05, 0.1, 1.0, 0.0, []),
    (5.1698, 1.55, 1.755, 0.0, []),
    (20703.652, 0.4, 2.0033, 0.0, []),
    (3.5377, 0.6, 1.0, 0.0, []),
    (21.6274, 1.35, 1.48749, 0.0, []),
    (-11.5997, 4.95223, 1.0, 0.0, []),
    (15.873, 1.45, 1.603, 0.0, []),
    (-127.5792, 1.99866, 1.0, 0.0, []),
    (be.inf, 0.25, 1.5168, 0.0, []),
    (be.inf, 0.5, 1.0, 0.0, []),
    (be.inf, 0.5, 1.5168, 0.0, []),
    (be.inf, 0.6, 1.0, 0.0, []),
)
PHONE_LENS_A = (
    (be.inf, -0.5, 1.0, 0.0, []),
    (
        1.8065,
        0.8491,
        1.544,
        -0.8713574,
        [
            0.01799885,
            0.006323573,
            0.0003132314,
            -0.006012494,
            0.007225464,
            -0.002845889,
        ],
    ),
    (
        3.2421,
        0.0261,
        1.0,
        5.187932,
        [-0.2002685, 0.09129184, -0.04320646, 0.04912646, -0.04271509, 0.01013785],
    ),
    (
        3.317,
        0.22,
        1.635,
        6.083215,
        [-0.2028143, 0.07899209, 0.005096319, 0.01817053, -0.0349394, 0.01052729],
    ),
    (
        4.3717,
        0.2277,
        1.0,
        -34.4422,
        [0.0278448, -0.006085758, -0.01163409, 0.1270235, -0.1499087, 0.060854],
    ),
    (be.inf, 0.1916, 1.0, 0.0, []),
    (
        166.7452,
        0.4804,
        1.544,
        0.0,
        [-0.04075504, -0.0003584771, 0.01375507, -0.08052377, 0.05900914, -0.01505322],
    ),
    (
        -2.3591,
        0.0363,
        1.0,
        2.387611,
        [0.2855199, -0.5560832, 0.78878, -0.8598284, 0.5183157, -0.1203122],
    ),
    (
        -2.35,
        0.2772,
        1.661,
        -7.790143,
        [
            0.2078458,
            -0.5955869,
            0.8858175,
            -0.9456142,
            0.5905899,
            -0.1688144,
            0.01330899,
        ],
    ),
    (
        -19.0856,
        0.2864,
        1.0,
        0.0,
        [
            -0.01883962,
            -0.01552552,
            -0.05606952,
            0.1103371,
            -0.07565305,
            0.02023766,
            -0.001195161,
        ],
    ),
    (
        5.9898,
        0.3497,
        1.661,
        -0.2054055,
        [
            -0.2497532,
            0.2607081,
            -0.2041775,
            0.01440439,
            0.08051068,
            -0.04502192,
            0.007160001,
        ],
    ),
    (
        2.4671,
        0.1234,
        1.0,
        -0.01831057,
        [
            -0.4331916,
            0.4068323,
            -0.4098793,
            0.2525492,
            -0.08287436,
            0.01382136,
            -0.0009471705,
        ],
    ),
    (
        2.5287,
        0.5173,
        1.614,
        0.6118166,
        [
            -0.1461394,
            0.1209365,
            -0.1371253,
            0.05474855,
            -0.008801273,
            0.0005810112,
            -2.823235e-05,
        ],
    ),
    (
        -2.8414,
        0.4126,
        1.0,
        -29.43461,
        [
            -0.002759665,
            0.126027,
            -0.1396376,
            0.06238795,
            -0.01413217,
            0.001608719,
            -7.304324e-05,
        ],
    ),
    (
        -2.5813,
        0.3994,
        1.584,
        -17.66004,
        [
            -0.2353954,
            0.1374028,
            -0.03186736,
            0.001613419,
            0.0006082489,
            -0.0001073754,
            5.240848e-06,
        ],
    ),
    (
        2.8295,
        0.4,
        1.0,
        -2.522795,
        [
            -0.1919556,
            0.1244629,
            -0.05390315,
            0.01419125,
            -0.002173418,
            0.0001766214,
            -5.861839e-06,
        ],
    ),
    (be.inf, 0.21, 1.517, 0.0, []),
    (be.inf, 0.2613, 1.0, 0.0, []),
)
PHONE_LENS_B = (
    (
        2.8601,
        0.24,
        1.544,
        -7.119618,
        [-0.0758426, -0.06039722, 0.07129003, -0.04673708, 0.02077377, -0.003946518],
    ),
    (
        9.8706,
        0.19,
        1.0,
        0.0,
        [0.04212414, -0.1144875, 0.06549679, -0.03958054, 0.02666707, -0.007073556],
    ),
    (be.inf, -0.15, 1.0, 0.0, []),
    (
        4.2527,
        0.5253,
        1.544,
        13.2388,
        [0.1661576, -0.08533486, 0.0309331, -0.02883378, 0.009995412],
    ),
    (
        -8.0121,
        0.033,
        1.0,
        0.0,
        [-0.02941222, 0.1400833, -0.1463996, 0.06242907, -0.03192561, 0.02640954],
    ),
    (
        4.4226,
        0.24,
        1.671,
        0.0,
        [-0.08855759, 0.2090077, -0.2067023, 0.05009526, 0.0223609, 0.0006741982],
    ),
    (
        2.2934,
        0.5798,
        1.0,
        -5.770253,
        [0.01602557, 0.06848954, 0.02667041, -0.08505825, 0.03610562, 0.0176361],
    ),
    (
        5.9367,
        0.24,
        1.635,
        0.0,
        [
            -0.16656,
            0.1561221,
            -0.2557359,
            0.2214793,
            -0.08311034,
            0.004501481,
            0.002945119,
        ],
    ),
    (
        5.0517,
        0.2821,
        1.0,
        0.0,
        [
            -0.1595458,
            0.09965457,
            -0.07869376,
            -0.0105878,
            0.04657178,
            -0.0220051,
            0.003540119,
        ],
    ),
    (
        -2.7123,
        0.4528,
        1.544,
        -2.669948,
        [-0.1142745, 0.1388004, -0.1182545, 0.05291877, -0.007601432],
    ),
    (
        -1.5814,
        0.03,
        1.0,
        -1.376121,
        [
            -0.09623048,
            0.1748223,
            -0.2981512,
            0.3010704,
            -0.1554546,
            0.04003229,
            -0.004096957,
        ],
    ),
    (
        110.7996,
        0.4422,
        1.65,
        0.0,
        [
            0.07144468,
            -0.1250066,
            0.07822683,
            -0.02693368,
            0.003510244,
            7.511942e-05,
            -3.028343e-05,
        ],
    ),
    (
        -386.2523,
        0.3341,
        1.0,
        0.0,
        [
            0.0620317,
            -0.1047211,
            0.06673987,
            -0.024777,
            0.005050589,
            -0.0005134509,
            1.995363e-05,
        ],
    ),
    (
        3.2983,
        0.4882,
        1.544,
        -0.07901102,
        [
            -0.2950687,
            0.1208786,
            -0.03649851,
            0.0088401,
            -0.001405462,
            0.0001207896,
            -4.18053e-06,
        ],
    ),
    (
        1.2815,
        0.5,
        1.0,
        -4.970906,
        [
            -0.1393296,
            0.06486657,
            -0.02114458,
            0.004264996,
            -0.0004984456,
            3.027275e-05,
            -7.261609e-07,
        ],
    ),
    (be.inf, 0.21, 1.517, 0.0, []),
    (be.inf, 0.442, 1.0, 0.0, []),
)
PHONE_LENS_C = (
    (be.inf, 0.016, 1.0, 0.0, []),
    (
        2.046,
        0.706,
        1.5444,
        -0.91193,
        [-0.037039, 0.4022, -7.6702, 79.041, -511.01, 2066.1, -5060.1, 6844.5, -3920.2],
    ),
    (
        -7.431,
        0.098,
        1.0,
        93.364,
        [-0.078346, -1.8299, 19.542, -135.5, 592.61, -1631.3, 2749.3, -2593.6, 1048.2],
    ),
    (
        -42.163,
        0.211,
        1.661,
        -886.89,
        [-0.1137, -0.72476, 4.4519, -16.182, 7.2595, 143.83, -485.99, 655.42, -336.74],
    ),
    (
        4.851,
        0.171,
        1.0,
        0.66649,
        [-0.053902, -0.1808, 2.8696, -18.219, 62.609, -135.76, 187.26, -151.49, 54.632],
    ),
    (
        18.471,
        0.395,
        1.5444,
        124.95,
        [-0.3404, 1.1121, -7.1623, 33.245, -103.51, 205.36, -253.53, 176.07, -50.745],
    ),
    (
        18.396,
        0.372,
        1.0,
        -194.72,
        [-0.31728, 0.74093, -4.4928, 16.986, -40.67, 61.265, -56.613, 29.156, -6.2872],
    ),
    (
        -24.332,
        0.496,
        1.5346,
        173.13,
        [0.25104, -1.7699, 5.9628, -14.054, 21.584, -20.993, 12.349, -3.9511, 0.51735],
    ),
    (
        -1.352,
        0.127,
        1.0,
        -1.5193,
        [
            -0.17828,
            0.89742,
            -2.6024,
            4.4509,
            -4.9847,
            3.7202,
            -1.7316,
            0.44539,
            -0.047914,
        ],
    ),
    (
        0.687,
        0.258,
        1.5346,
        -4.9809,
        [
            -0.43855,
            0.13056,
            0.095757,
            -0.085964,
            0.024586,
            -0.0010552,
            -0.00094009,
            0.00020116,
            -1.283e-05,
        ],
    ),
    (
        0.457,
        0.631,
        1.0,
        -2.4613,
        [
            -0.38674,
            0.36425,
            -0.23001,
            0.099093,
            -0.028815,
            0.0055124,
            -0.00066142,
            4.4951e-05,
            -1.3166e-06,
        ],
    ),
    (be.inf, 0.21, 1.5168, 0.0, []),
    (be.inf, 0.257, 1.0, 0.0, []),
)

# The rows, the index of the stop, and the printed f, F-number, half angle of view and
# image height.
LENSES = {
    "US7920334_example_2": (ZOOM_LENS, 5, 5.15, 2.80, 38.50, 3.9),
    "US11262546_example_4": (PHONE_LENS_A, 1, 4.32, 1.68, 38.8, 3.53),
    "US11169363_example_5": (PHONE_LENS_B, 3, 4.21, 2.13, 39.5, 3.53),
    "US12000982_embodiment_4": (PHONE_LENS_C, 1, 2.626, 2.25, 44.5, 2.92),
}

# Chief rays at single surfaces: r, k and A4, A6, ... of the surface, then y and z of
# the start and the slope M of the ray, in the frame of the surface.
RAYS = {
    # The stop is behind the vertex.
    "US7920334_surface_6": (*ZOOM_LENS[5][::3], ZOOM_LENS[5][4], 0.0, 0.4, 0.274382),
    # The ray misses the base conic.
    "US11262546_surface_13": (
        *PHONE_LENS_A[12][::3],
        PHONE_LENS_A[12][4],
        1.494048,
        -0.453693,
        0.752769,
    ),
    # The ray meets the surface three times ahead.
    "US11169363_surface_15": (
        *PHONE_LENS_B[14][::3],
        PHONE_LENS_B[14][4],
        1.924996,
        -1.108721,
        0.628638,
    ),
    # A crossing behind the ray is as near as the one ahead.
    "US9285573_surface_7": (
        -56.7078,
        0.0,
        [-1.78054e-4, 4.87857e-5, -1.92618e-6, 3.11771e-8, -1.98035e-10],
        -6.773119,
        -0.288656,
        0.965483,
    ),
}
# Surface R1 of US 11,867,883 B2: r, k and A4, A6, ...
VERTEX_SURFACE = (
    1.31,
    -0.59619,
    [
        0.042137,
        -0.0013221,
        0.25597,
        -1.4891,
        5.807,
        -13.816,
        19.573,
        -15.167,
        5.0841,
    ],
)


def _optic(rows, stop, focal_length, f_number, half_angle, _height=None):
    optic = Optic()
    optic.surfaces.add(index=0, thickness=be.inf)
    for i, (radius, distance, index, conic, terms) in enumerate(rows, start=1):
        shape = {}
        if terms:
            # The first coefficient is that of r^2, which the patents do not use.
            shape = {"surface_type": "even_asphere", "coefficients": [0.0, *terms]}
        optic.surfaces.add(
            index=i,
            radius=radius,
            thickness=distance,
            conic=conic,
            material=IdealMaterial(index),
            is_stop=i == stop,
            **shape,
        )
    optic.surfaces.add(index=len(rows) + 1)
    optic.set_aperture("EPD", focal_length / f_number)
    optic.fields.set_type("angle")
    optic.fields.add(y=0)
    optic.fields.add(y=half_angle)
    optic.wavelengths.add(0.58756, is_primary=True)
    return optic


def _surface(radius, conic, terms):
    return EvenAsphere(CoordinateSystem(), radius, conic, coefficients=[0.0, *terms])


def _ray(y, z, M, before=0.0, sign=1.0):
    """A ray in the y-z plane that starts a distance before the point (y, z)."""
    N = np.sqrt(1 - M**2)
    start = (0.0, y - before * M, sign * (z - before * N))
    return RealRays(*start, 0.0, M, sign * N, 1.0, 0.5876)


def _crossings(surface, y, z, M):
    """The crossings of a ray where it goes into the surface, from a dense scan."""
    t = np.linspace(-4.0, 4.0, 80001)
    height = be.array(y + M * t)
    gap = be.to_numpy(surface.sag(be.zeros_like(height), height)) - z
    gap = gap - np.sqrt(1 - M**2) * t
    return t[np.flatnonzero((gap[:-1] > 0) & (gap[1:] <= 0))]


def _right_crossing(surface, y, z, M):
    """The first of the crossings ahead, or the nearest behind a start past them."""
    crossings = _crossings(surface, y, z, M)
    if z > float(be.to_numpy(surface.sag(be.array([0.0]), be.array([y])))[0]):
        return crossings[crossings < 0][-1]
    return crossings[crossings > 0][0]


@pytest.mark.parametrize("name", LENSES)
def test_chief_ray_lands_at_the_printed_image_height(set_test_backend, name):
    optic = _optic(*LENSES[name])
    _, _, focal_length, _, _, height = LENSES[name]

    # The focal length shows that the lens is the printed one.
    assert float(optic.paraxial.f2()) == pytest.approx(focal_length, rel=2e-3)
    ray = optic.trace_generic(0.0, 1.0, 0.0, 0.0, 0.58756)
    assert float(be.to_numpy(ray.y)[0]) == pytest.approx(height, rel=0.01)


@pytest.mark.parametrize("name", RAYS)
def test_ray_stops_at_the_right_crossing(set_test_backend, name):
    *shape, y, z, M = RAYS[name]
    surface = _surface(*shape)
    expected = _right_crossing(surface, y, z, M)
    assert_allclose(surface.distance(_ray(y, z, M)), [expected], atol=2e-4)


@pytest.mark.parametrize("name", RAYS)
def test_mirror_image_has_the_same_distance(set_test_backend, name):
    # A ray that travels toward -z, as after a mirror.
    radius, conic, terms, y, z, M = RAYS[name]
    mirrored = _surface(-radius, conic, [-a for a in terms])
    expected = _right_crossing(_surface(radius, conic, terms), y, z, M)
    distance = mirrored.distance(_ray(y, z, M, sign=-1.0))
    assert_allclose(distance, [expected], atol=2e-4)


@pytest.mark.parametrize("before", [10.0, 1000.0])
@pytest.mark.parametrize("name", list(RAYS)[1:])
def test_ray_from_afar_has_the_same_crossing(set_test_backend, name, before):
    # Far from the axis the polynomial is large, and the ray starts past the surface.
    *shape, y, z, M = RAYS[name]
    surface = _surface(*shape)
    expected = before + _right_crossing(surface, y, z, M)
    distance = surface.distance(_ray(y, z, M, before))
    assert_allclose(distance, [expected], atol=2e-4)


def test_ray_from_the_vertex_does_not_move(set_test_backend):
    """The stop of US 11,867,883 B2, Embodiment 1, is at the next vertex."""
    surface = _surface(*VERTEX_SURFACE)
    assert_allclose(surface.distance(_ray(0.0, 0.0, 0.642788)), [0.0])


@pytest.mark.parametrize("r_max, ahead", [(None, False), (5.0, False), (40.0, True)])
def test_aperture_keeps_a_deep_mirror_around_its_source(set_test_backend, r_max, ahead):
    # A ray from the focus of a paraboloid, 10 mm from the vertex. The mirror has the
    # crossing ahead, at y = 34.6 mm, only if its aperture says so.
    surface = _surface(20.0, -1.0, [0.0])
    aperture = None if r_max is None else RadialAperture(r_max=r_max)
    M = np.sqrt(3) / 2
    distance = surface.distance(_ray(0.0, 10.0, M), aperture=aperture)
    # The polar equation of a parabola: 2 f / (1 -+ cos 60 deg).
    assert_allclose(distance, [40.0 if ahead else -40.0 / 3])


def test_ray_that_meets_no_surface_stays_lost(set_test_backend):
    *shape, _, _, _ = RAYS["US11262546_surface_13"]
    surface = _surface(*shape)
    # The rim ends where the root of the base conic does, at r = 1.99 mm.
    assert np.isnan(be.to_numpy(surface.distance(_ray(4.0, -0.5, 0.1)))).all()


def test_low_max_iter_still_loses_the_ray(set_test_backend):
    *shape, y, z, M = RAYS["US11262546_surface_13"]
    surface = _surface(*shape)
    surface.max_iter = 3
    assert np.isnan(be.to_numpy(surface.distance(_ray(y, z, M)))).all()


@pytest.mark.parametrize("name", LENSES)
def test_compiled_trace_has_the_bits_of_the_generic_trace(monkeypatch, name):
    traced = {}
    for enabled in (True, False):
        monkeypatch.setattr(plan, "_ENABLED", enabled)
        optic = _optic(*LENSES[name])
        for field in (0.0, 0.7, 1.0):
            optic.trace(0.0, field, 0.58756, num_rays=24, distribution="uniform")
            traced[enabled, field] = [optic.surfaces.y, optic.surfaces.opd]
    for field in (0.0, 0.7, 1.0):
        for fast, generic in zip(
            traced[True, field], traced[False, field], strict=True
        ):
            np.testing.assert_array_equal(fast, generic)


def test_compiled_check_repeats_the_constants_of_the_search():
    assert _crossing_check._SAMPLES == _crossing_search.SAMPLES
    assert _crossing_check._MAX_STEPS == _crossing_search.MAX_STEPS
