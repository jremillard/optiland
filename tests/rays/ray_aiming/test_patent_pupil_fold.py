"""Chief rays of patent zoom lenses at the wide end, where the pupil folds.

With growing height at the front lens, the ray of a wide field moves across the stop,
turns round near the edge of the front group, and comes back. Two rays of the field
then pass the center of the stop. The chief ray is the one that follows from the axis
with growing field, and it meets the printed image height. The paraxial start value of
ray aiming is past the fold, and led to the other one.

Farther out, more rays come back to the center of the stop from the other side. They
see the stop turned by half a turn. A start value from another field led to them.

- US 7,859,765 B2, "Zoom lens and image pickup apparatus equipped with same" (Olympus
  Imaging), Example 1.
- US 7,974,017 B2, "Zoom lens and image pickup apparatus" (Olympus Imaging), Example 2.
- US 8,964,302 B2, "Image pickup apparatus having zoom lens" (Olympus Imaging),
  Example 2.
- US 8,023,199 B2, "Zoom lens and image pickup apparatus equipped with same" (Olympus
  Imaging), Numerical Example 5.

The lens data come from the tables Surface data, Aspherical (surface) data and Zoom
data (wide end) of each example.
"""

from __future__ import annotations

import numpy as np
import pytest

import optiland.backend as be
from optiland.materials import IdealMaterial
from optiland.optic import Optic
from optiland.rays.ray_aiming.iterative import IterativeRayAimer
from optiland.rays.ray_aiming.registry import create_ray_aimer
from optiland.rays.ray_aiming.robust import RobustRayAimer
from optiland.samples.objectives import DoubleGauss
from tests.utils import assert_allclose

WAVELENGTH = 0.58756

# Each row is a surface: r and d in mm at the wide end, the index behind it at the d
# line, the conic constant k, and A4, A6, A8, ...
ZOOM_A = (
    (
        -9.669,
        7.2,
        1.883,
        -6.995,
        [8.86364e-05, -1.36794e-06, 9.48088e-08, -1.27868e-09],
    ),
    (be.inf, 0.2, 1.0, 0.0, []),
    (12.688, 1.5, 1.8061, 0.0, [-0.000808906, 4.52266e-07, -1.05791e-06]),
    (
        -462.757,
        0.6,
        1.0,
        13073.884,
        [-0.000196823, -1.48392e-05, -5.72156e-07, 4.81467e-09],
    ),
    (-10.258, 0.8, 1.883, 0.0, []),
    (14.005, 1.54, 1.82114, 0.0, []),
    (-34.185, 12.57, 1.0, 0.0, [-0.000120746, 5.92893e-06, -2.74132e-07, 1.07999e-08]),
    (be.inf, -0.5, 1.0, 0.0, []),
    (4.98, 2.3, 1.58313, 0.0, [-0.000241925, 4.71805e-06, 3.967e-08]),
    (22.87, 0.58, 1.84666, 0.0, []),
    (7.514, 2.5, 1.59201, 0.0, []),
    (-75.687, 5.22, 1.0, 0.0, [0.00181119, 8.4161e-05, 3.96164e-07, 7.96156e-07]),
    (
        -9.866,
        1.0,
        1.52542,
        -11.682,
        [-0.00168789, 5.61511e-05, -4.53373e-07, -1.35706e-07],
    ),
    (-18.904, 4.79, 1.0, 0.0, []),
    (be.inf, 0.5, 1.53996, 0.0, []),
    (be.inf, 0.27, 1.0, 0.0, []),
    (be.inf, 0.5, 1.51633, 0.0, []),
    (be.inf, 0.23, 1.0, 0.0, []),
)
ZOOM_B = (
    (-27.016, 0.7, 1.85135, 0.0, [0.000447752, -8.91704e-06, 5.85976e-08]),
    (7.61, 1.7, 1.0, 0.0, [0.000130254, -1.83562e-06, -3.59895e-07, 3.46324e-09]),
    (13.311, 2.2, 1.92286, 0.0, []),
    (93.847, 19.84, 1.0, 0.0, []),
    (be.inf, 0.0, 1.0, 0.0, []),
    (6.462, 2.5, 1.497, 0.0, [-0.000880733, -2.63541e-05, -2.19176e-06]),
    (-11.052, 0.0, 1.0, 0.0, [3.66913e-06, -3.40917e-05, -1.13661e-06]),
    (7.271, 2.2, 1.883, 0.0, []),
    (-9.443, 0.5, 1.90366, 0.0, []),
    (3.961, 1.65, 1.0, 0.0, []),
    (be.inf, 0.23, 1.0, 0.0, []),
    (-22.783, 1.1, 1.497, 0.0, []),
    (-60.731, 1.6, 1.0, 0.0, [0.000198305, -1.3164e-05]),
    (34.126, 2.0, 1.77377, 0.0, [0.000471006]),
    (-12.529, 2.51, 1.0, 0.0, [0.000951166, 8.56015e-07]),
    (be.inf, 0.5, 1.53996, 0.0, []),
    (be.inf, 0.5, 1.0, 0.0, []),
    (be.inf, 0.49, 1.51633, 0.0, []),
    (be.inf, 0.36, 1.0, 0.0, []),
)
ZOOM_C = (
    (299.953, 0.45, 2.001, 0.0, []),
    (9.356, 2.1, 1.0, 0.0, []),
    (be.inf, 8.2, 1.92286, 0.0, []),
    (be.inf, 0.2, 1.0, 0.0, []),
    (11.797, 3.038, 1.61881, 0.0, [-0.0001193, -6.4148e-06, 3.43e-07, -7.1474e-09]),
    (-11.055, 0.501, 1.0, 0.0, [0.00018562, -5.0887e-06, 2.8382e-07, -5.9523e-09]),
    (-16.484, 0.55, 1.8061, 0.0, [-0.00012476, 4.1414e-05, -2.6727e-06, 2.6974e-08]),
    (4.847, 1.897, 1.0, 0.0, [-0.0025315, 0.0001149, 2.9216e-06, -6.3305e-07]),
    (7.817, 1.021, 2.10205, 0.0, [-0.0018058, 6.5818e-05, 4.954e-06, -5.6048e-09]),
    (13.465, 7.743, 1.0, 0.0, [-0.0013992, 7.2022e-05, 8.5678e-07, 3.4596e-07]),
    (be.inf, 8.798, 1.0, 0.0, []),
    (6.252, 2.635, 1.4971, 0.0, [-0.00062311, 1.3964e-05, -2.7245e-06, 1.4025e-07]),
    (-9.244, 3.869, 1.0, 0.0, [0.00073328, 1.0499e-05, -2.5966e-06, 1.5771e-07]),
    (67.469, 0.4, 2.001, 0.0, []),
    (4.556, 2.616, 1.497, 0.0, []),
    (-10.06, 1.369, 1.0, 0.0, []),
    (-7.978, 0.5, 1.53071, 0.0, [0.0097391, -0.0015415, 0.00013351, -3.9845e-06]),
    (14.265, 1.107, 1.0, 0.0, [0.010258, -0.0015018, 0.00012555, -3.5394e-06]),
    (
        17.022,
        2.8,
        1.53071,
        0.0,
        [0.0012664, -7.658e-05, 2.8783e-06, -5.5512e-08, 2.4683e-12],
    ),
    (-8.363, 2.237, 1.0, 0.0, [0.00212, -0.00011507, 3.7223e-06, -6.4e-08]),
    (be.inf, 0.5, 1.51633, 0.0, []),
    (be.inf, 0.5, 1.0, 0.0, []),
    (be.inf, 0.5, 1.51633, 0.0, []),
    (be.inf, 0.37, 1.0, 0.0, []),
)
ZOOM_D = (
    (-33.169, 0.7, 1.85135, 0.0, [0.000465723, -6.75729e-06, 3.00586e-08]),
    (6.38, 1.8, 1.0, -3.135, [0.00150232, -4.04704e-06, -3.75924e-07, 2.652e-09]),
    (11.481, 1.9, 2.0017, 0.0, []),
    (36.652, 18.08, 1.0, 0.0, []),
    (be.inf, 0.3, 1.0, 0.0, []),
    (
        5.519,
        2.0,
        1.76802,
        -0.152,
        [-0.000270882, 3.16426e-05, -5.34649e-06, 7.546e-07],
    ),
    (-387.323, 0.1, 1.0, 0.0, [-0.000297122, 4.7356e-05, -4.89964e-06, 1.14175e-06]),
    (6.944, 1.75, 1.65838, 0.0, []),
    (-8.0, 0.6, 1.90366, 0.0, []),
    (3.722, 0.6, 1.0, 0.0, []),
    (6.018, 1.1, 1.54975, 0.0, [-0.00168514, 3.50142e-05, 5.59533e-06]),
    (15.865, 2.43, 1.0, 0.0, []),
    (50.0, 1.8, 1.85135, 0.0, []),
    (-30.573, 2.78, 1.0, 0.0, []),
    (be.inf, 0.4, 1.51633, 0.0, []),
    (be.inf, 0.4, 1.0, 0.0, []),
    (be.inf, 0.4, 1.517, 0.0, []),
    (be.inf, 0.36, 1.0, 0.0, []),
)
# The rows, the index of the stop, and the printed f, F-number, half angle of view and
# image height.
LENSES = {
    "US7859765_example_1": (ZOOM_A, 8, 6.46, 3.31, 33.44, 3.6),
    "US7974017_example_2": (ZOOM_B, 5, 4.53, 2.88, 45.62, 3.84),
    "US8964302_example_2": (ZOOM_C, 11, 3.831, 4.122, 45.2, 3.26),
    "US8023199_example_5": (ZOOM_D, 5, 4.49, 3.5, 46.965, 3.84),
}


def _optic(name, mode):
    rows, stop, focal_length, f_number, half_angle, _ = LENSES[name]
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
    optic.wavelengths.add(WAVELENGTH, is_primary=True)
    optic.ray_tracer.set_aiming(mode)
    return optic


def _chief_heights(optic, field):
    """Height of the chief ray at the stop and at the image."""
    optic.trace_generic(0.0, field, 0.0, 0.0, WAVELENGTH)
    y = be.to_numpy(optic.surfaces.y)[:, 0]
    return y[optic.surfaces.stop_index], y[-1]


@pytest.mark.parametrize("mode", ["iterative", "robust"])
@pytest.mark.parametrize("name", LENSES)
def test_chief_ray_lands_at_the_printed_image_height(set_test_backend, name, mode):
    optic = _optic(name, mode)
    _, _, focal_length, _, _, height = LENSES[name]
    # The focal length shows that the lens is the printed one.
    assert float(optic.paraxial.f2()) == pytest.approx(focal_length, rel=2e-3)
    at_stop, at_image = _chief_heights(optic, 1.0)
    assert at_stop == pytest.approx(0.0, abs=1e-6)
    assert at_image == pytest.approx(height, rel=5e-3)


@pytest.mark.parametrize("name", LENSES)
def test_chief_ray_follows_from_the_axis(set_test_backend, name):
    # Small steps in field from the axis, each from the launch height of the last one.
    optic = _optic(name, "robust")
    fields = np.linspace(0.05, 1.0, 20)
    heights = [_chief_heights(optic, field)[1] for field in fields]
    steps = np.diff(heights)
    assert np.all((steps / steps[0] > 0.5) & (steps / steps[0] < 1.5))
    # A new lens has the same chief ray without the steps.
    cold = _chief_heights(_optic(name, "robust"), 1.0)[1]
    assert cold == pytest.approx(heights[-1], abs=1e-6)


@pytest.mark.parametrize("mode", ["iterative", "robust"])
def test_whole_pupil_is_around_the_chief_ray(set_test_backend, mode):
    optic = _optic("US7974017_example_2", mode)
    pupil = np.linspace(-1, 1, 9)
    fan = [be.array(v) for v in (0 * pupil, 0 * pupil + 1, 0 * pupil, pupil)]
    rays = optic.trace_generic(*fan, WAVELENGTH)
    # Higher at the stop is higher at the front lens: no ray is past the fold.
    y = be.to_numpy(optic.surfaces.y)
    assert np.all(np.diff(y[1]) > 0)
    # The coma of the edge rays is under 3 percent; past the fold it is 23 percent.
    assert_allclose(rays.y, np.full(9, 3.84), rtol=0.03)


def _axis_spot(optic):
    """Largest distance of a ray of the axial bundle from the axis, at the image."""
    px = np.array([0.0, 0.0, 0.0, 1.0, -0.5])
    py = np.array([0.0, 1.0, -1.0, 0.0, 0.5])
    fan = [be.array(v) for v in (0 * px, 0 * px, px, py)]
    rays = optic.trace_generic(*fan, WAVELENGTH)
    return np.max(np.hypot(be.to_numpy(rays.x), be.to_numpy(rays.y)))


@pytest.mark.parametrize("field", [1.0, -1.0])
def test_axis_is_sharp_after_a_trace_of_the_full_field(set_test_backend, field):
    # The chief ray of the full field, as a start value for the axis, led to a ring of
    # rays 7.7 mm off the axis that also pass the center of the stop.
    optic = _optic("US8023199_example_5", "robust")
    fresh = _axis_spot(optic)
    assert fresh < 0.003
    optic = _optic("US8023199_example_5", "robust")
    _chief_heights(optic, field)
    assert _axis_spot(optic) == pytest.approx(fresh, abs=1e-6)
    assert be.to_numpy(optic.surfaces.y)[1, 0] == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("name", [*LENSES, "DoubleGauss"])
def test_order_of_the_fields_does_not_matter(set_test_backend, name):
    def heights(fields):
        optic = DoubleGauss() if name == "DoubleGauss" else _optic(name, "robust")
        optic.ray_tracer.set_aiming("robust")
        traced = {}
        for field in fields:
            optic.trace_generic(0.0, field, 0.0, 0.5, WAVELENGTH)
            y = be.to_numpy(optic.surfaces.y)
            traced[field] = [y[1, 0], y[-1, 0]]
        return np.array([traced[field] for field in sorted(traced)])

    forward = heights([0.0, 0.5, 1.0])
    assert np.all(np.isfinite(forward))
    for fields in ([1.0, 0.5, 0.0], [1.0, 0.0, 0.5]):
        assert_allclose(heights(fields), forward, rtol=0, atol=1e-6)


@pytest.mark.parametrize("mode", ["iterative", "robust"])
def test_stop_behind_a_focus_is_not_taken_for_a_fold(set_test_backend, mode):
    # The lens turns the bundle upside down before the stop, for every ray.
    optic = Optic()
    optic.surfaces.add(index=0, thickness=be.inf)
    optic.surfaces.add(index=1, radius=50, thickness=2, material=IdealMaterial(1.5))
    optic.surfaces.add(index=2, radius=-50, thickness=100)
    optic.surfaces.add(index=3, is_stop=True, thickness=10)
    optic.surfaces.add(index=4)
    optic.set_aperture("EPD", 2.0)
    optic.fields.set_type("angle")
    optic.fields.add(y=0)
    optic.fields.add(y=2)
    optic.wavelengths.add(WAVELENGTH, is_primary=True)
    optic.ray_tracer.set_aiming(mode)
    pupil = np.linspace(-1, 1, 5)
    aimer = create_ray_aimer(mode, optic)
    fan = [be.array(v) for v in (0 * pupil, 0 * pupil + 1, 0 * pupil, pupil)]
    launch = aimer.aim_rays(fan[:2], WAVELENGTH, fan[2:])
    optic.trace_generic(*fan, WAVELENGTH)
    at_stop = be.to_numpy(optic.surfaces.y)[3]
    assert_allclose(at_stop, at_stop[-1] * pupil, atol=1e-6)
    assert np.all(np.diff(be.to_numpy(launch[1])) * at_stop[-1] < 0)
    if mode == "robust":
        assert not aimer.last_report.fallback_used


def test_only_ray_left_is_kept(set_test_backend, monkeypatch):
    # If the walk from the axis ends before the field, the aimer gives what it has.
    monkeypatch.setattr(RobustRayAimer, "_march_chief", lambda *args, **kwargs: None)
    optic = _optic("US7974017_example_2", "robust")
    at_stop, at_image = _chief_heights(optic, 1.0)
    assert at_stop == pytest.approx(0.0, abs=1e-6)
    assert at_image > 4.5


def test_ordinary_lens_pays_no_trace_for_the_check(set_test_backend, monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("the check traced a ray")

    monkeypatch.setattr(IterativeRayAimer, "_jacobian_at", fail)
    for mode in ("iterative", "robust"):
        optic = DoubleGauss()
        optic.ray_tracer.set_aiming(mode)
        optic.trace(0.0, 1.0, WAVELENGTH, num_rays=6, distribution="hexapolar")
