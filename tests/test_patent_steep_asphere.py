"""The edge of the field of two phone lenses of a patent.

Source: US 8,654,242 B2, "Single-focus optical system, image pickup device, and
digital apparatus" (Konica Minolta Opto), Numerical Examples 1 and 17. The data
are those of the tables "Surface Data", "Aspherical Data" and "Other Data" of
each example. The patent prints the half angle of view and the image height that
belongs to it, so the chief ray at that angle must land there.

The chief ray crosses the last lens surface twice. A trace that takes the second
crossing loses the ray in example 1, and puts it at 3.48 mm in example 17, where
the patent prints 2.990 mm.
"""

from __future__ import annotations

import pytest

import optiland.backend as be
from optiland.materials import AbbeMaterial
from optiland.optic import Optic

# Each row is a surface, from the aperture stop to the cover glass: r and d in
# mm, (nd, vd) of the medium behind it or None for air, K, and A4, A6, A8, ...
EXAMPLE_1 = (
    (be.inf, -0.198, None, 0.0, []),
    (
        2.233,
        0.719,
        (1.5447, 56.15),
        0.27712,
        [0.0010727, -0.00097461, 0.0049097, -0.0035422, 1.7884e-05, 0.00090659],
    ),
    (
        -10.845,
        0.057,
        None,
        30.0,
        [0.028807, 0.0044642, -0.024924, 0.03666, -0.027454, 0.009198],
    ),
    (
        8.923,
        0.309,
        (1.632, 23.41),
        9.1369,
        [-0.031674, 0.041982, -0.059335, 0.059406, -0.032711, 0.0076099],
    ),
    (
        2.541,
        1.153,
        None,
        -3.471,
        [-0.020407, 0.028638, 0.001793, -0.029256, 0.039051, -0.021808, 0.0044472],
    ),
    (
        -8.649,
        0.989,
        (1.5447, 56.15),
        -30.0,
        [-0.029093, -0.020359, 0.020323, -0.017842, 0.0063347, -0.0007779],
    ),
    (
        -2.164,
        0.434,
        None,
        -2.1956,
        [-0.02689, 0.0036781, -0.012738, 0.0085083, -0.0031449, 0.00044186],
    ),
    (
        -1.236,
        0.717,
        (1.5447, 56.15),
        -2.2049,
        [-0.01956, 0.01065, -0.00047651, -0.00096018, 0.00016999, -7.3347e-06],
    ),
    (
        -1.208,
        0.365,
        None,
        -3.1011,
        [-0.039066, 0.021035, -0.0032228, 0.00019546, -6.9519e-06, 1.439e-06],
    ),
    (
        -13.767,
        0.741,
        (1.5447, 56.15),
        10.018,
        [-0.032152, 0.0027496, 0.00037554, -8.9298e-05, 1.285e-05, -7.8443e-07],
    ),
    (
        2.216,
        0.545,
        None,
        -13.055,
        [-0.020428, 0.0033677, -0.00078814, 0.00011238, -9.0963e-06, 3.1728e-07],
    ),
    (be.inf, 0.3, (1.51633, 64.14), 0.0, []),
    (be.inf, 0.539, None, 0.0, []),
)
EXAMPLE_17 = (
    (be.inf, 0.004, None, 0.0, []),
    (
        2.166,
        0.667,
        (1.5447, 56.15),
        0.30304,
        [0.0010051, -0.00088779, -0.002367, 0.0056888],
    ),
    (-9.662, 0.05, None, 28.128, [0.039928, -0.040265, 0.10559, -0.058458]),
    (
        3.369,
        0.3,
        (1.632, 23.41),
        -19.261,
        [-0.033015, -0.02368, 0.086145, -0.0041031, -0.033236],
    ),
    (
        1.504,
        0.813,
        None,
        -3.6779,
        [-0.013736, 0.026633, -0.025386, 0.051478, -0.027594],
    ),
    (
        88.347,
        0.956,
        (1.5447, 56.15),
        23.252,
        [0.028991, -0.01634, 0.012472, -0.0043172, 0.0005919],
    ),
    (
        -2.435,
        0.559,
        None,
        -8.2051,
        [-0.080791, 0.064742, -0.036155, 0.015863, -0.0032747, 7.7253e-05, 4.469e-05],
    ),
    (
        1.709,
        0.528,
        (1.5447, 56.15),
        -7.3049,
        [-0.13561, 0.029873, -0.0025393, 0.00052932, -0.0001921, 2.0635e-05],
    ),
    (
        0.997,
        0.7,
        None,
        -3.4495,
        [-0.08815, 0.029371, -0.0074753, 0.0012352, -0.0001141, 4.3445e-06],
    ),
    (be.inf, 0.3, (1.51633, 64.14), 0.0, []),
    (be.inf, 0.324, None, 0.0, []),
)


def _optic(rows, focal_length, f_number, half_angle):
    optic = Optic()
    optic.surfaces.add(index=0, thickness=be.inf)
    for i, (radius, distance, glass, conic, terms) in enumerate(rows, start=1):
        shape = {}
        if terms:
            # The first coefficient is that of r^2, which the patent does not use.
            shape = {"surface_type": "even_asphere", "coefficients": [0.0, *terms]}
        optic.surfaces.add(
            index=i,
            radius=radius,
            thickness=distance,
            conic=conic,
            material=AbbeMaterial(*glass, model="buchdahl") if glass else "air",
            is_stop=i == 1,
            **shape,
        )
    optic.surfaces.add(index=len(rows) + 1)
    optic.set_aperture("EPD", focal_length / f_number)
    optic.fields.set_type("angle")
    optic.fields.add(y=0)
    optic.fields.add(y=half_angle)
    optic.wavelengths.add(0.58756, is_primary=True)
    return optic


@pytest.mark.parametrize(
    "rows, focal_length, f_number, half_angle, image_height",
    [
        pytest.param(EXAMPLE_1, 5.676, 2.800, 31.835, 3.658, id="example_1"),
        pytest.param(EXAMPLE_17, 4.041, 2.881, 36.124, 2.990, id="example_17"),
    ],
)
def test_chief_ray_lands_at_the_printed_image_height(
    set_test_backend, rows, focal_length, f_number, half_angle, image_height
):
    optic = _optic(rows, focal_length, f_number, half_angle)

    # The focal length shows that the lens is the printed one.
    assert float(optic.paraxial.f2()) == pytest.approx(focal_length, abs=2e-3)
    ray = optic.trace_generic(0.0, 1.0, 0.0, 0.0, 0.58756)
    height = float(be.to_numpy(ray.y)[0])
    assert height == pytest.approx(image_height, abs=1e-3)
