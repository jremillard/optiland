"""Non-sequential scenes in the optimization framework."""

from __future__ import annotations

import math

import numpy as np
import pytest

import optiland.backend as be
from optiland.coatings import SimpleCoating
from optiland.coordinate_system import CoordinateSystem
from optiland.materials.ideal import IdealMaterial
from optiland.nonsequential import (
    VACUUM,
    CollimatedSourceConfig,
    ConicGeometry,
    IrradianceDetectorConfig,
    NSQMaterial,
    NSQScene,
    ParametricScene,
    PointSourceConfig,
    RefractiveComponent,
    Spectrum,
)
from optiland.nonsequential.optim import detector_image
from optiland.optimization import (
    LeastSquares,
    OptimizationProblem,
    OptimizerGeneric,
    TorchAdamOptimizer,
)
from optiland.optimization.scaling.linear import LinearScaler
from tests.utils import assert_allclose

SPECTRUM = Spectrum.monochromatic(0.55)
INDEX = 1.5
DISTANCE = 60.0


def _immersed_focus(p) -> NSQScene:
    """A beam focused by one surface onto a detector inside the glass."""
    scene = NSQScene()
    scene.add_source(
        "S",
        CoordinateSystem(z=-5.0),
        CollimatedSourceConfig(spectrum=SPECTRUM, aperture_radius=6.0),
    )
    scene.add_component(
        "face",
        RefractiveComponent(
            CoordinateSystem(),
            ConicGeometry(p["radius"], p["conic"], 8.0),
            VACUUM,
            NSQMaterial(IdealMaterial(n=INDEX)),
            coating=SimpleCoating(transmittance=1.0, reflectance=0.0),
        ),
    )
    scene.add_detector(
        "D",
        CoordinateSystem(z=DISTANCE),
        IrradianceDetectorConfig(
            width=2.0, height=2.0, num_pixels_x=400, num_pixels_y=400, splat="bilinear"
        ),
    )
    return scene


def _focus_problem(radius: float, conic: float, **kwargs):
    scene = ParametricScene(
        _immersed_focus, {"radius": radius, "conic": conic}, num_rays=4_000, **kwargs
    )
    problem = OptimizationProblem()
    problem.add_operand("nsq_rms_radius", target=0.0, input_data={"optic": scene})
    return scene, problem


# An ellipsoid with conic -1 / n**2 images a distant point without aberration
# at R * n / (n - 1) behind its vertex.
STIGMATIC_CONIC = -1.0 / INDEX**2
STIGMATIC_RADIUS = DISTANCE * (INDEX - 1.0) / INDEX


@pytest.mark.parametrize("method", ["trf", "dls"])
def test_least_squares_finds_the_stigmatic_conic(set_test_backend, method):
    scene, problem = _focus_problem(STIGMATIC_RADIUS, 0.0)
    problem.add_variable(scene, "parameter", name="conic", min_val=-1.0, max_val=0.5)
    LeastSquares(problem).optimize(method_choice=method, tol=1e-9, maxiter=60)
    found = float(scene.get_parameter("conic"))
    assert found == pytest.approx(STIGMATIC_CONIC, abs=0.02)
    # With other rays the spot stays as small as a pixel of 5 um.
    scene.seed = 99
    assert problem.sum_squared() < 0.005**2


def test_radius_and_conic_together():
    scene, problem = _focus_problem(21.0, 0.0)
    scaler = LinearScaler(factor=0.1)
    problem.add_variable(scene, "parameter", name="radius", scaler=scaler)
    problem.add_variable(scene, "parameter", name="conic")
    OptimizerGeneric(problem).optimize(method="Nelder-Mead", tol=1e-9, maxiter=150)
    # A spot smaller than a pixel of 5 um always reads half its diagonal, so a
    # small defocus and a small conic error can still cancel to within that.
    assert problem.sum_squared() ** 0.5 == pytest.approx(0.005 / 2**0.5, rel=1e-3)
    assert scene.get_parameter("radius") == pytest.approx(STIGMATIC_RADIUS, abs=0.03)
    assert scene.get_parameter("conic") == pytest.approx(STIGMATIC_CONIC, abs=0.05)


def test_torch_optimizer_uses_the_gradient():
    pytest.importorskip("torch")
    be.set_backend("torch")
    be.set_precision("float64")
    be.grad_mode.enable()
    scene, problem = _focus_problem(20.0, 0.0)
    problem.add_variable(scene, "parameter", name="conic")
    TorchAdamOptimizer(problem).optimize(n_steps=60, lr=0.05, gamma=0.95, disp=False)
    found = float(scene.get_parameter("conic"))
    assert found == pytest.approx(STIGMATIC_CONIC, abs=0.02)
    be.set_backend("numpy")


def _shifted_spots(p) -> NSQScene:
    """Two beams, placed and weighted by array parameters."""
    scene = NSQScene()
    for i in range(2):
        scene.add_source(
            f"S{i}",
            CoordinateSystem(x=float(be.to_numpy(p["x"][i])), z=-1.0),
            CollimatedSourceConfig(
                spectrum=SPECTRUM, aperture_radius=0.2, total_flux=p["flux"][i]
            ),
        )
    scene.add_detector(
        "D",
        CoordinateSystem(),
        IrradianceDetectorConfig(
            width=4.0, height=4.0, num_pixels_x=40, num_pixels_y=20, splat="bilinear"
        ),
    )
    return scene


def test_array_parameters_and_target_image():
    start = {"x": np.array([-1.1, 1.0]), "flux": np.array([1.0, 2.0])}
    scene = ParametricScene(_shifted_spots, start, num_rays=2_000)
    wanted = ParametricScene(
        _shifted_spots, {"x": [-1.2, 1.1], "flux": [1.0, 3.0]}, num_rays=2_000
    )
    image = detector_image(wanted.result(), "D")[0]
    problem = OptimizationProblem()
    problem.add_variable(scene, "parameter", name="x", coeff_index=0)
    problem.add_variable(scene, "parameter", name="x", coeff_index=1)
    problem.add_variable(
        scene, "parameter", name="flux", coeff_index=1, min_val=0.1, max_val=10.0
    )
    data = {"optic": scene, "detector": "D", "image": image, "normalize": False}
    problem.add_operand("nsq_image_error", target=0.0, weight=1e3, input_data=data)
    before = problem.sum_squared()
    OptimizerGeneric(problem).optimize(method="Nelder-Mead", tol=1e-10, maxiter=400)
    assert problem.sum_squared() < 1e-6 * before
    assert_allclose(scene.parameters["x"], [-1.2, 1.1], atol=1e-4)
    assert_allclose(scene.parameters["flux"], [1.0, 3.0], rtol=1e-4)


def test_operand_values(set_test_backend):
    def build(p):
        scene = NSQScene()
        scene.add_source(
            "S",
            CoordinateSystem(x=p["x"]),
            CollimatedSourceConfig(spectrum=SPECTRUM, aperture_radius=1.0),
        )
        config = IrradianceDetectorConfig(
            width=4.0, height=4.0, num_pixels_x=80, num_pixels_y=80, splat="bilinear"
        )
        scene.add_detector("D", CoordinateSystem(z=1.0), config)
        return scene

    from optiland.nonsequential.parametric import (
        nsq_efficiency,
        nsq_nonuniformity,
        nsq_rms_radius,
    )

    scene = ParametricScene(build, {"x": 0.5}, num_rays=100_000)
    # An even disk of radius 1 has an RMS radius of 1 / sqrt(2).
    radius = 1.0 / math.sqrt(2.0)
    assert_allclose(nsq_rms_radius(scene, "D"), radius, rtol=3e-3)
    off_center = nsq_rms_radius(scene, "D", center=(0.0, 0.0))
    assert_allclose(off_center, math.hypot(radius, 0.5), rtol=3e-3)
    assert_allclose(nsq_efficiency(scene), 1.0, rtol=1e-9)
    # Light on a fraction a of the area varies by sqrt((1 - a) / a).
    area = math.pi / 16.0
    expected = math.sqrt((1.0 - area) / area)
    assert_allclose(nsq_nonuniformity(scene), expected, rtol=0.02)
    # Half the beam misses the detector when it is centered on the edge.
    scene.set_parameter("x", 2.0)
    assert_allclose(nsq_efficiency(scene), 0.5, atol=0.02)


def test_operands_share_one_trace(set_test_backend, monkeypatch):
    scene, problem = _focus_problem(20.0, 0.0)
    problem.add_operand("nsq_efficiency", target=1.0, input_data={"optic": scene})
    traces = []
    original = ParametricScene._trace
    monkeypatch.setattr(
        ParametricScene, "_trace", lambda self: traces.append(1) or original(self)
    )
    first = problem.sum_squared()
    assert len(traces) == 1
    assert_allclose(problem.sum_squared(), first)
    scene.set_parameter("conic", -0.4)
    assert problem.sum_squared() < first


def test_reset_and_labels():
    scene, problem = _focus_problem(20.0, 0.0)
    problem.add_variable(scene, "parameter", name="conic")
    variable = problem.variables[0]
    variable.update(-0.3)
    assert scene.get_parameter("conic") == -0.3
    variable.reset()
    assert scene.get_parameter("conic") == 0.0
    assert str(variable) == "Parameter conic"
    problem.info()


def test_wrong_names_and_indices():
    scene = ParametricScene(_shifted_spots, {"x": [0.0, 1.0], "flux": [1.0, 1.0]})
    problem = OptimizationProblem()
    with pytest.raises(ValueError, match="Unknown parameter 'y'"):
        problem.add_variable(scene, "parameter", name="y")
    with pytest.raises(ValueError, match="coeff_index must have 1"):
        problem.add_variable(scene, "parameter", name="x")
    with pytest.raises(ValueError):
        scene.get_parameter("x", 2)


def test_point_source_fraction_against_solid_angle():
    # The distance at which a detector of radius-free width w catches a wanted
    # share of a cone follows from the cone's area at that distance.
    def build(p):
        scene = NSQScene()
        scene.add_source(
            "S",
            CoordinateSystem(),
            PointSourceConfig(spectrum=SPECTRUM, half_angle_deg=60.0),
        )
        config = IrradianceDetectorConfig(
            width=100.0, height=2.0, num_pixels_x=2, num_pixels_y=40, splat="bilinear"
        )
        scene.add_detector("D", CoordinateSystem(z=p["z"]), config)
        return scene

    scene = ParametricScene(build, {"z": 2.0}, num_rays=100_000)
    value = OptimizationProblem()
    value.add_operand("nsq_efficiency", target=0.6, input_data={"optic": scene})
    value.add_variable(scene, "parameter", name="z", min_val=0.2, max_val=10.0)
    OptimizerGeneric(value).optimize(method="Nelder-Mead", tol=1e-6)
    z = float(scene.get_parameter("z"))
    # Share of directions within 60 degrees with |y| < 1 at depth z, by
    # integration over the hemisphere cap.
    cos_t = np.linspace(0.5, 1.0, 4001)[:-1] + 0.5 / 8000
    tan_t = np.sqrt(1 - cos_t**2) / cos_t
    share = np.where(
        z * tan_t <= 1.0, 1.0, 2 / np.pi * np.arcsin(np.minimum(1.0, 1 / (z * tan_t)))
    ).mean()
    assert share == pytest.approx(0.6, abs=0.01)
