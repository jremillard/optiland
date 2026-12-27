"""Non-sequential scenes in the optimization framework of the sequential engine.

A :class:`ParametricScene` stands where an ``Optic`` stands in an
``OptimizationProblem``: its parameters are variables of type ``"parameter"``,
and the ``nsq_*`` operands registered here read its detectors. All optimizers
of :mod:`optiland.optimization` then work on it.

Kramer Harrison, 2026
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

import optiland.backend as be
from optiland import _epoch
from optiland.backend.utils import to_numpy
from optiland.nonsequential.optim import (
    detector_image,
    efficiency,
    target_irradiance_loss,
    uniformity_loss,
)
from optiland.optimization.operand import operand_registry

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from optiland.nonsequential.scene import NSQScene
    from optiland.nonsequential.tracer import SimulationResult

# Added under a square root, whose slope at zero is infinite.
_EPS = 1e-24


class ParametricScene:
    """A non-sequential scene that is rebuilt from named numbers.

    Every evaluation traces with the same seed, so the merit is a
    deterministic function of the parameters. Its optimum belongs to that
    sample of rays: check the result with another seed or with more rays.

    Example::

        def build(p):
            scene = NSQScene()
            ...  # use p["conic"]
            return scene

        scene = ParametricScene(build, {"conic": 0.0})
        problem = OptimizationProblem()
        problem.add_variable(scene, "parameter", name="conic")
        problem.add_operand(
            "nsq_rms_radius", target=0.0, input_data={"optic": scene}
        )
        LeastSquares(problem).optimize()

    Attributes:
        num_rays: Rays per trace.
        seed: Seed of every trace.
        trace_kwargs: Extra keyword arguments of ``NSQScene.trace``.
    """

    def __init__(
        self,
        scene_fn: Callable[[dict[str, Any]], NSQScene],
        parameters: Mapping[str, Any],
        num_rays: int = 20_000,
        seed: int = 0,
        trace_kwargs: Mapping[str, Any] | None = None,
    ) -> None:
        """Initialize the scene.

        Args:
            scene_fn: Builds the scene from a dict of parameter values.
            parameters: Start values, numbers or arrays, by name.
            num_rays: Rays per trace.
            seed: Seed of every trace.
            trace_kwargs: Extra keyword arguments of ``NSQScene.trace``.
        """
        self._scene_fn = scene_fn
        self._shapes: dict[str, tuple[int, ...]] = {}
        # Every number is held on its own, so writing one of an array cannot
        # disturb the autograd graph of the others.
        self._numbers: dict[str, list[Any]] = {}
        for name, value in parameters.items():
            array = np.asarray(to_numpy(value), dtype=float)
            self._shapes[name] = array.shape
            self._numbers[name] = array.ravel().tolist()
        self.num_rays = num_rays
        self.seed = seed
        self.trace_kwargs = dict(trace_kwargs or {})

    @property
    def parameters(self) -> dict[str, Any]:
        """Current parameter values by name, as passed to ``scene_fn``."""
        values = {}
        for name, shape in self._shapes.items():
            numbers = self._numbers[name]
            if shape:
                stacked = be.stack([be.array(x) for x in numbers])
                values[name] = be.reshape(stacked, shape)
            else:
                values[name] = numbers[0]
        return values

    def _position(self, name: str, index: int | tuple[int, ...] | None) -> int:
        """Place of one number in the flat list of its parameter."""
        if name not in self._shapes:
            raise ValueError(
                f"Unknown parameter {name!r}. The scene has {sorted(self._shapes)}."
            )
        shape = self._shapes[name]
        multi = () if index is None else np.atleast_1d(index).tolist()
        if len(multi) != len(shape):
            raise ValueError(
                f"Parameter {name!r} has shape {shape}, so coeff_index must "
                f"have {len(shape)} entries, got {index!r}."
            )
        return int(np.ravel_multi_index(multi, shape)) if shape else 0

    def get_parameter(
        self, name: str, index: int | tuple[int, ...] | None = None
    ) -> Any:
        """Return one number of a parameter.

        Args:
            name: Name of the parameter.
            index: Its position in an array parameter.

        Returns:
            The number.

        Raises:
            ValueError: If the name or the number of indices is wrong.
        """
        position = self._position(name, index)
        return self._numbers[name][position]

    def set_parameter(
        self, name: str, value: Any, index: int | tuple[int, ...] | None = None
    ) -> None:
        """Replace one number of a parameter.

        Args:
            name: Name of the parameter.
            value: The new number, or a tensor with one element.
            index: Its position in an array parameter.

        Raises:
            ValueError: If the name or the number of indices is wrong.
        """
        position = self._position(name, index)
        self._numbers[name][position] = value

    def build(self) -> NSQScene:
        """Build the scene from the current parameters.

        Returns:
            A new scene.
        """
        return self._scene_fn(self.parameters)

    def result(self) -> SimulationResult:
        """Trace the scene.

        Within one evaluation of an optimization problem the scene is traced
        once, however many operands read it.

        Returns:
            The simulation result.
        """
        epoch = _epoch.current()
        if epoch is None:
            return self._trace()
        return epoch.get_or_compute(self, "ParametricScene.result", self._trace)

    def _trace(self) -> SimulationResult:
        return self.build().trace(
            num_rays=self.num_rays, seed=self.seed, **self.trace_kwargs
        )

    # An optimization problem updates its optics and follows their pickups.
    # Nothing in a scene depends on a parameter until the scene is built.

    @property
    def updater(self) -> SimpleNamespace:
        """Updater of an ``Optic``, with nothing to do here."""
        return SimpleNamespace(update=lambda: None)

    @property
    def pickups(self) -> SimpleNamespace:
        """Pickups of an ``Optic``; a scene has none."""
        return SimpleNamespace(pickups=[])

    def to_dict(self) -> dict[str, Any]:
        """Return the parameter values as plain lists.

        Returns:
            Shape and numbers of each parameter.
        """
        return {
            name: {
                "shape": list(shape),
                "values": [float(to_numpy(x)) for x in self._numbers[name]],
            }
            for name, shape in self._shapes.items()
        }


def _root(value: Any) -> Any:
    return be.sqrt(value + _EPS)


def nsq_efficiency(optic: ParametricScene, detector: str | None = None) -> Any:
    """Fraction of the launched flux that a detector recorded.

    Args:
        optic: The scene.
        detector: Name of the detector; may be left out if there is only one.

    Returns:
        The fraction, from 0 to 1.
    """
    return efficiency(optic.result(), detector)


def nsq_nonuniformity(
    optic: ParametricScene, detector: str | None = None, mask: Any = None
) -> Any:
    """Standard deviation of a detector image, divided by its mean.

    Args:
        optic: The scene.
        detector: Name of the detector; may be left out if there is only one.
        mask: Boolean ``(ny, nx)`` array of the pixels to use. All by default.

    Returns:
        The relative standard deviation, 0 for an even image.
    """
    return _root(uniformity_loss(optic.result(), detector, mask))


def nsq_image_error(
    optic: ParametricScene,
    image: Any,
    detector: str | None = None,
    metric: Literal["mse", "kl"] = "mse",
    normalize: bool = True,
) -> Any:
    """Distance between a detector image and a wanted image.

    Args:
        optic: The scene.
        image: The wanted image, ``(ny, nx)``.
        detector: Name of the detector; may be left out if there is only one.
        metric: See :func:`~optiland.nonsequential.optim.target_irradiance_loss`.
        normalize: Compare the shape only, not the total flux.

    Returns:
        Square root of the loss, so that its square enters the merit function.
    """
    return _root(
        target_irradiance_loss(optic.result(), detector, image, metric, normalize)
    )


def nsq_rms_radius(
    optic: ParametricScene,
    detector: str | None = None,
    center: tuple[float, float] | None = None,
) -> Any:
    """Flux-weighted RMS radius of the light on a detector.

    The pixels limit how small a radius can be told apart from zero.

    Args:
        optic: The scene.
        detector: Name of the detector; may be left out if there is only one.
        center: Point to measure from, in detector coordinates [mm]. The
            centroid by default.

    Returns:
        The radius [mm].
    """
    image, x, y = detector_image(optic.result(), detector)
    x, y = be.array(np.asarray(x)), be.array(np.asarray(y))
    total = be.sum(image) + _EPS
    # Rows of the image are y, columns are x.
    in_x, in_y = be.sum(image, axis=0) / total, be.sum(image, axis=1) / total
    if center is None:
        center = be.sum(in_x * x), be.sum(in_y * y)
    return _root(
        be.sum(in_x * (x - center[0]) ** 2) + be.sum(in_y * (y - center[1]) ** 2)
    )


OPERANDS = {
    "nsq_efficiency": nsq_efficiency,
    "nsq_nonuniformity": nsq_nonuniformity,
    "nsq_image_error": nsq_image_error,
    "nsq_rms_radius": nsq_rms_radius,
}
for _name, _function in OPERANDS.items():
    operand_registry.register(_name, _function, overwrite=True)
