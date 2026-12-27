"""Base Solve Module

Defines the base class for solve operations.

Kramer Harrison, 2025
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import optiland.backend as be

if TYPE_CHECKING:
    from collections.abc import Callable

    from optiland._types import BEArray

_MAX_TRACES = 50


class BaseSolve(ABC):
    """Applies a solve operation.

    This method should be implemented by subclasses to define the specific
    behavior of the solve operation.

    Raises:
        NotImplementedError: If the method is not implemented by the subclass.

    """

    _registry = {}

    def __init_subclass__(cls, **kwargs):
        """Automatically register subclasses."""
        super().__init_subclass__(**kwargs)
        BaseSolve._registry[cls.__name__] = cls

    @abstractmethod
    def apply(self):
        """Applies the solve operation to the optic."""
        pass  # pragma: no cover

    def scale_lengths(self, scale_factor: float) -> None:  # noqa: B027
        """Scales the targets that are lengths, as when the optic is scaled.

        The default does nothing. Override it in a solve that has such a target,
        for example a ray height.

        Args:
            scale_factor: The factor by which the optical system is scaled.
        """

    def to_dict(self):
        """Returns a dictionary representation of the solve.

        Returns:
            dict: A dictionary representation of the solve.

        """
        return {
            "type": self.__class__.__name__,
        }

    @staticmethod
    def _correct(
        measure: Callable[[], tuple[BEArray, float]],
        move: Callable[[BEArray], None],
        miss: BEArray,
        step: BEArray,
    ) -> bool:
        """Repeat a solve step until the ray is on its target.

        One step is exact only if the ray that arrives at the surface stays the
        same. It does not when the step moves the stop or changes the size of
        the entrance pupil. This is a secant search that halves a step which
        takes the ray away from the target.

        Args:
            measure: Traces the ray and returns its distance from the target
                and the scale of that quantity.
            move: Changes the solved parameter by a step.
            miss: The distance from the target before the first step.
            step: The first step, which has been made already.

        Returns:
            bool: Whether the ray is on the target.
        """
        first = True
        for _ in range(_MAX_TRACES):
            new_miss, scale = measure()
            if abs(_as_float(new_miss)) <= _relative_tolerance(new_miss) * scale:
                return True
            closer = abs(_as_float(new_miss)) < abs(_as_float(miss))
            if closer or first:
                moved = _as_float(step)
                change = _as_float(new_miss) - _as_float(miss)
                slope = change / moved if moved else 0.0
                if slope == 0 or not math.isfinite(slope):
                    return False
                first = False
                if closer:
                    miss, step = new_miss, 0.0
                next_step = -miss / slope
            else:
                next_step = step / 2
            # "step" leads from the best point so far to the present one
            move(next_step - step)
            step = next_step
        return False

    @classmethod
    def from_dict(cls, optic, data):
        """Creates a solve from a dictionary representation.

        Args:
            optic (Optic): The optic object.
            data (dict): The dictionary representation of the solve.

        Returns:
            BaseSolve: The solve.

        """
        solve_type = data["type"]
        if solve_type not in BaseSolve._registry:
            raise ValueError(f"Unknown solve type: {solve_type}")
        solve_class = BaseSolve._registry[data["type"]]
        return solve_class.from_dict(optic, data)


def _as_float(value: BEArray | float) -> float:
    """Convert a number or a one-element array to a Python float."""
    return float(be.to_numpy(value).reshape(-1)[0])


def _relative_tolerance(value: BEArray) -> float:
    """Return about 2e-10 in double and 5e-5 in single precision."""
    return float(be.finfo(be.to_numpy(value).dtype).eps) ** 0.625
