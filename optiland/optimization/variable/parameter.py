"""Named Parameter Variable Module

This module contains the ParameterVariable class, a variable for one number of
a model that is built from named parameters instead of a list of surfaces.

Kramer Harrison, 2026
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol

from optiland.optimization.scaling.identity import IdentityScaler
from optiland.optimization.variable.base import VariableBehavior

if TYPE_CHECKING:
    from optiland.optimization.scaling.base import Scaler


class ParametricModel(Protocol):
    """What a model needs so that its parameters can be variables."""

    def get_parameter(self, name: str, index: int | tuple[int, ...] | None) -> Any:
        """Return one number of a parameter."""

    def set_parameter(
        self, name: str, value: Any, index: int | tuple[int, ...] | None
    ) -> None:
        """Replace one number of a parameter."""


class ParameterVariable(VariableBehavior):
    """A variable for one number of a model with named parameters.

    Attributes:
        name: Name of the parameter.
        coeff_index: Position of the number in an array parameter, ``None``
            for a scalar one.
    """

    def __init__(
        self,
        optic: ParametricModel,
        name: str,
        coeff_index: int | tuple[int, ...] | None = None,
        scaler: Scaler | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the variable.

        Args:
            optic: The model that holds the parameter.
            name: Name of the parameter.
            coeff_index: Position of the number in an array parameter.
            scaler: Scaler of the variable. Defaults to no scaling.
            **kwargs: Ignored; the variable type is among them.
        """
        # The base class looks up the surfaces of an optic, which a parametric
        # model does not have.
        self.optic = optic
        self.name = name
        self.coeff_index = coeff_index
        self.scaler = IdentityScaler() if scaler is None else scaler

    def get_value(self) -> Any:
        """Return the current number."""
        return self.optic.get_parameter(self.name, self.coeff_index)

    def update_value(self, new_value: Any) -> None:
        """Replace the number.

        Args:
            new_value: The new number.
        """
        self.optic.set_parameter(self.name, new_value, self.coeff_index)

    def __str__(self) -> str:
        """Return the name of the parameter, with its index if it has one."""
        if self.coeff_index is None:
            return f"Parameter {self.name}"
        return f"Parameter {self.name}[{self.coeff_index}]"
