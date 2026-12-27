"""Base class of the materials that modify another material."""

from __future__ import annotations

from abc import abstractmethod
from typing import TYPE_CHECKING

from optiland.materials.base import BaseMaterial
from optiland.propagation.homogeneous import HomogeneousPropagation

if TYPE_CHECKING:
    from optiland._types import ScalarOrArray
    from optiland.propagation.base import BasePropagationModel


class WrapperMaterial(BaseMaterial):
    """A material that modifies the index of another material.

    A gradient-index medium depends on the position, so it changes when its lens is
    turned around or scaled. The wrapper then has to change with it.

    Args:
        material: The wrapped material.
        propagation_model: The propagation model of this material. If None, it is
            the special model of ``material``, as a gradient-index medium has. The
            homogeneous model is not shared, because it reads the absorption of
            its own material.
    """

    def __init__(
        self,
        material: BaseMaterial,
        propagation_model: BasePropagationModel | None = None,
    ):
        inherited = material.propagation_model
        if propagation_model is None and not isinstance(
            inherited, HomogeneousPropagation
        ):
            propagation_model = inherited
        super().__init__(propagation_model)
        self._material = material

    @abstractmethod
    def _rewrapped(
        self, material: BaseMaterial, propagation_model: BasePropagationModel
    ) -> WrapperMaterial:
        """Returns a wrapper with the settings of this one around ``material``."""

    def flipped(self, thickness: ScalarOrArray) -> BaseMaterial:
        """Returns the wrapped medium turned around, with the same modification.

        Args:
            thickness: Distance in mm along z between the vertices of the two
                surfaces that bound the medium.

        Returns:
            A new material, or this one if the wrapped medium does not change.
        """
        material = self._material.flipped(thickness)
        if material is self._material:
            return self
        return self._rewrapped(material, self.propagation_model)

    def scaled(self, scale_factor: float) -> BaseMaterial:
        """Returns the wrapped medium of a larger system, with the same modification.

        Args:
            scale_factor: The factor by which the optical system is scaled.

        Returns:
            A new material, or this one if the wrapped medium does not change.
        """
        material = self._material.scaled(scale_factor)
        if material is self._material:
            return self
        return self._rewrapped(material, self.propagation_model.scaled(scale_factor))
