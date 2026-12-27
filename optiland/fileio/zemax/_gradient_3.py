"""Zemax handler of a surface in front of a gradient-index medium (GRINSUR3)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

from optiland.fileio._surface_common import parse_surface_kwargs, radius_and_conic
from optiland.fileio.zemax.surfaces import (
    BaseSurfaceHandler,
    _curvature,
    register,
)
from optiland.materials.gradient_material import GradientMaterial
from optiland.propagation.grin import GRINPropagation

if TYPE_CHECKING:
    from optiland.surfaces.standard_surface import Surface


@register
class StandardGradientSurfaceHandler(BaseSurfaceHandler):
    """Handler for GRINSUR3 (gradient 3) surfaces.

    A sphere or conic where a gradient-index medium starts. Parameter 1 is the
    maximum integration step, and parameters 2 to 8 are the coefficients of the
    index. The law is that of ``GradientMaterial``, without dispersion.
    """

    zemax_type: ClassVar[str] = "GRINSUR3"
    optiland_type: ClassVar[str] = "gradient"
    parsed_on_read: ClassVar[bool] = True
    # The attributes of GradientMaterial in parameters 2 to 8.
    coefficients: ClassVar[tuple[str, ...]] = (
        "n0", "nr2", "nr4", "nr6", "nz1", "nz2", "nz3",
    )  # fmt: skip

    def parameter_length_power(self, number: int) -> int:
        """See the base class. PARM 1 is a step, PARM 2 the base index."""
        powers = {1: 1, 3: -2, 4: -4, 5: -6, 6: -1, 7: -2, 8: -3}
        return powers.get(number, 0)

    def parse(self, raw: dict[str, Any]) -> dict[str, Any]:
        """Parse a GRINSUR3 surface raw dict.

        Args:
            raw: Raw surface dict from ZemaxDataParser.

        Returns:
            Kwargs for ``optic.surfaces.add()``.

        Raises:
            ValueError: If the base index is not positive.
        """
        # The parser stores parameter n as param_{n-1}.
        values = {
            name: raw.get(f"param_{k}", 0.0)
            for k, name in enumerate(self.coefficients, start=1)
        }
        if values["n0"] <= 0.0:
            raise ValueError(
                f"Zemax surface type {self.zemax_type}: the base index must be "
                f"positive, got {values['n0']}."
            )
        step = raw.get("param_0", 0.0)
        model = GRINPropagation(step_size=step) if step > 0.0 else None
        return {
            **parse_surface_kwargs("standard", raw, "radius", "conic"),
            "material": GradientMaterial(**values, propagation_model=model),
        }

    def format(self, surface: Surface) -> dict[str, Any]:
        """Format a surface in front of a gradient medium to Zemax operand dict.

        Args:
            surface: The Optiland surface.

        Returns:
            Raw operand dict for ZemaxFileEncoder.

        Raises:
            NotImplementedError: If the surface is not a refracting plane or
                conic.
        """
        model = surface.interaction_model
        if (
            str(surface.geometry) not in ("Planar", "Standard")
            or model.interaction_type != "refractive_reflective"
            or model.is_reflective
        ):
            raise NotImplementedError(
                "The Zemax writer supports a gradient-index medium only after a "
                "refracting plane, sphere or conic."
            )
        medium = surface.material_post
        radius, conic = radius_and_conic(surface)
        result = {
            "TYPE": self.zemax_type,
            "CURV": _curvature(radius),
            "CONI": conic,
            "PARM_1": medium.propagation_model.step_size,
        }
        for number, name in enumerate(self.coefficients, start=2):
            result[f"PARM_{number}"] = float(getattr(medium, name))
        return result
