"""Zemax handler of the rotationally symmetric diffractive surface (BINARY_2)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

from optiland.fileio._surface_common import parse_surface_kwargs, radius_and_conic
from optiland.fileio.zemax.surfaces import (
    BaseSurfaceHandler,
    _curvature,
    register,
)
from optiland.phase import RadialPhaseProfile

if TYPE_CHECKING:
    from optiland.surfaces.standard_surface import Surface


@register
class Binary2SurfaceHandler(BaseSurfaceHandler):
    """Handler for BINARY_2 (rotationally symmetric diffractive) surfaces.

    The shape is that of an even asphere, with parameters 1 to 8. Parameter 0 is
    the diffraction order M, 13 the number of phase terms and 14 the
    normalization radius. The phase coefficients follow from parameter 15 on, in
    radians: the phase is M times the sum of ``a_i * (r / r_norm) ** (2 * i)``.
    A positive phase adds to the optical path, as in Optiland.
    """

    zemax_type: ClassVar[str] = "BINARY_2"
    optiland_type: ClassVar[str] = "phase"
    parsed_on_read: ClassVar[bool] = True
    max_terms: ClassVar[int] = 240

    def parameter_length_power(self, number: int) -> int:
        """See the base class. The phase terms, from PARM 15 on, are in radians."""
        if 1 <= number <= 8:
            return 1 - 2 * number
        return 1 if number == 14 else 0

    def parse(self, raw: dict[str, Any]) -> dict[str, Any]:
        """Parse a BINARY_2 surface raw dict.

        Args:
            raw: Raw surface dict from ZemaxDataParser.

        Returns:
            Kwargs for ``optic.surfaces.add()``.

        Raises:
            ValueError: If the surface has phase terms but no normalization
                radius.
        """
        # The parser stores parameter n as param_{n-1}. Old files have no
        # parameter 0; the order is then 1.
        order = raw.get("param_-1", 1.0)
        count = int(raw.get("param_12", 0))
        norm = raw.get("param_13", 0.0)
        shape = [raw.get(f"param_{k}", 0.0) for k in range(8)]
        if any(shape):
            kwargs = parse_surface_kwargs("even_asphere", raw, "radius", "conic", shape)
        else:
            kwargs = parse_surface_kwargs("standard", raw, "radius", "conic")
        if count == 0 or order == 0.0:
            return kwargs
        if norm <= 0.0:
            raise ValueError(
                f"Zemax surface type {self.zemax_type}: the normalization radius "
                f"must be positive, got {norm}."
            )
        kwargs["phase_profile"] = RadialPhaseProfile(
            [
                order * raw.get(f"param_{14 + k}", 0.0) / norm ** (2 * (k + 1))
                for k in range(count)
            ]
        )
        return kwargs

    def format(self, surface: Surface) -> dict[str, Any]:
        """Format a surface with a radial phase profile to Zemax operand dict.

        Args:
            surface: The Optiland surface.

        Returns:
            Raw operand dict for ZemaxFileEncoder.

        Raises:
            NotImplementedError: If the phase profile is not a
                ``RadialPhaseProfile`` of up to 240 terms, or the surface is not
                a plane, a conic or an even asphere of up to 8 terms.
        """
        profile = surface.interaction_model.phase_profile
        if type(profile) is not RadialPhaseProfile:
            raise NotImplementedError(
                f"Phase profile '{type(profile).__name__}' is not supported by the "
                "Zemax writer; only RadialPhaseProfile is."
            )
        phase = [float(c) for c in profile.coefficients]
        geometry = surface.geometry
        shape = (
            [float(c) for c in geometry.coefficients]
            if str(geometry) == "Even Asphere"
            else []
        )
        if (
            str(geometry) not in ("Planar", "Standard", "Even Asphere")
            or any(shape[8:])
            or len(phase) > self.max_terms
        ):
            raise NotImplementedError(
                f"Zemax surface type {self.zemax_type} holds a plane, a conic or an "
                f"even asphere of up to 8 terms, and {self.max_terms} phase terms; "
                f"the surface is '{geometry}' with {len(phase)} phase terms."
            )
        radius, conic = radius_and_conic(surface)
        # A normalization radius of 1 keeps the coefficients as they are.
        result = {
            "TYPE": self.zemax_type,
            "CURV": _curvature(radius),
            "CONI": conic,
            "PARM_0": 1.0,
            "PARM_13": float(len(phase)),
            "PARM_14": 1.0,
        }
        result.update({f"PARM_{1 + k}": c for k, c in enumerate(shape[:8])})
        result.update({f"PARM_{15 + k}": c for k, c in enumerate(phase)})
        return result
