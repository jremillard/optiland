"""Zemax handler of the odd asphere with up to 240 terms (XOSPHERE)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

from optiland.fileio._surface_common import parse_surface_kwargs, radius_and_conic
from optiland.fileio.zemax.surfaces import (
    BaseSurfaceHandler,
    _asphere_terms,
    _curvature,
    register,
)

if TYPE_CHECKING:
    from optiland.surfaces.standard_surface import Surface


@register
class ExtendedOddAsphereSurfaceHandler(BaseSurfaceHandler):
    """Handler for XOSPHERE (extended odd asphere) surfaces, with up to 240 terms.

    Parameter 13 is the number of terms N and parameter 14 the normalization
    radius. The coefficients follow from parameter 15 on, in lens units: the sag
    is the conic plus the sum of ``b_i * (r / r_norm) ** i``, for i from 1 to N.
    """

    zemax_type: ClassVar[str] = "XOSPHERE"
    optiland_type: ClassVar[str] = "odd_asphere"
    parsed_on_read: ClassVar[bool] = True
    max_terms: ClassVar[int] = 240

    def parameter_length_power(self, number: int) -> int:
        """See the base class. All are lengths from the normalization radius on."""
        return 1 if number >= 14 else 0

    def parse(self, raw: dict[str, Any]) -> dict[str, Any]:
        """Parse an XOSPHERE surface raw dict.

        Parameters 1 to 8 are not used: OpticStudio can keep the
        coefficients of an earlier surface type there.

        Args:
            raw: Raw surface dict from ZemaxDataParser.

        Returns:
            Kwargs for ``optic.surfaces.add()``.

        Raises:
            ValueError: If the surface has terms but no normalization radius.
        """
        # The parser stores parameter n as param_{n-1}.
        count = int(raw.get("param_12", 0))
        norm = raw.get("param_13", 0.0)
        if count > 0 and norm <= 0.0:
            raise ValueError(
                f"Zemax surface type {self.zemax_type}: the normalization radius "
                f"must be positive, got {norm}."
            )
        coeffs = [
            raw.get(f"param_{14 + k}", 0.0) / norm ** (k + 1) for k in range(count)
        ]
        return parse_surface_kwargs(self.optiland_type, raw, "radius", "conic", coeffs)

    def format(self, surface: Surface) -> dict[str, Any]:
        """Format an asphere surface to Zemax operand dict.

        Args:
            surface: The Optiland surface.

        Returns:
            Raw operand dict for ZemaxFileEncoder.

        Raises:
            NotImplementedError: If the surface has more than 240 terms.
        """
        radius, conic = radius_and_conic(surface)
        coeffs = _asphere_terms(surface)
        if len(coeffs) > self.max_terms:
            raise NotImplementedError(
                f"Zemax surface type {self.zemax_type} holds {self.max_terms} terms; "
                f"the surface has {len(coeffs)}."
            )
        # A normalization radius of 1 keeps the coefficients as they are.
        result = {
            "TYPE": self.zemax_type,
            "CURV": _curvature(radius),
            "CONI": conic,
            "PARM_13": float(len(coeffs)),
            "PARM_14": 1.0,
        }
        result.update({f"PARM_{15 + k}": c for k, c in enumerate(coeffs)})
        return result
