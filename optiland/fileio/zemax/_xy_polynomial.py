"""Zemax handler of the XY polynomial surface (XPOLYNOM)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

from optiland.fileio._surface_common import parse_surface_kwargs, radius_and_conic
from optiland.fileio.zemax.surfaces import (
    BaseSurfaceHandler,
    _curvature,
    register,
)

if TYPE_CHECKING:
    from optiland.surfaces.standard_surface import Surface


@register
class XYPolynomialSurfaceHandler(BaseSurfaceHandler):
    """Handler for XPOLYNOM (extended polynomial) surfaces.

    Parameter 13 is the number of terms and parameter 14 the normalization
    radius of x and y. The coefficients follow from parameter 15 on, in lens
    units, in the order x, y, x^2, xy, y^2, x^3, x^2 y, ... They add to a conic.
    """

    zemax_type: ClassVar[str] = "XPOLYNOM"
    optiland_type: ClassVar[str] = "polynomial"
    parsed_on_read: ClassVar[bool] = True
    max_order: ClassVar[int] = 20

    def parameter_length_power(self, number: int) -> int:
        """See the base class. All are lengths from the normalization radius on."""
        return 1 if number >= 14 else 0

    def _powers(self, count: int | None = None) -> list[tuple[int, int]]:
        """Return the powers (i, j) of x and y of the terms, in Zemax's order."""
        powers = [
            (order - j, j)
            for order in range(1, self.max_order + 1)
            for j in range(order + 1)
        ]
        return powers[:count]

    def parse(self, raw: dict[str, Any]) -> dict[str, Any]:
        """Parse an XPOLYNOM surface raw dict.

        Args:
            raw: Raw surface dict from ZemaxDataParser.

        Returns:
            Kwargs for ``optic.surfaces.add()``.

        Raises:
            ValueError: If the surface has terms but no normalization radius.
        """
        # The parser stores parameter n as param_{n-1}.
        powers = self._powers(int(raw.get("param_12", 0)))
        norm = raw.get("param_13", 0.0)
        if powers and norm <= 0.0:
            raise ValueError(
                f"Zemax surface type {self.zemax_type}: the normalization radius "
                f"must be positive, got {norm}."
            )
        size = max((i + j for i, j in powers), default=0) + 1
        coeffs = [[0.0] * size for _ in range(size)]
        for k, (i, j) in enumerate(powers):
            coeffs[i][j] = raw.get(f"param_{14 + k}", 0.0) / norm ** (i + j)
        return parse_surface_kwargs(self.optiland_type, raw, "radius", "conic", coeffs)

    def format(self, surface: Surface) -> dict[str, Any]:
        """Format an XY polynomial surface to Zemax operand dict.

        Args:
            surface: The Optiland surface.

        Returns:
            Raw operand dict for ZemaxFileEncoder.

        Raises:
            NotImplementedError: If the surface has a constant term, or a term of
                an order above 20.
        """
        radius, conic = radius_and_conic(surface)
        terms = {
            (i, j): float(c)
            for i, row in enumerate(surface.geometry.coefficients)
            for j, c in enumerate(row)
            if float(c) != 0.0
        }
        powers = self._powers()
        unsupported = sorted(terms.keys() - set(powers))
        if unsupported:
            i, j = unsupported[0]
            raise NotImplementedError(
                f"Zemax surface type {self.zemax_type} has no x^{i} y^{j} term. It "
                f"holds orders 1 to {self.max_order}."
            )
        count = max((powers.index(p) + 1 for p in terms), default=0)
        # A normalization radius of 1 keeps the coefficients as they are.
        result = {
            "TYPE": self.zemax_type,
            "CURV": _curvature(radius),
            "CONI": conic,
            "PARM_13": float(count),
            "PARM_14": 1.0,
        }
        for k, power in enumerate(powers[:count]):
            result[f"PARM_{15 + k}"] = terms.get(power, 0.0)
        return result
