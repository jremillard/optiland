"""Check whether a part of a lens can be used from its other end."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

    from optiland.surfaces.standard_surface import Surface


def require_even_number_of_mirrors(segment: Sequence[Surface]) -> None:
    """Reject a segment that light leaves on the side where it came in.

    Args:
        segment: The surfaces to be flipped.

    Raises:
        ValueError: If the number of mirrors is odd.
    """
    num_mirrors = sum(surface.interaction_model.is_reflective for surface in segment)
    if num_mirrors % 2:
        raise ValueError(
            f"Cannot flip surfaces with an odd number of mirrors ({num_mirrors}): the "
            "light leaves them on the side where it came in, so flipping would put "
            "them behind the light. To use the light path backwards, build the lens "
            "with the surfaces in reverse order, with the same radii and with the "
            "gaps in reverse order and of opposite sign. Nothing was changed."
        )
