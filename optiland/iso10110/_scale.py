"""Drawing scales and how the title block states them."""

from __future__ import annotations

from fractions import Fraction

_REDUCTIONS = (0.01, 0.02, 0.05, 0.1, 0.2, 0.25, 0.5, 0.75)
_ENLARGEMENTS = (1, 1.5, 2, 3, 4, 5, 6, 8, 10, 15, 20, 25, 50)

#: Used on a sheet too small to leave any room for the lens.
_NO_ROOM = 0.25


def largest_scale(limit: float) -> float:
    """Return the largest standard scale that is not above *limit*."""
    if limit <= 0:
        return _NO_ROOM
    scales = (*_REDUCTIONS, *_ENLARGEMENTS)
    return max((s for s in scales if s <= limit), default=scales[0])


def scale_label(scale: float) -> str:
    """Return *scale* as a ratio, such as ``"1.5:1"`` or ``"3:4"``."""
    if scale >= 1:
        return f"{scale:g}:1"
    ratio = Fraction(scale).limit_denominator(100)
    return f"{ratio.numerator}:{ratio.denominator}"
