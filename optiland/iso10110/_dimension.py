"""Format-agnostic description of a linear dimension on an ISO 10110 sheet."""

from __future__ import annotations

from dataclasses import dataclass

Point = tuple[float, float]


@dataclass(frozen=True)
class _LinearDimension:
    """One horizontal or vertical dimension, in sheet mm.

    Attributes:
        line: End points of the dimension line.
        witness: The two witness lines, each ``(start near the lens, end)``.
        label_pos: Anchor of the label.
        ha: Horizontal label alignment.
        va: Vertical label alignment.
        value: The dimensioned length in optical mm.
        text_role: Text role of the label.
        prefix: Label text before the value.
        tolerance: Formatted tolerance, directly after the value.
        suffix: Label text after the tolerance.
        arrow_role: Role passed to the dimension-arrow primitive.
    """

    line: tuple[Point, Point]
    witness: tuple[tuple[Point, Point], tuple[Point, Point]]
    label_pos: Point
    ha: str
    va: str
    value: float
    text_role: str
    prefix: str = ""
    tolerance: str = ""
    suffix: str = ""
    arrow_role: str = "dims"

    @property
    def is_vertical(self) -> bool:
        """Whether the dimension line runs vertically."""
        return self.line[0][0] == self.line[1][0]

    @classmethod
    def horizontal(
        cls,
        xs: tuple[float, float],
        ys: tuple[float, float],
        *,
        label_y: float,
        **kwargs,
    ) -> _LinearDimension:
        """Build a horizontal dimension, labelled at its middle.

        Args:
            xs: Ends of the dimension.
            ys: Start and end of the witness lines; the dimension line lies at
                the end.
            label_y: Height of the label anchor.
            **kwargs: The remaining attributes.
        """
        (xa, xb), (y0, y1) = xs, ys
        return cls(
            line=((xa, y1), (xb, y1)),
            witness=(((xa, y0), (xa, y1)), ((xb, y0), (xb, y1))),
            label_pos=((xa + xb) / 2, label_y),
            ha="center",
            **kwargs,
        )
