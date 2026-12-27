"""Named sequences follow the surfaces of a lens through a flip.

A flip changes the numbers of the surfaces and the order in which light meets them. The
path of a sequence through the flipped surfaces is therefore run backwards: by the
reversibility of light it visits the same surfaces and has the same reflections.
"""

from __future__ import annotations

import warnings
from itertools import groupby
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from optiland.sequences.sequenced_optic import SequencedOptic
    from optiland.sequences.steps import RawStep
    from optiland.surfaces.surface_group import SurfaceGroup


def turn_sequences(group: SurfaceGroup, start: int, end: int) -> None:
    """Lead the named sequences of a group's optic along the flipped surfaces.

    A sequence that has no counterpart in the flipped lens is dropped with a
    warning.

    Args:
        group: The surfaces, after the flip.
        start: The number of the first flipped surface.
        end: The number after that of the last flipped surface.
    """
    optic = group.optic
    # A group that was replaced still names its optic, but is no longer in use.
    if optic is None or optic.surfaces is not group:
        return
    dropped = []
    for name, sequence in list(optic.sequences.items()):
        try:
            sequence.set_steps(_turned_steps(sequence, start, end))
        except ValueError:
            dropped.append(name)
            del optic.sequences[name]
    for name in dropped:
        warnings.warn(
            f"Dropped the sequence {name!r}, because its path does not exist in the "
            "flipped lens.",
            stacklevel=3,
        )


def _turned_steps(sequence: SequencedOptic, start: int, end: int) -> list[RawStep]:
    """Return the steps of a sequence after the surfaces start to end - 1 are flipped.

    Args:
        sequence: The sequence, as it was before the flip.
        start: The number of the first flipped surface.
        end: The number after that of the last flipped surface.

    Returns:
        The new raw steps.

    Raises:
        ValueError: If the path leaves the flipped surfaces on the side where it
            came in. The flipped surfaces show that side their other end.
    """

    def is_flipped(visit: tuple) -> bool:
        return start <= visit[0] < end

    visits = []
    for step, view in zip(sequence.raw_steps, sequence.surfaces, strict=True):
        index, *override = step if isinstance(step, tuple | list) else (step,)
        visits.append((index, override, view))

    steps: list[RawStep] = []
    for flipped, group in groupby(visits, key=is_flipped):
        run = list(group)
        if flipped:
            first, last = run[0][2], run[-1][2]
            leaves_in_reverse = last.reverse != last.interaction_model.is_reflective
            if first.reverse != leaves_in_reverse:
                raise ValueError("The path turns back inside the flipped surfaces.")
            run = [(start + end - 1 - i, override, v) for i, override, v in run[::-1]]
        steps += [(i, *override) if override else i for i, override, _ in run]
    return steps
