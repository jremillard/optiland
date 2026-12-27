"""New surface numbers after a surface is inserted or removed.

Pickups, solves and the steps of sequences refer to surfaces by number. The functions
here give the maps that keep those numbers on the same surfaces. Negative numbers count
from the end. Appending a surface changes no number: a lens can be cleared and built
again, and -1 is still its last surface.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from optiland.sequences.sequenced_optic import SequencedOptic
    from optiland.surfaces.surface_group import SurfaceGroup

SurfaceMap = Callable[[int], int | None]


def renumber_links(group: SurfaceGroup, remap_func: SurfaceMap) -> None:
    """Give the links of a group's optic their new surface numbers.

    The links are the pickups, the solves and the steps of the named sequences.

    Args:
        group: The surfaces that were edited.
        remap_func: Maps an old surface number to the new one, or to None if the
            surface was removed.
    """
    optic = group.optic
    # A group that was replaced still names its optic, but is no longer in use.
    if optic is not None and optic.surfaces is group:
        dropped = _renumber_sequences(optic.sequences, remap_func)
        try:
            optic.pickups.remap_surface_indices(remap_func)
        finally:  # also when the warning about a dropped pickup is an error
            optic.solves.remap_surface_indices(remap_func)
        for name in dropped:
            warnings.warn(
                f"Dropped the sequence {name!r}, because a surface of its path "
                "was removed.",
                stacklevel=3,
            )


def _renumber_sequences(
    sequences: dict[str, SequencedOptic], remap_func: SurfaceMap
) -> list[str]:
    """Renumber the steps of each sequence; drop those that lost a surface.

    An inserted surface does not become part of a path, as a sequence keeps the
    traversal that it was defined with.

    Args:
        sequences: The named sequences of an optic. Edited in place.
        remap_func: As in :func:`renumber_links`.

    Returns:
        The names of the dropped sequences.
    """
    dropped = []
    for name, sequence in list(sequences.items()):
        steps = []
        for step in sequence.raw_steps:
            index, *override = step if isinstance(step, tuple | list) else (step,)
            new_index = remap_func(index)
            if new_index is None:
                dropped.append(name)
                del sequences[name]
                break
            steps.append((new_index, *override) if override else new_index)
        else:
            sequence.raw_steps = sequence.surfaces.raw_steps = steps
    return dropped


def insertion_map(index: int, num_surfaces: int) -> SurfaceMap:
    """Return the map from old to new surface numbers for an insertion.

    Args:
        index: The number that the new surface gets.
        num_surfaces: The number of surfaces before the insertion.

    Returns:
        The map.
    """

    def remap(old: int) -> int:
        if index == num_surfaces:
            return old
        if old < 0:
            return old if old + num_surfaces >= index else old - 1
        return old + 1 if old >= index else old

    return remap


def removal_map(index: int, num_surfaces: int) -> SurfaceMap:
    """Return the map from old to new surface numbers for a removal.

    Args:
        index: The number of the removed surface, not negative.
        num_surfaces: The number of surfaces before the removal.

    Returns:
        The map. It gives None for the removed surface.
    """

    def remap(old: int) -> int | None:
        position = old + num_surfaces if old < 0 else old
        if position == index:
            return None
        if old < 0:
            return old if position > index else old + 1
        return old - 1 if old > index else old

    return remap
