"""STEP File Exporter

Entry point for exporting the lenses of an Optiland Optic as solid models.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import TYPE_CHECKING

from optiland.fileio.base import BaseOpticWriter
from optiland.fileio.step._bodies import optic_bodies
from optiland.fileio.step._model import StepModel
from optiland.optic import Optic

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence


def save_step_file(
    optic: Optic,
    filepath: str,
    *,
    elements: Sequence[int] | None = None,
    diameters: Mapping[int, float] | None = None,
    tolerance: float = 1e-6,
) -> None:
    """Export the lenses of an Optic as solid bodies to a STEP file.

    The file (AP214, in mm) is an assembly with one part per piece of glass, so a
    cemented doublet gives two parts. They sit at their global positions, including
    tilts and decenters of whole lenses.

    Names match the Python side. The assembly has the name of the optic, or else
    of its class. ``lens_1`` is the lens with index 1 in *elements*, ``lens_1_0`` is
    the first piece of it if it is cemented, and the face ``surface_3`` is
    ``optic.surfaces[3]``. Each part has its glass as the STEP material, with the
    density if the glass has one.

    Planes, spheres and conics are exact. Other rotationally symmetric surfaces
    are splines that follow the sag to *tolerance*. Every element is a plain
    cylinder at its edge, as wide as its largest surface. Smaller surfaces are
    continued to that edge, or joined to it by a flat ring where continuing them
    would leave no glass.

    Mirrors, stops and image surfaces have no thickness and are left out.

    Args:
        optic: The optic to export.
        filepath: Destination path (should end in ``.step`` or ``.stp``).
        elements: Zero-based lens elements to export. Defaults to all.
        diameters: Mechanical diameter in mm for each zero-based lens element
            that should not use the default.
        tolerance: Largest allowed deviation of fitted surfaces, in mm. The
            default is 1 nm.

    Raises:
        NotImplementedError: If a lens has a freeform surface, or surfaces that
            are tilted or decentered relative to each other.
        ValueError: If the optic has no lenses, an index or diameter is invalid,
            or the surfaces of a lens meet inside its diameter.
    """
    if not tolerance > 0:
        raise ValueError("The tolerance must be positive.")
    bodies = optic_bodies(optic, elements, diameters, tolerance)
    path = Path(filepath)
    text = StepModel(_assembly_name(optic) or path.stem, bodies).text()
    path.write_text(text, encoding="ascii", newline="\n")


def _assembly_name(optic: Optic) -> str | None:
    """Return the name of the optic, or of its class if that says more than Optic."""
    if optic.name:
        return optic.name
    return None if type(optic) is Optic else type(optic).__name__


class StepWriter(BaseOpticWriter):
    """BaseOpticWriter implementation for STEP files."""

    def write(self, optic: Optic, filepath: str) -> list[str]:
        """Write the lenses of *optic* to a STEP file at *filepath*.

        Args:
            optic: The optic to export.
            filepath: Destination path.

        Returns:
            The warnings that the export raised, as text.
        """
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            save_step_file(optic, filepath)
        return [str(w.message) for w in caught]
