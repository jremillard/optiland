"""STEP File Exporter

Entry point for exporting the lenses of an Optiland Optic as solid models.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import TYPE_CHECKING

from optiland.fileio.base import BaseOpticWriter
from optiland.fileio.step._bodies import optic_lenses
from optiland.fileio.step._model import StepModel
from optiland.fileio.step._reference import build_reference_geometry
from optiland.optic import Optic

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence


def save_step_file(
    optic: Optic,
    filepath: str,
    *,
    elements: Sequence[int] | None = None,
    diameters: Mapping[int, float] | None = None,
    chamfers: Mapping[int, float] | float | None = None,
    reference_geometry: bool = False,
) -> None:
    """Export the lenses of an Optic as solid bodies to a STEP file.

    The file (AP214, in mm) is an assembly of the lenses at their global positions,
    including tilts and decenters. A single lens is a part. A cemented doublet or
    triplet is a subassembly with one part per piece of glass. Every part and
    subassembly has its own coordinate system, with the origin at the vertex of its
    first surface (the one at the lowest z) and z along the optical axis.

    Names match the Python side. The assembly has the name of the optic, or else
    of its class. ``lens_1`` is the lens with index 1 in *elements*, and
    ``lens_1_0`` is the first piece of it if it is cemented. If the surface where a
    piece starts has a ``glass_name``, that is its name instead. The face
    ``surface_3`` is ``optic.surfaces[3]``. Each part has its glass as the
    STEP material, with the density if the glass has one.

    Planes, spheres and conics are exact. Other rotationally symmetric surfaces
    are splines that follow the sag to 1 nm. Every element is a cylinder at
    its edge, as wide as its largest surface. Smaller surfaces are continued to that
    edge, or joined to it by a flat ring where continuing them would leave no glass.

    Both outer edges of a lens have a protective chamfer, equally inclined to the
    surface and the cylinder. It is cut from the diameter, so it takes a little of
    the outermost clear aperture unless the lens is made wider. Edges at a cement
    interface stay sharp.

    Mirrors have no thickness and are left out. A lens that light passes twice, by way
    of a mirror, is exported once.

    Args:
        optic: The optic to export.
        filepath: Destination path (should end in ``.step`` or ``.stp``).
        elements: Zero-based lens elements to export. Defaults to all.
        diameters: Mechanical diameter in mm for each zero-based lens element
            that should not use the default.
        chamfers: Width of the chamfer in mm, measured across its face. Pass one
            width for all lenses, or a mapping from surface index to width for the
            surfaces that should not use the default. 0 keeps an edge sharp. The
            default is the middle of the ISO 10110-11 range for the lens diameter,
            such as 0.4 mm for 10 mm to 30 mm. A lens with no room for the default
            stays sharp, with a warning.
        reference_geometry: Whether to add the assembly ``reference_geometry``,
            which helps to design a mount. The parts ``stop`` and ``image`` are
            sheets as wide as the traced beam. The part ``clear_apertures`` has a
            circle around the beam on each outer surface of the lenses.

    Raises:
        NotImplementedError: If a lens has a freeform surface, a mirror on the
            glass, or surfaces that are tilted or decentered relative to each other.
        ValueError: If the optic has no lenses or no stop to trace a beam with, an
            index, diameter or chamfer width is invalid, a lens has no room for a
            requested chamfer, or the surfaces of a lens meet inside its diameter.
    """
    path = Path(filepath)
    name = _assembly_name(optic) or path.stem
    lenses = optic_lenses(optic, elements, diameters, chamfers, name)
    reference = (
        build_reference_geometry(optic, elements) if reference_geometry else None
    )
    text = StepModel(name, lenses, reference).text()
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
