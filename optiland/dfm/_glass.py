"""What the material catalogs say about working a material."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

from optiland.materials._glass_spec_parser import load_yaml, strip_unit

if TYPE_CHECKING:
    from optiland.materials.base import BaseMaterial

_CHALCOGENIDE_FOLDERS = {"ami", "vitron", "lightpath", "infrared"}
#: Entries of the "main" folder of the database that are not crystals.
_GLASSY = {"SiO2"}
_LIQUIDS = {"H2O", "D2O", "CS2"}
_METALS = {"Al", "Cu", "Au", "Ag", "Ni", "Be"}


@lru_cache(maxsize=256)
def _specs(filename: str) -> dict:
    return load_yaml(filename).get("SPECS") or {}


def catalog_value(material: BaseMaterial, key: str) -> float | str | None:
    """Return one entry of the SPECS block of a catalog material.

    Args:
        material: The material.
        key: Name of the entry, such as ``"stain_resistance"``.

    Returns:
        Its number, its text if it does not start with a number, or None.
    """
    filename = getattr(material, "filename", None)
    if filename is None:
        return None
    value = _specs(str(filename)).get(key)
    number = strip_unit(value)
    return value if number is None else number


def material_class(material: BaseMaterial) -> str:
    """Return the kind of a material, from its place in the database.

    Returns:
        ``"glass"``, ``"chalcogenide"``, ``"plastic"``, ``"crystal"``,
        ``"metal"`` or ``"unknown"``.
    """
    filename = getattr(material, "filename", None)
    if filename is None:
        return "unknown"
    folders = Path(filename).parts[:-1]
    if "commercial plastics" in folders:
        return "plastic"
    # polymers are filed as "(formula)n - name", other organics are liquids
    if "organic" in folders:
        return "plastic" if folders[-1].startswith("(") else "unknown"
    if "glass" in folders:
        return "chalcogenide" if _CHALCOGENIDE_FOLDERS & set(folders) else "glass"
    if "main" in folders and folders[-1] not in _LIQUIDS:
        if folders[-1] in _GLASSY:
            return "glass"
        return "metal" if folders[-1] in _METALS else "crystal"
    return "unknown"
