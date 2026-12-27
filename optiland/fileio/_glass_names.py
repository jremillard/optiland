"""Glass names that lens files write without naming a catalog."""

from __future__ import annotations

# Glasses whose name is also the formula of another material: SF6 is sulfur
# hexafluoride gas and LaF3 a crystal. A lookup by name alone finds those first,
# while a lens file means the glass. BAF2 is left out on purpose: there the
# crystal, a common infrared lens material, is the likelier meaning.
_LENS_FILE_GLASS_CATALOGS: dict[str, str] = {"SF6": "schott", "LAF3": "hikari"}


def lens_file_glass_catalog(name: str) -> str | None:
    """Return the catalog to search for a glass that a lens file names alone.

    Args:
        name: The glass name, without a catalog.

    Returns:
        The glass catalog, if a lookup without one would find a gas or crystal
        of the same name; otherwise None.
    """
    return _LENS_FILE_GLASS_CATALOGS.get(name.upper())
