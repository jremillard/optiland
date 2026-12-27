"""Glass names that lens files write without naming a catalog.

A lens file is only useful when each glass is the one its designer meant, so
the readers do not accept the nearest name in the material database. The name
has to be in the database, or be the older name of a glass that is.
"""

from __future__ import annotations

import re
import warnings
from itertools import product

from optiland.materials import (
    AbbeMaterial,
    MatchPolicy,
    Material,
    OptilandMaterialWarning,
)
from optiland.materials.registry import MaterialRegistry

# Glasses whose name is also the formula of another material: SF6 is sulfur
# hexafluoride gas and LaF3 a crystal. A lookup by name alone finds those first,
# while a lens file means the glass. BAF2 is left out on purpose: there the
# crystal, a common infrared lens material, is the likelier meaning.
_LENS_FILE_GLASS_CATALOGS: dict[str, str] = {"SF6": "schott", "LAF3": "hikari"}

# What each maker adds before and after a glass name for a new melt of the same
# glass: lead-free (N-, S-, E-, J-, H-), for moulding (P-, L-, M-, D-, K-) or with
# better transmission (HT, W, Y, ...). Digits are never an addition, since SK57 is
# not SK5, and neither are the letters of radiation-resistant glasses (G05) or of
# indices after moulding (P, (M), -25), which have a different index.
_VARIANTS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "schott": (("", "N-", "P-"), ("", "A", "HT", "HTI", "HTULTRA")),
    "hikari": (("", "J-", "E-"), ("", "A", "HS", "R")),
    "ohara": (("", "S-", "L-"), ("", "Y", "W", "V", "VS", "Q", "C")),
    "hoya": (("", "E-", "M-"), ("", "-W", "-SG", "D", "F", "G")),
    "sumita": (("", "K-"), ("", "RH")),
    "cdgm": (
        ("", "H-", "D-"),
        ("", "A", "B", "C", "D", "E", "N", "L", "LA", "GT", "GTI"),
    ),
}

# Glasses that their maker, or one that copied the glass, sells under another
# number. The index and Abbe number agree with the 1980 catalogs.
_RENAMED: dict[str, tuple[str, str]] = {
    "FD6": ("hoya", "FD60"),
    "FD11": ("hoya", "FD110"),
    "FD14": ("hoya", "FD140"),
    "FDS9": ("hoya", "FDS90"),
    "LACL6": ("hoya", "LACL60"),
    "K50": ("cdgm", "H-K50"),
}

# Hoya gave these names, with a prefix, to new glasses of much higher index.
_REUSED_NAMES = frozenset({"FDS2", "FDS3"})

# These makers number their glasses differently: LAK11 of SCHOTT and H-LAK11 of
# CDGM, or BK10 of SCHOTT and of LZOS, are different glasses.
_OWN_NUMBERING = frozenset({"cdgm", "lzos"})

# Names that also mean an older glass of SCHOTT, Ohara or Hoya with other data,
# which the database lacks (F7 is 1.625 of SCHOTT and 1.636 of CDGM).
_CLASHING_NAMES = frozenset(
    {"BAF5", "BAF7", "BK4", "BK6", "BK8", "F4", "F6", "F7", "F13"}
)

# Names that only CDGM uses, so that they need no maker to be understood: by the
# prefix, the family, a high number or a letter behind it. SCHOTT and Ohara made
# ZK1, ZK4, ZK5 and ZK7.
_CDGM_NAME = re.compile(
    r"[HD]-.+|K9[A-Z]*|(Z(K(?![1457]$)|F|LAF|BAF|PK)|QK|QF|TF)\d+[A-Z]*"
    r"|(LAK|LAF)[5-9]\d[A-Z]*|FK(61|71|95)[A-Z]*|(BAK|LAK|LAF)\d+[A-Z]+"
)

# K-LaKn7 of Sumita is not LAKN7 of SCHOTT, unlike its glasses without the n.
_SUMITA_N_NAME = re.compile(r"(?!PSFN|SFLDN)[A-Z]+N\d+")

# Materials that are known by a word. The database has the word in a title, not
# as a name, so only an inexact search finds them.
_MATERIAL_WORDS = frozenset(
    {
        "SILICA",
        "QUARTZ",
        "GERMANIUM",
        "SILICON",
        "SAPPHIRE",
        "DIAMOND",
        "WATER",
        "PMMA",
        "ACRYL",
        "STYRENE",
        "POLYCARB",
        "POLYCARBONATE",
        "POLYSTYR",
        "POLYSTYREN",
        "POLYSTYRENE",
        "ZEONEX",
        "E48R",
        "BOROFLOAT",
    }
)

# (nd, Vd) of glasses that the database lacks, for both readers. SF3: SCHOTT data
# sheet "SF3", glass code 740282, 21-Sep-2021; it agrees with the 1980 catalog as
# fitted by Robb and Mercado, Applied Optics 22, 1198 (1983).
_MISSING_GLASSES: dict[str, tuple[float, float]] = {"SF3": (1.74000, 28.20)}


def find_lens_file_glass(name: str, maker: str | None = None) -> Material:
    """Look up a glass of a lens file without ever taking a different glass.

    The name must be in the material database, or differ from the name there
    only by what the maker adds for a newer version of the same glass (SK5 is
    sold as N-SK5, FK51 as N-FK51A). The second case emits a warning.

    Args:
        name: The glass name.
        maker: The glass catalog the file names, if any. A glass that is not
            in it is searched in the others, unless that maker numbers its
            glasses differently.

    Returns:
        The catalog material.

    Raises:
        ValueError: If the database does not have the glass.
    """
    named = maker.lower() if maker is not None else ""
    found = _find_in_catalog(name, named) if named else None
    if found is None and named not in _OWN_NUMBERING:
        found = _find_anywhere(name, named)
    if found is None:
        raise ValueError(f"No glass {name!r} in the material database")
    return found


def approximate_missing_glass(name: str) -> AbbeMaterial | None:
    """Model a glass that the material database lacks from its nd and Vd.

    Args:
        name: The glass name.

    Returns:
        The approximate material, or None if the values are not known.
    """
    values = _MISSING_GLASSES.get(name.upper())
    return None if values is None else AbbeMaterial(*values, model="buchdahl")


def _find_in_catalog(name: str, maker: str) -> Material | None:
    """Return the glass from the catalog that the file names, or None."""
    if _exact(name, reference=maker) is not None:
        return Material(name, maker)
    return _variant(name, [maker])


def _find_anywhere(name: str, named: str) -> Material | None:
    """Return the glass from any catalog, or None.

    A glass of a maker with its own numbering is the last choice, and none at
    all if the file names one of the other makers (``named``).
    """
    catalog = _LENS_FILE_GLASS_CATALOGS.get(name.upper())
    exact = _exact(name, catalog=catalog)
    if exact is None:
        found = _variant(name, _makers_for(name)) or _renamed(name)
        is_word = name.upper() in _MATERIAL_WORDS
        return Material(name) if found is None and is_word else found
    if _maker_of(exact) not in _OWN_NUMBERING:
        return Material(name, catalog=catalog)
    makers = [maker for maker in _makers_for(name) if maker not in _OWN_NUMBERING]
    found = _variant(name, makers)
    if found is not None or named in _VARIANTS:
        return found
    _warn_if_clashing(name, exact)
    return Material(name)


def _exact(
    name: str, reference: str | None = None, catalog: str | None = None
) -> Material | None:
    """Return the material whose database name is ``name``, or None.

    It does not warn if several catalogs have the name.
    """
    try:
        best = Material(name, reference, catalog=catalog, match_policy=MatchPolicy.BEST)
    except ValueError:
        return None
    if best.material_data["similarity_score"] > 0:
        return None
    return best


def _maker_of(material: Material) -> str:
    """Return the lower-case catalog of a database material."""
    return material.material_data["catalog_dir"].lower()


def _warn_if_clashing(name: str, material: Material) -> None:
    """Warn if a glass of another maker, with other data, has the same name."""
    if name.upper() in _CLASHING_NAMES:
        warnings.warn(
            f"Glass {name!r} is taken from {_maker_of(material)}; SCHOTT, Ohara and "
            "Hoya used this name for a different glass that is not in the material "
            "database.",
            OptilandMaterialWarning,
            stacklevel=3,
        )


def _makers_for(name: str) -> list[str]:
    """Return the makers whose newer glasses a name without a maker can mean."""
    upper = name.upper()
    makers = [maker for maker in _VARIANTS if maker not in _OWN_NUMBERING]
    if _SUMITA_N_NAME.fullmatch(upper):
        makers.remove("sumita")
    if _CDGM_NAME.fullmatch(upper):
        makers.append("cdgm")
    return makers


def _variant(name: str, makers: list[str]) -> Material | None:
    """Return the same glass under the newer name of one of the makers."""
    upper = name.upper()
    if upper in _REUSED_NAMES:
        return None
    registry = MaterialRegistry.instance()
    for maker in makers:
        prefixes, suffixes = _VARIANTS.get(maker, ((), ()))
        glasses = {glass.upper(): glass for glass in registry.list_materials(maker)}
        for prefix, suffix in product(prefixes, suffixes):
            glass = glasses.get(prefix + upper + suffix)
            if glass is not None:
                return _newer_glass(name, maker, glass)
    return None


def _renamed(name: str) -> Material | None:
    """Return the same glass under the number it is sold under now."""
    if name.upper() not in _RENAMED:
        return None
    return _newer_glass(name, *_RENAMED[name.upper()])


def _newer_glass(name: str, maker: str, glass: str) -> Material:
    """Load the glass that replaces ``name`` and warn about it."""
    warnings.warn(
        f"Glass {name!r} is not in the material database under that name; using "
        f"{glass!r} of {maker}, the same glass under its newer name.",
        OptilandMaterialWarning,
        stacklevel=4,
    )
    return Material(glass, catalog=maker)
