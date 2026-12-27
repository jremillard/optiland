"""Manufacturing rules and the files they are read from.

A rule file (YAML) describes one manufacturing process or one shop. It names
its sources, and every limit names the source it came from. The four built-in
files are in ``optiland/dfm/rule_sets``; :func:`load_rules` also reads your own.

A file looks like this::

    name: my_shop
    extends: polished_glass      # optional: start from another rule set
    sources:
      shop:
        organization: My Shop
        title: Capability list, 2026
    rules:
      edge_thickness:
        prefer: {min: 1.5, source: shop}
        limit: {min: 0.8, source: shop}
      shallow_sag: null          # removes a rule of the extended set

The rule names are those of :func:`optiland.dfm.available_rules`.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields, replace
from enum import Enum
from importlib import resources
from pathlib import Path
from typing import Any

import yaml

from optiland._suggest import did_you_mean

_DIRECTORY = resources.files("optiland.dfm").joinpath("rule_sets")


class Level(Enum):
    """How serious a broken bound is."""

    ERROR = "error"
    WARNING = "warning"
    NOTE = "note"


#: The keys of a rule in a file, most serious first.
_LEVELS = {"limit": Level.ERROR, "prefer": Level.WARNING, "note": Level.NOTE}


@dataclass(frozen=True)
class Source:
    """Where a limit was published.

    Attributes:
        organization: The manufacturer or design house.
        title: The document, with its authors where they are known.
        year: Year of publication.
        url: Address of the document.
    """

    organization: str
    title: str
    year: int | None = None
    url: str | None = None

    def __str__(self) -> str:
        year = f", {self.year}" if self.year else ""
        return f"{self.organization}: {self.title}{year}"


@dataclass(frozen=True)
class Bound:
    """The values that a rule accepts. Unset fields are not checked.

    Attributes:
        level: How serious it is to break the bound.
        source: Where the bound was published.
        min: Smallest accepted value.
        max: Largest accepted value.
        above: The value must be greater than this.
        below: The value must be less than this.
        min_fraction: Smallest accepted value, as a fraction of the reference
            of the measurement (for a margin, the clear aperture). With ``min``
            the larger of the two applies.
        avoid: ``(low, high)``, a range that the value must stay out of.
        allowed: The accepted names, for a value that is a name.
        note: Why the bound exists, or what it assumes.
    """

    level: Level
    source: Source
    min: float | None = None
    max: float | None = None
    above: float | None = None
    below: float | None = None
    min_fraction: float | None = None
    avoid: tuple[float, float] | None = None
    allowed: tuple[str, ...] | None = None
    note: str = ""

    def requirement(self, value: float | str, reference: float = 0.0) -> str | None:
        """Return the requirement that ``value`` breaks, or None if it is met.

        Args:
            value: The measured value.
            reference: The reference of ``min_fraction``.

        Returns:
            For example ``">= 1"``, or None.
        """
        if self.allowed is not None:
            return None if value in self.allowed else " or ".join(self.allowed)
        lowest = self.min
        if self.min_fraction is not None:
            lowest = max(self.min or 0.0, self.min_fraction * reference)
        broken = {
            f">= {_number(lowest)}": lowest is not None and value < lowest,
            f"<= {_number(self.max)}": self.max is not None and value > self.max,
            f"> {_number(self.above)}": self.above is not None and value <= self.above,
            f"< {_number(self.below)}": self.below is not None and value >= self.below,
        }
        if self.avoid is not None:
            low, high = self.avoid
            broken[f"outside {_number(low)} to {_number(high)}"] = low <= value <= high
        return next((text for text, is_broken in broken.items() if is_broken), None)


def _number(value: float | None) -> str:
    return "" if value is None else f"{value:.4g}"


@dataclass(frozen=True)
class RuleSet:
    """The rules of one process or shop.

    Attributes:
        name: Short name.
        title: Name for people.
        rules: Rule name to bounds, most serious first.
        clear_margin: ``(length, fraction)``. A lens whose diameter is not known
            is taken to be larger than its clear aperture by the larger of the
            length and that fraction of the clear aperture.
        temperature_excursion: Largest temperature change in K that cemented
            parts must survive.
    """

    name: str
    title: str
    rules: dict[str, tuple[Bound, ...]]
    clear_margin: tuple[float, float] = (0.0, 0.0)
    temperature_excursion: float | None = None
    sources: dict[str, Source] = field(default_factory=dict)

    def with_margin(self, clear_diameter: float) -> float:
        """Return the diameter of a part with the given clear aperture."""
        length, fraction = self.clear_margin
        return clear_diameter + max(length, fraction * clear_diameter)


def available_rule_sets() -> list[str]:
    """Return the names of the built-in rule sets."""
    names = [path.name.removesuffix(".yaml") for path in _DIRECTORY.iterdir()]
    return sorted(name for name in names if name != "geometry")


def load_rules(name_or_path: str | Path) -> RuleSet:
    """Load a rule set.

    Args:
        name_or_path: A built-in name (see :func:`available_rule_sets`) or the
            path of a YAML file.

    Returns:
        The rule set.

    Raises:
        ValueError: If there is no such rule set, or the file is not valid.
    """
    builtin = _DIRECTORY.joinpath(f"{name_or_path}.yaml")
    if builtin.is_file():
        return _build(yaml.safe_load(builtin.read_text(encoding="utf-8")))
    path = Path(name_or_path)
    if not path.is_file():
        names = available_rule_sets()
        raise ValueError(
            f"No rule set or file named {str(name_or_path)!r}. Built-in rule sets: "
            f"{', '.join(names)}.{did_you_mean(str(name_or_path), names)}"
        )
    return _build(yaml.safe_load(path.read_text(encoding="utf-8")))


def _build(data: Any) -> RuleSet:
    """Turn the contents of a file into a rule set."""
    if not isinstance(data, dict) or "name" not in data:
        raise ValueError("A rule file must be a mapping with a 'name'.")
    name = data["name"]
    base = load_rules(data["extends"]) if "extends" in data else RuleSet(name, name, {})
    sources = dict(base.sources)
    for key, entry in (data.get("sources") or {}).items():
        sources[key] = Source(**entry)
    rules = dict(base.rules)
    for rule, levels in (data.get("rules") or {}).items():
        rules.pop(rule, None)
        if levels is not None:
            rules[rule] = _bounds(name, rule, levels, sources)
    margin = data.get("clear_margin")
    return replace(
        base,
        name=name,
        title=data.get("title", name),
        rules=rules,
        sources=sources,
        clear_margin=base.clear_margin
        if margin is None
        else (margin.get("length", 0.0), margin.get("fraction", 0.0)),
        temperature_excursion=data.get(
            "temperature_excursion", base.temperature_excursion
        ),
    )


def _bounds(
    name: str, rule: str, levels: dict, sources: dict[str, Source]
) -> tuple[Bound, ...]:
    """Build the bounds of one rule, most serious first."""
    known = {f.name for f in fields(Bound)} - {"level"}
    where = f"Rule {rule!r} of rule set {name!r}"
    if not isinstance(levels, dict) or not levels or set(levels) - set(_LEVELS):
        raise ValueError(f"{where} needs one or more of: {', '.join(_LEVELS)}.")
    bounds = []
    for key, level in _LEVELS.items():
        if key not in levels:
            continue
        entry = dict(levels[key])
        if set(entry) - known:
            unknown = ", ".join(sorted(set(entry) - known))
            raise ValueError(f"{where} has unknown keys: {unknown}.")
        if entry.get("source") not in sources:
            raise ValueError(f"{where} must name one of the sources of the file.")
        if not set(entry) - {"source", "note"}:
            raise ValueError(f"{where} has a {key!r} without a bound.")
        entry["source"] = sources[entry["source"]]
        for sequence in {"avoid", "allowed"} & set(entry):
            entry[sequence] = tuple(entry[sequence])
        bounds.append(Bound(level=level, **entry))
    return tuple(bounds)
