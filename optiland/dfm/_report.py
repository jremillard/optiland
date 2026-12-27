"""The result of a manufacturability check."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from optiland.dfm._rules import Level

if TYPE_CHECKING:
    from collections.abc import Iterator

    from optiland.dfm._rules import Source


@dataclass(frozen=True)
class Finding:
    """One broken manufacturing rule.

    Attributes:
        level: ERROR if the part is outside what the source says it can make,
            WARNING if it is outside what the source recommends, NOTE for a hint
            about cost.
        rule: Name of the rule.
        where: The part, such as ``"lens 2 (surfaces 3-4, N-BK7)"``.
        surfaces: Surface numbers of the part.
        value: The measured value.
        unit: Unit of the value.
        requirement: The requirement that the value breaks, such as ``">= 1"``.
        message: The finding in words.
        rule_set: Name of the rule set.
        source: Where the limit was published.
        note: Why the limit exists, or what it assumes.
    """

    level: Level
    rule: str
    where: str
    surfaces: tuple[int, ...]
    value: float | str
    unit: str
    requirement: str
    message: str
    rule_set: str
    source: Source
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Return the finding as plain values, ready for JSON."""
        return {
            "level": self.level.value,
            "rule": self.rule,
            "where": self.where,
            "surfaces": list(self.surfaces),
            "value": self.value,
            "unit": self.unit,
            "requirement": self.requirement,
            "message": self.message,
            "rule_set": self.rule_set,
            "source": str(self.source),
            "url": self.source.url,
            "note": self.note,
        }

    def __str__(self) -> str:
        note = f" ({self.note})" if self.note else ""
        return (
            f"{self.level.value.upper()} {self.where}: {self.message}{note} "
            f"[{self.source.organization}]"
        )


@dataclass(frozen=True)
class NotChecked:
    """A rule that could not be checked, so its silence means nothing.

    Attributes:
        rule: Name of the rule, or ``"all"``.
        where: The part it would apply to.
        reason: Why it was not checked.
    """

    rule: str
    where: str
    reason: str

    def to_dict(self) -> dict[str, str]:
        """Return the entry as plain values, ready for JSON."""
        return {"rule": self.rule, "where": self.where, "reason": self.reason}


@dataclass(frozen=True)
class PartSummary:
    """What was checked, and with which diameter.

    Attributes:
        where: The part.
        surfaces: Its surface numbers.
        rule_set: Name of the rule set it was checked with.
        diameter: Outside diameter, in mm.
        diameter_from: Where the diameter comes from.
        clear_aperture: Diameter of the largest beam on the part, in mm.
    """

    where: str
    surfaces: tuple[int, ...]
    rule_set: str
    diameter: float
    diameter_from: str
    clear_aperture: float

    def to_dict(self) -> dict[str, Any]:
        """Return the summary as plain values, ready for JSON."""
        return {
            "where": self.where,
            "surfaces": list(self.surfaces),
            "rule_set": self.rule_set,
            "diameter": self.diameter,
            "diameter_from": self.diameter_from,
            "clear_aperture": self.clear_aperture,
        }


class DFMReport:
    """All findings of a manufacturability check.

    Attributes:
        findings: The broken rules, most serious first.
        not_checked: The rules that could not be checked, with the reason.
        parts: The parts that were checked, with the diameters used.
    """

    def __init__(
        self,
        findings: list[Finding],
        not_checked: list[NotChecked],
        parts: list[PartSummary],
    ) -> None:
        """Initialize a report. The attributes of the class describe the arguments."""
        order = list(Level)
        self.findings = sorted(findings, key=lambda f: order.index(f.level))
        self.not_checked = not_checked
        self.parts = parts

    def at(self, level: Level) -> list[Finding]:
        """Return the findings of one level."""
        return [f for f in self.findings if f.level is level]

    @property
    def errors(self) -> list[Finding]:
        """Findings outside what a source says can be made."""
        return self.at(Level.ERROR)

    @property
    def warnings(self) -> list[Finding]:
        """Findings outside what a source recommends."""
        return self.at(Level.WARNING)

    @property
    def ok(self) -> bool:
        """Whether there are no errors. Warnings do not change it."""
        return not self.errors

    def __iter__(self) -> Iterator[Finding]:
        return iter(self.findings)

    def __len__(self) -> int:
        return len(self.findings)

    def to_dict(self) -> dict[str, Any]:
        """Return the report as plain values, ready for JSON."""
        return {
            "ok": self.ok,
            "findings": [f.to_dict() for f in self.findings],
            "not_checked": [n.to_dict() for n in self.not_checked],
            "parts": [p.to_dict() for p in self.parts],
        }

    def __repr__(self) -> str:
        return (
            f"DFMReport(errors={len(self.errors)}, warnings={len(self.warnings)}, "
            f"notes={len(self.at(Level.NOTE))}, not_checked={len(self.not_checked)})"
        )

    def __str__(self) -> str:
        lines = [
            f"Manufacturability: {len(self.errors)} errors, "
            f"{len(self.warnings)} warnings, {len(self.at(Level.NOTE))} notes"
        ]
        lines += [f"  {finding}" for finding in self.findings]
        if self.parts:
            lines.append("Checked:")
        lines += [
            f"  {p.where}: {p.rule_set}, diameter {p.diameter:.4g} mm "
            f"({p.diameter_from})"
            for p in self.parts
        ]
        reasons: dict[str, dict[str, None]] = {}
        for entry in self.not_checked:
            reasons.setdefault(entry.reason, {})[f"{entry.rule}: {entry.where}"] = None
        if reasons:
            lines.append("Not checked:")
        lines += [
            f"  {reason}: {'; '.join(entries)}" for reason, entries in reasons.items()
        ]
        return "\n".join(lines)
