"""Design for manufacturability (DFM) checks of the optics.

:func:`check_dfm` measures the lenses, windows, cemented groups and mirrors of a
system and compares them with limits that optics manufacturers and design houses
have published. Each finding names its source. The limits are in rule files, one
for each process, which you can extend with those of your own supplier.

Example::

    from optiland.dfm import check_dfm
    from optiland.samples.objectives import CookeTriplet

    report = check_dfm(CookeTriplet())
    print(report)
"""

from __future__ import annotations

from optiland.dfm._checker import available_rules, check_dfm
from optiland.dfm._report import DFMReport, Finding, NotChecked, PartSummary
from optiland.dfm._rules import (
    Bound,
    Level,
    RuleSet,
    Source,
    available_rule_sets,
    load_rules,
)

__all__ = [
    "Bound",
    "DFMReport",
    "Finding",
    "Level",
    "NotChecked",
    "PartSummary",
    "RuleSet",
    "Source",
    "available_rule_sets",
    "available_rules",
    "check_dfm",
    "load_rules",
]
