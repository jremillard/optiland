"""Checks an optical system against published manufacturing limits."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from optiland.coatings import FresnelCoating
from optiland.dfm._glass import material_class
from optiland.dfm._measures import MEASURES, Measure, Measurement, Skip
from optiland.dfm._parts import (
    Face,
    Part,
    aperture_radius,
    gap_profile,
    is_solid,
    offset_between,
    outside_diameter,
    piece_spans,
    trace_beams,
)
from optiland.dfm._report import DFMReport, Finding, NotChecked, PartSummary
from optiland.dfm._rules import Bound, Level, RuleSet, load_rules
from optiland.interactions.thin_lens_interaction_model import ThinLensInteractionModel
from optiland.materials.gradient_material import GradientMaterial
from optiland.tolerancing.tolerance import Tolerance
from optiland.tolerancing.types import (
    AbbeTolerance,
    FringesTolerance,
    IndexTolerance,
    IrregularityTolerance,
    RadiusTolerance,
    SurfaceTiltTolerance,
    ThicknessTolerance,
)

if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path

    from optiland.dfm._parts import Beam
    from optiland.multiconfig import MultiConfiguration
    from optiland.optic import Optic
    from optiland.tolerancing.core import Tolerancing

#: The process that a material is made with if the caller does not say.
_PROCESS = {
    "glass": "polished_glass",
    "plastic": "molded_plastic",
    "crystal": "diamond_turned",
    "chalcogenide": "diamond_turned",
    "metal": "diamond_turned",
    "unknown": "polished_glass",
}
_TOLERANCE_KINDS = {
    RadiusTolerance: "radius",
    FringesTolerance: "fringes",
    IrregularityTolerance: "irregularity",
    ThicknessTolerance: "thickness",
    SurfaceTiltTolerance: "surface_tilt",
    IndexTolerance: "index",
    AbbeTolerance: "abbe",
}
#: Fraction of lost rays above which the clear apertures are not trusted.
_LOST_RAYS = 0.02


@dataclass
class Joint:
    """A cemented joint between two parts."""

    first: Part
    second: Part


@dataclass
class Gap:
    """An air space between two parts, with its smallest width in mm."""

    first: Part
    second: Part
    smallest: float


@dataclass
class PartTolerance:
    """A tolerance on a part.

    Attributes:
        kind: Tolerance type, as named by ``Tolerancing.add_tolerance``.
        half_width: Half the distance between its limits.
        part: The part it is on.
        face: The face it is on.
    """

    kind: str
    half_width: float
    part: Part
    face: Face


def available_rules() -> dict[str, str]:
    """Return every rule that a rule file can use, with what it measures."""
    return {
        name: f"{m.label} ({m.unit})" if m.unit else m.label
        for name, m in MEASURES.items()
    }


def check_dfm(
    system: Optic | MultiConfiguration,
    rules: str | Path | RuleSet | Mapping[int, str | Path | RuleSet] | None = None,
    *,
    diameters: Mapping[int, float] | None = None,
    apertures_are_edges: bool = True,
    tolerancing: Tolerancing | None = None,
) -> DFMReport:
    """Check whether the optics of a system can be manufactured.

    Lenses, windows, cemented groups and mirrors are measured and compared with
    published limits of optics manufacturers. Mounts are not looked at. The
    system is not changed. Lengths are taken to be in mm.

    Args:
        system: The system. For a ``MultiConfiguration``, every part is made
            large enough for the beams of all configurations.
        rules: The rule set for all parts: a built-in name, the path of a rule
            file or a :class:`~optiland.dfm.RuleSet`. A mapping gives the rule
            sets of single parts, by the number of their first surface. A part
            without one gets the built-in set that fits its material.
        diameters: Outside diameters of single parts, by the number of their
            first surface.
        apertures_are_edges: Whether a physical aperture on a surface is the
            edge of the part. If False, it is the clear aperture, and the margin
            of the rule set is added.
        tolerancing: Also check the tolerances of this problem, which must be on
            the same system.

    Returns:
        The report. A part without a given diameter or physical aperture gets the
        beam diameter plus the margin of the rule set; the report says so.

    Raises:
        ValueError: If a rule set is not valid, a surface number does not start
            a part, or no rays can be traced.
    """
    checker = _Checker(system, rules, diameters or {}, apertures_are_edges)
    return checker.run(tolerancing)


def _most_serious(bounds: list[Bound], result: Measurement) -> tuple[Bound, str] | None:
    """Return the most serious bound that a value breaks, and what it requires."""
    for bound in sorted(bounds, key=lambda bound: list(Level).index(bound.level)):
        requirement = bound.requirement(result.value, result.reference)
        if requirement is not None:
            return bound, requirement
    return None


def _without_margin(
    measure: Measure,
    bare: Any,
    bounds: list[Bound],
    result: Measurement,
    broken: tuple[Bound, str],
) -> tuple[Bound, str]:
    """Turn an error into a warning if only the assumed margin causes it."""
    smallest = measure(bare)
    if not isinstance(smallest, Measurement):
        return broken
    still_broken = _most_serious(bounds, smallest)
    if still_broken and still_broken[0].level is Level.ERROR:
        return broken
    milder = [bound for bound in bounds if bound.level is not Level.ERROR]
    warning = _most_serious(milder, result)
    if warning:
        return warning
    bound, requirement = broken
    note = "only with the assumed margin outside the clear aperture"
    return replace(bound, level=Level.WARNING, note=note), requirement


class _Checker:
    """Builds the parts of a system and applies the rules to them."""

    def __init__(
        self,
        system: Optic | MultiConfiguration,
        rules: str | Path | RuleSet | Mapping[int, str | Path | RuleSet] | None,
        diameters: Mapping[int, float],
        apertures_are_edges: bool,
    ) -> None:
        self.optics: list[Optic] = list(getattr(system, "configurations", [system]))
        self.optic = self.optics[0]
        by_surface = isinstance(rules, Mapping)
        self.rules = None if by_surface else rules
        self.rules_by_surface = rules if by_surface else {}
        self.diameters = diameters
        self.apertures_are_edges = apertures_are_edges
        self.geometry = load_rules("geometry")
        self.loaded: dict[Any, RuleSet] = {}
        self.findings: list[Finding] = []
        self.not_checked: list[NotChecked] = []
        self.beams = self._beams()
        self.parts = self._parts()

    # --- Parts -----------------------------------------------------------------

    def _beams(self) -> list[list[Beam]]:
        if any(optic.surfaces.num_surfaces < 3 for optic in self.optics):
            raise ValueError("The system has no surface between object and image.")
        try:
            return [trace_beams(optic) for optic in self.optics]
        except Exception as error:
            raise ValueError(
                "The rays that set the lens diameters cannot be traced. "
                "optiland.diagnostics.check_system may say why."
            ) from error

    def _clear_diameter(self, index: int) -> float:
        """Return the largest beam on a surface that its aperture lets through."""
        beam = 2 * max(beams[index].radius for beams in self.beams)
        aperture = aperture_radius(self.optic.surfaces[index])
        return beam if aperture is None else min(beam, 2 * aperture)

    def _rule_set(self, first: int, kind: str) -> RuleSet:
        chosen = self.rules_by_surface.get(first, self.rules) or _PROCESS[kind]
        if isinstance(chosen, RuleSet):
            rule_set = chosen
        else:
            if chosen not in self.loaded:
                self.loaded[chosen] = load_rules(chosen)
            rule_set = self.loaded[chosen]
        unknown = sorted(set(rule_set.rules) - set(MEASURES))
        if unknown:
            raise ValueError(
                f"Rule set {rule_set.name!r} has unknown rules: {', '.join(unknown)}. "
                f"Known rules: {', '.join(MEASURES)}."
            )
        return rule_set

    def _parts(self) -> list[Part]:
        surfaces = self.optic.surfaces.surfaces
        spans = piece_spans(self.optic)
        in_glass = {k for span in spans for k in span}
        parts = [self._piece(n, *span) for n, span in enumerate(spans, start=1)]
        for k, surface in enumerate(surfaces[1:-1], start=1):
            where = f"surface {k}"
            if isinstance(surface.interaction_model, ThinLensInteractionModel):
                self._skip("all", where, "an ideal thin lens has no shape")
            elif surface.interaction_model.is_reflective and k not in in_glass:
                parts.append(self._mirror(k))
        if is_solid(surfaces[-2].material_post):
            reason = "the glass has no rear face before the image surface"
            self._skip("all", f"surface {len(surfaces) - 2}", reason)
        starts = {part.surfaces[0] for part in parts}
        chosen = {"rules": self.rules_by_surface, "diameters": self.diameters}
        for name, by_surface in chosen.items():
            wrong = sorted(set(by_surface) - starts)
            if wrong:
                raise ValueError(
                    f"{name} names surfaces {wrong}, but parts start at surfaces "
                    f"{sorted(starts)}."
                )
        return sorted(parts, key=lambda part: part.surfaces[0])

    def _build(
        self, label: str, sides: dict[int, int], rules: RuleSet, **kwargs
    ) -> Part:
        """Make a part from surface numbers and the side its material is on."""
        surfaces = self.optic.surfaces
        clear = {k: self._clear_diameter(k) for k in sides}
        size, origin = outside_diameter(
            {k: (surfaces[k], clear[k]) for k in sides},
            rules,
            self.diameters.get(next(iter(sides))),
            self.apertures_are_edges,
        )
        faces = [
            Face(k, surfaces[k], side, clear[k], size) for k, side in sides.items()
        ]
        part = Part(label, faces, rules=rules, diameter_from=origin, **kwargs)
        if origin == "traced rays plus margin":
            part.bare = part.cut_down()
        self._note_lost_rays(part)
        return part

    def _piece(self, count: int, first: int, last: int) -> Part:
        surfaces = self.optic.surfaces
        material = surfaces[first].material_post
        direction = self.beams[0][last].direction
        distance, is_coaxial = offset_between(surfaces[first], surfaces[last])
        label = f"lens {count} (surfaces {first}-{last}, {material.display_name})"
        part = self._build(
            label,
            {first: direction, last: -direction},
            self._rule_set(first, material_class(material)),
            material=material,
            thickness=direction * distance,
            is_coaxial=is_coaxial,
        )
        if not is_coaxial:
            reason = "the faces are tilted or decentered to each other (prism or wedge)"
            self._skip("thickness and centering", label, reason)
        if isinstance(material, GradientMaterial):
            reason = "no limits were found for gradient-index glass"
            self._skip("gradient", label, reason)
        return part

    def _mirror(self, k: int) -> Part:
        side = self.beams[0][k].direction
        label = f"mirror (surface {k})"
        rules = self._rule_set(k, "unknown")
        self._skip("thickness and material", label, "a mirror has no substrate here")
        return self._build(label, {k: side}, rules, material=None, thickness=None)

    def _note_lost_rays(self, part: Part) -> None:
        lost = max(beams[k].lost for beams in self.beams for k in part.surfaces)
        blocked = any(s.aperture is not None for s in self.optic.surfaces)
        if lost > _LOST_RAYS and not blocked and part.diameter_from != "given":
            self._skip(
                "clear aperture",
                part.label,
                f"{lost:.0%} of the rays do not get here, so the lens may be too small",
            )

    # --- Rules -----------------------------------------------------------------

    def _skip(self, rule: str, where: str, reason: str) -> None:
        self.not_checked.append(NotChecked(rule, where, reason))

    def _apply(
        self,
        scope: str,
        subject: Any,
        place: tuple[str, tuple[int, ...]],
        rules: RuleSet,
        bare: Any = None,
    ) -> None:
        """Apply all rules of a scope to one subject.

        Args:
            scope: The scope.
            subject: What the measures of that scope take.
            place: Label and surface numbers for the findings.
            rules: The rule set. The rules of geometry always apply too.
            bare: The subject without the assumed margin outside the clear
                aperture. Only what fails without it too is an error.
        """
        always = self.geometry.rules
        for name in dict.fromkeys([*always, *rules.rules]):
            measure = MEASURES[name]
            if measure.scope != scope:
                continue
            result = measure(subject)
            if isinstance(result, Skip):
                self._skip(name, place[0], result.reason)
            elif result is not None:
                bounds = [*always.get(name, ()), *rules.rules.get(name, ())]
                broken = _most_serious(bounds, result)
                if broken and broken[0].level is Level.ERROR and bare is not None:
                    broken = _without_margin(measure, bare, bounds, result, broken)
                if broken:
                    self._report(measure, result, broken, place, rules)

    def _report(
        self,
        measure: Measure,
        result: Measurement,
        broken: tuple[Bound, str],
        place: tuple[str, tuple[int, ...]],
        rules: RuleSet,
    ) -> None:
        """Add a finding."""
        bound, requirement = broken
        value = result.value
        text = result.text or (value if isinstance(value, str) else f"{value:.4g}")
        unit = f" {measure.unit}" if measure.unit else ""
        self.findings.append(
            Finding(
                level=bound.level,
                rule=measure.name,
                where=place[0],
                surfaces=place[1],
                value=value,
                unit=measure.unit,
                requirement=requirement,
                message=f"{measure.label} is {text}{unit}, should be {requirement}",
                rule_set=rules.name,
                source=bound.source,
                note=bound.note,
            )
        )

    def run(self, tolerancing: Tolerancing | None) -> DFMReport:
        """Apply the rules to everything and return the report."""
        for part in self.parts:
            bare = part.bare
            place = part.label, part.surfaces
            self._apply("part", part, place, part.rules, bare)
            for n, face in enumerate(part.faces):
                place = f"surface {face.index} of {part.label}", (face.index,)
                self._apply("face", face, place, part.rules, bare and bare.faces[n])
        for first, second in zip(self.parts, self.parts[1:], strict=False):
            self._check_neighbors(first, second)
        self._check_system()
        self._check_coatings()
        if tolerancing is not None:
            self._check_tolerances(tolerancing.perturbations)
        parts = [
            PartSummary(
                part.label,
                part.surfaces,
                part.rules.name,
                part.diameter,
                part.diameter_from,
                max(face.clear_diameter for face in part.faces),
            )
            for part in self.parts
        ]
        return DFMReport(self.findings, self.not_checked, parts)

    def _check_neighbors(self, first: Part, second: Part) -> None:
        """Check a cemented joint or the air space between two parts."""
        if not (first.is_lens and second.is_lens):
            return
        a, b = first.surfaces[-1], second.surfaces[0]
        where = f"{first.label} and {second.label}"
        if a == b:
            joint = Joint(first, second)
            self._apply("joint", joint, (where, (a,)), first.rules)
            return
        # Only where both faces are used. Outside its beam a hollow face is
        # usually ground flat, so the curves say nothing about a collision there.
        diameter = min(first.faces[-1].clear_diameter, second.faces[0].clear_diameter)
        smallest = self._smallest_gap(a, b, diameter)
        if smallest is not None:
            gap = Gap(first, second, smallest)
            self._apply("gap", gap, (where, (a, b)), first.rules)

    def _smallest_gap(self, a: int, b: int, diameter: float) -> float | None:
        """Return the smallest air gap over all configurations."""
        gaps = []
        for optic, beams in zip(self.optics, self.beams, strict=True):
            between = optic.surfaces.surfaces[a + 1 : b]
            if any(s.interaction_model.is_reflective for s in between):
                return None
            first, second = optic.surfaces[a], optic.surfaces[b]
            distance, is_coaxial = offset_between(first, second)
            if not is_coaxial:
                return None
            side = beams[b].direction
            change = gap_profile(first, second, diameter, side)
            gaps.append(float((side * (distance + change)).min()))
        # exactly touching faces come out as a rounding error on either side
        return round(min(gaps), 6) + 0.0

    def _check_system(self) -> None:
        """Apply the rules about all parts of one process together."""
        by_rules: dict[str, list[Part]] = {}
        for part in self.parts:
            by_rules.setdefault(part.rules.name, []).append(part)
        for parts in by_rules.values():
            surfaces = tuple(dict.fromkeys(k for part in parts for k in part.surfaces))
            self._apply("system", parts, ("all lenses", surfaces), parts[0].rules)

    def _check_coatings(self) -> None:
        for k, surface in enumerate(self.optic.surfaces):
            coating = surface.interaction_model.coating
            if coating is not None and not isinstance(coating, FresnelCoating):
                reason = "no published limits were found for coating layers"
                self._skip("coating", f"surface {k}", reason)

    # --- Tolerances ----------------------------------------------------------------

    def _check_tolerances(self, perturbations: Iterable[Any]) -> None:
        for perturbation in perturbations:
            label = perturbation.label
            if not isinstance(perturbation, Tolerance):
                self._skip("tolerance", label, "a perturbation has no limits")
                continue
            kind = next(
                (
                    name
                    for cls, name in _TOLERANCE_KINDS.items()
                    if isinstance(perturbation.type, cls)
                ),
                None,
            )
            if kind is None:
                reason = "position in the mount, or no published limit"
                self._skip("tolerance", label, reason)
                continue
            self._check_tolerance(perturbation, kind, label)

    def _check_tolerance(self, perturbation: Tolerance, kind: str, label: str) -> None:
        index = perturbation.type.surface_number
        # these belong to the glass behind the surface; the others to a face
        is_bulk = kind in ("thickness", "index", "abbe")
        owners = [
            (part, face)
            for part in self.parts
            for face in (part.faces[:1] if is_bulk else part.faces)
            if face.index == index
        ]
        if not owners:
            if not is_bulk:
                self._skip("tolerance", label, "the surface is not on a part")
            return
        part, face = owners[0]
        if kind == "thickness" and not part.is_lens:
            return
        rule = f"tolerance_{'power' if kind == 'fringes' else kind}"
        rule = "tolerance_wedge" if kind == "surface_tilt" else rule
        if rule not in part.rules.rules:
            reason = f"the {part.rules.name} rules have no limit for it"
            self._skip("tolerance", label, reason)
            return
        half_width = (perturbation.plus - perturbation.minus) / 2
        subject = PartTolerance(kind, half_width, part, face)
        where = f"surface {index} of {part.label}"
        self._apply("tolerance", subject, (where, (index,)), part.rules)
