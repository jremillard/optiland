"""The findings of :func:`optiland.design.diagnose`, and their text form.

All names here are *Experimental*.
"""

from __future__ import annotations

import math
import textwrap
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from optiland.design import _ray_errors as rays
from optiland.design._report import Status, _label, _location

if TYPE_CHECKING:
    from optiland.design._levers import OptimizerRun, Trial
    from optiland.design._report import RequirementResult, SpecReport

_WIDTH = 88
_INDENT = 10
# Parts of the blur below this share are not split by surface.
_WHERE_SHARE = 0.1
_WHERE_PARTS = 3
# Surfaces named for each part, and the least size of one, relative to the largest.
_WHERE_SURFACES = 6
_WHERE_LEAST = 0.05
# A trial counts as a gain above this, or above what one more run gives anyway.
_LEAST_GAIN = 0.02
_SETTLED = 0.05
_LISTED = 8


@dataclass(frozen=True)
class ErrorPart:
    """One part of an image error, split by surface. *Experimental*.

    Attributes:
        name: The aberration in plain words.
        size: Its size in um: the RMS radius for a part of the blur, else the
            signed error of the chief ray.
        share: Its share of the mean square of the whole error; the shares add up
            to 1.
        surfaces: What each surface adds to ``size``, in um, by surface number. The
            image plane has the number of the image surface, and stands for the
            distance to the paraxial focus. The amounts add up to ``size``. None if
            the lens has no such split: it is not centered on one axis, or has a
            gradient index.
    """

    name: str
    size: float
    share: float
    surfaces: dict[int, float] | None


@dataclass(frozen=True)
class ImageError:
    """An image error of one field and its parts, largest first. *Experimental*.

    Attributes:
        name: What the error is.
        field: Normalized field coordinates.
        wavelengths: Wavelengths in um that it covers.
        size: Its size in um.
        parts: Its parts.
    """

    name: str
    field: tuple[float, float]
    wavelengths: tuple[float, ...]
    size: float
    parts: tuple[ErrorPart, ...]


@dataclass(frozen=True)
class SurfaceStrain:
    """How hard one surface works. *Experimental*.

    Attributes:
        surface: Surface number.
        incidence: Largest angle of incidence of a ray, in degrees.
        slope: Largest slope of the surface where a ray meets it, in degrees.
        field: Normalized field coordinates of the ray with that incidence.
        blur: RMS radius in um of what the surface adds to the blur that the report
            looks at. Other surfaces correct most of it, so a value far above the
            blur of the lens means a sensitive surface. None without a split by
            surface.
    """

    surface: int
    incidence: float
    slope: float
    field: tuple[float, float]
    blur: float | None


@dataclass(frozen=True, repr=False)
class Diagnosis:
    """What :func:`diagnose` found. ``print`` it for the report. *Experimental*.

    Attributes:
        report: The verdict on the lens as it is.
        errors: Image errors of the lens as it is. The first one belongs to the
            requirement that is missed most, if that is an image error.
        strain: How hard each surface works in the lens as it is.
        run: What the optimizer reaches and what stops it, or None if it was not
            run.
        optimized: The verdict on ``run.optic``, or None.
        notes: What the report leaves out, and why.
    """

    report: SpecReport
    errors: tuple[ImageError, ...]
    strain: tuple[SurfaceStrain, ...]
    run: OptimizerRun | None
    optimized: SpecReport | None
    notes: tuple[str, ...]

    def __str__(self) -> str:
        """The report as text. It is ASCII, one paragraph per section."""
        sections = [
            ("VERDICT", _verdict(self.report)),
            ("CAUSE", [_cause_text(e) for e in self.errors]),
            ("WHERE", _where_text(self.errors)),
            ("STRAIN", _strain_text(self)),
        ]
        if self.run is not None and self.optimized is not None:
            sections += _run_sections(self.run, self.report, self.optimized)
        sections.append(("NOTES", list(self.notes)))
        lines = []
        for title, paragraphs in sections:
            for i, text in enumerate(paragraphs):
                head = title if i == 0 else ""
                lines += textwrap.wrap(
                    text,
                    _WIDTH,
                    initial_indent=head.ljust(_INDENT),
                    subsequent_indent=" " * (_INDENT + 2),
                    break_on_hyphens=False,
                )
        return "\n".join(lines)

    def __repr__(self) -> str:
        """The report as text."""
        return str(self)

    def to_dict(self) -> dict[str, Any]:
        """The findings as JSON-serializable data.

        Returns:
            A dictionary with the attributes. The optimized lens is left out;
            values that could not be measured are None.
        """
        run = None
        if self.run is not None:
            run = {k: _plain(v) for k, v in vars(self.run).items() if k != "optic"}
        optimized = None if self.optimized is None else self.optimized.to_dict()
        return {
            "report": self.report.to_dict(),
            "errors": _plain(self.errors),
            "strain": _plain(self.strain),
            "run": run,
            "optimized": optimized,
            "notes": list(self.notes),
        }


def _plain(value: Any) -> Any:
    if isinstance(value, tuple | list):
        return [_plain(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if hasattr(value, "__dataclass_fields__"):
        return {k: _plain(v) for k, v in vars(value).items()}
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _amount(value: float, sign: str = "") -> str:
    """Three digits, but never an exponent for a large value."""
    return f"{value:{sign}.0f}" if abs(value) >= 1000 else f"{value:{sign}.3g}"


def _field_text(field: tuple[float, float]) -> str:
    return "field ({:.3g}, {:.3g})".format(*field)


def _limit_text(result: RequirementResult) -> str:
    low, high = result.requirement.min, result.requirement.max
    if low is not None and high is not None:
        return f"must be {low:.4g} to {high:.4g}"
    return f"must be at least {low:.4g}" if high is None else f"limit {high:.4g}"


def _value_text(value: float | None, unit: str) -> str:
    if value is None:
        return "not measurable"
    return f"{value:.4g} {unit}".strip()


def _result_text(result: RequirementResult, primary: float | None) -> str:
    label = _label(result, primary)
    if result.status is Status.ERROR:
        return f"{label} cannot be measured: {result.message}"
    text = f"{label} is {_value_text(result.value, result.unit)}, {_limit_text(result)}"
    where = _location(result.worst)
    return text if where == "-" else f"{text} (worst at {where})"


def _missed(report: SpecReport) -> list[RequirementResult]:
    """The requirements that are not met, the worst first."""
    worst = report.worst
    missed = [r for r in report if r.status is not Status.PASS]
    return sorted(missed, key=lambda r: (r is not worst, r.relative_margin or 0.0))


def _verdict(report: SpecReport) -> list[str]:
    missed = _missed(report)
    if not missed:
        worst = report.worst
        nearest = _result_text(worst, report.primary_wavelength)
        return [f"meets the spec. Smallest margin: {nearest}"]
    lines = [f"misses {len(missed)} of {len(report)} requirements"]
    return lines + [_result_text(r, report.primary_wavelength) for r in missed]


def _waves_text(waves: tuple[float, ...]) -> str:
    if len(waves) > 3:
        return f"all {len(waves)} wavelengths"
    return " and ".join(f"{w:.4g}" for w in waves) + " um"


def _cause_text(error: ImageError) -> str:
    head = (
        f"{error.name} {_amount(error.size)} um at {_field_text(error.field)}, "
        f"{_waves_text(error.wavelengths)}"
    )
    shown = [p for p in error.parts if p.share >= 0.01]
    if len(error.parts) < 2:
        return head
    return head + ": " + ", ".join(f"{p.share:.0%} {p.name}" for p in shown)


def _surfaces_text(part: ErrorPart) -> str:
    amounts = part.surfaces or {}
    image = max(amounts)
    order = sorted(amounts, key=lambda s: -abs(amounts[s]))
    largest = abs(amounts[order[0]])
    shown = [s for s in order if abs(amounts[s]) >= _WHERE_LEAST * largest]
    names = [
        f"{'image plane' if s == image else f'surface {s}'} {_amount(amounts[s], '+')}"
        for s in shown[:_WHERE_SURFACES]
    ]
    return f"{part.name} {_amount(part.size)} um = " + ", ".join(names)


def _where_text(errors: tuple[ImageError, ...]) -> list[str]:
    if not errors:
        return []
    parts = [p for p in errors[0].parts if p.share >= _WHERE_SHARE][:_WHERE_PARTS]
    known = {p.name for p in parts}
    # What the requirement does not see, because it looks at one wavelength.
    for error in errors[1:]:
        color = (rays.LATERAL_COLOR, rays.AXIAL_COLOR)
        parts += [
            p
            for p in error.parts
            if p.name in color and p.name not in known and p.share >= _WHERE_SHARE
        ]
    return [_surfaces_text(p) for p in parts if p.surfaces]


def _strain_text(diagnosis: Diagnosis) -> list[str]:
    strain = diagnosis.strain
    if not strain:
        return []
    steep = sorted(strain, key=lambda s: -s.incidence)[:2]
    lines = [
        "largest angles of incidence: "
        + ", ".join(
            f"surface {s.surface} {s.incidence:.0f} deg at {_field_text(s.field)}"
            for s in steep
        )
    ]
    slope = max(strain, key=lambda s: s.slope)
    lines.append(f"steepest slope: surface {slope.surface} {slope.slope:.0f} deg")
    hard = sorted(
        (s for s in strain if s.blur is not None), key=lambda s: -(s.blur or 0.0)
    )[:2]
    if hard:
        lines.append(
            "largest blur added, before others correct it: "
            + ", ".join(f"surface {s.surface} {_amount(s.blur)} um" for s in hard)
        )
    return lines


def _names(names: tuple[str, ...]) -> str:
    text = ", ".join(names[:_LISTED])
    more = len(names) - _LISTED
    return f"{text} and {more} more" if more > 0 else text


def _trial_text(trial: Trial, result: RequirementResult, start: float | None) -> str:
    value = _value_text(trial.value, result.unit)
    if start is not None:
        value = f"{start:.4g} to {value}"
    label = _label(result, None)
    detail = f" ({trial.detail})" if trial.detail else ""
    return f"{trial.name}{detail}: merit {-trial.gain:+.0%}, {label} {value}"


def _optimizer_text(
    run: OptimizerRun, before: SpecReport, after: SpecReport
) -> list[str]:
    gain = 1 - run.merit_after / run.merit_before if run.merit_before else 0.0
    lines = [f"{run.evaluations} evaluations lower the merit by {gain:.0%}"]
    if after.passed:
        lines[0] += " and the lens then meets the spec"
    else:
        lines[0] += "; the lens then misses:"
        lines += [_result_text(r, after.primary_wavelength) for r in _missed(after)]
    if run.drift is not None and run.drift > _SETTLED:
        lines.append(
            f"not settled: one more short run lowers the merit by {run.drift:.0%}. "
            "STUCK and LEVERS count only what goes beyond that"
        )
    new = [
        _result_text(a, after.primary_wavelength)
        for a, b in zip(after, before, strict=True)
        if a.status is not Status.PASS and b.status is Status.PASS
    ]
    if new:
        lines.append("met before the run, so a price paid for the rest: " + new[0])
    return lines


def _run_sections(
    run: OptimizerRun, before: SpecReport, after: SpecReport
) -> list[tuple[str, list[str]]]:
    sections = [("OPTIMIZER", _optimizer_text(run, before, after))]
    levers = []
    if run.leaders:
        levers.append(
            f"best few variables for this gain: {_names(run.leaders)}; "
            f"alone they reach {min(max(run.leader_share, 0.0), 1.0):.0%} of it"
        )
    if run.idle:
        levers.append(f"variables with almost no effect: {_names(run.idle)}")
    if run.drift is None:
        return [*sections, ("LEVERS", levers)]
    target = after.worst
    least = max(_LEAST_GAIN, run.drift)
    stuck = [_trial_text(t, target, run.value) for t in run.stuck if t.gain >= least]
    weak = tuple(t.name for t in run.stuck if t.gain < least) + run.other_limits
    if weak:
        stuck.append(f"reached, but little to gain there: {_names(weak)}")
    if not run.stuck and not run.other_limits:
        stuck.append("no limit is in the way")
    freed = [
        f"free {_trial_text(t, target, run.value)}"
        for t in run.freed
        if t.gain >= least
    ]
    levers += freed
    if not freed:
        levers.append("no fixed parameter that was tried helps when freed")
    tried = tuple(t.name for t in run.freed if t.gain < least)
    if tried:
        levers.append(f"freed without a clear gain: {_names(tried)}")
    if run.untested:
        levers.append(f"not tried, less promising: {_names(run.untested)}")
    return [*sections, ("STUCK", stuck), ("LEVERS", levers)]
