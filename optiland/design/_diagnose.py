"""Why a lens misses its spec, and what still helps: :func:`diagnose`.

All names here are *Experimental*.
"""

from __future__ import annotations

import copy
import math
import warnings
from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np

from optiland.design import _ray_errors as rays
from optiland.design._diagnosis import (
    Diagnosis,
    ErrorPart,
    ImageError,
    SurfaceStrain,
)
from optiland.design._levers import explore_levers
from optiland.design._mtf import _array
from optiland.design._report import _judge
from optiland.design._spec_problem import spec_problem, without_operand

if TYPE_CHECKING:
    from collections.abc import Callable

    from optiland.design._levers import OptimizerRun
    from optiland.design._report import SpecReport
    from optiland.design._spec import LensSpec, Requirement
    from optiland.optic import Optic
    from optiland.optimization import OptimizationProblem

_BLUR_METRICS = ("rms_spot_um", "rms_wfe_waves", "mtf")


def _numbered(amounts: np.ndarray | None) -> dict[int, float] | None:
    """Amounts in mm by row as amounts in um by surface number."""
    if amounts is None:
        return None
    return {i + 1: 1000.0 * float(v) for i, v in enumerate(amounts)}


def _blur(
    optic: Optic, field: tuple[float, float], wavelengths: list[float] | None = None
) -> tuple[ImageError, rays.RayErrors] | None:
    traced = rays.trace_errors(optic, field, wavelengths)
    if traced is None:
        return None
    split = rays.split_blur(traced)
    sizes = {name: rays.rms(traced, part) for name, part in split.items()}
    total = math.sqrt(sum(size**2 for size in sizes.values()))
    parts = [
        ErrorPart(
            name,
            1000.0 * size,
            size**2 / total**2 if total else 0.0,
            _numbered(rays.part_by_surface(traced, split[name])),
        )
        for name, size in sizes.items()
        if size > 1e-9 * total
    ]
    parts.sort(key=lambda part: -part.share)
    waves = wavelengths or rays.wavelength_weights(optic)[0]
    name = "RMS blur radius"
    return ImageError(name, field, tuple(waves), 1000.0 * total, tuple(parts)), traced


def _chief_ray_error(
    optic: Optic, name: str, field: tuple[float, float], waves: tuple[float, ...]
) -> ImageError | None:
    """Distortion for one wavelength, lateral color for two."""
    shares = [rays.chief_shares(optic, field, w) for w in waves]
    if any(s is None for s in shares):
        return None
    amounts = shares[0] if len(waves) == 1 else shares[0] - shares[1]
    size = 1000.0 * float(amounts.sum())
    part = ErrorPart(name, size, 1.0, _numbered(amounts))
    return ImageError(f"{name} of the chief ray", field, waves, size, (part,))


def _widest_pair(optic: Optic, field: tuple[float, float]) -> tuple[float, ...]:
    """The two wavelengths whose chief rays land farthest apart."""
    heights = {}
    for wave in rays.wavelength_weights(optic)[0]:
        optic.trace_generic(*field, 0.0, 0.0, wave)
        point = [
            float(_array(v)[-1].ravel()[0])
            for v in (optic.surfaces.x, optic.surfaces.y)
        ]
        heights[wave] = point[0] * field[0] + point[1] * field[1]
    return max(heights, key=heights.__getitem__), min(heights, key=heights.__getitem__)


def _worst_field(optic: Optic, fields: list[tuple[float, float]]) -> tuple:
    blurs = [(b[0].size, f) for f in fields if (b := _blur(optic, f)) is not None]
    return max(blurs)[1] if blurs else fields[-1]


def _image_errors(
    optic: Optic, report: SpecReport
) -> tuple[list[ImageError], rays.RayErrors | None]:
    """The errors behind the worst requirement, and the blur of its field."""
    worst = report.worst
    metric, sample = worst.requirement.metric, worst.worst
    found = []
    field = sample.field if sample is not None else None
    if field is not None and metric == "max_distortion_pct":
        wave = (float(sample.wavelength),)
        found.append(_chief_ray_error(optic, "distortion", field, wave))
    elif field is not None and metric == "lateral_color_um":
        pair = _widest_pair(optic, field)
        found.append(_chief_ray_error(optic, "lateral color", field, pair))
    elif field is None or metric not in _BLUR_METRICS:
        field = _worst_field(optic, report.fields)
    elif len(set(report.wavelengths)) > 1 and sample.wavelength is not None:
        one = _blur(optic, field, [float(sample.wavelength)])
        found.append(one[0] if one else None)
    whole = _blur(optic, field)
    if whole is not None:
        found.append(whole[0])
    errors = [e for e in found if e is not None]
    return errors, None if whole is None else whole[1]


def _strain(
    optic: Optic, report: SpecReport, blur: rays.RayErrors | None
) -> list[SurfaceStrain]:
    adds: dict[int, float] = {}
    if blur is not None and blur.shares is not None:
        shares = blur.shares - np.einsum(
            "w,swcr->sc", blur.weights, blur.shares / blur.pupil.shape[1]
        ).reshape(blur.shares.shape[0], 1, 2, 1)
        flat = shares.reshape(*shares.shape[:2], -1)
        for i, share in enumerate(flat):
            adds[i + 1] = 1000.0 * rays.rms(blur, share)
    angles = rays.steepest_angles(optic, report.fields, report.primary_wavelength)
    return [
        SurfaceStrain(a.surface, a.incidence, a.slope, a.field, adds.get(a.surface))
        for a in angles
    ]


def _value_of(requirement: Requirement) -> Callable[[Optic], float | None]:
    def judge(optic: Optic) -> float | None:
        return _judge(requirement, copy.deepcopy(optic)).value

    return judge


def _run_optimizer(
    optic: Optic,
    spec: LensSpec,
    problem: OptimizationProblem | None,
    max_evaluations: int | None,
) -> tuple[OptimizerRun, SpecReport]:
    reports: list[SpecReport] = []

    def choose_judge(best: Optic) -> Callable[[Optic], float | None] | None:
        reports.append(spec.evaluate(best))
        done = reports[0].passed
        return None if done else _value_of(reports[0].worst.requirement)

    if problem is None:
        optic = copy.deepcopy(optic)  # building the problem can change it
        problem = spec_problem(spec, optic)
    with warnings.catch_warnings():
        # A step of the optimizer may lose rays; the optimizer then rejects it.
        warnings.simplefilter("ignore", RuntimeWarning)
        run = explore_levers(optic, problem, choose_judge, max_evaluations)
    return run, reports[0]


def diagnose(
    optic: Optic,
    spec: LensSpec,
    problem: OptimizationProblem | None = None,
    *,
    optimize: bool = True,
    max_evaluations: int | None = None,
) -> Diagnosis:
    """Explain why a lens misses its spec, and what still helps. *Experimental*.

    The report states facts for a designer, human or AI, to act on. It gives no
    advice. Its sections:

    - VERDICT: the requirements that are missed.
    - CAUSE: the aberrations that make up the image error of the worst one.
    - WHERE: the surfaces that add to them, and those that correct them.
    - STRAIN: steep rays, steep surfaces, and surfaces that others must correct.
    - OPTIMIZER: how far the variables alone get, if the lens misses the spec.
    - STUCK: the limits that stop the optimizer, and what moving each a little
      gives.
    - LEVERS: the variables that matter, those that do not, and the fixed
      parameters that help when freed.

    CAUSE, WHERE and STRAIN describe the lens as it is, with real rays. STUCK and
    LEVERS describe it after the optimizer run, and every gain in them is measured
    with a run of its own.

    Args:
        optic: The lens; it is not changed.
        spec: What it must achieve.
        problem: The optimization problem that you use for this lens; it is not
            changed. Its variables and limits are the ones that the report judges.
            Default: :meth:`LensSpec.problem`, with all radii and gaps.
        optimize: Whether to run the optimizer if the lens misses the spec. It
            takes most of the time: about a minute for a simple lens, longer for
            many surfaces or a requirement on the MTF.
        max_evaluations: Merit evaluations of the main run. Default: 40 for each
            variable. The trials take about 8 more runs of 8 Jacobians each.

    Returns:
        The findings. ``print`` them, or use the attributes.

    Raises:
        ValueError: If ``problem`` has no variable of this lens, or
            ``max_evaluations`` is below 1.

    Example::

        spec = LensSpec(efl=50, fno=5, hfov=20)
        spec.require("rms_spot_um", max=8)
        found = diagnose(lens, spec)
        print(found)
        better = found.run.optic
    """
    if max_evaluations is not None and max_evaluations < 1:
        raise ValueError(f"max_evaluations must be at least 1, got {max_evaluations}.")
    if problem is not None and all(v.optic is not optic for v in problem.variables):
        raise ValueError("The problem has no variable of this lens.")
    report = spec.evaluate(optic)
    empty = Diagnosis(report, (), (), None, None, ())
    if not report.diagnostics.ok:
        return replace(empty, notes=("The lens cannot be traced as it is.",))
    work = copy.deepcopy(optic)
    errors, blur = _image_errors(work, report)
    notes = []
    if not errors:
        notes.append("CAUSE: too few rays reach the image.")
    elif errors[0].parts and errors[0].parts[0].surfaces is None:
        notes.append(
            "WHERE: no split by surface. It needs a lens on one axis with a focus "
            "and without a gradient index."
        )
    found = replace(
        empty, errors=tuple(errors), strain=tuple(_strain(work, report, blur))
    )
    if optimize and not report.passed:
        try:
            run, optimized = _run_optimizer(optic, spec, problem, max_evaluations)
        except (ValueError, ArithmeticError) as error:
            notes.append(f"OPTIMIZER: it cannot run. {error}")
        else:
            found = replace(found, run=run, optimized=optimized)
            notes += run.notes
            if problem is None and (names := without_operand(spec, work)):
                notes.append(
                    "Judged but not optimized, because no operand stands for them: "
                    + ", ".join(names)
                )
    return replace(found, notes=tuple(notes))
