"""What still helps a lens, found by trial: optimizer runs on copies of it.

A run of the optimizer shows how far the variables alone get. Where it ends,
each limit that it presses against is moved a little, and each parameter that it
may not change is freed, one at a time. A short run then shows what that is worth.
All gains are measured on the lens, not predicted. A linear model only picks what
to try.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import numpy as np

import optiland.backend as be
from optiland.design._fixed_parameters import (
    Parameter,
    describe_change,
    fixed_parameters,
    free_parameter,
    number,
    raw_value,
    variable_name,
)
from optiland.design._mtf import _array
from optiland.design._problem import _is_glass_gap
from optiland.optimization.evaluators import FiniteDiffEvaluator
from optiland.optimization.failure import ConfigurationError
from optiland.optimization.native import dls
from optiland.surfaces._detached_copy import seed_detached_copies

if TYPE_CHECKING:
    from optiland.optic import Optic
    from optiland.optimization import OptimizationProblem
    from optiland.optimization.operand.operand import Operand

# Limits that are moved, and parameters that are freed, in trial runs.
_TRIALS = 4
# Parts of a run: single ray errors, then the problem with two variable scales.
_TURNS = 3
# Variables named as the ones that matter, and the least share of their
# gain together that one more must add.
_LEADERS = 3
_LEADER_STEP = 0.05
# Jacobians that a trial run may use.
_TRIAL_JACOBIANS = 8
# Optimizer evaluations for each variable, if the caller sets no number.
_EVALUATIONS_PER_VARIABLE = 40
# A limit is moved by this share of its value, or of the focal length if it is 0.
_LIMIT_SHARE = 0.1
_ZERO_LIMIT_SHARE = 0.01
# A variable has no effect if a change by the first share alters the merit
# residuals by less than the second.
_NUDGE = 0.05
_NO_EFFECT = 0.01
# Quality operands: missing their limit is the problem, not a limit on the way.
_QUALITY = frozenset({"rms_spot_size", "rms_wavefront", "mtf", "OPD_difference"})

Judge = Callable[["Optic"], float | None]


@dataclass(frozen=True)
class Trial:
    """What one change does, once the optimizer has adapted the rest.

    *Experimental*.

    Attributes:
        name: The change in plain words.
        merit: Merit after the run.
        gain: Relative drop of the merit, against the same run without the change.
        value: The requirement that the report looks at, after the run, in its
            unit. None if it cannot be measured.
        detail: Where the freed parameter went, or how far the limit moved.
    """

    name: str
    merit: float
    gain: float
    value: float | None
    detail: str = ""


@dataclass(frozen=True)
class OptimizerRun:
    """How far the variables alone get. *Experimental*.

    Attributes:
        optic: The lens after the run.
        merit_before: Sum of squares that the optimizer lowers, at the start.
        merit_after: The same after the run.
        evaluations: Merit evaluations used.
        drift: Relative drop of the merit in one more short run, the yardstick for
            the gains of the trials. None if there were no trials.
        value: The requirement of the trials after that run, in its unit.
        leaders: The variables that matter most for the gain, best first.
        leader_share: Share of the gain in merit that they reach without the
            others.
        idle: Variables with next to no effect.
        stuck: Limits that the optimizer presses against, by gain. Those beyond
            the trials have no gain and are in ``other_limits``.
        other_limits: Names of further limits that it presses against.
        freed: Parameters that it may not change, by gain.
        untested: Fixed parameters for which the linear model shows less gain
            than for those in ``freed``.
        notes: What was left out, and why.
    """

    optic: Optic
    merit_before: float
    merit_after: float
    evaluations: int
    drift: float | None = None
    value: float | None = None
    leaders: tuple[str, ...] = ()
    leader_share: float = 0.0
    idle: tuple[str, ...] = ()
    stuck: tuple[Trial, ...] = ()
    other_limits: tuple[str, ...] = ()
    freed: tuple[Trial, ...] = ()
    untested: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()


@dataclass
class _State:
    """A lens with its problem, on their own copy."""

    optic: Optic
    problem: OptimizationProblem

    def copy(self) -> _State:
        pair, memo = (self.optic, self.problem), {}
        if be.get_backend() == "torch":
            # The start values of the variables can carry a graph, which deepcopy
            # refuses. The copy of an optic takes care of its own tensors only.
            seed_detached_copies(pair, memo)
        return _State(*copy.deepcopy(pair, memo))

    def merit(self) -> float:
        return number(self.problem.sum_squared())

    def run(self, evaluations: int) -> int:
        """Run the optimizer in place; return the evaluations used.

        Single ray errors come first, see :func:`_ray_model`: they lead close to
        the optimum in few steps, where spot sizes creep. The problem itself has
        the last word, with both variable scales in turn, as neither is better on
        every lens.
        """
        share = max(evaluations // _TURNS, 1)
        used = self._run_ray_model(share)
        for scale in (1.0, "jac"):
            used += self.descend(share, scale)
        return used

    def descend(self, evaluations: int, scale: float | str) -> int:
        evaluator = FiniteDiffEvaluator(self.problem)
        result = dls(evaluator, max_nfev=evaluations, ftol=1e-4, x_scale=scale)
        return int(result.nfev)

    def _run_ray_model(self, evaluations: int) -> int:
        """Take over the optimum for single ray errors if the merit is lower there."""
        model = self.copy()
        if not _ray_model(model):
            return 0
        try:
            used = model.descend(evaluations, "jac")
        except ConfigurationError:  # rays that a spot size leaves out
            return 0
        evaluator = FiniteDiffEvaluator(self.problem)
        start = evaluator.read_x()
        before = evaluator.value(start)
        reached = FiniteDiffEvaluator(model.problem).read_x()
        if not evaluator.value(reached) < before:
            evaluator.write_x(start)
        return used + 2


@dataclass(frozen=True)
class _Limit:
    """A limit that the optimizer presses against."""

    name: str
    pull: float  # merit lost per unit of the limit, to first order
    step: float  # how far a trial moves it
    move: Callable[[OptimizationProblem], None]


def _operand_name(operand: Operand) -> str:
    data = operand.input_data or {}
    surface = data.get("surface_number")
    kind = operand.operand_type
    if kind == "total_track":
        return "total track"
    if kind in ("center_thickness", "edge_thickness") and surface is not None:
        optic = data["optic"]
        if surface == optic.surfaces.num_surfaces - 2 and kind == "center_thickness":
            return "back focal distance"
        medium = "glass" if _is_glass_gap(optic, surface) else "air"
        place = "center" if kind == "center_thickness" else "edge"
        return f"{place} thickness {surface} ({medium})"
    name = kind.replace("_", " ")
    if "Hy" in data:
        name += f" at field ({data.get('Hx', 0):.3g}, {data['Hy']:.3g})"
    return name if surface is None else f"{name} {surface}"


def _limit_step(limit: float, focal_length: float) -> float:
    return abs(limit) * _LIMIT_SHARE or focal_length * _ZERO_LIMIT_SHARE


def _shift(owner: Any, name: str, by: float) -> None:
    setattr(owner, name, getattr(owner, name) + by)


def _side_word(lower: bool, limit: float) -> str:
    return f"at its {'minimum' if lower else 'maximum'} of {limit:.4g}"


class _Search:
    """The trial runs from one optimized lens."""

    def __init__(self, best: _State, judge: Judge, evaluations: int) -> None:
        self.best = best
        self.judge = judge
        self.focal_length = abs(number(best.optic.paraxial.f2()))
        evaluator = FiniteDiffEvaluator(best.problem)
        self.x = evaluator.read_x()
        self.r = evaluator.residuals(self.x)
        self.jacobian = evaluator.jacobian(self.x, self.r)
        self.lower, self.upper = evaluator.bounds()
        self.budget = min(_TRIAL_JACOBIANS * (self.x.size + 3), evaluations)
        control = best.copy()
        control.run(self.budget)
        self.merit = control.merit()
        self.value = judge(control.optic)
        merit = float(self.r @ self.r)
        self.drift = 1 - self.merit / merit if merit > 0 else 0.0

    # -- limits ---------------------------------------------------------------

    def _variable_limits(self) -> list[_Limit]:
        gradient = 2 * self.jacobian.T @ self.r
        room = 1e-6 * np.maximum(np.abs(self.x), 1.0)
        found = []
        for i, variable in enumerate(self.best.problem.variables):
            lower = self.x[i] <= self.lower[i] + room[i] and gradient[i] > 0
            upper = self.x[i] >= self.upper[i] - room[i] and gradient[i] < 0
            if not (lower or upper):
                continue
            name = "min_val" if lower else "max_val"
            limit = number(getattr(variable, name))
            step = _limit_step(limit, self.focal_length)
            per_unit = abs(
                number(variable.variable.scale(limit + step))
                - number(variable.variable.scale(limit))
            )
            by = -step if lower else step
            found.append(
                _Limit(
                    f"{variable_name(variable)} {_side_word(bool(lower), limit)}",
                    abs(gradient[i]) * per_unit / step,
                    step,
                    lambda p, i=i, name=name, by=by: _shift(p.variables[i], name, by),
                )
            )
        return found

    def _operand_limits(self) -> list[_Limit]:
        found = []
        for i, operand in enumerate(self.best.problem.operands):
            if operand.target is not None or operand.operand_type in _QUALITY:
                continue
            if abs(self.r[i]) == 0:
                continue
            value = number(operand.value)
            lower = operand.min_val is not None and value < operand.min_val
            name = "min_val" if lower else "max_val"
            limit = float(getattr(operand, name))
            step = _limit_step(limit, self.focal_length)
            by = -step if lower else step
            found.append(
                _Limit(
                    f"{_operand_name(operand)} {_side_word(lower, limit)}",
                    2 * abs(self.r[i]) * operand.effective_weight(),
                    step,
                    lambda p, i=i, name=name, by=by: _shift(
                        p.operands.operands[i], name, by
                    ),
                )
            )
        return found

    def _constraint_limits(self) -> list[_Limit]:
        """Hard constraints that hold with no room to spare."""
        found = []
        values = _array(self.best.problem.constraint_vector()).ravel()
        for i, row in enumerate(self.best.problem.constraints.rows):
            weight = row.operand.effective_weight()
            limit = float(row.operand.target)
            if row.kind == "equality" or values[i] < -1e-6 * weight * max(
                abs(limit), 1.0
            ):
                continue
            step = _limit_step(limit, self.focal_length)
            by = step * row.sign
            found.append(
                _Limit(
                    f"{_operand_name(row.operand)} {_side_word(row.sign < 0, limit)}",
                    math.inf,  # hard: tried first
                    step,
                    lambda p, i=i, by=by: _shift(
                        p.constraints.rows[i].operand, "target", by
                    ),
                )
            )
        return found

    def limits(self) -> tuple[tuple[Trial, ...], tuple[str, ...]]:
        """Move the limits that pull hardest; name the others."""
        limits = self._variable_limits() + self._operand_limits()
        limits += self._constraint_limits() if self.best.problem.constraints else []
        limits.sort(key=lambda limit: -limit.pull * limit.step)
        trials = []
        for limit in limits[:_TRIALS]:
            state = self.best.copy()
            limit.move(state.problem)
            trials.append(self._trial(state, limit.name, f"moved by {limit.step:.3g}"))
        trials = [t for t in trials if t is not None]
        trials.sort(key=lambda trial: -trial.gain)
        return tuple(trials), tuple(limit.name for limit in limits[_TRIALS:])

    # -- fixed parameters -----------------------------------------------------

    def free(self) -> tuple[tuple[Trial, ...], tuple[str, ...]]:
        """Free the parameters that promise most; name the others."""
        parameters = fixed_parameters(self.best.optic, self.best.problem)
        if not parameters:
            return (), ()
        promise = self._promise(parameters)
        order = np.argsort(-promise)
        chosen = [parameters[i] for i in order[:_TRIALS] if promise[i] > 0]
        trials = []
        for parameter in chosen:
            state = self.best.copy()
            first = len(state.problem.variables)
            free_parameter(state.optic, state.problem, parameter)
            start = [raw_value(v) for v in list(state.problem.variables)[first:]]
            trial = self._trial(state, parameter.name, "")
            if trial is not None:
                detail = describe_change(
                    state.optic, list(state.problem.variables)[first:], parameter, start
                )
                trials.append(replace(trial, detail=detail))
        trials.sort(key=lambda trial: -trial.gain)
        rest = [p.name for p in parameters if p not in chosen]
        return tuple(trials), tuple(rest)

    def _promise(self, parameters: list[Parameter]) -> np.ndarray:
        """Merit drop of each parameter in the linear model, the rest adapting."""
        state = self.best.copy()
        for parameter in parameters:
            free_parameter(state.optic, state.problem, parameter)
        _ray_model(state)
        r, jacobian = _linear_model(state)
        extra = jacobian[:, self.x.size :]
        room = 1e-6 * np.maximum(np.abs(self.x), 1.0)
        inside = (self.x > self.lower + room) & (self.x < self.upper - room)
        used = jacobian[:, : self.x.size][:, inside]
        damping = 1e-6 * np.trace(used.T @ used) / max(used.shape[1], 1)
        normal = used.T @ used + damping * np.eye(used.shape[1])

        def adapted(column: np.ndarray) -> np.ndarray:
            if not used.shape[1]:
                return column
            return column - used @ np.linalg.solve(normal, used.T @ column)

        r_free = adapted(r)
        drops, at = [], 0
        for parameter in parameters:
            columns = np.stack(
                [adapted(extra[:, at + k]) for k in range(len(parameter.steps))], 1
            )
            at += len(parameter.steps)
            step = np.linalg.lstsq(columns, -r_free, rcond=None)[0]
            step = np.clip(
                step, *(sign * np.array(parameter.steps) for sign in (-1, 1))
            )
            after = r_free + columns @ step
            drops.append(r_free @ r_free - after @ after)
        return np.array(drops)

    # -- trial ----------------------------------------------------------------

    def _trial(self, state: _State, name: str, detail: str) -> Trial | None:
        try:
            state.run(self.budget)
        except (ValueError, ArithmeticError):
            return None
        merit = state.merit()
        gain = 1 - merit / self.merit if self.merit > 0 else 0.0
        return Trial(name, merit, gain, self.judge(state.optic), detail)


def _ray_model(state: _State) -> bool:
    """Replace the image quality operands by the errors of single rays, in place.

    An RMS value or an MTF is far from linear in the parameters, but ray errors are
    close to it. Damped least squares and the choice of what to try both rest on
    a linear model.

    Returns:
        False if the problem has no such operand to replace.
    """
    problem = state.problem
    operands = list(problem.operands)
    quality = [op for op in operands if op.operand_type in _QUALITY]
    rows = _array(problem.residual_vector()).ravel()[: len(operands)]
    size = sum(r**2 for r, op in zip(rows, operands, strict=True) if op in quality)
    if not size > 0:
        return False
    block = problem.add_default_merit(state.optic, rings=4)
    spot = float(
        np.nansum(_array(problem.residual_vector()).ravel()[-block.size() :] ** 2)
    )
    problem.clear_residual_blocks()
    problem.operands.operands = [op for op in operands if op not in quality]
    weight = math.sqrt(size / spot) if spot > 0 else 1.0
    problem.add_default_merit(state.optic, rings=4, weight=weight)
    return True


def _linear_model(state: _State) -> tuple[np.ndarray, np.ndarray]:
    """Residuals and Jacobian of the rows that can be evaluated."""
    evaluator = FiniteDiffEvaluator(state.problem)
    x = evaluator.read_x()
    r = evaluator.residuals(x)
    jacobian = evaluator.jacobian(x, r)
    good = np.isfinite(r) & np.isfinite(jacobian).all(axis=1)
    return r[good], jacobian[good]


def _leaders(state: _State) -> list[int]:
    """The variables that lower the merit most from here, best first.

    Greedy choice in a damped linear model: each one adds most to those before it.
    """
    model = state.copy()
    _ray_model(model)
    r, jacobian = _linear_model(model)
    count = jacobian.shape[1]

    def merit(columns: list[int]) -> float:
        a = jacobian[:, columns]
        normal = a.T @ a
        normal += 1e-3 * np.diag(np.diag(normal)) + 1e-30 * np.eye(len(columns))
        after = r - a @ np.linalg.solve(normal, a.T @ r)
        return float(after @ after)

    chosen: list[int] = []
    start = now = float(r @ r)
    while len(chosen) < min(_LEADERS, count):
        options = {i: merit([*chosen, i]) for i in range(count) if i not in chosen}
        best = min(options, key=options.__getitem__)
        if now - options[best] <= _LEADER_STEP * (start - options[best]):
            break
        chosen.append(best)
        now = options[best]
    return chosen


def _idle(search: _Search) -> tuple[str, ...]:
    size = np.linalg.norm(search.r)
    names = []
    for i, variable in enumerate(search.best.problem.variables):
        raw = raw_value(variable)
        nudged = number(variable.variable.scale(raw * (1 + _NUDGE)))
        step = abs(nudged - search.x[i]) or _NUDGE
        if np.linalg.norm(search.jacobian[:, i]) * step < _NO_EFFECT * size:
            names.append(variable_name(variable))
    return tuple(names)


def explore_levers(
    optic: Optic,
    problem: OptimizationProblem,
    choose_judge: Callable[[Optic], Judge | None],
    evaluations: int | None = None,
) -> OptimizerRun:
    """Run the optimizer, then try what could get it further.

    Args:
        optic: The lens; it is not changed.
        problem: The problem on this lens; it is not changed.
        choose_judge: Called with the optimized lens. Returns what measures the
            requirement that the trials are about, or None if there is no need
            for trials.
        evaluations: Merit evaluations of the run. Default: 40 per variable.

    Returns:
        The findings.

    Raises:
        ConfigurationError: If the problem has no variables, or cannot be
            evaluated at the lens as it is.
    """
    start = _State(optic, problem).copy()
    notes = []
    variables = start.problem.variables.variables
    numeric = [v for v in variables if not isinstance(v.value, str)]
    if len(numeric) < len(variables):
        notes.append("Glass variables were held; damped least squares has no step.")
        start.problem.variables.variables = numeric
    evaluations = evaluations or _EVALUATIONS_PER_VARIABLE * max(len(numeric), 1)
    before = start.merit()
    best = start.copy()
    used = best.run(evaluations)
    after = best.merit()
    run = OptimizerRun(best.optic, before, after, used)
    leaders, share = (), 0.0
    if before - after > 0.01 * before:
        chosen = _leaders(start)
        few = start.copy()
        kept = few.problem.variables.variables
        leaders = tuple(variable_name(kept[i]) for i in chosen)
        few.problem.variables.variables = [kept[i] for i in chosen]
        if chosen:
            few.run(evaluations)
            share = (before - few.merit()) / (before - after)
    run = replace(run, leaders=leaders, leader_share=share, notes=tuple(notes))
    judge = choose_judge(best.optic)
    if judge is None:
        return run
    search = _Search(best, judge, evaluations)
    stuck, other_limits = search.limits()
    freed, untested = search.free()
    return replace(
        run,
        drift=search.drift,
        value=search.value,
        idle=_idle(search),
        stuck=stuck,
        other_limits=other_limits,
        freed=freed,
        untested=untested,
    )
