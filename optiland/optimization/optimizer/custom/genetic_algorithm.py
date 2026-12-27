"""Genetic algorithm with real-coded variables."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from scipy import optimize

import optiland.backend as be
from optiland.optimization.failure import reject_hard_constraints

from ..scipy.base import _FAILED_EVALUATION_MERIT, OptimizerGeneric

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import NDArray

    from ...problem import OptimizationProblem


@dataclass(frozen=True)
class GeneticSettings:
    """Settings of the genetic operators and of the stop criterion.

    Attributes:
        crossover_rate: The probability that two parents are mixed. Otherwise
            their children start as copies.
        crossover_eta: The distribution index of the crossover. With a larger
            value, children stay closer to their parents.
        mutation_rate: The probability that a variable of a child is changed at
            random. None gives one change per child on average.
        mutation_eta: The distribution index of the mutation. With a larger
            value, the changes are smaller.
        elite: The number of best designs that go on unchanged.
        tol: The best merit must improve by more than this fraction of itself,
            or the generation counts as stalled.
        stall_generations: The search stops after this many stalled
            generations in a row.
    """

    crossover_rate: float = 0.9
    crossover_eta: float = 10.0
    mutation_rate: float | None = None
    mutation_eta: float = 20.0
    elite: int = 2
    tol: float = 1e-6
    stall_generations: int = 40

    def __post_init__(self) -> None:
        for name in ("crossover_rate", "mutation_rate"):
            value = getattr(self, name)
            if value is not None and not 0 <= value <= 1:
                raise ValueError(f"{name} must be between 0 and 1, got {value}.")
        for name in ("crossover_eta", "mutation_eta", "elite", "tol"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must not be negative.")
        if self.stall_generations < 1:
            raise ValueError("stall_generations must be at least 1.")


def _crossover(
    parents: NDArray, mates: NDArray, settings: GeneticSettings, rng
) -> NDArray:
    """Mix pairs of designs with simulated binary crossover.

    The two possible children of a pair lie on the line through the parents, at
    equal distances from their mean. This function returns one of them.

    Args:
        parents: The first design of each pair, one per row.
        mates: The second design of each pair.
        settings: The settings.
        rng: The random generator.

    Returns:
        One child per pair.
    """
    u = rng.random(parents.shape)
    exponent = 1 / (settings.crossover_eta + 1)
    spread = np.where(u <= 0.5, 2 * u, 1 / (2 * (1 - u))) ** exponent
    side = rng.choice([-1.0, 1.0], size=parents.shape)
    children = 0.5 * (parents + mates + side * spread * (parents - mates))
    # Each variable is mixed with a probability of one half.
    mixed = rng.random((len(parents), 1)) < settings.crossover_rate
    mixed = mixed & (rng.random(parents.shape) < 0.5)
    return np.where(mixed, children, parents)


def _mutate(designs: NDArray, span: NDArray, settings: GeneticSettings, rng) -> NDArray:
    """Change some variables with polynomial mutation.

    Args:
        designs: The designs, one per row.
        span: The width of the range of each variable.
        settings: The settings.
        rng: The random generator.

    Returns:
        The changed designs. They can lie outside the bounds.
    """
    u = rng.random(designs.shape)
    exponent = 1 / (settings.mutation_eta + 1)
    step = np.where(u < 0.5, (2 * u) ** exponent - 1, 1 - (2 * (1 - u)) ** exponent)
    rate = settings.mutation_rate
    if rate is None:
        rate = 1 / designs.shape[1]
    return designs + np.where(rng.random(designs.shape) < rate, step * span, 0.0)


def _reflect(designs: NDArray, lower: NDArray, upper: NDArray) -> NDArray:
    """Bring designs back into the bounds.

    A value that is outside goes as far inside, so designs do not pile up on a
    bound.
    """
    designs = np.where(designs < lower, 2 * lower - designs, designs)
    designs = np.where(designs > upper, 2 * upper - designs, designs)
    return np.clip(designs, lower, upper)


class GeneticAlgorithm(OptimizerGeneric):
    """Genetic algorithm, a global search without derivatives.

    A population of designs evolves over generations. Two tournaments of two
    designs each choose the parents of a child. Simulated binary crossover
    (Deb and Agrawal, Complex Systems 9, 115, 1995) mixes the parents, and
    polynomial mutation changes some of the variables of the child. The best
    designs go on unchanged, so the best merit never gets worse.

    The current design is a member of the first population. All variables need
    finite bounds. The search finds a good region, but converges slowly inside
    it: continue with :func:`~optiland.optimization.minimize` from its result.

    Args:
        problem: The optimization problem.
        settings: The settings of the genetic operators. Defaults to
            ``GeneticSettings()``.
    """

    def __init__(
        self, problem: OptimizationProblem, settings: GeneticSettings | None = None
    ) -> None:
        super().__init__(problem)
        self.settings = GeneticSettings() if settings is None else settings

    def _bounds(self) -> tuple[NDArray, NDArray]:
        """Return the lower and upper bounds of the variables."""
        message = "GeneticAlgorithm requires finite bounds on all variables."
        bounds = [var.bounds for var in self.problem.variables]
        if any(b is None or len(b) != 2 or None in b for b in bounds):
            raise ValueError(message)
        lower, upper = np.array(bounds, dtype=float).T
        if not np.all(np.isfinite(lower) & np.isfinite(upper)):
            raise ValueError(message)
        if np.any(upper < lower):
            raise ValueError("Each variable bound must satisfy lower <= upper.")
        return lower, upper

    def optimize(
        self,
        maxiter: int = 200,
        population_size: int | None = None,
        seed: int | None = None,
        disp: bool = True,
        callback: Callable[[], object] | None = None,
    ) -> optimize.OptimizeResult:
        """Run the genetic algorithm and set the variables to the best design.

        Args:
            maxiter: The maximum number of generations. Defaults to 200.
            population_size: The number of designs in a generation. Defaults to
                ten times the number of variables, and at least 20.
            seed: The seed of the random generator, for repeatable runs.
            disp: Whether to print the progress. Defaults to True.
            callback: Called without arguments after each generation.

        Returns:
            The result: ``x``, ``fun``, ``nit``, ``nfev``, ``success``,
            ``message`` and ``population_size``. ``success`` means that the
            search stalled before ``maxiter``, which is not a proof that the
            minimum is the global one.

        Raises:
            ValueError: If a variable has no finite bounds, or if the population
                is not larger than the elite.
        """
        reject_hard_constraints(self.problem, type(self).__name__)
        settings = self.settings
        lower, upper = self._bounds()
        size = population_size or max(20, 10 * len(lower))
        if size < max(2, settings.elite + 1):
            raise ValueError("population_size must be at least 2 and exceed elite.")
        start = [var.value for var in self.problem.variables]
        self._x.append(start)

        rng = np.random.default_rng(seed)
        population = rng.uniform(lower, upper, size=(size, len(lower)))
        population[0] = np.clip(np.asarray(be.to_numpy(start), float), lower, upper)
        merit = self._merits(population)
        n_evaluations = size
        stalled = generation = 0
        while generation < maxiter and stalled < settings.stall_generations:
            generation += 1
            order = np.argsort(merit, kind="stable")
            elite = order[: settings.elite]
            children = self._children(population, merit, size - len(elite), rng)
            children = _reflect(children, lower, upper)
            best = merit[order[0]]
            population = np.concatenate([population[elite], children])
            merit = np.concatenate([merit[elite], self._merits(children)])
            n_evaluations += len(children)
            improved = best - merit.min() > settings.tol * abs(best)
            stalled = 0 if improved else stalled + 1
            if disp:
                print(f"Generation {generation:4d} | best merit = {merit.min():.12g}")
            if callback is not None:
                callback()

        winner = int(np.argmin(merit))
        for value, var in zip(population[winner], self.problem.variables, strict=True):
            var.update(value)
        self.problem.update_optics()

        success = stalled >= settings.stall_generations
        message = "Maximum number of generations reached."
        if success:
            message = f"The best merit stalled for {stalled} generations."
        if merit[winner] == _FAILED_EVALUATION_MERIT:
            success = False
            message = "No valid merit evaluation: every design failed. " + message
        return optimize.OptimizeResult(
            x=population[winner].copy(),
            fun=float(merit[winner]),
            nit=generation,
            nfev=n_evaluations,
            success=success,
            message=message,
            population_size=size,
        )

    def _merits(self, designs: NDArray) -> NDArray:
        """Return the merit of each design."""
        return np.array([float(self._fun(design)) for design in designs])

    def _children(
        self, population: NDArray, merit: NDArray, count: int, rng
    ) -> NDArray:
        """Select parents by tournament, mix them and mutate the children."""
        rivals = rng.integers(len(population), size=(2, 2, count))
        first_wins = merit[rivals[0]] <= merit[rivals[1]]
        parents, mates = population[np.where(first_wins, rivals[0], rivals[1])]
        children = _crossover(parents, mates, self.settings, rng)
        # The population spans the bounds at the start, so the bounds set the scale.
        lower, upper = self._bounds()
        return _mutate(children, upper - lower, self.settings, rng)
