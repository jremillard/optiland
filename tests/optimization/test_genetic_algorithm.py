"""Tests of the genetic algorithm on functions and a lens with known minima."""

from __future__ import annotations

import numpy as np
import pytest

import optiland.backend as be
from optiland.materials import IdealMaterial
from optiland.optic import Optic
from optiland.optimization import (
    GeneticAlgorithm,
    GeneticSettings,
    OptimizationProblem,
)
from optiland.optimization.optimizer.custom.genetic_algorithm import (
    _crossover,
    _mutate,
    _reflect,
)


class _Variable:
    def __init__(self, value, bounds):
        self.value, self.bounds = value, bounds

    def update(self, value):
        self.value = value


class _Problem:
    """A merit function of plain numbers in the place of an optical problem."""

    initial_value = 0.0

    def __init__(self, function, variables):
        self.function, self.variables = function, variables

    def update_optics(self):
        pass

    def sum_squared(self):
        x = np.array([float(be.to_numpy(v.value)) for v in self.variables])
        return be.array(self.function(x))


def _rastrigin(x):
    """About 11^n local minima. The global one is 0 at x = 0.7."""
    x = x - 0.7
    return np.sum(x**2 - 10 * np.cos(2 * np.pi * x) + 10)


def _rastrigin_problem(n=4):
    return _Problem(_rastrigin, [_Variable(4.0, (-5.0, 5.0)) for _ in range(n)])


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_finds_the_global_minimum_among_many(set_test_backend, seed):
    problem = _rastrigin_problem()
    result = GeneticAlgorithm(problem).optimize(maxiter=250, seed=seed, disp=False)
    # The nearest other minimum has a merit of about 1.
    assert result.fun < 0.05
    np.testing.assert_allclose(result.x, 0.7, atol=0.02)
    np.testing.assert_allclose([float(v.value) for v in problem.variables], result.x)
    assert result.nfev == 40 + 38 * result.nit


def test_the_best_merit_never_gets_worse_and_starts_at_the_design(set_test_backend):
    problem = _rastrigin_problem()
    start = float(be.to_numpy(problem.sum_squared()))
    merits, optimizer = [], GeneticAlgorithm(problem)
    evaluate = optimizer._merits

    def record(designs):
        values = evaluate(designs)
        merits.append(values.min())
        return values

    optimizer._merits = record
    result = optimizer.optimize(maxiter=1, seed=0, disp=False)
    assert merits[0] <= start
    assert result.fun == min(merits)


def test_same_seed_same_result(set_test_backend):
    first, second = (
        GeneticAlgorithm(_rastrigin_problem(2)).optimize(maxiter=10, seed=5, disp=False)
        for _ in range(2)
    )
    np.testing.assert_array_equal(first.x, second.x)


def test_bounds_hold_and_a_minimum_at_a_bound_is_found(set_test_backend):
    seen = []

    def plane(x):
        seen.append(x)
        return 10 + x[0] - x[1]

    fixed = _Variable(2.0, (2.0, 2.0))
    problem = _Problem(plane, [_Variable(0.0, (-1, 3)), _Variable(0, (-1, 3)), fixed])
    result = GeneticAlgorithm(problem).optimize(maxiter=80, seed=0, disp=False)
    seen = np.array(seen)
    assert seen[:, :2].min() >= -1
    assert seen[:, :2].max() <= 3
    assert np.all(seen[:, 2] == 2)
    np.testing.assert_allclose(result.x, [-1, 3, 2], atol=0.01)


def test_crossover_keeps_the_mean_and_mutation_has_no_drift():
    rng = np.random.default_rng(0)
    settings = GeneticSettings(crossover_rate=1.0, mutation_rate=1.0)
    parents, mates = np.full((200_000, 1), 1.0), np.full((200_000, 1), 3.0)
    children = _crossover(parents, mates, settings, rng)
    # Half of the children are copies of the first parent, half have the mean 2.
    assert children.mean() == pytest.approx(1.5, abs=0.01)
    mutated = _mutate(parents, np.array([10.0]), settings, rng)
    assert mutated.mean() == pytest.approx(1, abs=0.01)
    assert np.all(np.abs(mutated - 1) <= 10)
    copies = _crossover(parents, mates, GeneticSettings(crossover_rate=0.0), rng)
    np.testing.assert_array_equal(copies, parents)


def test_reflection_at_the_bounds():
    designs = np.array([[-1.5, 0.5, 1.2, 9.0]])
    # -1.5 passes the upper bound after the first reflection, and turns again.
    expected = [[0.5, 0.5, 0.8, 0.0]]
    np.testing.assert_allclose(_reflect(designs, np.zeros(4), np.ones(4)), expected)


def test_finds_the_best_form_of_a_singlet(set_test_backend):
    """The minimum spherical aberration of a thin lens has a known bending.

    For an object at infinity, the shape factor (r2 + r1) / (r2 - r1) is
    2 (n^2 - 1) / (n + 2) (Jenkins and White, Fundamentals of Optics).
    """
    n, focal_length = 1.5, 100.0
    lens = Optic()
    lens.surfaces.add(index=0, thickness=be.inf)
    lens.surfaces.add(
        index=1,
        radius=90,
        thickness=1e-3,
        material=IdealMaterial(n=n),
        is_stop=True,
    )
    lens.surfaces.add(index=2, radius=-120, thickness=focal_length)
    lens.surfaces.add(index=3)
    lens.set_aperture("EPD", 10)
    lens.fields.set_type("angle")
    lens.fields.add(y=0)
    lens.wavelengths.add(0.55, is_primary=True)
    problem = OptimizationProblem()
    problem.add_operand("f2", focal_length, weight=1, input_data={"optic": lens})
    problem.add_operand("TSC_sum", 0, weight=100, input_data={"optic": lens})
    problem.add_variable(lens, "radius", surface_number=1, min_val=30, max_val=200)
    problem.add_variable(lens, "radius", surface_number=2, min_val=-900, max_val=-60)
    GeneticAlgorithm(problem).optimize(maxiter=60, seed=1, disp=False)

    r1, r2 = (float(be.to_numpy(lens.surfaces[i].geometry.radius)) for i in (1, 2))
    assert float(be.to_numpy(lens.paraxial.f2())) == pytest.approx(100, abs=0.5)
    shape = (r2 + r1) / (r2 - r1)
    assert shape == pytest.approx(2 * (n**2 - 1) / (n + 2), abs=0.05)


def test_undo_returns_to_the_start(set_test_backend):
    problem = _rastrigin_problem(2)
    optimizer = GeneticAlgorithm(problem)
    optimizer.optimize(maxiter=5, seed=0, disp=False)
    optimizer.undo()
    assert [float(v.value) for v in problem.variables] == [4.0, 4.0]


def test_failed_designs_are_not_a_success(set_test_backend, capsys):
    problem = _Problem(lambda x: np.nan, [_Variable(0.5, (0, 1))])
    calls = []
    result = GeneticAlgorithm(problem, GeneticSettings(stall_generations=2)).optimize(
        callback=lambda: calls.append(1)
    )
    assert not result.success
    assert "every design failed" in result.message
    assert len(calls) == result.nit == 2
    assert "Generation    1" in capsys.readouterr().out


@pytest.mark.parametrize("bounds", [None, (None, 1.0), (0.0, np.inf), (1.0, 0.0)])
def test_rejects_bad_bounds(set_test_backend, bounds):
    problem = _Problem(np.sum, [_Variable(0.5, bounds)])
    with pytest.raises(ValueError, match="bound"):
        GeneticAlgorithm(problem).optimize()


def test_rejects_bad_settings(set_test_backend):
    with pytest.raises(ValueError, match="between 0 and 1"):
        GeneticSettings(crossover_rate=1.5)
    with pytest.raises(ValueError, match="must not be negative"):
        GeneticSettings(elite=-1)
    with pytest.raises(ValueError, match="at least 1"):
        GeneticSettings(stall_generations=0)
    with pytest.raises(ValueError, match="population_size"):
        GeneticAlgorithm(_rastrigin_problem()).optimize(population_size=2)
