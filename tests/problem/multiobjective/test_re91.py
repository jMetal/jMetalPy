"""Regression tests for rng support in RE91.

evaluate() draws its own random variables (x7-x10) from a private random.Random()
instance; without an injected rng, that instance is independent of the global
`random` module, so evaluate() was never reproducible via `random.seed()` either
way. Passing rng= at construction makes it reproducible.
"""

import random

import numpy as np

from jmetal.problem.multiobjective.re import RE91


class TestRE91:
    def test_rng_produces_deterministic_objectives_for_a_fixed_seed(self):
        problem_a = RE91(rng=np.random.default_rng(42))
        problem_b = RE91(rng=np.random.default_rng(42))

        random.seed(7)
        solution_a = problem_a.create_solution()
        random.seed(7)
        solution_b = problem_b.create_solution()

        problem_a.evaluate(solution_a)
        problem_b.evaluate(solution_b)

        assert solution_a.objectives == solution_b.objectives

    def test_a_different_seed_gives_different_objectives(self):
        problem_a = RE91(rng=np.random.default_rng(42))
        problem_b = RE91(rng=np.random.default_rng(99))

        random.seed(7)
        solution_a = problem_a.create_solution()
        random.seed(7)
        solution_b = problem_b.create_solution()

        problem_a.evaluate(solution_a)
        problem_b.evaluate(solution_b)

        assert solution_a.objectives != solution_b.objectives

    def test_without_rng_still_produces_a_valid_solution(self):
        problem = RE91()

        solution = problem.create_solution()
        problem.evaluate(solution)

        assert len(solution.objectives) == 9

    def test_should_have_the_published_upper_bounds(self):
        # RE9-7-1 in the supplementary file of Tanabe and Ishibuchi (2020)
        assert RE91().upper_bound[:7] == [1.5, 1.35, 1.5, 1.5, 2.625, 1.2, 1.2]

    def test_should_create_solution_initialize_the_random_variables_to_zero(self):
        problem = RE91()

        solution = problem.create_solution()

        assert solution.variables[7:] == [0.0, 0.0, 0.0, 0.0]
        assert all(
            lower <= value <= upper
            for value, lower, upper in zip(
                solution.variables[:7], problem.lower_bound[:7], problem.upper_bound[:7]
            )
        )

    def test_should_create_solution_with_rng_be_reproducible(self):
        problem = RE91()

        solution_a = problem.create_solution(np.random.default_rng(3))
        solution_b = problem.create_solution(np.random.default_rng(3))

        assert solution_a.variables == solution_b.variables
        assert solution_a.variables[7:] == [0.0, 0.0, 0.0, 0.0]
