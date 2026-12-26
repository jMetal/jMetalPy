"""Constraint violation objective of RE41, RE42 and RE61.

A constraint g(x) >= 0 is violated by -g(x) when g(x) is negative (Tanabe and Ishibuchi, 2020,
https://github.com/ryojitanabe/reproblems). The expected values follow from those formulas.
"""

import pytest

from jmetal.core.solution import FloatSolution
from jmetal.problem.multiobjective.re import RE41, RE42, RE61


@pytest.mark.parametrize(
    "problem, variables, violation",
    [
        (RE41(), [1.0] * 7, 0.0395),
        (RE42(), [150.0, 20.0, 13.0, 10.0, 14.0, 0.63], 1.84506316),
        (RE61(), [0.01, 0.01, 0.01], 93789.32252),
    ],
    ids=["RE41", "RE42", "RE61"],
)
def test_should_sum_the_amounts_by_which_constraints_are_violated(problem, variables, violation):
    solution = FloatSolution(
        problem.lower_bound, problem.upper_bound, problem.number_of_objectives()
    )
    solution.variables = variables

    problem.evaluate(solution)

    assert solution.objectives[-1] == pytest.approx(violation, rel=1e-6)
