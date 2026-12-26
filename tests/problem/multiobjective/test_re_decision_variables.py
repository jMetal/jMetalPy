"""Decision variables of RE23 and RE41 (Tanabe and Ishibuchi, 2020).

RE23 has two thicknesses in steps of 0.0625. All variables of RE41 are continuous. Reference
code: https://github.com/ryojitanabe/reproblems
"""

import pytest

from jmetal.core.solution import FloatSolution
from jmetal.problem.multiobjective.re import RE23, RE41


def evaluate(problem, variables):
    solution = FloatSolution(
        problem.lower_bound, problem.upper_bound, problem.number_of_objectives()
    )
    solution.variables = variables
    return problem.evaluate(solution).objectives


class TestREDecisionVariables:
    def test_should_re23_count_the_thicknesses_in_steps_of_0_0625(self):
        objectives = evaluate(RE23(), [1.0, 1.0, 10.0, 10.0])

        # 0.6224*0.0625*100 + 1.7781*0.0625*100 + 3.1661*0.0625**2*10 + 19.84*0.0625**2*10
        assert objectives[0] == pytest.approx(15.9018008)

    def test_should_re41_use_the_variables_without_rounding(self):
        problem = RE41()

        objectives = evaluate(problem, problem.lower_bound)

        # 1.98 + 4.9*0.5 + 6.67*0.45 + 6.98*0.5 + 4.01*0.5 + 1.78*0.875 + 0.00001*0.4 + 2.73*0.4
        assert objectives[0] == pytest.approx(15.576004)
        # 4.72 - 0.5*0.5 - 0.19*0.45*0.5
        assert objectives[1] == pytest.approx(4.42725)
