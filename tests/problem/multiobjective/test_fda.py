"""Pareto fronts of the dynamic problems FDA3 and FDA5.

The expected fronts follow from the definitions in Farina, Deb and Amato, IEEE Transactions on
Evolutionary Computation 8(5), 2004, https://doi.org/10.1109/TEVC.2004.831456.
"""

from math import pi, sin, sqrt

import pytest

from jmetal.problem.multiobjective.fda import FDA3, FDA5

TIMES = [0.0, 0.3, 0.5, 1.0]


def evaluate_optimal_solution(problem, time: float, position: list[float]) -> list[float]:
    """Evaluate a Pareto-optimal solution: every distance variable equals G(t)."""
    problem.time = time
    distance = abs(sin(0.5 * pi * time))
    solution = problem.create_solution()
    size = problem.number_of_variables() - len(position)
    solution.variables = position + [distance] * size
    return problem.evaluate(solution).objectives


class TestFDA3:
    @pytest.mark.parametrize("time", TIMES)
    @pytest.mark.parametrize("x", [0.2, 0.9, 1.0])
    def test_should_place_optimal_solutions_on_the_pareto_front(self, time, x):
        g = 1.0 + abs(sin(0.5 * pi * time))

        f1, f2 = evaluate_optimal_solution(FDA3(), time, [x])

        assert f1 == pytest.approx(x ** (10.0 ** (2.0 * sin(0.5 * pi * time))))
        assert f2 == pytest.approx(g * (1.0 - sqrt(f1 / g)))


class TestFDA5:
    @pytest.mark.parametrize("time", TIMES)
    @pytest.mark.parametrize("position", [[0.2, 0.7], [0.9, 0.99]])
    def test_should_place_optimal_solutions_on_a_sphere_of_radius_one_plus_g(self, time, position):
        radius = 1.0 + abs(sin(0.5 * pi * time))

        objectives = evaluate_optimal_solution(FDA5(), time, position)

        assert sqrt(sum(f * f for f in objectives)) == pytest.approx(radius)
