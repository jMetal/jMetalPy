"""Definitions of the dynamic problems FDA2, FDA2Mod, FDA3 and FDA5.

The expected fronts follow from the definitions in Farina, Deb and Amato, IEEE Transactions on
Evolutionary Computation 8(5), 2004, https://doi.org/10.1109/TEVC.2004.831456.
FDA2 and FDA2Mod are also compared with the reference values of jMetal, whose random variables
exercise every group of variables.
"""

import csv
from math import pi, sin, sqrt
from pathlib import Path

import pytest

from jmetal.problem.multiobjective.fda import FDA1, FDA2, FDA3, FDA5, FDA2Mod

TIMES = [0.0, 0.3, 0.5, 1.0]
REFERENCE_VALUES = Path(__file__).parent / "fda2_reference_values.csv"


def read_reference_values(name: str) -> list[tuple[float, list[float], list[float]]]:
    """Read the (time, variables, objectives) rows of a problem."""
    with REFERENCE_VALUES.open() as file:
        rows = [row for row in csv.reader(file) if row[0] == name]
    return [
        (int(row[1]) / 10, [float(v) for v in row[3:-2]], [float(v) for v in row[-2:]])
        for row in rows
    ]


def evaluate_optimal_solution(problem, time: float, position: list[float]) -> list[float]:
    """Evaluate a Pareto-optimal solution: every distance variable equals G(t)."""
    problem.time = time
    distance = abs(sin(0.5 * pi * time))
    solution = problem.create_solution()
    size = problem.number_of_variables() - len(position)
    solution.variables = position + [distance] * size
    return problem.evaluate(solution).objectives


class TestFDAUpdate:
    @pytest.mark.parametrize("counter, changed", [(4, False), (5, True), (9, True)])
    def test_should_be_marked_as_changed_only_when_the_time_changes(self, counter, changed):
        problem = FDA1()
        problem.update(COUNTER=0)
        problem.clear_changed()

        problem.update(COUNTER=counter)

        assert problem.the_problem_has_changed() is changed

    def test_should_keep_a_pending_change_when_the_time_does_not_change_again(self):
        problem = FDA1()
        problem.update(COUNTER=5)

        problem.update(COUNTER=6)

        assert problem.the_problem_has_changed()


class TestFDA2:
    @pytest.mark.parametrize("time, variables, expected", read_reference_values("FDA2"))
    def test_should_match_the_reference_values_of_jmetal(self, time, variables, expected):
        problem = FDA2(len(variables))
        problem.time = time
        solution = problem.create_solution()
        solution.variables = variables

        objectives = problem.evaluate(solution).objectives

        assert list(objectives) == pytest.approx(expected)

    def test_should_raise_error_with_fewer_than_three_variables(self):
        with pytest.raises(ValueError):
            FDA2(2)


class TestFDA2Mod:
    @pytest.mark.parametrize("time, variables, expected", read_reference_values("FDA2Mod"))
    def test_should_match_the_reference_values_of_jmetal(self, time, variables, expected):
        problem = FDA2Mod(len(variables))
        problem.time = time
        solution = problem.create_solution()
        solution.variables = variables

        objectives = problem.evaluate(solution).objectives

        assert list(objectives) == pytest.approx(expected)

    @pytest.mark.parametrize("time", TIMES)
    @pytest.mark.parametrize("x", [0.2, 0.9, 1.0])
    def test_should_place_optimal_solutions_on_the_pareto_front(self, time, x):
        """The optimum has x_II = 0 and x_III = -1."""
        problem = FDA2Mod()
        problem.time = time
        solution = problem.create_solution()
        solution.variables = [x] + 15 * [0.0] + 15 * [-1.0]

        f1, f2 = problem.evaluate(solution).objectives

        assert f1 == x
        assert f2 == pytest.approx(1.0 - x ** (0.2 + 4.8 * time**2))

    def test_should_raise_error_with_fewer_than_three_variables(self):
        with pytest.raises(ValueError):
            FDA2Mod(2)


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
