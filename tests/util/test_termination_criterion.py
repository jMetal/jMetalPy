import pytest

from jmetal.core.quality_indicator import FitnessValue, HyperVolume
from jmetal.core.solution import FloatSolution
from jmetal.util.termination_criterion import StoppingByQualityIndicator


def make_solution(objectives):
    solution = FloatSolution([0.0], [1.0], len(objectives))
    solution.objectives = objectives
    return solution


class TestStoppingByQualityIndicator:
    @pytest.mark.parametrize(
        "indicator, value",
        [
            (HyperVolume([2.0, 2.0]), 0.75),  # two boxes of area 0.5 share an area of 0.25
            (FitnessValue(), 1.25),  # mean of the objective values
        ],
        ids=["hypervolume", "fitness"],
    )
    def test_should_compute_the_indicator_of_a_list_of_solutions(self, indicator, value):
        criterion = StoppingByQualityIndicator(indicator, expected_value=0.5, degree=1.0)

        criterion.update(SOLUTIONS=[make_solution([1.0, 1.5]), make_solution([1.5, 1.0])])

        assert criterion.value == pytest.approx(value)

    def test_should_accept_a_tuple_of_solutions(self):
        criterion = StoppingByQualityIndicator(FitnessValue(), expected_value=0.5, degree=1.0)

        criterion.update(SOLUTIONS=(make_solution([1.0, 1.5]), make_solution([1.5, 1.0])))

        assert criterion.value == pytest.approx(1.25)

    def test_should_accept_the_solution_of_a_single_objective_algorithm(self):
        criterion = StoppingByQualityIndicator(FitnessValue(), expected_value=0.5, degree=1.0)

        criterion.update(SOLUTIONS=make_solution([0.25]))

        assert criterion.value == pytest.approx(0.25)
        assert criterion.is_met

    @pytest.mark.parametrize(
        "indicator",
        [FitnessValue(), HyperVolume([2.0, 2.0])],
        ids=["minimized", "maximized"],
    )
    def test_should_not_be_met_before_the_first_update(self, indicator):
        criterion = StoppingByQualityIndicator(indicator, expected_value=0.5, degree=1.0)

        assert not criterion.is_met
