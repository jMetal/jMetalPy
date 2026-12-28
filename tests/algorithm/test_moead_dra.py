import numpy as np
import pytest

from jmetal.algorithm.multiobjective.moead import MOEAD_DRA
from jmetal.operator.crossover import DifferentialEvolutionCrossover
from jmetal.operator.mutation import PolynomialMutation
from jmetal.problem import ZDT1
from jmetal.util.aggregation_function import Tschebycheff
from jmetal.util.termination_criterion import StoppingByEvaluations


def _build_moead_dra(population_size, max_evaluations=1000):
    rng = np.random.default_rng(1)
    return MOEAD_DRA(
        problem=ZDT1(),
        population_size=population_size,
        mutation=PolynomialMutation(probability=0.1, distribution_index=20, rng=rng),
        crossover=DifferentialEvolutionCrossover(CR=1.0, F=0.5, rng=rng),
        aggregation_function=Tschebycheff(dimension=2),
        neighbourhood_selection_probability=0.9,
        max_number_of_replaced_solutions=2,
        neighbor_size=10,
        weight_files_path="resources/MOEAD_weights",
        termination_criterion=StoppingByEvaluations(max_evaluations=max_evaluations),
        rng=rng,
    )


class TestMOEADDRA:
    @pytest.mark.parametrize("population_size", [50, 75])
    def test_should_search_every_selected_subproblem(self, population_size):
        algorithm = _build_moead_dra(population_size)
        algorithm.solutions = algorithm.evaluate(algorithm.create_initial_solutions())
        algorithm.init_progress()
        selected = list(algorithm.order)

        searched = []
        for _ in selected:
            algorithm.step()
            searched.append(algorithm.current_subproblem)
            algorithm.update_progress()

        assert searched == selected

    def test_should_run_when_the_number_of_selected_subproblems_is_odd(self):
        algorithm = _build_moead_dra(population_size=75, max_evaluations=300)

        algorithm.run()

        assert algorithm.evaluations == 300
        assert len(algorithm.result()) == 75
