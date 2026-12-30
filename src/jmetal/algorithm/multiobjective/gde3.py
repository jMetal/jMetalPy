import time
from typing import TypeVar

import numpy as np

from jmetal.core.algorithm import DynamicAlgorithm, EvolutionaryAlgorithm, thread_rng_into_operators
from jmetal.core.problem import DynamicProblem, Problem
from jmetal.core.solution import FloatSolution
from jmetal.operator.crossover import DifferentialEvolutionCrossover
from jmetal.operator.selection import (
    DifferentialEvolutionSelection,
    RankingAndCrowdingDistanceSelection,
)
from jmetal.util.comparator import Comparator, DominanceComparator
from jmetal.util.evaluator import Evaluator, SequentialEvaluator
from jmetal.util.generator import Generator, RandomGenerator
from jmetal.util.termination_criterion import StoppingByEvaluations, TerminationCriterion

S = TypeVar("S")
R = list[S]


class GDE3(EvolutionaryAlgorithm[FloatSolution, FloatSolution]):
    def __init__(
        self,
        problem: Problem,
        population_size: int,
        cr: float,
        f: float,
        termination_criterion: TerminationCriterion | None = None,
        k: float = 0.5,
        population_generator: Generator = RandomGenerator(),
        population_evaluator: Evaluator = SequentialEvaluator(),
        dominance_comparator: Comparator = DominanceComparator(),
        rng: np.random.Generator | None = None,
    ):
        if termination_criterion is None:
            termination_criterion = StoppingByEvaluations(max_evaluations=25000)

        super().__init__(
            problem=problem,
            population_size=population_size,
            offspring_population_size=population_size,
        )
        self.dominance_comparator = dominance_comparator
        self.selection_operator: DifferentialEvolutionSelection = DifferentialEvolutionSelection()
        self.crossover_operator = DifferentialEvolutionCrossover(cr, f, k, rng=rng)

        self.population_generator = population_generator
        self.population_evaluator = population_evaluator

        self.termination_criterion = termination_criterion
        self.observable.register(termination_criterion)

        self.rng = rng
        thread_rng_into_operators(self.rng, self.selection_operator, self.crossover_operator)

    def selection(self, population: list[FloatSolution]) -> list[FloatSolution]:
        mating_pool: list[FloatSolution] = []

        for i in range(self.population_size):
            self.selection_operator.set_index_to_exclude(i)
            selected_solutions = self.selection_operator.execute(self.solutions)
            mating_pool = mating_pool + selected_solutions

        return mating_pool

    def reproduction(self, mating_pool: list[S]) -> list[S]:
        offspring_population = []
        first_parent_index = 0

        for solution in self.solutions:
            self.crossover_operator.current_individual = solution
            parents = mating_pool[first_parent_index : first_parent_index + 3]
            first_parent_index += 3

            offspring_population.append(self.crossover_operator.execute(parents)[0])

        return offspring_population

    def replacement(
        self, population: list[S], offspring_population: list[FloatSolution]
    ) -> list[list[FloatSolution]]:
        tmp_list = []

        for solution1, solution2 in zip(self.solutions, offspring_population):
            result = self.dominance_comparator.compare(solution1, solution2)
            if result == -1:
                tmp_list.append(solution1)
            elif result == 1:
                tmp_list.append(solution2)
            else:
                tmp_list.append(solution1)
                tmp_list.append(solution2)

        join_population = population + offspring_population

        return RankingAndCrowdingDistanceSelection(
            self.population_size, dominance_comparator=self.dominance_comparator
        ).execute(join_population)

    def create_initial_solutions(self) -> list[FloatSolution]:
        return [
            self.population_generator.new(self.problem, self.rng)
            for _ in range(self.population_size)
        ]

    def evaluate(self, solution_list: list[FloatSolution]) -> list[FloatSolution]:
        return self.population_evaluator.evaluate(solution_list, self.problem)

    def stopping_condition_is_met(self) -> bool:
        return self.termination_criterion.is_met

    def result(self) -> list[FloatSolution]:
        return self.solutions

    def get_name(self) -> str:
        return "GDE3"


class DynamicGDE3(GDE3, DynamicAlgorithm):
    def __init__(
        self,
        problem: DynamicProblem,
        population_size: int,
        cr: float,
        f: float,
        termination_criterion: TerminationCriterion,
        k: float = 0.5,
        population_generator: Generator = RandomGenerator(),
        population_evaluator: Evaluator = SequentialEvaluator(),
        dominance_comparator: Comparator = DominanceComparator(),
        rng: np.random.Generator | None = None,
    ):
        super().__init__(
            problem,
            population_size,
            cr,
            f,
            termination_criterion,
            k,
            population_generator,
            population_evaluator,
            dominance_comparator,
            rng,
        )

        self.completed_iterations = 0

    def restart(self) -> None:
        self.solutions = self.evaluate(self.solutions)

    def update_progress(self):
        if self.problem.the_problem_has_changed():
            # Cleared first so that a change during the restart is not lost
            self.problem.clear_changed()
            self.restart()

        observable_data = self.observable_data()
        self.observable.notify_all(**observable_data)

        self.evaluations += self.offspring_population_size

    def stopping_condition_is_met(self):
        if self.termination_criterion.is_met:
            observable_data = self.observable_data()
            observable_data["TERMINATION_CRITERIA_IS_MET"] = True
            self.observable.notify_all(**observable_data)

            self.start_computing_time = time.time()
            self.restart()
            self.init_progress()

            self.completed_iterations += 1
