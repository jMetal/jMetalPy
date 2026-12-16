from copy import copy
from typing import TypeVar

import numpy as np

from jmetal.core.algorithm import EvolutionaryAlgorithm, thread_rng_into_operators
from jmetal.core.operator import Mutation
from jmetal.core.problem import Problem
from jmetal.util.constraint_handling import overall_constraint_violation_degree
from jmetal.util.evaluator import Evaluator, SequentialEvaluator
from jmetal.util.generator import Generator, RandomGenerator
from jmetal.util.termination_criterion import TerminationCriterion

S = TypeVar("S")
R = TypeVar("R")

"""
.. module:: evolutionary_algorithm
   :platform: Unix, Windows
   :synopsis: Implementation of Evolutionary Algorithms.

.. moduleauthor:: Antonio J. Nebro <antonio@lcc.uma.es>, Antonio Benítez-Hidalgo <antonio.b@uma.es>
"""


class EvolutionStrategy(EvolutionaryAlgorithm[S, R]):
    def __init__(
        self,
        problem: Problem,
        mu: int,
        lambda_: int,
        elitist: bool,
        mutation: Mutation,
        termination_criterion: TerminationCriterion,
        population_generator: Generator = RandomGenerator(),
        population_evaluator: Evaluator = SequentialEvaluator(),
        rng: np.random.Generator | None = None,
    ):
        super().__init__(
            problem=problem, population_size=mu, offspring_population_size=lambda_
        )
        self.mu = mu
        self.lambda_ = lambda_
        self.elitist = elitist

        self.mutation_operator = mutation

        self.population_generator = population_generator
        self.population_evaluator = population_evaluator

        self.termination_criterion = termination_criterion
        self.observable.register(termination_criterion)

        self.rng = rng
        thread_rng_into_operators(self.rng, self.mutation_operator)

    def create_initial_solutions(self) -> list[S]:
        return [
            self.population_generator.new(self.problem, self.rng)
            for _ in range(self.population_size)
        ]

    def evaluate(self, solution_list: list[S]):
        return self.population_evaluator.evaluate(solution_list, self.problem)

    def stopping_condition_is_met(self) -> bool:
        return self.termination_criterion.is_met

    def selection(self, population: list[S]) -> list[S]:
        return population

    def reproduction(self, population: list[S]) -> list[S]:
        offspring_population = []
        children_per_parent, remainder = divmod(self.lambda_, self.mu)
        for index, solution in enumerate(population):
            child_count = children_per_parent + (index < remainder)
            for _ in range(child_count):
                new_solution = copy(solution)
                offspring_population.append(self.mutation_operator.execute(new_solution))

        return offspring_population

    def replacement(self, population: list[S], offspring_population: list[S]) -> list[S]:
        population_pool = []

        if self.elitist:
            population_pool = population
            population_pool.extend(offspring_population)
        else:
            population_pool.extend(offspring_population)

        population_pool.sort(
            key=lambda s: (-overall_constraint_violation_degree(s), s.objectives[0])
        )

        new_population = []
        for i in range(self.mu):
            new_population.append(population_pool[i])

        return new_population

    def result(self) -> R:
        return self.solutions[0]

    def get_name(self) -> str:
        if self.elitist:
            return "(mu + lambda) Evolution Strategy"
        else:
            return "(mu, lambda) Evolution Strategy"
