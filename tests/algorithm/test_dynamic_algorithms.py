"""Behavior shared by the dynamic algorithms when they solve dynamic problems."""

import numpy as np
import pytest

from jmetal.algorithm.multiobjective.gde3 import DynamicGDE3
from jmetal.algorithm.multiobjective.nsgaii import DynamicNSGAII
from jmetal.algorithm.multiobjective.smpso import DynamicSMPSO
from jmetal.core.observer import Observer
from jmetal.operator.crossover import SBXCrossover
from jmetal.operator.mutation import PolynomialMutation
from jmetal.problem.multiobjective.fda import FDA1, FDA2, FDA3, FDA4, FDA5, FDA2Mod
from jmetal.util.archive import (
    CrowdingDistanceArchive,
    CrowdingDistanceArchiveWithReferencePoint,
)
from jmetal.util.observer import PlotFrontToFileObserver, WriteFrontToFileObserver
from jmetal.util.termination_criterion import StoppingByEvaluations, StoppingByTime

POPULATION_SIZE = 20
MAX_EVALUATIONS = 200
MAX_NOTIFICATIONS = 100
COUNTER_OF_NEW_TIME = 15


class StopRun(Exception):
    """Ends the run of a dynamic algorithm, which otherwise never finishes."""


class ChangeProblemAndStop(Observer):
    """Change the problem when the first front is complete, and stop when the second one is.

    The number of notifications is limited so that a missing completion notice does not make the
    run endless.
    """

    def __init__(self, problem):
        self.problem = problem
        self.notifications = 0
        self.completed_fronts = 0
        self.last_front = []

    def update(self, *args, **kwargs):
        self.notifications += 1
        if kwargs.get("TERMINATION_CRITERIA_IS_MET"):
            self.completed_fronts += 1
            self.last_front = kwargs["SOLUTIONS"]
            if self.completed_fronts == 1:
                self.problem.update(COUNTER=COUNTER_OF_NEW_TIME)
        if self.completed_fronts == 2 or self.notifications == MAX_NOTIFICATIONS:
            raise StopRun


def dynamic_nsgaii(problem):
    return DynamicNSGAII(
        problem=problem,
        population_size=POPULATION_SIZE,
        offspring_population_size=POPULATION_SIZE,
        mutation=PolynomialMutation(1.0 / problem.number_of_variables(), 20),
        crossover=SBXCrossover(1.0, 20),
        termination_criterion=StoppingByEvaluations(MAX_EVALUATIONS),
        rng=np.random.default_rng(1),
    )


def dynamic_smpso(problem):
    return DynamicSMPSO(
        problem=problem,
        swarm_size=POPULATION_SIZE,
        mutation=PolynomialMutation(1.0 / problem.number_of_variables(), 20),
        leaders=CrowdingDistanceArchive(POPULATION_SIZE),
        termination_criterion=StoppingByEvaluations(MAX_EVALUATIONS),
        rng=np.random.default_rng(1),
    )


def dynamic_gde3(problem):
    return DynamicGDE3(
        problem=problem,
        population_size=POPULATION_SIZE,
        cr=0.5,
        f=0.5,
        termination_criterion=StoppingByEvaluations(MAX_EVALUATIONS),
        rng=np.random.default_rng(1),
    )


def start(algorithm) -> None:
    """Take the steps of run() previous to the main loop."""
    algorithm.solutions = algorithm.evaluate(algorithm.create_initial_solutions())
    algorithm.init_progress()


@pytest.mark.parametrize("build_algorithm", [dynamic_nsgaii, dynamic_smpso, dynamic_gde3])
class TestDynamicAlgorithms:
    @pytest.mark.parametrize("problem_class", [FDA1, FDA2, FDA2Mod, FDA3, FDA4, FDA5])
    def test_should_evaluate_the_next_front_with_the_changed_problem(
        self, build_algorithm, problem_class
    ):
        problem = problem_class()
        problem.update(COUNTER=0)
        algorithm = build_algorithm(problem)
        driver = ChangeProblemAndStop(problem)
        algorithm.observable.register(driver)

        with pytest.raises(StopRun):
            algorithm.run()

        assert driver.completed_fronts == 2
        for solution in driver.last_front:
            expected = problem.create_solution()
            expected.variables = list(solution.variables)
            problem.evaluate(expected)
            assert list(solution.objectives) == pytest.approx(list(expected.objectives))

    def test_should_write_and_plot_the_completed_fronts(self, build_algorithm, tmp_path):
        problem = FDA2()
        problem.update(COUNTER=0)
        algorithm = build_algorithm(problem)
        algorithm.observable.register(WriteFrontToFileObserver(str(tmp_path / "fronts")))
        algorithm.observable.register(PlotFrontToFileObserver(str(tmp_path / "plots"), step=1))
        algorithm.observable.register(ChangeProblemAndStop(problem))

        with pytest.raises(StopRun):
            algorithm.run()

        assert len(list((tmp_path / "fronts").iterdir())) == 2
        assert list((tmp_path / "plots").iterdir())

    def test_should_attend_a_change_that_happens_during_a_restart(
        self, build_algorithm, monkeypatch
    ):
        problem = FDA2()
        problem.update(COUNTER=0)
        algorithm = build_algorithm(problem)
        start(algorithm)
        restart = algorithm.restart

        def restart_while_the_problem_changes():
            restart()
            problem.update(COUNTER=2 * COUNTER_OF_NEW_TIME)

        monkeypatch.setattr(algorithm, "restart", restart_while_the_problem_changes)
        problem.update(COUNTER=COUNTER_OF_NEW_TIME)

        algorithm.update_progress()

        assert problem.the_problem_has_changed()

    def test_should_give_the_whole_time_limit_to_each_front(self, build_algorithm):
        algorithm = build_algorithm(FDA2())
        algorithm.termination_criterion = StoppingByTime(max_seconds=1000)
        algorithm.observable.register(algorithm.termination_criterion)
        start(algorithm)
        algorithm.start_computing_time = 0
        algorithm.update_progress()
        assert algorithm.termination_criterion.is_met

        algorithm.stopping_condition_is_met()
        algorithm.update_progress()

        assert not algorithm.termination_criterion.is_met


class TestDynamicSMPSO:
    def test_should_keep_the_configuration_of_the_leaders_after_a_restart(self):
        problem = FDA2()
        algorithm = dynamic_smpso(problem)
        algorithm.leaders = CrowdingDistanceArchiveWithReferencePoint(POPULATION_SIZE, [0.5, 0.5])
        start(algorithm)

        algorithm.restart()

        assert algorithm.leaders.get_reference_point() == [0.5, 0.5]
        assert algorithm.leaders.size() > 0
