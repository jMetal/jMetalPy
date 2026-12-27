"""Environmental selection in NSGA-III."""

import numpy as np
import pytest

from jmetal.algorithm.multiobjective.nsgaiii import (
    NSGAIII,
    UniformReferenceDirectionFactory,
    get_nadir_point,
)
from jmetal.core.problem import FloatProblem
from jmetal.core.solution import FloatSolution
from jmetal.operator import NullCrossover, NullMutation
from jmetal.problem import DTLZ1, Srinivas
from jmetal.util.comparator import DominanceWithConstraintsComparator


@pytest.fixture
def algorithm() -> NSGAIII:
    """Use the three coordinate axes as reference directions."""
    return NSGAIII(
        problem=DTLZ1(number_of_variables=3),
        reference_directions=UniformReferenceDirectionFactory(n_dim=3, n_partitions=1),
        mutation=NullMutation(),
        crossover=NullCrossover(),
        rng=np.random.default_rng(42),
    )


def _evaluate(problem: FloatProblem, *variables: float) -> FloatSolution:
    """Evaluate a fixed decision vector without random initialization."""
    solution = FloatSolution(
        problem.lower_bound,
        problem.upper_bound,
        problem.number_of_objectives(),
        problem.number_of_constraints(),
    )
    solution.variables = list(variables)
    return problem.evaluate(solution)


class TestNSGAIIIReplacement:
    """Check which points define the normalization bounds for niching."""

    @pytest.mark.parametrize("axes_in_offspring", [True, False])
    def test_should_keep_points_on_the_reference_axes(
        self, algorithm: NSGAIII, axes_in_offspring: bool
    ) -> None:
        """Only the three axis points have zero perpendicular distance on this front."""
        problem = algorithm.problem
        axes = [_evaluate(problem, x, y, 0.5) for x, y in [(1, 1), (1, 0), (0, 0)]]
        interior = [
            _evaluate(problem, 0.75, 2 / 3, 0.5),
            _evaluate(problem, 0.75, 1 / 3, 0.5),
            _evaluate(problem, 0.5, 0.5, 0.5),
        ]
        parents, offspring = (interior, axes) if axes_in_offspring else (axes, interior)

        survivors = algorithm.replacement(parents, offspring)

        assert sorted(s.objectives for s in survivors) == sorted(s.objectives for s in axes)

    def test_should_exclude_fronts_beyond_the_population_cutoff(self, algorithm: NSGAIII) -> None:
        """Each parent is dominated by the offspring on the same axis."""
        coordinates = [(1, 1), (1, 0), (0, 0)]
        parents = [_evaluate(algorithm.problem, x, y, 0.0) for x, y in coordinates]
        offspring = [_evaluate(algorithm.problem, x, y, 0.5) for x, y in coordinates]

        algorithm.replacement(parents, offspring)

        np.testing.assert_array_equal(algorithm.worst_point, [0.5, 0.5, 0.5])

    def test_should_only_update_running_bounds_from_feasible_points(self) -> None:
        """An all-infeasible generation must not bias the first feasible bounds."""
        problem = Srinivas()
        algorithm = NSGAIII(
            problem=problem,
            reference_directions=UniformReferenceDirectionFactory(n_dim=2, n_partitions=2),
            mutation=NullMutation(),
            crossover=NullCrossover(),
            dominance_comparator=DominanceWithConstraintsComparator(),
            rng=np.random.default_rng(42),
        )
        # All six points violate the second constraint by the same amount.
        infeasible = [_evaluate(problem, 3 * y - 9, y) for y in (0, 0.5, 1, 1.5, 2, 2.5)]
        # Only the first two offspring are feasible. The third has a better first objective.
        offspring = [_evaluate(problem, x, y) for x, y in [(-4, 2), (2, 4), (0, 3)]]

        parents = algorithm.replacement(infeasible[:3], infeasible[3:])
        algorithm.replacement(parents, offspring)

        np.testing.assert_array_equal(algorithm.ideal_point, [11, -37])
        np.testing.assert_array_equal(algorithm.worst_point, [39, 9])
        np.testing.assert_array_equal(algorithm.extreme_points, [[39, -37], [11, 9]])


class TestNSGAIIINormalization:
    """Check the fallback when not all intercepts are finite."""

    def test_should_use_front_maxima_for_an_axis_parallel_plane(self) -> None:
        """The plane x + y = 8 has no intercept on the third axis."""
        extremes = np.array([[8.0, 0, 0], [0, 8, 0], [4, 4, 1]])
        worst = np.array([8.0, 8.0, 3.0])

        with np.errstate(divide="raise"):
            nadir = get_nadir_point(
                extreme_points=extremes,
                ideal_point=np.zeros(3),
                worst_point=worst,
                worst_of_front=extremes.max(axis=0),
                worst_of_population=worst,
            )

        np.testing.assert_array_equal(nadir, [8, 8, 1])
