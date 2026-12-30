"""Reuse of a bounded archive after removing its solutions."""

import pytest

from jmetal.core.solution import FloatSolution
from jmetal.util.archive import (
    CrowdingDistanceArchive,
    CrowdingDistanceArchiveWithReferencePoint,
    DistanceBasedArchive,
)
from jmetal.util.comparator import DominanceComparator


def solution_with(objectives: list[float]) -> FloatSolution:
    solution = FloatSolution([0.0], [1.0], len(objectives))
    solution.objectives = objectives
    return solution


class TestBoundedArchiveClear:
    @pytest.mark.parametrize(
        "archive",
        [
            CrowdingDistanceArchive(2),
            CrowdingDistanceArchiveWithReferencePoint(2, [0.0, 0.0]),
            DistanceBasedArchive(2),
        ],
        ids=lambda archive: archive.get_name(),
    )
    def test_should_accept_solutions_dominated_by_the_removed_ones(self, archive):
        archive.add(solution_with([1.0, 1.0]))
        previous_solutions = archive.solution_list

        archive.clear()
        for objectives in ([2.0, 5.0], [3.0, 4.0], [5.0, 2.0]):
            archive.add(solution_with(objectives))

        assert archive.size() == 2
        assert [list(s.objectives) for s in previous_solutions] == [[1.0, 1.0]]

    def test_should_keep_the_dominance_comparator(self):
        comparator = DominanceComparator()
        archive = CrowdingDistanceArchive(2, dominance_comparator=comparator)

        archive.clear()

        assert archive.non_dominated_solution_archive.comparator is comparator
