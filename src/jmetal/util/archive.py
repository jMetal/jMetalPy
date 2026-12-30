import copy
import logging
import random
import threading
import warnings
from abc import ABC, abstractmethod
from threading import Lock
from typing import Generic, TypeVar

import moocore
import numpy as np

from jmetal.util.comparator import Comparator, DominanceComparator, SolutionAttributeComparator
from jmetal.util.density_estimator import CrowdingDistanceDensityEstimator, DensityEstimator
from jmetal.util.distance import DistanceCalculator, DistanceMetric

S = TypeVar("S")

"""
.. module:: archive
   :platform: Unix, Windows
   :synopsis: Archive implementation.

.. moduleauthor:: Antonio J. Nebro <antonio@lcc.uma.es>
"""


class Archive(Generic[S], ABC):
    def __init__(self):
        self.solution_list: list[S] = []

    @abstractmethod
    def add(self, solution: S) -> bool:
        pass

    def add_batch(self, solutions: list[S]) -> None:
        """Add many solutions at once.

        The default implementation just calls `add()` once per solution; it exists
        so callers that have a whole batch on hand (e.g. an `Evaluation` component
        adding a generation's worth of evaluated solutions) have one method to call
        regardless of archive type. Subclasses where checking the whole batch at
        once is meaningfully faster than one insertion at a time (see
        `NonDominatedSolutionsArchive`) should override it.

        Args:
            solutions: The solutions to add.
        """
        for solution in solutions:
            self.add(solution)

    def get(self, index: int) -> S:
        return self.solution_list[index]

    def size(self) -> int:
        return len(self.solution_list)

    def get_name(self) -> str:
        return self.__class__.__name__


class BoundedArchive(Archive[S]):
    def __init__(
        self,
        maximum_size: int,
        comparator: Comparator[S] = None,
        density_estimator: DensityEstimator = None,
        dominance_comparator: Comparator[S] = DominanceComparator(),
    ):
        super().__init__()
        self.maximum_size = maximum_size
        self.comparator = comparator
        self.density_estimator = density_estimator
        self.non_dominated_solution_archive: NonDominatedSolutionsArchive[S] = (
            NonDominatedSolutionsArchive(dominance_comparator=dominance_comparator)
        )
        self.solution_list = self.non_dominated_solution_archive.solution_list

    def clear(self) -> None:
        """Remove all the solutions, keeping the configuration of the archive.

        The list of solutions is replaced instead of emptied, so a list obtained before the call
        does not change.
        """
        self.non_dominated_solution_archive.solution_list = []
        self.solution_list = self.non_dominated_solution_archive.solution_list

    def compute_density_estimator(self):
        self.density_estimator.compute_density_estimator(self.solution_list)

    def add(self, solution: S) -> bool:
        success = self.non_dominated_solution_archive.add(solution)

        if success:
            if self.size() > self.maximum_size:
                self.compute_density_estimator()
                worst_solution, index_to_remove = self.__find_worst_solution(self.solution_list)
                self.solution_list.pop(index_to_remove)

        return success

    def __find_worst_solution(self, solution_list: list[S]) -> S:
        if solution_list is None:
            raise Exception("The solution list is None")
        elif len(solution_list) == 0:
            raise Exception("The solution list is empty")

        worst_solution = solution_list[0]
        index_to_remove = 0

        for solution_index, solution in enumerate(solution_list[1:]):
            if self.comparator.compare(worst_solution, solution) < 0:
                worst_solution = solution
                index_to_remove = solution_index + 1

        return worst_solution, index_to_remove


class NonDominatedSolutionsArchive(Archive[S]):
    """
    Archive that maintains only non-dominated solutions using Pareto dominance.

    This implementation efficiently manages a collection of solutions by:
    - Adding new non-dominated solutions
    - Removing solutions dominated by new ones
    - Preventing duplicate solutions based on objectives

    Time Complexity: O(n) per insertion, where n is archive size
    Space Complexity: O(n) for storing solutions
    """

    def __init__(
        self,
        dominance_comparator: Comparator = DominanceComparator(),
        objective_tolerance: float = 1e-10,
    ):
        """
        Initialize the non-dominated solutions archive.

        Args:
            dominance_comparator: Comparator to determine dominance relationships
            objective_tolerance: Tolerance for comparing floating-point objectives
        """
        super().__init__()
        self.comparator = dominance_comparator
        self.objective_tolerance = objective_tolerance

    def _objectives_equal(self, solution1: S, solution2: S) -> bool:
        """
        Check if two solutions have equal objectives within tolerance.

        Args:
            solution1: First solution to compare
            solution2: Second solution to compare

        Returns:
            True if objectives are equal within tolerance, False otherwise
        """
        if len(solution1.objectives) != len(solution2.objectives):
            return False

        for obj1, obj2 in zip(solution1.objectives, solution2.objectives):
            if abs(obj1 - obj2) > self.objective_tolerance:
                return False
        return True

    def add(self, solution: S) -> bool:
        """
        Add a solution to the archive if it's non-dominated and not duplicate.

        This method efficiently handles the archive by:
        1. Checking if the new solution is dominated by existing ones
        2. Removing existing solutions dominated by the new one
        3. Preventing addition of duplicate solutions

        Args:
            solution: Solution to add to the archive

        Returns:
            True if solution was added, False if rejected (dominated or duplicate)

        Time Complexity: O(n) where n is the number of solutions in archive
        """
        # Handle empty archive case
        if not self.solution_list:
            self.solution_list.append(solution)
            return True

        # Check dominance against all existing solutions
        remaining_solutions = []

        for current_solution in self.solution_list:
            dominance_flag = self.comparator.compare(solution, current_solution)

            if dominance_flag == 1:
                # New solution is dominated by current -> reject immediately
                return False
            elif dominance_flag == 0:
                # No dominance relationship -> check for duplicates
                if self._objectives_equal(solution, current_solution):
                    # Duplicate found -> reject
                    return False
                # Keep the current solution as it's not dominated
                remaining_solutions.append(current_solution)
            # dominance_flag == -1: current solution is dominated -> don't add to remaining

        # Update archive with non-dominated solutions and add new one
        # IMPORTANT: Modify list in-place to maintain references from BoundedArchive
        self.solution_list.clear()
        self.solution_list.extend(remaining_solutions)
        self.solution_list.append(solution)
        return True

    def add_batch(self, solutions: list[S]) -> None:
        """Add many solutions at once, filtering the combined set in a single pass.

        `add()` is O(n) per call (checks the new solution against every existing
        one), so adding a batch of k solutions one at a time costs O(k * n) --
        the pattern `SequentialEvaluationWithArchive` used to follow, calling
        `add()` once per evaluated solution even though a whole generation's worth
        was available at once. This instead combines the archive's current
        contents with the batch and filters the result with
        `moocore.is_nondominated` in one C-backed call, which is much faster than
        even a single Python-level `add()` call once the archive has more than a
        handful of solutions. Only meaningful when using the default
        `DominanceComparator`, matching `add()`'s own accelerated path elsewhere in
        this module; a custom comparator falls back to the base class's
        one-at-a-time loop, since `moocore.is_nondominated` only knows Pareto
        dominance.

        Args:
            solutions: The solutions to add.
        """
        if not solutions:
            return

        # Exact type check: subclasses such as GDominanceComparator change the
        # dominance relation, which moocore.is_nondominated does not know about.
        if type(self.comparator) is not DominanceComparator:
            super().add_batch(solutions)
            return

        combined = self.solution_list + list(solutions)
        objectives = np.array([solution.objectives for solution in combined], dtype=float)
        keep = moocore.is_nondominated(objectives, keep_weakly=True)
        kept_indices = self._drop_near_duplicates(objectives, np.flatnonzero(keep))

        # IMPORTANT: Modify list in-place to maintain references from BoundedArchive
        self.solution_list.clear()
        self.solution_list.extend(combined[index] for index in kept_indices)

    def _drop_near_duplicates(self, objectives: np.ndarray, candidates: np.ndarray) -> np.ndarray:
        """Drop candidates within `objective_tolerance` of an earlier kept candidate.

        Gives the same result as checking each candidate, in index order, against
        every candidate kept so far (what repeated `add()` calls do), so solutions
        already in the archive win over new ones. That check is quadratic, so it
        only runs inside the small groups of candidates that can possibly be
        near-duplicates of each other.

        Args:
            objectives: Objective matrix, one row per solution.
            candidates: Ascending row indices of the solutions to filter.

        Returns:
            Ascending row indices of the kept solutions.
        """
        # Exact duplicates first: np.unique reports the first (lowest-index) occurrence.
        _, first_occurrences = np.unique(objectives[candidates], axis=0, return_index=True)
        candidates = candidates[np.sort(first_occurrences)]
        if len(candidates) < 2 or self.objective_tolerance <= 0:
            return candidates

        # Two rows within tolerance on every objective have projections within
        # `threshold`, so after sorting by projection any such pair falls inside one
        # run of consecutive gaps <= threshold. Generic (non-uniform) weights keep
        # distinct points off the same projection, e.g. on linear fronts.
        rows = objectives[candidates]
        weights = 1.0 + np.sqrt(np.arange(2, rows.shape[1] + 2)) % 1.0
        projection = rows @ weights
        # Slack for rounding in the dot product so the filter never misses a pair.
        largest_magnitude = float((np.abs(rows) @ weights).max())
        rounding_slack = 4 * rows.shape[1] * np.finfo(float).eps * largest_magnitude
        threshold = self.objective_tolerance * weights.sum() + rounding_slack

        order = np.argsort(projection, kind="stable")
        close_to_next = np.diff(projection[order]) <= threshold
        if not close_to_next.any():
            return candidates

        dropped = np.zeros(len(candidates), dtype=bool)
        # A run of True in close_to_next[start:end] spans sorted positions start..end.
        edges = np.diff(np.concatenate(([0], close_to_next.astype(int), [0])))
        run_starts = np.flatnonzero(edges == 1)
        run_ends = np.flatnonzero(edges == -1)
        for start, end in zip(run_starts, run_ends, strict=True):
            self._mark_near_duplicates(rows, np.sort(order[start : end + 1]), dropped)

        return candidates[~dropped]

    def _mark_near_duplicates(
        self, rows: np.ndarray, group: np.ndarray, dropped: np.ndarray
    ) -> None:
        """Mark, in index order, group members within tolerance of an earlier kept one."""
        kept: list[int] = []
        for position in group:
            if kept and np.any(
                np.all(np.abs(rows[kept] - rows[position]) <= self.objective_tolerance, axis=1)
            ):
                dropped[position] = True
            else:
                kept.append(int(position))


class VectorizedNonDominatedSolutionsArchive(NonDominatedSolutionsArchive[S]):
    """Faster `NonDominatedSolutionsArchive` for the default Pareto dominance.

    It has the same contract as its base class (only mutually non-dominated
    solutions, no duplicates within `objective_tolerance`) but keeps a NumPy copy
    of the objectives so dominance and duplicate checks run vectorized. For two
    objectives it also keeps `solution_list` sorted by the first objective, which
    makes insertion a binary search. The base class's `add` is used whenever the
    fast path does not apply: a custom comparator or mismatching dimensions.

    It accepts and rejects exactly the same solutions as the base class. The only
    difference callers must not rely on is the order of `solution_list`: sorted by
    the first objective when there are two objectives, insertion order otherwise.

    Small archives use the base implementation because the fixed cost of NumPy
    array operations outweighs vectorization until the archive grows larger.
    """

    _MIN_VECTORIZED_SIZE = 128
    _MIN_VECTORIZED_SIZE_2D = 32

    def __init__(
        self,
        dominance_comparator: Comparator = DominanceComparator(),
        objective_tolerance: float = 1e-10,
    ):
        super().__init__(dominance_comparator, objective_tolerance)
        # NumPy copy of the objectives; kept in sync with solution_list
        self._objectives: np.ndarray | None = None

    def _rebuild_objectives(self) -> None:
        if not self.solution_list:
            self._objectives = None
        else:
            self._objectives = np.asarray([s.objectives for s in self.solution_list], dtype=float)

    def _prepare_fast_path(self) -> None:
        if not self.solution_list:
            self._objectives = None
            return

        number_of_objectives = len(self.solution_list[0].objectives)
        minimum_size = (
            self._MIN_VECTORIZED_SIZE_2D if number_of_objectives == 2 else self._MIN_VECTORIZED_SIZE
        )
        if len(self.solution_list) <= minimum_size:
            self._objectives = None
            return

        dimensions = {len(solution.objectives) for solution in self.solution_list}
        if len(dimensions) != 1:
            self._objectives = None
            return

        if dimensions == {2}:
            self.solution_list.sort(key=lambda solution: tuple(solution.objectives))
        self._rebuild_objectives()

    def _sync_objectives(self) -> None:
        """Rebuild the cache if `solution_list` was modified from outside this class."""
        cached_size = 0 if self._objectives is None else self._objectives.shape[0]
        if cached_size != len(self.solution_list):
            self._prepare_fast_path()

    def _add_with_base_class(self, solution: S) -> bool:
        added = super().add(solution)
        self._objectives = None
        return added

    def add(self, solution: S) -> bool:
        # Exact type check: see NonDominatedSolutionsArchive.add_batch
        if type(self.comparator) is not DominanceComparator:
            return self._add_with_base_class(solution)

        self._sync_objectives()
        if self._objectives is None:
            added = super().add(solution)
            if added and len(solution.objectives) == 2:
                self.solution_list.sort(key=lambda item: tuple(item.objectives))
            self._prepare_fast_path()
            return added

        new_obj = np.asarray(solution.objectives, dtype=float)

        if self._objectives.shape[1] != new_obj.shape[0]:
            return self._add_with_base_class(solution)
        if new_obj.shape[0] == 2:
            return self._add_two_objective(solution)
        return self._add_vectorized(solution, new_obj)

    def add_batch(self, solutions: list[S]) -> None:
        super().add_batch(solutions)
        # Exact type check: see NonDominatedSolutionsArchive.add_batch
        if type(self.comparator) is DominanceComparator:
            self._prepare_fast_path()
        else:
            self._objectives = None

    def _add_vectorized(self, solution: S, new_obj: np.ndarray) -> bool:
        existing = self._objectives  # shape (n, m)

        existing_dominates_new = np.all(existing <= new_obj, axis=1) & np.any(
            existing < new_obj, axis=1
        )
        new_dominates_existing = np.all(new_obj <= existing, axis=1) & np.any(
            new_obj < existing, axis=1
        )
        within_tolerance = np.all(np.abs(existing - new_obj) <= self.objective_tolerance, axis=1)
        # as in the base class, closeness only counts between non-comparable solutions
        duplicates = within_tolerance & ~existing_dominates_new & ~new_dominates_existing
        if np.any(existing_dominates_new) or np.any(duplicates):
            return False

        keep_mask = ~new_dominates_existing
        if np.all(keep_mask):
            self.solution_list.append(solution)
            self._objectives = np.vstack([existing, new_obj])
        else:
            kept = [s for k, s in zip(keep_mask, self.solution_list) if k]
            kept.append(solution)
            self.solution_list[:] = kept
            self._objectives = np.vstack([existing[keep_mask], new_obj])

        return True

    def _is_within_tolerance(self, first: np.ndarray, second: np.ndarray) -> bool:
        return bool(np.all(np.abs(first - second) <= self.objective_tolerance))

    def _add_two_objective(self, solution: S) -> bool:
        """Insertion specialised for two objectives, with the same semantics as the base class.

        The archive is a front sorted by the first objective (strictly increasing)
        with the second one strictly decreasing, so the only solutions that can
        interact with the new one are its neighbors: a binary search finds the
        insertion point, the dominated successors form a contiguous run, and
        near-duplicates can only be the closest kept neighbors.
        """
        new_obj = np.asarray(solution.objectives, dtype=float)
        x, y = new_obj
        existing = self._objectives  # shape (n, 2)
        n = existing.shape[0]
        pos = int(np.searchsorted(existing[:, 0], x, side="left"))

        # a predecessor (smaller f1 than every other one) or an equal-f0 successor dominates/equals new
        if pos > 0 and existing[pos - 1, 1] <= y:
            return False
        if pos < n and existing[pos, 0] == x and existing[pos, 1] <= y:
            return False

        # successors with f1 >= y are dominated by the new solution
        end = pos
        while end < n and existing[end, 1] >= y:
            end += 1

        neighbors = [existing[j] for j in (pos - 1, end) if 0 <= j < n]
        if any(self._is_within_tolerance(neighbor, new_obj) for neighbor in neighbors):
            return False

        del self.solution_list[pos:end]
        self.solution_list.insert(pos, solution)
        self._objectives = np.insert(
            np.delete(existing, slice(pos, end), axis=0), pos, new_obj, axis=0
        )
        return True


class CrowdingDistanceArchive(BoundedArchive[S]):
    def __init__(self, maximum_size: int, dominance_comparator=DominanceComparator()):
        super().__init__(
            maximum_size=maximum_size,
            comparator=SolutionAttributeComparator("crowding_distance", lowest_is_best=False),
            dominance_comparator=dominance_comparator,
            density_estimator=CrowdingDistanceDensityEstimator(),
        )


class ArchiveWithReferencePoint(BoundedArchive[S]):
    def __init__(
        self,
        maximum_size: int,
        reference_point: list[float],
        comparator: Comparator[S],
        density_estimator: DensityEstimator,
        rng: np.random.Generator | None = None,
    ):
        super().__init__(maximum_size, comparator, density_estimator)
        self.__reference_point = reference_point
        self.__comparator = comparator
        self.__density_estimator = density_estimator
        self.lock = Lock()
        self.rng = rng

    def add(self, solution: S) -> bool:
        with self.lock:
            dominated_solution = None

            if self.__dominance_test(solution.objectives, self.__reference_point) == 0:
                if len(self.solution_list) == 0:
                    result = True
                else:
                    draw = self.rng.random() if self.rng is not None else random.uniform(0.0, 1.0)
                    if draw < 0.05:
                        result = True
                        dominated_solution = solution
                    else:
                        result = False
            else:
                result = True

            if result:
                result = super().add(solution)

            if result and dominated_solution is not None and len(self.solution_list) > 1:
                if dominated_solution in self.solution_list:
                    self.solution_list.remove(dominated_solution)

            if result and len(self.solution_list) > self.maximum_size:
                self.compute_density_estimator()

        return result

    def filter(self):
        # In case of having at least a solution which is non-dominated with the reference point, filter it
        if len(self.solution_list) > 1:
            self.solution_list[:] = [
                sol
                for sol in self.solution_list
                if self.__dominance_test(sol.objectives, self.__reference_point) != 0
            ]

    def update_reference_point(self, new_reference_point) -> None:
        with self.lock:
            self.__reference_point = new_reference_point

            # Use copy.copy which delegates to solution.__copy__ implementations
            # (more efficient than deepcopy and avoids unnecessary recursion).
            first_solution = copy.copy(self.solution_list[0])
            self.filter()

            if len(self.solution_list) == 0:
                self.solution_list.append(first_solution)

    def get_reference_point(self) -> list[float]:
        with self.lock:
            return self.__reference_point

    def __dominance_test(self, vector1: list[float], vector2: list[float]) -> int:
        best_is_one = 0
        best_is_two = 0

        for value1, value2 in zip(vector1, vector2):
            if value1 != value2:
                if value1 < value2:
                    best_is_one = 1
                if value2 < value1:
                    best_is_two = 1

        if best_is_one > best_is_two:
            result = -1
        elif best_is_two > best_is_one:
            result = 1
        else:
            result = 0

        return result


class CrowdingDistanceArchiveWithReferencePoint(ArchiveWithReferencePoint[S]):
    def __init__(
        self,
        maximum_size: int,
        reference_point: list[float],
        rng: np.random.Generator | None = None,
    ):
        super().__init__(
            maximum_size=maximum_size,
            reference_point=reference_point,
            comparator=SolutionAttributeComparator("crowding_distance", lowest_is_best=False),
            density_estimator=CrowdingDistanceDensityEstimator(),
            rng=rng,
        )


def distance_based_subset_selection_robust(
    solution_list: list[S],
    subset_size: int,
    metric: DistanceMetric = DistanceMetric.L2_SQUARED,
    weights: np.ndarray | None = None,
    random_seed: int | None = None,
    use_vectorized: bool = True,
    rng: np.random.Generator | None = None,
) -> list[S]:
    """
    Robust distance-based subset selection with multiple metrics and improved normalization.

    This implementation follows the SafeBestSolutionsArchive approach:
    - For 2 objectives: Uses crowding distance selection (fast and standard)
    - For >2 objectives: Uses robust distance-based selection with smart normalization
    - Only normalizes dimensions with non-zero range to avoid division by zero
    - Supports multiple distance metrics for performance and flexibility

    Args:
        solution_list: List of solutions to select from
        subset_size: Number of solutions to select
        metric: Distance metric to use (default: L2_SQUARED)
        weights: Optional weights for TCHEBY_WEIGHTED metric
        random_seed: Optional seed for reproducible results
        use_vectorized: Whether to use vectorized implementation (default: True)

    Returns:
        List of selected solutions

    Raises:
        ValueError: If parameters are invalid
    """
    if not solution_list:
        return []

    if subset_size <= 0:
        raise ValueError("Subset size must be positive")

    if subset_size >= len(solution_list):
        return solution_list[:]

    # Prepare RNG for reproducibility
    if rng is None:
        rng = np.random.default_rng(random_seed)

    # Get number of objectives from first solution
    num_objectives = len(solution_list[0].objectives)

    # For 2 objectives, use crowding distance (fast and standard in jMetal)
    if num_objectives == 2:
        return _crowding_distance_selection(solution_list, subset_size)

    # For >2 objectives, use robust distance-based selection
    return _robust_distance_based_selection(
        solution_list, subset_size, metric, weights, use_vectorized, rng
    )


def _identify_valid_dimensions(objectives_matrix: np.ndarray) -> np.ndarray:
    """
    Identify dimensions with non-zero range to avoid normalization issues.

    Args:
        objectives_matrix: Matrix of objectives (n_solutions x n_objectives)

    Returns:
        Array of valid dimension indices (those with max > min)
    """
    min_vals = np.min(objectives_matrix, axis=0)
    max_vals = np.max(objectives_matrix, axis=0)

    # Find dimensions where max > min (non-constant objectives)
    valid_dims = np.where(max_vals > min_vals)[0]
    return valid_dims


def _robust_distance_based_selection(
    solution_list: list[S],
    subset_size: int,
    metric: DistanceMetric,
    weights: np.ndarray | None = None,
    use_vectorized: bool = True,
    rng: np.random.Generator | None = None,
) -> list[S]:
    """
    Robust distance-based selection for >2 objective problems.

    Algorithm improvements:
    1. Identify valid dimensions (non-zero range) for normalization
    2. Fallback to crowding distance if all dimensions are constant
    3. Use best solution in random objective as seed (not extremes)
    4. Apply efficient distance calculations with selectable metrics
    5. Choose between vectorized and original implementations

    Args:
        solution_list: List of solutions to select from
        subset_size: Number of solutions to select
        metric: Distance metric to use
        weights: Optional weights for TCHEBY_WEIGHTED metric
        use_vectorized: Whether to use vectorized implementation
    """
    # Convert solutions to matrix
    objectives_matrix = np.array([sol.objectives for sol in solution_list])
    n_solutions, n_objectives = objectives_matrix.shape

    # Identify valid dimensions (non-zero range)
    valid_dims = _identify_valid_dimensions(objectives_matrix)

    if len(valid_dims) == 0:
        # All objectives are constant -> fallback to crowding distance
        return _crowding_distance_selection(solution_list, subset_size)

    # Normalize only valid dimensions
    normalized_matrix = np.zeros((n_solutions, len(valid_dims)))
    min_vals = np.min(objectives_matrix[:, valid_dims], axis=0)
    max_vals = np.max(objectives_matrix[:, valid_dims], axis=0)
    ranges = max_vals - min_vals

    for i in range(n_solutions):
        normalized_matrix[i] = (objectives_matrix[i, valid_dims] - min_vals) / ranges

    # Project weights to valid dimensions if using weighted metric
    projected_weights = None
    if metric == DistanceMetric.TCHEBY_WEIGHTED:
        if weights is None:
            projected_weights = np.ones(len(valid_dims))
        else:
            if len(weights) != n_objectives:
                raise ValueError(
                    f"Weights length ({len(weights)}) must match number of objectives ({n_objectives})"
                )
            projected_weights = weights[valid_dims]

    # Seed selection: best solution in a random valid objective
    random_objective_idx = int(rng.integers(0, len(valid_dims)))
    random_objective = valid_dims[random_objective_idx]

    # Find best (minimum) value in the random objective
    seed_idx = np.argmin(objectives_matrix[:, random_objective])

    # The non-vectorized implementation has been removed; if callers still
    # request `use_vectorized=False` we log a warning and fall back to the
    # vectorized implementation to preserve behavior for existing tests/users.
    if not use_vectorized:
        logging.warning(
            "Non-vectorized subset selection was removed; falling back to vectorized implementation."
        )

    return _vectorized_subset_selection(
        solution_list, normalized_matrix, subset_size, seed_idx, metric, projected_weights, rng
    )


def _original_subset_selection(
    solution_list: list[S],
    normalized_matrix: np.ndarray,
    subset_size: int,
    seed_idx: int,
    metric: DistanceMetric,
    weights: np.ndarray | None = None,
    rng: np.random.Generator | None = None,
) -> list[S]:
    """
    Backwards-compatible wrapper: delegate original (non-vectorized) calls
    to the vectorized implementation. This preserves API compatibility while
    removing the legacy implementation body.
    """
    logging.warning(
        "_original_subset_selection: legacy non-vectorized implementation removed; delegating to vectorized version."
    )
    # Delegate to vectorized implementation (ensures tests and users get
    # consistent behavior even if they explicitly call the original function).
    return _vectorized_subset_selection(
        solution_list, normalized_matrix, subset_size, seed_idx, metric, weights, rng
    )


def _vectorized_subset_selection(
    solution_list: list[S],
    normalized_matrix: np.ndarray,
    subset_size: int,
    seed_idx: int,
    metric: DistanceMetric,
    weights: np.ndarray | None = None,
    rng: np.random.Generator | None = None,
) -> list[S]:
    """
    Vectorized implementation of subset selection using optimized distance calculations.

    This function uses the new vectorized distance calculation methods to significantly
    improve performance when selecting subsets from large solution sets.

    Args:
        solution_list: List of solutions to select from
        normalized_matrix: Normalized objective matrix
        subset_size: Number of solutions to select
        seed_idx: Index of seed solution
        metric: Distance metric to use
        weights: Optional weights for weighted metrics

    Returns:
        List[S]: Selected solutions
    """
    # Fast path for L2 squared distances using incremental updates
    if metric == DistanceMetric.L2_SQUARED:
        return _vectorized_subset_selection_l2(
            solution_list, normalized_matrix, subset_size, seed_idx
        )

    n_solutions = len(solution_list)

    # Initialize selection with seed
    selected_indices = [seed_idx]

    # Iteratively select solutions with maximum minimum distance
    while len(selected_indices) < subset_size:
        # Calculate minimum distances using vectorized operations
        min_distances = DistanceCalculator.calculate_min_distances_vectorized(
            normalized_matrix, selected_indices, metric, weights
        )

        # Convert to actual index (since argmax works on finite subset)
        finite_indices = np.where(np.isfinite(min_distances))[0]
        if len(finite_indices) == 0:
            # All remaining solutions are already selected
            break

        best_candidate_idx = finite_indices[np.argmax(min_distances[finite_indices])]

        # Add to selection
        selected_indices.append(best_candidate_idx)

    # Return selected solutions
    return [solution_list[i] for i in selected_indices]


def _vectorized_subset_selection_l2(
    solution_list: list[S],
    normalized_matrix: np.ndarray,
    subset_size: int,
    seed_idx: int,
    rng: np.random.Generator | None = None,
) -> list[S]:
    """
    Optimized vectorized subset selection for the L2 squared metric.

    This routine maintains and updates the minimum squared distance to the
    selected set incrementally. Complexity O(n * k) where k is subset_size.
    Memory overhead is minimal (O(n)).
    """
    n_solutions = len(solution_list)

    # Initialize
    selected_indices = [seed_idx]
    selected_mask = np.zeros(n_solutions, dtype=bool)
    selected_mask[seed_idx] = True

    # Minimum distances to the selected set (squared L2)
    min_distances = np.full(n_solutions, np.inf)

    # Compute distances to seed
    seed_vec = normalized_matrix[seed_idx]
    dists = np.sum((normalized_matrix - seed_vec) ** 2, axis=1)
    min_distances = np.minimum(min_distances, dists)

    # Iteratively select points with maximum minimum distance
    while len(selected_indices) < subset_size:
        candidates = np.where(~selected_mask)[0]
        if len(candidates) == 0:
            break

        candidate_distances = min_distances[candidates]
        best_local = int(np.argmax(candidate_distances))
        best_idx = int(candidates[best_local])

        # Add to selection
        selected_indices.append(best_idx)
        selected_mask[best_idx] = True

        # Update minimum distances using vectorized squared L2
        vec = normalized_matrix[best_idx]
        dists = np.sum((normalized_matrix - vec) ** 2, axis=1)
        min_distances = np.minimum(min_distances, dists)

    return [solution_list[i] for i in selected_indices]


# The legacy non-vectorized helpers have been removed. Any attempt to use them
# should fail fast and ask callers to migrate to the vectorized API.


def _crowding_distance_selection(solution_list: list[S], subset_size: int) -> list[S]:
    """
    Selects solutions using crowding distance for 2-objective problems.
    """
    # Compute objectives matrix
    if not solution_list:
        return []

    objectives = np.array([sol.objectives for sol in solution_list])

    distances = _compute_crowding_distances(objectives)

    # Sort indices by distance descending
    idx_sorted = np.argsort(-distances)
    selected_idx = idx_sorted[:subset_size]

    return [solution_list[i] for i in selected_idx]


def _compute_crowding_distances(objectives: np.ndarray) -> np.ndarray:
    """Compute crowding distances for a population of objective vectors.

    Returns an array of distances (higher is less crowded). Uses standard
    normalization per objective and sums normalized gaps.
    """
    n_solutions, n_obj = objectives.shape

    if n_solutions == 0:
        return np.array([])

    distances = np.zeros(n_solutions, dtype=float)

    if n_solutions == 1:
        return np.array([np.inf])

    for m in range(n_obj):
        vals = objectives[:, m]
        order = np.argsort(vals)
        sorted_vals = vals[order]

        # Assign infinite distance to boundary solutions
        distances[order[0]] = np.inf
        distances[order[-1]] = np.inf

        denom = sorted_vals[-1] - sorted_vals[0]
        if denom <= 0:
            # all values equal for this objective: skip contribution
            continue

        # internal solutions get contribution
        for i in range(1, n_solutions - 1):
            prev_v = sorted_vals[i - 1]
            next_v = sorted_vals[i + 1]
            distances[order[i]] += (next_v - prev_v) / denom

    return distances


# Backward compatibility alias
def distance_based_subset_selection(
    solution_list: list[S],
    subset_size: int,
    distance_measure: object | None = None,
    metric: DistanceMetric = DistanceMetric.L2_SQUARED,
    weights: np.ndarray | None = None,
    random_seed: int | None = None,
) -> list[S]:
    """
    Backward compatibility wrapper for distance_based_subset_selection_robust.

    Args:
        solution_list: List of solutions to select from
        subset_size: Number of solutions to select
        distance_measure: Deprecated parameter (ignored)
        metric: Distance metric to use
        weights: Optional weights for TCHEBY_WEIGHTED metric
        random_seed: Optional seed for reproducible results

    Returns:
        List of selected solutions
    """
    return distance_based_subset_selection_robust(
        solution_list, subset_size, metric, weights, random_seed
    )


class DistanceBasedArchive(BoundedArchive[S]):
    """
    Archive that maintains solutions using adaptive distance-based subset selection.

    This archive extends BoundedArchive to use a sophisticated selection mechanism:
    - For 2 objectives: Uses crowding distance selection
    - For >2 objectives: Uses robust distance-based subset selection with normalization

    The implementation follows the Java jMetal SafeBestSolutionsArchive algorithm.
    """

    def __init__(
        self,
        maximum_size: int,
        metric: DistanceMetric = DistanceMetric.L2_SQUARED,
        weights: np.ndarray | None = None,
        random_seed: int | None = None,
        dominance_comparator: Comparator | None = None,
        use_vectorized: bool = True,
    ):
        """
        Initialize the distance-based archive.

        Args:
            maximum_size: Maximum number of solutions to maintain
            metric: Distance metric to use (default: L2_SQUARED)
            weights: Optional weights for TCHEBY_WEIGHTED metric
            random_seed: Optional seed for reproducible results
            dominance_comparator: Comparator for dominance (default: DominanceComparator)
            use_vectorized: Whether to use vectorized implementation (default: True)
        """
        if dominance_comparator is None:
            dominance_comparator = DominanceComparator()

        # Initialize parent with dummy comparator and density estimator
        # We'll override the selection mechanism in our custom add method
        super().__init__(
            maximum_size=maximum_size,
            comparator=SolutionAttributeComparator("dummy", lowest_is_best=True),
            density_estimator=CrowdingDistanceDensityEstimator(),
            dominance_comparator=dominance_comparator,
        )

        self.metric = metric
        self.weights = weights
        self.random_seed = random_seed
        self.use_vectorized = use_vectorized
        # Persistent RNG: created once so the draw sequence advances across
        # successive prunes instead of being replayed identically on every add().
        self._rng = np.random.default_rng(random_seed)
        # Deprecation warning: non-vectorized path will be removed in future releases
        if not self.use_vectorized:
            logging.warning(
                "DistanceBasedArchive: use_vectorized=False is deprecated and will be removed in a future release. "
                "Prefer the vectorized implementation (use_vectorized=True)."
            )
            warnings.warn(
                "DistanceBasedArchive: use_vectorized=False is deprecated and will be removed in a future release.",
                DeprecationWarning,
            )

        # Thread safety for concurrent access
        self._lock = threading.Lock()
        # If requested, replace the non-dominated archive with the vectorized implementation.
        # We do this here (instead of changing BoundedArchive) to keep changes minimal
        # and to preserve backward-compatibility when use_vectorized=False.
        if self.use_vectorized:
            try:
                # Instantiate vectorized archive with the same dominance comparator
                self.non_dominated_solution_archive = VectorizedNonDominatedSolutionsArchive(
                    dominance_comparator=dominance_comparator
                )
                # Keep the solution_list reference in sync as BoundedArchive expects
                self.solution_list = self.non_dominated_solution_archive.solution_list
            except Exception as _e:
                logging.warning(
                    "DistanceBasedArchive: could not create VectorizedNonDominatedSolutionsArchive (%s). Falling back.",
                    _e,
                )

    def add(self, solution: S) -> bool:
        """
        Add a solution to the archive using non-dominated sorting and distance-based selection.
        Thread-safe implementation for concurrent use.

        Args:
            solution: Solution to add

        Returns:
            True if solution was added or archive was modified, False otherwise
        """
        with self._lock:
            # First, add to non-dominated archive (this handles dominance)
            success = self.non_dominated_solution_archive.add(solution)
            if success and self.size() > self.maximum_size:
                # Apply distance-based subset selection, reusing the persistent RNG
                # so its state advances across successive prunes.
                selected_solutions = distance_based_subset_selection_robust(
                    self.solution_list,
                    self.maximum_size,
                    self.metric,
                    self.weights,
                    self.random_seed,
                    self.use_vectorized,
                    self._rng,
                )

                # Update solution list with selected solutions
                # IMPORTANT: Clear and extend to maintain reference from parent class
                self.solution_list.clear()
                self.solution_list.extend(selected_solutions)

            return success

    def compute_density_estimator(self):
        """
        Override parent method since we use distance-based selection instead.
        This method is called by parent class but we don't need density estimation.
        """
        # Do nothing - we use distance-based selection instead of density estimation
        pass
