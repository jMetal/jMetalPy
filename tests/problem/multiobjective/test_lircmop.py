"""Objectives and constraints of the LIR-CMOP problems.

The expected values follow from the definitions in Fan et al., Soft Computing (2019),
https://doi.org/10.1007/s00500-019-03794-x, with the sign of jMetalPy for the constraints: a
negative value is a violation.
"""

import pytest

from jmetal.problem.multiobjective import lircmop

VARIABLES = [0.3, 0.8, 0.6, 0.9, 0.2]

EXPECTED_VALUES = {
    "LIRCMOP1": (
        [0.38582995, 0.91836307],
        [-0.17567853, -0.24662324],
    ),
    "LIRCMOP2": (
        [0.38582995, 0.46064051],
        [-0.17567853, -0.24662324],
    ),
    "LIRCMOP3": (
        [0.38582995, 0.91836307],
        [-0.17567853, -0.24662324, -0.5],
    ),
    "LIRCMOP4": (
        [0.38582995, 0.46064051],
        [-0.17567853, -0.24662324, -0.5],
    ),
    "LIRCMOP5": (
        [2.68127884, 1.49913025],
        [0.06382135, -0.00511607],
    ),
    "LIRCMOP6": (
        [2.68127884, 1.95685281],
        [0.03881461, 0.01974879],
    ),
    "LIRCMOP7": (
        [2.68127884, 1.49913025],
        [0.31564145, -0.08697659, 0.54299481],
    ),
    "LIRCMOP8": (
        [2.68127884, 1.95685281],
        [0.53344295, -0.09665137, 0.34889773],
    ),
    "LIRCMOP9": (
        [1.36912045, 2.08171995],
        [0.48890035, 0.00118458],
    ),
    "LIRCMOP10": (
        [1.36912045, 1.03463184],
        [0.53111343, -0.09275505],
    ),
    "LIRCMOP11": (
        [1.36912045, 1.03463184],
        [-0.56888657, -0.09775922],
    ),
    "LIRCMOP12": (
        [1.36912045, 2.08171995],
        [-0.01109965, -0.07896483],
    ),
    "LIRCMOP13": (
        [1.1855149, 3.64863968, 1.95474689],
        [138.68878486, 228.40035767],
    ),
    "LIRCMOP14": (
        [1.1855149, 3.64863968, 1.95474689],
        [138.68878486, 228.40035767, 247.3006446],
    ),
}


class TestLIRCMOP:
    @pytest.mark.parametrize("name", EXPECTED_VALUES)
    def test_should_evaluate_return_the_values_of_the_definition(self, name):
        objectives, constraints = EXPECTED_VALUES[name]
        problem = getattr(lircmop, name)(number_of_variables=len(VARIABLES))
        solution = problem.create_solution()
        solution.variables = VARIABLES

        problem.evaluate(solution)

        assert solution.objectives == pytest.approx(objectives, abs=1e-7)
        assert solution.constraints == pytest.approx(constraints, abs=1e-6)

    @pytest.mark.parametrize("name", EXPECTED_VALUES)
    def test_should_the_problem_declare_the_values_it_computes(self, name):
        objectives, constraints = EXPECTED_VALUES[name]

        problem = getattr(lircmop, name)()

        assert problem.number_of_objectives() == len(objectives)
        assert problem.number_of_constraints() == len(constraints)
