"""Regression tests for the exact two-sided p-value of sign_test()."""

import numpy as np
import pytest
from scipy.stats import binomtest

from jmetal.lab.statistical_test.functions import sign_test


def _make_data(n_minus: int, n_plus: int, n_ties: int) -> np.ndarray:
    """Builds an (n x 2) array with n_minus pairs X<Y, n_plus pairs X>Y and n_ties ties."""
    differences = np.array([-1.0] * n_minus + [1.0] * n_plus + [0.0] * n_ties)
    y = np.arange(differences.size, dtype=float)

    return np.column_stack([y + differences, y])


class TestSignTest:
    @pytest.mark.parametrize(
        "n_minus, n_plus, n_ties",
        [(2, 8, 0), (0, 10, 0), (5, 5, 0), (3, 3, 4), (0, 6, 4)],
    )
    def test_should_match_exact_binomial_test_on_untied_pairs(self, n_minus, n_plus, n_ties):
        data = _make_data(n_minus, n_plus, n_ties)
        expected = binomtest(min(n_minus, n_plus), n_minus + n_plus, 0.5).pvalue

        result = sign_test(data)

        assert result.loc["p-value", "Results"] == pytest.approx(expected)

    def test_should_return_one_when_all_pairs_tie(self):
        result = sign_test(_make_data(0, 0, 5))

        assert result.loc["p-value", "Results"] == 1.0

    def test_should_report_counts_of_each_direction(self):
        result = sign_test(_make_data(2, 8, 4))

        assert result.loc["Num X<Y", "Results"] == 2
        assert result.loc["Num X>Y", "Results"] == 8
