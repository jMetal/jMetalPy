"""Regression tests for the standard error of friedman_aligned_ph_test()."""

import numpy as np
import pytest

from jmetal.lab.statistical_test.functions import friedman_aligned_ph_test


class TestFriedmanAlignedPhTest:
    def test_should_divide_by_the_standard_error_of_the_average_aligned_ranks(self):
        # Aligned ranks per problem: (1.5, 3.5, 5.5) and (1.5, 5.5, 3.5), so the average
        # aligned ranks are (1.5, 4.5, 4.5). With n = 2 problems and k = 3 algorithms the
        # standard error is sqrt(k (n k + 1) / 6) = sqrt(3.5).
        data = np.array([[1.0, 2.0, 3.0], [1.0, 3.0, 2.0]])

        z_values, _ = friedman_aligned_ph_test(data, control=0)

        assert z_values.to_numpy()[0] == pytest.approx(
            [0.0, 3.0 / np.sqrt(3.5), 3.0 / np.sqrt(3.5)]
        )

    def test_should_keep_the_rejection_rate_under_h0_below_three_times_alpha(self):
        rng = np.random.default_rng(0)
        n_runs, alpha = 500, 0.05

        p_values = [
            friedman_aligned_ph_test(rng.normal(size=(20, 5)), control=0)[1].to_numpy()[0, 1]
            for _ in range(n_runs)
        ]

        # The statistic is slightly liberal. The previous standard error gave about 0.4.
        assert np.mean(np.array(p_values) < alpha) < 0.15
