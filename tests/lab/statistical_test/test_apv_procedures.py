"""Regression tests for the adjusted p-value procedures."""

import numpy as np
import pandas as pd
import pytest
from statsmodels.stats.multitest import multipletests

from jmetal.lab.statistical_test.apv_procedures import hochberg, holm


def _p_values_against_control(p_values: list[float]) -> pd.DataFrame:
    """Builds the one-row frame of a 1-vs-all test. Column 0 is the control (p-value 1)."""
    columns = ["A"] + [f"B{i}" for i in range(len(p_values))]

    return pd.DataFrame([[1.0, *p_values]], columns=columns)


class TestHochberg:
    @pytest.mark.parametrize(
        "p_values, expected",
        [
            ([0.01, 0.02, 0.03, 0.04], [0.04, 0.04, 0.04, 0.04]),
            ([0.001, 0.30, 0.04, 0.2], [0.004, 0.12, 0.3, 0.3]),
        ],
    )
    def test_should_return_the_step_up_adjusted_p_values(self, p_values, expected):
        result = hochberg(_p_values_against_control(p_values), control=0)

        assert result["Hochberg"].to_numpy() == pytest.approx(expected)
        assert result["Hochberg"].to_numpy() == pytest.approx(
            multipletests(sorted(p_values), method="simes-hochberg")[1]
        )

    def test_should_not_decrease_with_the_rank_and_not_exceed_holm(self):
        rng = np.random.default_rng(0)
        p_values = _p_values_against_control(list(rng.uniform(size=7)))

        adjusted = hochberg(p_values, control=0)["Hochberg"].to_numpy()
        holm_adjusted = holm(p_values, control=0)["Holm"].to_numpy()

        assert np.all(np.diff(adjusted) >= 0)
        assert np.all(adjusted <= holm_adjusted + 1e-12)
