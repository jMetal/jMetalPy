"""Regression tests for the rank-based statistical tests.

The tests failed with NumPy 2.4 or later, which removed the ``newshape`` keyword of
``np.reshape`` and the conversion of arrays with ndim > 0 to scalars.
"""

import matplotlib
import numpy as np
import pandas as pd
import pytest
from scipy.stats import friedmanchisquare, rankdata

from jmetal.lab.statistical_test import apv_procedures
from jmetal.lab.statistical_test.critical_distance import CDplot
from jmetal.lab.statistical_test.functions import (
    friedman_aligned_ph_test,
    friedman_aligned_rank_test,
    friedman_ph_test,
    friedman_test,
    quade_ph_test,
    quade_test,
    ranks,
)

matplotlib.use("Agg")

POST_HOC_TESTS = [friedman_ph_test, friedman_aligned_ph_test, quade_ph_test]
ONE_VS_ALL_PROCEDURES = [
    apv_procedures.bonferroni_dunn,
    apv_procedures.holm,
    apv_procedures.hochberg,
    apv_procedures.holland,
    apv_procedures.finner,
    apv_procedures.li,
]


def _results(n_problems: int = 8, n_algorithms: int = 4, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    return pd.DataFrame(
        rng.normal(size=(n_problems, n_algorithms)), columns=list("ABCDEFGH")[:n_algorithms]
    )


class TestRanks:
    @pytest.mark.parametrize("descending", [False, True])
    @pytest.mark.parametrize("shape", [(12,), (6, 5)])
    def test_should_match_rankdata_with_ties(self, shape, descending):
        data = np.random.default_rng(1).integers(0, 4, size=shape).astype(float)

        result = ranks(data, descending=descending)

        np.testing.assert_allclose(result, rankdata(-data if descending else data, axis=-1))

    def test_should_keep_the_input_shape(self):
        assert ranks(np.arange(6.0).reshape(2, 3)).shape == (2, 3)


class TestFriedmanTest:
    def test_should_match_scipy_on_data_without_ties(self):
        data = _results()

        result = friedman_test(data)

        reference = friedmanchisquare(*[data[column] for column in data])
        assert result.loc["Friedman-statistic", "Results"] == pytest.approx(reference.statistic)
        assert result.loc["p-value", "Results"] == pytest.approx(reference.pvalue)


class TestQuadeTest:
    def test_should_return_an_infinite_statistic_when_all_problems_rank_alike(self):
        data = np.array([[1, 2, 3], [2, 3, 4], [5, 6, 7], [0, 1, 2]], dtype=float)

        result = quade_test(data)

        assert np.isinf(result.loc["Quade Test statistic", "Results"])
        assert result.loc["p-value", "Results"] == pytest.approx(1 / 216)

    def test_should_return_a_p_value_in_the_unit_interval(self):
        result = quade_test(_results())

        assert 0.0 <= result.loc["p-value", "Results"] <= 1.0


class TestAlignedAndPostHocTests:
    def test_should_return_a_p_value_for_the_aligned_rank_test(self):
        result = friedman_aligned_rank_test(_results())

        assert 0.0 <= result.loc["p-value", "Results"] <= 1.0

    @pytest.mark.parametrize("test", POST_HOC_TESTS)
    @pytest.mark.parametrize("control", [None, 0])
    def test_should_return_finite_p_values_in_the_unit_interval(self, test, control):
        _, p_values = test(_results(), control=control)

        assert np.isfinite(p_values.to_numpy()).all()
        assert ((p_values.to_numpy() >= 0.0) & (p_values.to_numpy() <= 1.0)).all()


class TestControlByName:
    @pytest.mark.parametrize("test", POST_HOC_TESTS)
    def test_should_give_the_same_post_hoc_result_for_a_name_and_an_index(self, test):
        data = _results()

        by_name = test(data, control="B", apv_procedure="Holm")
        by_index = test(data, control=1, apv_procedure="Holm")

        for name_frame, index_frame in zip(by_name, by_index):
            np.testing.assert_allclose(name_frame.to_numpy(), index_frame.to_numpy())

    @pytest.mark.parametrize("procedure", ONE_VS_ALL_PROCEDURES)
    def test_should_give_the_same_procedure_result_for_a_name_and_an_index(self, procedure):
        _, p_values = friedman_ph_test(_results(), control=1)

        by_name = procedure(p_values, control="B")
        by_index = procedure(p_values, control=1)

        pd.testing.assert_frame_equal(by_name, by_index)


class TestCDplot:
    @pytest.mark.parametrize("higher_is_better", [False, True])
    def test_should_run_with_current_numpy(self, tmp_path, higher_is_better):
        results = _results(n_problems=10).T

        CDplot(
            results,
            higher_is_better=higher_is_better,
            output_filename=str(tmp_path / "cdplot.png"),
        )

        assert (tmp_path / "cdplot.png").exists()
