"""The pipeline scores: the Graham tolerance, the seeds, and the table of one made-up case."""
import numpy as np

from period.metrics import RATIOS
from period.pipeline import graham_match, score_rows, unique_seeds


def test_unique_seeds_drop_copies_and_bad_values():
    assert unique_seeds([2.0, 2.001, float("nan"), -1.0, 4.0, 9.0], 3) == [2.0, 4.0, 9.0]
    assert unique_seeds([], 5) == []


def test_graham_tolerance_is_a_drift_in_cycles_over_the_light_curve():
    p, span = 0.5, 1000.0  # 2,000 cycles; dphi = 0.1 cycle allows a relative error of 0.1 / 2000
    lim = 0.1 * p / span
    assert graham_match(p * (1 + 0.9 * lim), p, span, 0.1)
    assert not graham_match(p * (1 + 1.1 * lim), p, span, 0.1)
    assert not graham_match(2 * p, p, span, 0.1)
    assert graham_match(2 * p, p, span, 0.1, RATIOS)
    assert not graham_match(float("nan"), p, span, 0.1)


def test_score_rows_counts_exact_and_ratio_hits():
    p_cat = np.array([1.0, 2.0, 3.0, 4.0])
    found = {("m", "first"): [1.0, 4.0, 3.02, float("nan")]}
    (row,) = score_rows(found, p_cat, p_cat, np.full(4, 1000.0), [0.01, 0.001], [1.0], ["A", "A", "B", "B"])
    assert row["exact@0.01"] == 0.5 and row["ratio@0.01"] == 0.75
    assert row["exact@0.001"] == 0.25 and row["ratio@0.001"] == 0.5
    assert row["exact@dphi1"] == 0.25 and row["ratio@dphi1"] == 0.5
    assert row["class:A"] == [2, 0.5] and row["found"] == 3
