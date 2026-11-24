"""Matching, recall at k, phase dispersion, the peak picker and the grid."""

from __future__ import annotations

import numpy as np
import pytest

from period import metrics
from period.grid import frequency_grid, log_period_grid
from period.peaks import pick_peaks, refine_peaks

from .conftest import make_bands


def test_match_tolerances():
    assert metrics.match(1.004, 1.0, 0.01)
    assert not metrics.match(1.02, 1.0, 0.01)
    assert metrics.match(1.02, 1.0, 0.1)
    assert not metrics.match(1.0005, 1.0, 0.0001)
    assert not metrics.match(np.nan, 1.0) and not metrics.match(1.0, np.nan)
    got = metrics.match(np.array([1.0, 2.0, 0.5]), 1.0, 0.01)
    assert got.tolist() == [True, False, False]


@pytest.mark.parametrize("factor,name", [
    (1.0, "P"), (2.0, "2P"), (0.5, "P/2"), (3.0, "3P"), (1 / 3, "P/3"), (1.5, "3P/2"), (2 / 3, "2P/3"),
])
def test_match_alias_names_the_relation(factor, name):
    p_true = 0.737
    got = metrics.match_alias(p_true * factor * 1.001, p_true, tol=0.01)
    assert got.relation == name
    assert got.exact == (name == "P")
    assert got.ratio and got.any


def test_match_alias_none_and_custom_ratios():
    assert metrics.match_alias(0.9, 0.737).relation is None
    assert not metrics.match_alias(0.9, 0.737).any
    # 4P is not in the default list, but the list is a parameter
    assert metrics.match_alias(4 * 0.737, 0.737).relation is None
    assert metrics.match_alias(4 * 0.737, 0.737, ratios=((4, 1),)).relation == "4P"


@pytest.mark.parametrize("k,sign,name", [(1, 1, "f+1"), (1, -1, "|f-1|"), (2, 1, "f+2"), (2, -1, "|f-2|")])
def test_one_day_alias(k, sign, name):
    p_true = 0.737  # f = 1.357 c/d
    f_alias = abs(1 / p_true + sign * k)
    got = metrics.match_alias(1 / f_alias, p_true, tol=0.001)
    assert got.day_alias == name
    assert got.relation is None and not got.ratio and got.any
    # the true period itself is not a one-day alias
    assert metrics.match_alias(p_true, p_true).day_alias is None


def test_recall_at_k_hand_made():
    p_true = np.array([1.0, 2.0, 3.0, 4.0, np.nan])
    cands = [
        [1.0, 9.0, 9.0],        # right at rank 1
        [9.0, 2.0, 9.0],        # right at rank 2
        [6.0, 9.0, 3.0],        # 2P at rank 1, right at rank 3
        [],                     # the method failed: a miss
        [1.0],                  # no true period: left out
    ]
    classes = ["A", "A", "B", "B", "B"]
    rows = metrics.recall_at_k(cands, p_true, classes, ks=(1, 2, 3), tols=(0.01,))
    by = {r["group"]: r for r in rows}
    assert by["all"]["n"] == 4 and by["A"]["n"] == 2 and by["B"]["n"] == 2
    assert by["all"]["strict@1"] == 0.25
    assert by["all"]["strict@2"] == 0.5
    assert by["all"]["strict@3"] == 0.75
    assert by["all"]["ratio@1"] == 0.5
    assert by["A"]["strict@1"] == 0.5 and by["A"]["strict@3"] == 1.0
    assert by["B"]["strict@1"] == 0.0 and by["B"]["ratio@1"] == 0.5 and by["B"]["strict@3"] == 0.5


def test_recall_counts_a_day_alias_only_in_the_day_column():
    p_true = np.array([0.737])
    alias = 1 / (1 / 0.737 + 1.0)
    row = metrics.recall_at_k([[alias]], p_true, ks=(1,), tols=(0.001,))[0]
    assert row["strict@1"] == 0.0 and row["ratio@1"] == 0.0 and row["day@1"] == 1.0


def test_top1_relations():
    got = metrics.top1_relations([[1.0], [4.0], [1.0], [7.7], []], np.array([1.0, 2.0, 2.0, 1.0, 1.0]))
    assert got["P"] == 1 and got["2P"] == 1 and got["P/2"] == 1
    assert got["none"] == 1 and got["missing"] == 1


def test_phase_dispersion_sine(sine):
    p = 0.737
    t, y, _ = sine["r_ZTF"]
    assert metrics.pdm_theta(t, y, p) < 0.1            # tight at the true period
    assert metrics.pdm_theta(t, y, 2 * p) < 0.15       # a fold at 2P is tight too
    assert metrics.pdm_theta(t, y, 1.37 * p) > 0.85    # near 1 at a wrong period
    assert metrics.pdm_theta(t, y, 0.5 * p) > 0.85     # a sine folded at P/2 is not tight
    both = metrics.phase_dispersion(sine, p)
    assert set(both["bands"]) == set(sine)
    assert both["combined"] < 0.1                      # the offset between bands does not count
    assert metrics.phase_dispersion(sine, 1.37 * p)["combined"] > 0.85


def test_phase_dispersion_report_and_edge_cases(eclipse):
    # 20 bins: the dips are narrow, and a fold at 2P has half as many bins per cycle
    rep = metrics.fold_report(eclipse, 1.613, 1.613, n_bins=20)
    assert rep["pred"] == rep["true"] and rep["pred"] < 0.3
    assert rep["pred_x2"] < 0.5 and set(rep) == {
        "pred", "pred_x2", "pred_half", "true", "true_x2", "true_half"}
    # two dips half a period apart: the fold at P/2 is tight too, which is why it is reported
    assert rep["pred_half"] < 0.5
    assert metrics.fold_report(eclipse, 1.37 * 1.613, n_bins=20)["pred"] > 0.85
    t = np.array([0.0, 0.3]); y = np.array([1.0, 2.0])
    assert np.isnan(metrics.pdm_theta(t, y, 1.0))               # no bin with two points
    assert np.isnan(metrics.pdm_theta(np.arange(50.0), np.ones(50), 3.3))  # a constant band
    assert np.isnan(metrics.pdm_theta(np.arange(50.0), np.arange(50.0), np.nan))
    # empty bins are left out: all points in two of ten bins
    t = np.concatenate([np.arange(20) + 0.05, np.arange(20) + 0.55])
    y = np.concatenate([np.zeros(20), np.ones(20)]) + 1e-3 * np.sin(np.arange(40.0))
    assert metrics.pdm_theta(t, y, 1.0) < 0.01


def test_peak_picker_returns_distinct_peaks():
    f = np.linspace(0.01, 10.0, 100_000)
    power = np.zeros_like(f)
    for centre, height in ((2.0, 1.0), (5.0, 0.8), (7.5, 0.5)):
        power += height * np.exp(-0.5 * ((f - centre) / 0.002) ** 2)
    idx = pick_peaks(f, power, 3, baseline=1000.0)
    assert np.allclose(f[idx], [2.0, 5.0, 7.5], atol=1e-3)   # not three samples of one peak
    assert np.ptp(np.argsort(-power)[:3]) < 5                  # the plain top 3 would be neighbours
    # fewer peaks than asked for: only what is there
    assert pick_peaks(f, power, 10, baseline=1000.0).size == 3
    # a low score is good
    assert np.isclose(f[pick_peaks(f, -power, 1, maximize=False)[0]], 2.0, atol=1e-3)


def test_peak_picker_minimum_distance():
    f = np.linspace(1.0, 2.0, 20_001)
    power = np.exp(-0.5 * ((f - 1.5) / 1e-4) ** 2) + 0.9 * np.exp(-0.5 * ((f - 1.5008) / 1e-4) ** 2)
    power += 0.5 * np.exp(-0.5 * ((f - 1.7) / 1e-4) ** 2)
    near = pick_peaks(f, power, 2, min_rel=1e-5, min_rayleigh=0.0)
    assert np.allclose(np.sort(f[near]), [1.5, 1.5008], atol=1e-4)   # two close maxima
    far = pick_peaks(f, power, 2, min_rel=1e-3, min_rayleigh=0.0)
    assert np.allclose(np.sort(f[far]), [1.5, 1.7], atol=1e-4)       # 0.05 % apart: the same peak
    floor = pick_peaks(f, power, 2, baseline=1000.0, min_rel=0.0, min_rayleigh=3.0)
    assert np.allclose(np.sort(f[floor]), [1.5, 1.7], atol=1e-4)     # closer than 3 / baseline
    assert pick_peaks(f, np.full_like(f, np.nan), 3).size == 0


def test_refine_peaks_parabola():
    f = np.linspace(1.0, 2.0, 11)                       # step 0.1
    power = 3.0 - (f - 1.537) ** 2                      # a parabola: the top is found exactly
    i = int(np.argmax(power))
    assert np.isclose(refine_peaks(f, power, [i])[0], 1.537)
    assert np.isclose(refine_peaks(f, -power, [i])[0], 1.537)       # a minimum works too
    uneven = np.array([1.0, 1.2, 1.5, 1.6, 1.9, 2.0])               # any spacing
    assert np.isclose(refine_peaks(uneven, 3.0 - (uneven - 1.537) ** 2, [2])[0], 1.537)
    # kept on the grid: an end of the grid, a NaN neighbour, a sample that is not the top
    bad = power.copy()
    bad[i + 1] = np.nan
    assert refine_peaks(f, power, [0, 10]).tolist() == [1.0, 2.0]
    assert refine_peaks(f, bad, [i])[0] == f[i]
    assert refine_peaks(f, power, [i - 2])[0] == f[i - 2]
    assert refine_peaks(f, power, []).size == 0
    # never more than half a step away
    rng = np.random.default_rng(0)
    noise = rng.normal(size=2000)
    idx = pick_peaks(np.arange(2000.0), noise, 50, min_rel=0.0)
    assert np.all(np.abs(refine_peaks(np.arange(2000.0), noise, idx) - idx) <= 0.5 + 1e-12)


def test_grid_rule_and_cap():
    g = frequency_grid(1000.0, p_min=0.1, p_max=50.0)
    assert not g.capped and np.isclose(g.df, 1 / 5000.0)
    assert np.isclose(g.f_min, 0.02) and g.f_max >= 10.0 and g.frequency.size == g.n
    assert np.isclose(g.oversample_eff, 5.0)
    capped = frequency_grid(1000.0, p_min=0.1, p_max=50.0, max_freq=1000)
    assert capped.capped and capped.n == 1000
    assert np.isclose(capped.f_max, 10.0) and capped.oversample_eff < 0.2
    assert "CAP HIT" in capped.describe() and "CAP HIT" not in g.describe()
    with pytest.raises(ValueError):
        frequency_grid(0.0)
    p = log_period_grid(0.1, 50.0, 1000)
    assert p.size == 1000 and np.isclose(p[0], 0.1) and np.isclose(p[-1], 50.0)
    assert np.allclose(p[1:] / p[:-1], p[1] / p[0])


def test_sawtooth_helper_is_periodic():
    b = make_bands("sawtooth", 0.551, seed=2)
    # The jump of the sawtooth falls inside one phase bin, so theta is not as low as for a sine.
    assert metrics.phase_dispersion(b, 0.551)["combined"] < 0.4
    assert metrics.phase_dispersion(b, 0.551, n_bins=40)["combined"] < 0.15
    assert metrics.phase_dispersion(b, 0.7)["combined"] > 0.85


def test_chance_recall_is_small_when_strict_and_large_with_aliases():
    rng = np.random.default_rng(1)
    p_true = np.exp(rng.uniform(np.log(0.1), np.log(300.0), 2000))
    classes = np.where(p_true < 1.0, "short", "long")
    rows = metrics.chance_recall(p_true, classes, n_draws=5)
    by = {(r["group"], r["tol"]): r for r in rows}
    loose, tight = by[("all", 0.1)], by[("all", 0.001)]
    assert loose["n"] == 2000 and by[("short", 0.1)]["n"] + by[("long", 0.1)]["n"] == 2000
    # random guesses: the strict recall is small, the alias-tolerant recall is not
    assert loose["strict@1"] < 0.05 and loose["strict@10"] < 0.3
    assert loose["ratio@10"] > 0.6 and loose["day@10"] > 0.75
    assert tight["day@10"] < 0.06
    assert loose["strict@10"] <= loose["ratio@10"] <= loose["day@10"]
    # the same seed gives the same numbers
    assert metrics.chance_recall(p_true, classes, n_draws=5) == rows


def test_recall_table_ends_with_the_chance_row():
    table = {"gaia_id": ["1", "1", "2", "2"], "method": ["a", "b", "a", "b"],
             "period_true": np.array([2.0, 2.0, 3.0, 3.0]),
             "periods": [[2.0], [4.0], [3.0], [9.9]],
             "file_meta": [{"p_min": 1.0, "p_max": 10.0}]}
    rows = metrics.recall_table(table, tol=0.01, ks=(1, 3))
    assert [r["method"] for r in rows] == ["a", "b", metrics.RANDOM]
    assert rows[-1]["n"] == 2 and 0.0 <= rows[-1]["strict@3"] < rows[0]["strict@1"] == 1.0
    assert metrics.period_range(table) == (1.0, 10.0)
    assert len(metrics.recall_table(table, ks=(1,), chance=False)) == 2
