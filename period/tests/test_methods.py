"""Each wrapper finds a known period on the common grid (CPU)."""

from __future__ import annotations

import numpy as np
import pytest

from period import metrics
from period.grid import log_period_grid
from period.methods import METHODS, best_band, parse_methods, run_method


def in_top(res, period, n=3, tol=0.01):
    return bool(metrics.match(res.periods[:n], period, tol).any())


@pytest.mark.parametrize("name", METHODS)
def test_wrapper_finds_the_sine(name, sine, grid):
    res = run_method(name, sine, grid, k=5, backend="cpu")
    assert res.ok, res.error
    assert in_top(res, 0.737), (name, res.periods)
    assert res.periods.size == res.scores.size and 1 <= res.periods.size <= 5
    assert res.seconds > 0 and res.n_freq == grid.n
    # distinct peaks: no two candidates within 0.01 % of each other
    p = np.sort(res.periods)
    assert np.all(np.diff(p) / p[:-1] > 1e-4), (name, res.periods)
    if name.endswith("_mb"):
        assert res.band == "g_ZTF+r_ZTF+i_ZTF" and res.n_points == 590
    else:
        assert res.band == "r_ZTF" and res.n_points == 300


@pytest.mark.parametrize("name", ["pdm", "ce", "bls", "mhaov", "nifty_ls_n2", "pdm_mb"])
def test_eclipse_up_to_a_ratio(name, eclipse, grid):
    # A star with two dips: the period or half of it must be among the first three.
    res = run_method(name, eclipse, grid, k=3)
    assert res.ok, res.error
    names = [metrics.match_alias(p, 1.613).relation for p in res.periods]
    assert "P" in names or "P/2" in names, (name, res.periods)


@pytest.mark.parametrize("name", ["nifty_ls", "nifty_ls_n3", "gls_mb", "mhaov", "pdm"])
def test_sawtooth(name, sawtooth, grid):
    res = run_method(name, sawtooth, grid, k=3)
    assert res.ok and in_top(res, 0.551), (name, res.periods, res.error)


def test_scores_are_ordered_best_first(sine, grid):
    up = run_method("gls", sine, grid, k=5).scores
    down = run_method("pdm", sine, grid, k=5).scores  # a low score is good
    assert np.all(np.diff(up) <= 0) and np.all(np.diff(down) >= 0)


def test_a_failure_is_recorded(sine, grid):
    few = {b: tuple(a[:5] for a in v) for b, v in sine.items()}
    for name in ("nifty_ls", "nifty_ls_mb", "gls", "bls", "gls_mb"):
        res = run_method(name, few, grid, k=3)
        assert not res.ok and res.error and res.periods.size == 0, name
    with pytest.raises(KeyError):
        run_method("no_such_method", sine, grid)


def test_period_grid_for_cuperiod_only(sine):
    periods = log_period_grid(0.1, 50.0, 20_000)
    res = run_method("pdm", sine, periods, k=3)
    assert res.ok and in_top(res, 0.737, tol=0.01) and res.n_freq == 20_000
    res = run_method("nifty_ls", sine, periods, k=3)
    assert not res.ok and "evenly spaced" in res.error


def test_best_band_and_parse_methods(sine):
    assert best_band(sine) == "r_ZTF"
    assert parse_methods("gls, pdm,gls") == ["gls", "pdm"]
    assert parse_methods("all") == list(METHODS)
    assert "nifty_ls" in parse_methods("fast")
    with pytest.raises(KeyError):
        parse_methods("gls,nope")
