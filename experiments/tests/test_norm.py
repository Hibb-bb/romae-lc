"""--norm asinh: the median of every band is removed, the amplitude is kept (src.normalize, experiments.data)."""

import argparse

import numpy as np
import pytest

from experiments import train
from experiments.checkpoint import load_encoder
from experiments.data import data_args_from, load_data, norm_kwargs
from src import Record, normalize
from experiments.tests.test_tied import RECIPES, TOY


def star(amp, seed=0, n=200):
    rng = np.random.default_rng(seed)
    t = np.sort(rng.uniform(0, 300, n)).astype(np.float32)
    band = (np.arange(n) % 2).astype(np.int64)
    y = (amp * np.sin(2 * np.pi * t / 0.7) + 15.0 + 0.5 * band).astype(np.float32)  # the bands differ in mean
    return Record(t, y, np.full(n, 0.02, np.float32), band, 0, 0.7)


def test_asinh_keeps_the_amplitude_and_drops_the_mean():
    small, big = normalize(star(0.02), scale="asinh"), normalize(star(3.0), scale="asinh")
    for r in (small, big):
        for b in (0, 1):
            assert abs(float(np.median(r.y[r.band == b]))) < 0.05  # the median of every band is 0
    assert np.ptp(big.y) > 5 * np.ptp(small.y)  # the big star is still bigger ...
    assert np.ptp(big.y) < 20 * np.ptp(small.y)  # ... but not 150 times
    std = normalize(star(0.02)), normalize(star(3.0))
    assert np.ptp(std[1].y) == pytest.approx(np.ptp(std[0].y), rel=0.05)  # the standard scaling hides the amplitude


def test_asinh_is_linear_near_zero_and_scales_the_error_by_the_slope():
    r = star(0.001)
    out = normalize(r, scale="asinh", soft=0.05)
    for b in (0, 1):
        g = r.band == b
        x = (r.y[g] - np.median(r.y[g])) / 0.05
        np.testing.assert_allclose(out.y[g], np.arcsinh(x), atol=1e-5)
        np.testing.assert_allclose(out.err[g], r.err[g] / (0.05 * np.sqrt(1 + x * x)), rtol=1e-4)
    with pytest.raises(ValueError):
        normalize(r, scale="other")
    with pytest.raises(ValueError):
        normalize(r, scale="asinh", soft=0.0)


def test_norm_kwargs_and_old_checkpoints():
    assert norm_kwargs({}) == {} and norm_kwargs(dict(norm=None)) == {} and norm_kwargs(dict(norm="standard")) == {}
    assert norm_kwargs(dict(norm="asinh")) == dict(scale="asinh", soft=0.05)
    assert norm_kwargs(argparse.Namespace(norm="asinh", norm_soft=0.1)) == dict(scale="asinh", soft=0.1)
    ns = data_args_from(dict(data="sim"))  # a checkpoint from before --norm
    assert ns.norm is None and norm_kwargs(ns) == {}


def test_load_data_uses_the_setting():
    base = dict(data="sim", classes=None, surveys=None, max_rows=None, min_points=8, norm_days=None, n_sim=16, seed=0)
    a = load_data(argparse.Namespace(**base, norm="standard"), splits=("train",)).splits["train"]
    b = load_data(argparse.Namespace(**base, norm="asinh", norm_soft=0.05), splits=("train",)).splits["train"]
    c = load_data(argparse.Namespace(**base), splits=("train",)).splits["train"]  # no entry = standard
    assert not np.allclose(a[0].y, b[0].y) and np.allclose(a[0].y, c[0].y)


def test_a_run_trains_with_asinh_and_the_checkpoint_keeps_it(tmp_path):
    out = tmp_path / "run"
    train.main(["--recipe", str(RECIPES / "enc_le3x.toml")] + TOY + ["--steps", "2", "--out", str(out), "--norm", "asinh"])
    _, meta = load_encoder(str(out / "mae.pt"), "cpu")
    assert meta.args["norm"] == "asinh" and norm_kwargs(meta.args) == dict(scale="asinh", soft=0.05)
    assert data_args_from(meta.args).norm == "asinh"


def test_le3a_recipe_differs_in_the_scaling_only():
    from experiments.recipe import read_recipe

    a, b = (read_recipe(f"experiments/recipes/{n}.toml") for n in ("enc_le3a", "enc_le3"))
    assert {k for k in set(a) | set(b) if a.get(k) != b.get(k)} == {"norm"} and a["norm"] == "asinh"


def test_le3xa_recipe_is_le3x_with_the_scaling():
    from experiments.recipe import read_recipe

    a, b = (read_recipe(f"experiments/recipes/{n}.toml") for n in ("enc_le3xa", "enc_le3x"))
    assert {k for k in set(a) | set(b) if a.get(k) != b.get(k)} == {"norm"} and a["norm"] == "asinh" and a["err_input"] == "zero"


def test_le3xa_recipe_is_le3x_with_the_scaling():
    from experiments.recipe import read_recipe

    a, b = (read_recipe(f"experiments/recipes/{n}.toml") for n in ("enc_le3xa", "enc_le3x"))
    assert {k for k in set(a) | set(b) if a.get(k) != b.get(k)} == {"norm"} and a["norm"] == "asinh" and a["err_input"] == "zero"
