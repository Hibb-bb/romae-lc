"""CPU tests of the few-label classification (experiments.eval.few_label)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from experiments import train
from experiments.eval import encode
from experiments.eval import few_label as fl
from experiments.tests._args import MAE_ARGS


def blobs(n_per_class, centres, rng, spread=0.3):
    x = np.concatenate([c + spread * rng.normal(size=(n, len(c))) for c, n in zip(centres, n_per_class)]).astype(np.float32)
    y = np.concatenate([np.full(n, i) for i, n in enumerate(n_per_class)])
    return x, y


def write_set(folder, x_tr, y_tr, x_te, y_te, names, order=None):
    folder.mkdir(parents=True, exist_ok=True)
    for s, x, y in (("train", x_tr, y_tr), ("test", x_te, y_te)):
        ids = np.array([f"{s}{i}" for i in range(len(y))])
        o = np.arange(len(y)) if order is None else order(len(y))
        np.savez(folder / f"{s}.npz", ids=ids[o], labels=np.array([names[i] for i in y])[o], features=x[o])


def test_draws_are_n_per_class_and_a_small_class_is_used_in_full():
    y = np.array([0] * 50 + [1] * 3 + [2] * 20)
    rows = fl.draw_labels(y, 5, np.random.default_rng(0))
    assert np.bincount(y[rows]).tolist() == [5, 3, 5] and len(set(rows.tolist())) == len(rows)
    assert len(fl.draw_labels(y, 0, np.random.default_rng(0))) == len(y)
    assert len(fl.draw_labels(y, 5, np.random.default_rng(0), natural=True)) == 15
    a, b = (fl.draw_labels(y, 5, np.random.default_rng([42, 5, 3])) for _ in range(2))
    assert a.tolist() == b.tolist()


def test_readouts_separate_clear_classes_and_fail_on_noise():
    rng = np.random.default_rng(0)
    centres = [np.array([0.0, 0, 0, 0]), np.array([4.0, 0, 0, 0]), np.array([0.0, 4, 0, 0])]
    x_tr, y_tr = blobs([200, 200, 30], centres, rng)
    x_te, y_te = blobs([100, 100, 100], centres, rng)
    res = fl.few_label(x_tr, y_tr, x_te, y_te, 3, ns=(1, 5, 0), draws=4)
    for m in fl.METHODS:
        assert res[m]["5"]["f1_mean"] > 0.95 and res[m]["0"]["f1_mean"] > 0.95, m
        assert res[m]["1"]["n_labels"] == 3 and res[m]["0"]["draws"] == 1 and len(res[m]["5"]["f1"]) == 4
    noise = fl.few_label(rng.normal(size=x_tr.shape), y_tr, rng.normal(size=x_te.shape), y_te, 3, ns=(5,), draws=6)
    assert noise["centroid"]["5"]["f1_mean"] < 0.5


def test_one_scale_does_not_decide_the_nearest_mean():
    """A feature with a huge scale and no information must not drown the others: the pool statistics scale it."""
    rng = np.random.default_rng(1)
    x_tr, y_tr = blobs([100, 100], [np.array([0.0, 0]), np.array([3.0, 0])], rng)
    x_te, y_te = blobs([100, 100], [np.array([0.0, 0]), np.array([3.0, 0])], rng)
    x_tr[:, 1] = 1e4 * rng.normal(size=len(x_tr))
    x_te[:, 1] = 1e4 * rng.normal(size=len(x_te))
    assert fl.few_label(x_tr, y_tr, x_te, y_te, 2, ns=(20,), draws=3, methods=("centroid",))["centroid"]["20"]["f1_mean"] > 0.8


def test_files_class_map_and_excluded_stars(tmp_path):
    rng = np.random.default_rng(2)
    names = ["A", "B", "C"]
    centres = [np.array([0.0, 0, 0]), np.array([4.0, 0, 0]), np.array([0.0, 4, 0])]
    x_tr, y_tr = blobs([40, 40, 40], centres, rng)
    x_te, y_te = blobs([30, 30, 30], centres, rng)
    write_set(tmp_path / "good", x_tr, y_tr, x_te, y_te, names)
    # the second set holds the same stars in another order, with features that say nothing
    write_set(tmp_path / "noise", rng.normal(size=x_tr.shape), y_tr, rng.normal(size=x_te.shape), y_te, names, order=lambda n: np.arange(n)[::-1])
    (tmp_path / "map.json").write_text(json.dumps({"A": "A", "B": "B"}))
    (tmp_path / "skip.txt").write_text("test0\ntest1\n\ntest31\n")
    res = fl.main(["--sets", f"good={tmp_path / 'good'}", f"noise={tmp_path / 'noise'}", "--out", str(tmp_path / "out"), "--ns", "2", "10", "0", "--draws", "3",
                   "--class-map", str(tmp_path / "map.json"), "--exclude-ids", str(tmp_path / "skip.txt")])  # fmt: skip
    assert res["labels"] == ["A", "B"] and res["counts"]["train"] == dict(stars=80, dropped_by_class_map=40, dropped_by_exclude_ids=0)
    assert res["counts"]["test"] == dict(stars=57, dropped_by_class_map=30, dropped_by_exclude_ids=3)
    assert res["results"]["good"]["logistic"]["10"]["f1_mean"] > 0.95 > 0.75 > res["results"]["noise"]["logistic"]["10"]["f1_mean"]
    saved = json.load(open(tmp_path / "out" / "results.json"))
    assert saved["test_per_class"] == {"A": 28, "B": 29} and (tmp_path / "out" / "tables.md").read_text().count("| good |") == 2


def test_a_set_that_misses_stars_is_refused(tmp_path):
    rng = np.random.default_rng(3)
    x, y = blobs([10, 10], [np.zeros(2), np.ones(2)], rng)
    write_set(tmp_path / "a", x, y, x, y, ["A", "B"])
    write_set(tmp_path / "b", x[:15], y[:15], x, y, ["A", "B"])
    with pytest.raises(SystemExit, match="missing"):
        fl.main(["--sets", f"a={tmp_path / 'a'}", f"b={tmp_path / 'b'}", "--out", str(tmp_path / "out")])
    with pytest.raises(SystemExit, match="either"):
        fl.main(["--out", str(tmp_path / "out")])


def test_few_label_on_caches(tmp_path):
    train.main(MAE_ARGS + ["--steps", "2", "--out", str(tmp_path / "mae")])
    for name, extra in (("latents.pt", []), ("latents_test.pt", ["--splits", "test"])):
        encode.main(["--ckpt", str(tmp_path / "mae" / "mae.pt"), "--out", str(tmp_path / name), "--stride", "0.5", "--device", "cpu", "--workers", "0", "--batch-size", "16"] + extra)
    res = fl.main(["--latents", str(tmp_path / "latents.pt"), "--test-latents", str(tmp_path / "latents_test.pt"), "--out", str(tmp_path / "out"),
                   "--ns", "1", "2", "0", "--draws", "2", "--data", "sim", "--n-sim", "48"])  # fmt: skip
    assert set(res["results"]) == {"mean", "hand"}
    for feat in ("mean", "hand"):
        for m in fl.METHODS:
            assert 0.0 <= res["results"][feat][m]["2"]["f1_mean"] <= 1.0
    assert res["counts"]["test"]["stars"] == sum(res["test_per_class"].values()) > 0
