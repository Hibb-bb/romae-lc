"""CPU tests of the matched-star analysis (``experiments.eval.matched``) and of ``card_xsurvey --save-pred``."""

from __future__ import annotations

import json

import numpy as np

from experiments.eval import card_xsurvey as cx
from experiments.eval import matched
from experiments.tests.test_xsurvey import PROBE, caches, ckpt, roots  # noqa: F401  (fixtures)


def test_four_way_and_f1():
    a = np.array([1, 1, 0, 0, 1, 0], bool)
    r = matched.four_way(a, a)
    assert r["both_right"] == 0.5 and r["both_wrong"] == 0.5 and r["only_a_right"] == 0 and abs(r["phi"] - 1) < 1e-12
    assert r["b_wrong_given_a_wrong"] == 1.0 and r["b_wrong_given_a_right"] == 0.0
    r = matched.four_way(a, ~a)
    assert r["both_wrong"] == 0 and abs(r["phi"] + 1) < 1e-12
    from sklearn.metrics import f1_score

    rng = np.random.default_rng(0)
    y, p = rng.integers(0, 4, 200), rng.integers(0, 5, 200)
    assert abs(matched.macro_f1(y, p, 5) - f1_score(y, p, average="macro", labels=list(range(5)), zero_division=0)) < 1e-12


def _pred(path, ids, fine, labels, pred, logp, logp_pred):
    np.savez(path, ids=np.array(ids, dtype=str), fine=np.array(fine, dtype=str), labels=np.array(labels, dtype=str), class_pred=np.array(pred),
             logp=np.array(logp, float), logp_pred=np.array(logp_pred, float))  # fmt: skip


def test_errors_on_known_answers(tmp_path):
    """Four stars in both files (in another order), one star only in A. A is right on s1..s3, B on s1 and s4,
    the strict readout only on s1. The class lists differ in order and B has one class more."""
    ids_a, fine_a = ["s1", "s2", "s3", "s4", "s9"], ["EA", "EA", "RR", "RR", "EA"]
    _pred(tmp_path / "a.npz", ids_a, fine_a, ["EA", "RR"], [[0, 0, 1, 0, 0]], [0, 0, 0, 0, 0], [[0, 0, 0, 1, 0]])
    ids_b, fine_b = ["s4", "s3", "s2", "s1"], ["RR", "RR", "EA", "EA"]
    _pred(tmp_path / "b.npz", ids_b, fine_b, ["CEP", "RR", "EA"], [[1, 2, 1, 2]], [0, 0, 0, 0], [[1, 1, 0, 0]])
    _pred(tmp_path / "s.npz", ids_b, fine_b, ["EA", "RR"], [[0, 0, 1, 0]], [0, 0, 0, 0], [[1, 1, 1, 1]])
    res = matched.main(["errors", "--a", str(tmp_path / "a.npz"), "--b", str(tmp_path / "b.npz"), "--b-strict", str(tmp_path / "s.npz"),
                        "--names", "ZTF", "ATLAS", "--boot", "20", "--out", str(tmp_path / "o.json")])  # fmt: skip
    assert json.load(open(tmp_path / "o.json"))["a"] == "ZTF"
    c = res["class"]
    assert res["n_stars_in"] == dict(a=5, b=4, b_strict=4, in_all=4) and c["labels"] == ["EA", "RR"] and c["n_stars"] == 4
    assert c["scores"]["a"]["acc"] == 0.75 and c["scores"]["b"]["acc"] == 0.5 and c["scores"]["b_strict"]["acc"] == 0.25
    g = c["agreement"]
    assert (g["both_right"], g["only_a_right"], g["only_b_right"], g["both_wrong"]) == (0.25, 0.5, 0.25, 0.0)
    assert abs(c["costs"]["data"]["acc"] - 0.25) < 1e-12 and abs(c["costs"]["shift"]["acc"] - 0.25) < 1e-12
    assert c["per_class"]["EA"] == dict(n=2, a=1.0, b=0.5, b_strict=0.5) and c["per_class"]["RR"]["a"] == 0.5
    p = res["period"]
    assert p["n_stars"] == 4 and p["scores"]["a"]["within"] == 0.75 and p["scores"]["b"]["within"] == 0.5 and p["scores"]["b_strict"]["within"] == 0.0
    assert p["agreement"]["both_right"] == 0.5 and p["agreement"]["only_a_right"] == 0.25


def test_agree_periods():
    p = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    pa = np.array([1.0, 2.0, 6.0, 8.0, np.nan])
    pb = np.array([1.0, 4.0, 6.0, 4.0, 5.0])
    r = matched.agree(pa, pb, p)
    assert r["n_both"] == 4 and r["a_vs_catalogue"]["strict"][0] == 0.5 and r["b_vs_catalogue"]["strict"][0] == 0.5
    assert r["a_vs_b"]["strict"][0] == 0.5 and r["a_vs_b"]["alias"][0] == 1.0
    assert r["hits_10"]["both_right"] == 0.25 and r["both_miss_but_agree_10"] == 1.0


def test_save_pred_and_matched_end_to_end(caches, tmp_path):  # noqa: F811
    """card_xsurvey --save-pred keeps the scores, and its files go through matched errors with the caches."""
    base = ["--fit", str(caches["ZTF"]), "--score", str(caches["ZTF"]), "--score-split", "validation", "--test-ids-from", str(caches["ATLAS"]),
            "--out", str(tmp_path)] + PROBE  # fmt: skip
    plain = cx.main(base + ["--name", "plain"])
    saved = cx.main(base + ["--name", "saved", "--save-pred", str(tmp_path / "a.npz")])
    for task in ("class", "logp"):
        assert saved[task]["mean"]["mean_std"] == plain[task]["mean"]["mean_std"]
    d = np.load(tmp_path / "a.npz")
    assert d["class_pred"].shape == (3, len(d["ids"])) and d["logp_pred"].shape == (3, len(d["ids"])) and len(d["ids"]) == saved["n"]["test_used"]
    ok = np.isin(d["fine"], d["labels"])
    assert (d["class_pred"][:, ok] >= 0).all() and (d["class_pred"][:, ~ok] == -1).all()
    acc = np.mean([(d["labels"][d["class_pred"][s, ok]] == d["fine"][ok]).mean() for s in range(3)])
    assert abs(acc - saved["class"]["mean"]["mean_std"]["acc"][0]) < 1e-9
    cx.main(["--fit", str(caches["ATLAS"]), "--score", str(caches["ATLAS"]), "--score-split", "validation", "--test-ids-from", str(caches["ZTF"]),
             "--out", str(tmp_path), "--name", "b", "--save-pred", str(tmp_path / "b.npz")] + PROBE)  # fmt: skip
    cx.main(["--fit", str(caches["ZTF"]), str(caches["ASASSN"]), "--score", str(caches["ATLAS"]), "--score-split", "validation", "--test-ids-from", str(caches["ZTF"]),
             "--out", str(tmp_path), "--name", "s", "--save-pred", str(tmp_path / "s.npz")] + PROBE)  # fmt: skip
    res = matched.main(["errors", "--a", str(tmp_path / "a.npz"), "--b", str(tmp_path / "b.npz"), "--b-strict", str(tmp_path / "s.npz"),
                        "--cache-a", str(caches["ZTF"]), "--cache-b", str(caches["ATLAS"]), "--boot", "10", "--out", str(tmp_path / "m.json")])  # fmt: skip
    c = res["class"]
    assert c["n_stars"] > 0 and len(c["by_points_of_b"]) == 4 and sum(r["n"] for r in c["by_points_of_b"]) == c["n_stars"]
    g = c["agreement"]
    assert abs(g["both_right"] + g["only_a_right"] + g["only_b_right"] + g["both_wrong"] - 1) < 1e-9
