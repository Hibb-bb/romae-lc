"""CPU tests of ``experiments.eval.starembed_hand``: the joined table, and (when the StarEmbed checkout and its
packages are here) the features of one star against a direct call of the StarEmbed functions."""

from pathlib import Path

import numpy as np
import pytest

from experiments.eval import starembed_hand as sh


def test_joined_table(tmp_path):
    f = tmp_path / "feats"
    f.mkdir()
    np.savez(f / "A_train.npz", x=np.array([[1.0, 2.0], [3.0, 4.0]]), ids=np.array(["s1", "s2"]), fine=np.array(["EA", "ROT"]), columns=np.array(["a_1", "a_2"]), bands=np.array(["a"]))
    np.savez(f / "B_train.npz", x=np.array([[9.0], [7.0]]), ids=np.array(["s3", "s1"]), fine=np.array(["RRAB", "EA"]), columns=np.array(["b_1"]), bands=np.array(["b"]))
    one = sh.load_set(str(tmp_path), "A", "train")
    assert one["x"].shape == (2, 2) and one["columns"] == ["a_1", "a_2"]
    t = sh.load_set(str(tmp_path), "A+B", "train")
    assert t["ids"].tolist() == ["s1", "s2", "s3"] and t["fine"].tolist() == ["EA", "ROT", "RRAB"] and t["columns"] == ["a_1", "a_2", "b_1"]
    assert np.array_equal(t["x"], np.array([[1.0, 2.0, 7.0], [3.0, 4.0, -1.0], [-1.0, -1.0, 9.0]]))  # -1: the star is not in that part
    with pytest.raises(SystemExit):
        sh.load_set(str(tmp_path), "C", "train")


def test_features_are_those_of_starembed():
    pytest.importorskip("FATS")
    pytest.importorskip("light_curve")
    if not (Path(sh.STAREMBED) / "src/model/handcrafted_features/extract_feats.py").is_file():
        pytest.skip("no StarEmbed checkout")
    from types import SimpleNamespace

    ef = sh.starembed_module(sh.STAREMBED)
    rng = np.random.default_rng(0)
    n = 120
    mjd = np.sort(rng.uniform(58000, 58400, n))
    mag = 14 + 0.3 * np.sin(2 * np.pi * mjd / 0.7) + 0.02 * rng.normal(size=n)
    band = np.array([0] * 80 + [1] * 40)
    order = rng.permutation(n)  # the record is not sorted by time
    rec = SimpleNamespace(y=(-mag[order]).astype(np.float32), err=np.full(n, 0.02, dtype=np.float32), band=band[order], meta=dict(mjd=mjd[order]))
    curves = sh.band_curves(rec, [0, 1, 2])
    assert curves[2] is None and len(curves[0]["mjd"]) == 80 and np.all(np.diff(curves[0]["mjd"]) > 0)
    assert np.allclose(curves[0]["target"], np.sort(mag[order][band[order] == 0][np.argsort(mjd[order][band[order] == 0])])[np.argsort(np.argsort(curves[0]["target"]))], atol=1e-5)
    x = sh.star_features((sh.STAREMBED, curves))
    nf, nl = len(ef.FATS_feature_names), len(ef.LC_extractor.names)
    assert x.shape == (3 * (nf + nl),)
    assert np.all(x[2 * nf : 3 * nf] == -1) and np.all(x[3 * nf + 2 * nl :] == -1)  # the band without points
    assert np.allclose(x[3 * nf : 3 * nf + nl], ef.calc_LC_features(curves[0]), equal_nan=True)  # the same numbers as a direct call
    assert abs(x[3 * nf + list(ef.LC_extractor.names).index("mean")] - mag[order][band[order] == 0].mean()) < 1e-3  # magnitudes, not minus magnitudes
