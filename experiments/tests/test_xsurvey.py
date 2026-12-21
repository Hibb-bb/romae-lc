"""CPU tests of the cross-survey evaluation: ``--surveys``, the latent caches per survey, the card
(``experiments.eval.card_xsurvey``) and the hand-feature baseline (``experiments.eval.rf_xsurvey``).

The data is a tiny fake copy of the ZTF-ATLAS-ASASSN-min2 layout, written to disk once per module:
the nested ``lightcurve`` struct with seven bands, Gaia ids, class names, periods, and some stars that
lack one survey. A second data root holds the same stars plus one more class, so its class numbers
differ from the first root's.
"""

from __future__ import annotations

import argparse
import json
import shutil

import numpy as np
import pytest
import torch

from experiments import train
from experiments.data import data_args_from, load_data, survey_list
from experiments.eval import card_xsurvey as cx
from experiments.eval import encode
from experiments.eval import rf_xsurvey
from experiments.eval.common_eval import star_tables
from experiments.tests._args import MAE_ARGS
from src import PC_BANDS, load_pc

BANDS = ("g_ZTF", "r_ZTF", "i_ZTF", "c_ATLAS", "o_ATLAS", "g_ASASSN", "V_ASASSN")
POINTS = dict(g_ZTF=60, r_ZTF=70, i_ZTF=20, c_ATLAS=25, o_ATLAS=30, g_ASASSN=50, V_ASASSN=40)
CLASSES = ("EA", "ROT", "RRAB")
SUPER = dict(EA="ECL", ROT="ROT", RRAB="RR", ACEP="CEP")
N = dict(train=36, validation=15, test=15)


def _shape(cls, phase):
    if cls == "EA":
        x = np.mod(phase + 0.5, 1.0) - 0.5
        return 0.8 * np.exp(-0.5 * (x / 0.05) ** 2)
    if cls == "RRAB":
        return 0.5 * (np.mod(phase, 1.0) - 0.5)
    return 0.2 * np.sin(2 * np.pi * phase)


def lacks(gid: int) -> str | None:
    """The survey a star has no points in: every 5th star has no ASAS-SN, else every 7th no ATLAS, else every 11th no ZTF."""
    return "ASASSN" if gid % 5 == 0 else "ATLAS" if gid % 7 == 0 else "ZTF" if gid % 11 == 0 else None


def _star(rng, gid, cls):
    """One row. Some stars lack a survey (``lacks``). A third of the stars have no ZTF i band."""
    period = float(dict(EA=rng.uniform(2, 5), RRAB=rng.uniform(0.4, 0.8), ROT=rng.uniform(8, 20), ACEP=rng.uniform(1, 2))[cls])
    lc = {}
    for b in BANDS:
        n = 0 if b.rsplit("_", 1)[1] == lacks(gid) or (b == "i_ZTF" and gid % 3 == 0) else POINTS[b]
        t = np.sort(rng.uniform(58000.0, 58400.0, n))
        unc = rng.uniform(0.01, 0.05, n)
        mag = 15.0 + _shape(cls, t / period + 0.1 * BANDS.index(b)) + unc * rng.standard_normal(n)
        lc[b] = dict(mjd=t.tolist(), mag=mag.tolist(), mag_unc=unc.tolist(), length=n)
        if "ATLAS" not in b:  # the ATLAS bands have no clean flag in the real data
            lc[b]["clean"] = (rng.uniform(size=n) > 0.05).tolist()
    return dict(gaia_dr3_source_id=str(4_000_000_000_000 + gid), period=period, class_str=cls, superclass_str=SUPER[cls], lightcurve=lc)


def make_root(path, extra_class=False):
    """A DatasetDict on disk. ``extra_class``: two more test stars of the class ACEP. ACEP sorts first,
    so every class number of this root is one higher than in the root without it."""
    import datasets

    seq = lambda t: datasets.Sequence(datasets.Value(t))
    band = lambda b: dict(mjd=seq("float64"), mag=seq("float64"), mag_unc=seq("float64"), length=datasets.Value("int64"), **({} if "ATLAS" in b else {"clean": seq("bool")}))
    features = datasets.Features(dict(gaia_dr3_source_id=datasets.Value("string"), period=datasets.Value("float64"), class_str=datasets.Value("string"),
                                      superclass_str=datasets.Value("string"), lightcurve={b: band(b) for b in BANDS}))
    rng = np.random.default_rng(0)
    gid, dd = 1, {}
    for split, n in N.items():
        rows = []
        for i in range(n):
            rows.append(_star(rng, gid, CLASSES[i % 3]))
            gid += 1
        dd[split] = rows
    if extra_class:
        dd["test"] += [_star(rng, 1000 + k, "ACEP") for k in (3, 4)]  # ids that lack no survey
    datasets.DatasetDict({s: datasets.Dataset.from_list(r, features=features) for s, r in dd.items()}).save_to_disk(str(path))
    return str(path)


def data_ns(root, **kw):
    return argparse.Namespace(**{**dict(data=root, classes=None, max_rows=None, min_points=8, n_sim=None, seed=0, norm_days=None), **kw})


@pytest.fixture(scope="module")
def roots(tmp_path_factory):
    d = tmp_path_factory.mktemp("min2")
    return make_root(d / "a"), make_root(d / "b", extra_class=True)


@pytest.fixture(scope="module")
def ckpt(roots, tmp_path_factory):
    """A toy encoder trained for two steps on every band of the fake data."""
    out = tmp_path_factory.mktemp("run")
    flags = [f for f in MAE_ARGS if f not in ("sim", "--n-sim", "48")]
    assert flags[0] == "--data"
    train.main(["--data", roots[0]] + flags[1:] + ["--steps", "2", "--out", str(out)])
    return out / "mae.pt"


ENC = ["--stride", "0.5", "--device", "cpu", "--workers", "0", "--batch-size", "32"]


@pytest.fixture(scope="module")
def caches(roots, ckpt):
    """Fit caches (train + validation) of ZTF, ASAS-SN and ATLAS from root a, and test caches of ZTF
    (root a) and ATLAS (root b, the root with other class numbers)."""
    d, out = ckpt.parent, {}
    for s in ("ZTF", "ASASSN", "ATLAS"):
        out[s] = d / f"latents_min2_{s}.pt"
        encode.main(["--ckpt", str(ckpt), "--surveys", s, "--out", str(out[s])] + ENC)
    out["ZTF_test"] = d / "latents_min2_ZTF_test.pt"
    encode.main(["--ckpt", str(ckpt), "--surveys", "ZTF", "--splits", "test", "--out", str(out["ZTF_test"])] + ENC)
    out["ATLAS_test_b"] = d / "latents_b_ATLAS_test.pt"
    encode.main(["--ckpt", str(ckpt), "--data", roots[1], "--surveys", "ATLAS", "--splits", "test", "--out", str(out["ATLAS_test_b"])] + ENC)
    return out


# ------------------------------------------------------------------------------------ survey selection


def test_surveys_keep_bands_and_ids(roots):
    full = {r.meta["id"]: r for r in load_pc(roots[0], "train", label_field="class_str", classes=CLASSES)}
    for survey, ids in (("ZTF", {0, 1, 2}), ("ATLAS", {3, 4}), ("ASASSN", {5, 6})):
        recs = load_pc(roots[0], "train", label_field="class_str", classes=CLASSES, surveys=(survey,))
        assert recs and all(set(np.unique(r.band)) <= ids for r in recs)
        assert all(PC_BANDS[b].endswith("_" + survey) for r in recs for b in np.unique(r.band))
        assert all(r.meta["surveys"] == (survey,) and r.meta["id"] for r in recs)
        for r in recs[:10]:  # the same points as in the full record, under the same band ids
            f = full[r.meta["id"]]
            m = np.isin(f.band, sorted(ids))
            assert r.n == int(m.sum()) and np.array_equal(r.band, f.band[m])
            assert np.allclose(r.y, f.y[m]) and np.allclose(r.t + r.meta["t0"], f.t[m] + f.meta["t0"], atol=1e-2)
    # a shorter band list is NOT the way to pick a survey: it numbers the bands again from 0
    short = load_pc(roots[0], "train", bands=("c_ATLAS", "o_ATLAS"), label_field="class_str", classes=CLASSES)
    assert set(np.unique(np.concatenate([r.band for r in short]))) == {0, 1}


def test_surveys_drop_stars_without_points(roots):
    all_ids = {r.meta["id"] for r in load_data(data_ns(roots[0]))["train"]}
    assert len(all_ids) == N["train"]
    for survey in ("ASASSN", "ATLAS", "ZTF"):
        got = {r.meta["id"] for r in load_data(data_ns(roots[0], surveys=[survey]))["train"]}
        lacking = {i for i in all_ids if lacks(int(i) - 4_000_000_000_000) == survey}
        assert lacking and got == all_ids - lacking, survey


def test_surveys_not_set_is_as_before(roots):
    base = argparse.Namespace(data=roots[0], classes=None, max_rows=None, min_points=8, n_sim=None, seed=0)  # a Namespace from before --surveys
    a = load_data(base)
    for ns in (data_ns(roots[0], surveys=None), data_ns(roots[0], surveys=["all"]), data_ns(roots[0], surveys=["ZTF", "ATLAS", "ASASSN"])):
        b = load_data(ns)
        assert b.classes == a.classes and b.wavelengths == a.wavelengths
        for split in ("train", "validation"):
            assert len(a[split]) == len(b[split])
            for x, y in zip(a[split], b[split]):
                assert x.meta["id"] == y.meta["id"] and x.label == y.label and x.period == y.period
                for k in ("t", "y", "err", "band"):
                    assert np.array_equal(getattr(x, k), getattr(y, k)), k
    assert a["train"][0].meta["surveys"] is None
    assert survey_list(None) is None and survey_list(["all"]) is None and survey_list(["ATLAS", "ZTF"]) == ("ZTF", "ATLAS")
    with pytest.raises(ValueError):
        survey_list(["LSST"])


def test_data_args_and_checkpoint(roots, ckpt, tmp_path):
    # an old checkpoint has no "surveys": it resolves to "not set"
    assert data_args_from({"data": "x"}).surveys is None
    assert data_args_from({"data": "x", "surveys": ["ZTF"]}).surveys == ["ZTF"]
    assert data_args_from({"data": "x"}, argparse.Namespace(surveys=["ATLAS"])).surveys == ["ATLAS"]
    # a run without --surveys does not save the key; a run with it does
    plain = torch.load(ckpt, map_location="cpu", weights_only=False)
    assert "surveys" not in plain["args"] and "surveys" not in json.load(open(ckpt.parent / "args.json"))
    flags = [f for f in MAE_ARGS if f not in ("sim", "--n-sim", "48")]
    train.main(["--data", roots[0], "--surveys", "ZTF"] + flags[1:] + ["--steps", "2", "--out", str(tmp_path / "ztf")])
    saved = torch.load(tmp_path / "ztf" / "mae.pt", map_location="cpu", weights_only=False)
    assert saved["args"]["surveys"] == ["ZTF"]
    recs = load_data(data_args_from(saved["args"]))["train"]
    assert all(set(np.unique(r.band)) <= {0, 1, 2} for r in recs)


# ---------------------------------------------------------------------------------------------- caches


def test_cache_has_ids_and_surveys(roots, caches):
    c = torch.load(caches["ATLAS"], map_location="cpu", weights_only=False)
    assert c["meta"]["surveys"] == ["ATLAS"] and c["meta"]["data"] == roots[0] and c["meta"]["classes"] == list(CLASSES)
    recs = load_data(data_ns(roots[0], surveys=["ATLAS"]))
    for split in ("train", "validation"):
        objs = c["objects"][split]
        assert objs["gaia_id"] == [r.meta["id"] for r in recs[split]]
        assert objs["fine"] == [r.meta["class_str"] for r in recs[split]]
        assert [CLASSES[i] for i in objs["label"].tolist()] == objs["fine"]
    info = json.load(open(caches["ATLAS"].with_suffix(".json")))
    sv = info["counts"]["stars_valid"]
    for split in ("train", "validation"):
        tab = cx.star_table(c, split)
        assert sv[split] == len(tab["ids"]) == tab["n_all"] - tab["n_no_window"] and 0 < sv[split] <= info["counts"]["objects"][split]
    # the other root numbers the classes differently, the names are the same
    b = torch.load(caches["ATLAS_test_b"], map_location="cpu", weights_only=False)
    assert b["meta"]["classes"] == ["ACEP", *CLASSES]
    ob = b["objects"]["test"]
    assert [b["meta"]["classes"][i] for i in ob["label"].tolist()] == ob["fine"] and "ACEP" in ob["fine"]


def test_old_cache_still_loads(ckpt, tmp_path):
    """A cache without the new fields (as written before 2026-11-23) works with the old readers. The
    cross-survey card says clearly that it needs a new one."""
    new = {}
    for name, splits in (("latents.pt", ["train", "validation"]), ("latents_test.pt", ["test"])):
        path = tmp_path / name
        encode.main(["--ckpt", str(ckpt), "--splits", *splits, "--out", str(path)] + ENC)
        c = torch.load(path, map_location="cpu", weights_only=False)
        assert c["meta"]["surveys"] is None
        new[name] = {s: list(o["gaia_id"]) for s, o in c["objects"].items()}
        for o in c["objects"].values():
            del o["gaia_id"], o["fine"]
        for k in ("data", "surveys", "classes"):
            del c["meta"][k]
        torch.save(c, path)
    _, _, tabs = star_tables(str(tmp_path / "latents.pt"), str(tmp_path / "latents_test.pt"))
    assert len(tabs["train"]["fine"]) > 0 and tabs["test"]["features"]["mean"].shape[1] == 24
    assert set(tabs["test"]["ids"]) <= set(new["latents_test.pt"]["test"])
    with pytest.raises(SystemExit):
        cx.load_cache(tmp_path / "latents.pt")


# ------------------------------------------------------------------------------------------- the card

PROBE = ["--epochs", "2", "--hidden", "16", "--batch-size", "16", "--seeds", "1", "2", "3"]


def test_card_end_to_end(caches, tmp_path):
    """Fit on ZTF + ASAS-SN (root a), score on ATLAS (root b), pair with ZTF."""
    res = cx.main(["--fit", str(caches["ZTF"]), str(caches["ASASSN"]), "--score", str(caches["ATLAS_test_b"]), "--pair-cache", str(caches["ZTF_test"]),
                   "--score-fit", str(caches["ATLAS"]), "--out", str(tmp_path), "--name", "toy"] + PROBE)  # fmt: skip
    assert json.load(open(tmp_path / "toy.json"))["name"] == "toy"
    assert res["labels"] == list(CLASSES)
    assert res["classes"]["only_in_score"] == ["ACEP"] and res["classes"]["only_in_fit"] == []
    n = res["n"]
    fit = [torch.load(caches[s], map_location="cpu", weights_only=False) for s in ("ZTF", "ASASSN")]
    assert n["train_stars"] == sum(len(c["objects"]["train"]["fine"]) for c in fit)  # one row per star and survey
    assert n["train_used"] == n["train_stars"] - n["train_no_valid_window"] and n["train_dropped_is_test_star"] == 0
    assert n["test_class_not_scored"] == 2 and n["probe_stars"]["class"]["test"] == n["test_used"] - 2
    for task, keys in (("class", ("macro_f1", "acc")), ("logp", ("r2", "rec10"))):
        r = res[task]["mean"]
        assert len(r["seeds"]) == 3 and all(np.isfinite(r["mean_std"][k]).all() for k in keys)
    assert 0.0 <= res["class"]["mean"]["mean_std"]["macro_f1"][0] <= 1.0
    # retrieval: ATLAS test stars against the ZTF vectors of the same stars (matched by Gaia id)
    ztf = set(cx.star_table(cx.load_cache(caches["ZTF_test"]), "test")["ids"])
    atl = set(cx.star_table(cx.load_cache(caches["ATLAS_test_b"]), "test")["ids"])
    r = res["retrieval"]
    assert r["n"] == len(ztf & atl) and 0 < r["n"] < len(atl)
    for kind in ("raw", "standardised"):
        for way in ("score_to_pair", "pair_to_score"):
            assert 0.0 <= r[kind][way]["top1"] <= r[kind][way]["top5"] <= 1.0 and 1 <= r[kind][way]["median_rank"] <= r["n"]
    sp = res["survey_probe"]
    assert 0.0 <= sp["balanced_accuracy"] <= 1.0 and sp["n_test_stars"] == r["n"] and sp["surveys"] == ["ATLAS", "ZTF"]


def test_card_scores_validation_stars(caches, tmp_path):
    """--score-split validation: the validation stars of the score cache are scored, the epoch is picked on a
    tenth of the fit train stars, and no star is on two sides. The default (test) is as before."""
    res = cx.main(["--fit", str(caches["ZTF"]), str(caches["ASASSN"]), "--score", str(caches["ATLAS"]), "--pair-cache", str(caches["ZTF"]),
                   "--score-split", "validation", "--out", str(tmp_path), "--name", "val"] + PROBE)  # fmt: skip
    assert res["score_split"] == "validation"
    atl = cx.star_table(cx.load_cache(caches["ATLAS"]), "validation")
    n = res["n"]
    assert n["test_stars"] == atl["n_all"] and n["test_used"] == len(atl["ids"])
    assert n["validation_stars"] == 0 and n["train_dropped_is_test_star"] == 0
    held = n["train_held_out_to_pick_the_epoch"]
    assert held > 0 and n["validation_used"] == held and n["train_used"] + held == n["train_stars"] - n["train_no_valid_window"]
    # the held-out part is cut by star: a star with a ZTF row and an ASAS-SN row has both on one side
    tr = [cx.star_table(cx.load_cache(caches[s]), "train") for s in ("ZTF", "ASASSN")]
    ids = np.concatenate([t["ids"] for t in tr])
    import zlib
    pick = np.array([zlib.crc32(i.encode()) % 10 == 0 for i in ids])
    assert pick.sum() == held and not set(ids[pick]) & set(ids[~pick])
    for task in ("class", "logp"):
        assert len(res[task]["mean"]["seeds"]) == 3
    # retrieval on the validation stars both surveys have
    ztf = set(cx.star_table(cx.load_cache(caches["ZTF"]), "validation")["ids"])
    assert res["retrieval"]["n"] == len(ztf & set(atl["ids"])) > 0
    # the default is the test split
    res = cx.main(["--fit", str(caches["ZTF"]), "--score", str(caches["ZTF_test"]), "--out", str(tmp_path), "--name", "t"] + PROBE)
    assert res["score_split"] == "test" and "train_held_out_to_pick_the_epoch" not in res["n"] and res["n"]["validation_stars"] > 0


def test_align_rows(caches, tmp_path):
    """--align: "none" is the card without the flag; centre, spread and rotation run and move the latents;
    the rotation lowers the fit error on the matched stars and needs a pair cache."""
    base = ["--fit", str(caches["ZTF"]), "--score", str(caches["ATLAS"]), "--pair-cache", str(caches["ZTF"]), "--score-split", "validation",
            "--out", str(tmp_path)] + PROBE  # fmt: skip
    plain = cx.main(base + ["--name", "plain"])
    assert "align" not in plain and "aligned" not in plain["retrieval"]
    none = cx.main(base + ["--name", "none", "--align", "none"])
    assert none["class"]["mean"]["mean_std"] == plain["class"]["mean"]["mean_std"]
    for kind in ("centre", "spread"):
        r = cx.main(base + ["--name", kind, "--align", kind])
        assert r["align"]["kind"] == kind and r["align"]["n_train_stars"] > 0
        assert 0.0 <= r["retrieval"]["aligned"]["score_to_pair"]["top1"] <= 1.0
        assert np.isfinite(r["class"]["mean"]["mean_std"]["macro_f1"]).all()
        assert r["logp"]["mean"]["mean_std"] != plain["logp"]["mean"]["mean_std"]  # the latents did move
    r = cx.main(base + ["--name", "rot", "--align", "rotation"])
    assert r["align"]["n_matched"] > 0 and r["align"]["fit_error_after"] <= r["align"]["fit_error_before"]
    with pytest.raises(SystemExit, match="needs --pair-cache"):
        cx.main(["--fit", str(caches["ZTF"]), "--score", str(caches["ATLAS"]), "--score-split", "validation", "--out", str(tmp_path),
                 "--name", "rot2", "--align", "rotation"] + PROBE)  # fmt: skip


def test_align_rotation_finds_a_known_rotation():
    """Score survey = the pair survey turned by a known rotation, shifted and stretched: the move brings it back."""
    rng = np.random.default_rng(0)
    d, n = 6, 400
    q, _ = np.linalg.qr(rng.standard_normal((d, d)))
    zb = rng.standard_normal((n, d)).astype(np.float32)
    za = (zb @ q.T * 2.0 + 3.0).astype(np.float32)

    def cache(z, path):
        ids = [str(i) for i in range(n)]
        return dict(z=torch.from_numpy(z), n_tokens=torch.full((n,), 99), start=torch.zeros(n), splits={"train": [0, n]}, ptr={"train": torch.arange(n + 1)},
                    objects={"train": dict(gaia_id=ids, fine=["A"] * n, period=torch.ones(n))}, meta=dict(min_tokens=1), path=path)

    a, b = cache(za, "a"), cache(zb, "b")
    mu, sd = torch.from_numpy(zb).mean(0), torch.from_numpy(zb).std(0) + 1e-6
    move, info = cx.make_align(argparse.Namespace(align="rotation", pair_fit=None), a, b, [], mu, sd, set())
    assert info["n_matched"] == n and info["fit_error_after"] < 0.01 < info["fit_error_before"]
    err = np.abs(move(za) - (zb - mu.numpy()) / sd.numpy())  # not exact: the scatter is taken per dimension
    assert err.mean() < 0.05 and err.max() < 0.3


def _class_vectors(path, out):
    """A copy of a cache whose window latents are a one-hot vector of the star's class NAME."""
    c = torch.load(path, map_location="cpu", weights_only=False)
    names = ["ACEP", *CLASSES]
    for split, objs in c["objects"].items():
        ptr = c["ptr"][split]
        for i, name in enumerate(objs["fine"]):
            c["z"][int(ptr[i]) : int(ptr[i + 1])] = torch.nn.functional.one_hot(torch.tensor(names.index(name)), c["z"].shape[1]).half()
    torch.save(c, out)
    return str(out)


def test_labels_are_matched_by_name(caches, tmp_path):
    """The fit cache and the score cache number the classes differently. Latents that hold the class
    name give a perfect score only when the labels are compared by name."""
    fit = _class_vectors(caches["ZTF"], tmp_path / "fit.pt")
    score = _class_vectors(caches["ATLAS_test_b"], tmp_path / "score.pt")
    a = torch.load(fit, map_location="cpu", weights_only=False)["objects"]["train"]
    b = torch.load(score, map_location="cpu", weights_only=False)["objects"]["test"]
    num_a = {n: l for n, l in zip(a["fine"], a["label"].tolist())}
    num_b = {n: l for n, l in zip(b["fine"], b["label"].tolist())}
    assert all(num_b[c] == num_a[c] + 1 for c in CLASSES)  # the integer labels disagree
    res = cx.main(["--fit", fit, "--score", score, "--tasks", "class", "--out", str(tmp_path), "--epochs", "30", "--hidden", "32", "--batch-size", "8", "--seeds", "1", "2", "3"])
    assert res["class"]["mean"]["mean_std"]["macro_f1"][0] > 0.99 and res["class"]["mean"]["mean_std"]["acc"][0] > 0.99
    assert "retrieval" not in res and "survey_probe" not in res
    assert len(list(tmp_path.glob("*_ZTF_to_ATLAS.json"))) == 1  # the default name: RUN_FIT_to_SCORE


def test_retrieval_and_survey_probe_on_copies(caches, tmp_path):
    """The pair cache is a copy of the score cache: every star finds itself, and no probe can tell the
    two "surveys" apart."""
    pair, pair_fit = tmp_path / "pair_test.pt", tmp_path / "pair_fit.pt"
    shutil.copy(caches["ZTF_test"], pair)
    shutil.copy(caches["ZTF"], pair_fit)
    res = cx.main(["--fit", str(caches["ZTF"]), "--score", str(caches["ZTF_test"]), "--pair-cache", str(pair), "--pair-fit", str(pair_fit),
                   "--tasks", "class", "--out", str(tmp_path), "--name", "copy"] + PROBE)  # fmt: skip
    r = res["retrieval"]
    assert r["n"] == res["n"]["test_used"] > 5
    for kind in ("raw", "standardised"):
        for way in ("score_to_pair", "pair_to_score"):
            assert r[kind][way]["top1"] == 1.0 and r[kind][way]["median_rank"] == 1.0
    assert abs(res["survey_probe"]["balanced_accuracy"] - 0.5) < 1e-9
    assert res["survey_probe"]["score_fit"] == str(caches["ZTF"])  # found among the --fit caches
    # without a train cache of the pair survey the survey probe is skipped, retrieval still runs
    res = cx.main(["--fit", str(caches["ASASSN"]), "--score", str(caches["ZTF_test"]), "--pair-cache", str(pair), "--tasks", "class", "--out", str(tmp_path), "--name", "skip"] + PROBE)
    assert "retrieval" in res and "survey_probe" not in res


def test_retrieval_and_probe_numbers():
    rng = np.random.default_rng(0)
    a = rng.standard_normal((200, 16))
    near = cx.retrieval(a, a + 0.01 * rng.standard_normal(a.shape))
    assert near["top1"] == 1.0 and near["median_rank"] == 1.0
    far = cx.retrieval(a, rng.standard_normal(a.shape))
    assert far["top1"] < 0.1 and 50 < far["median_rank"] < 150
    # two "surveys" that differ by a constant shift are told apart
    b = a + 3.0
    assert cx.survey_probe(a[:150], b[:150], a[150:], b[150:])["balanced_accuracy"] > 0.95
    ia, ib = cx.match(np.array(["x", "y", "z"], dtype=object), np.array(["z", "q", "x"], dtype=object))
    assert ia.tolist() == [0, 2] and ib.tolist() == [2, 0]
    labels, info = cx.class_list(["EA", "ROT", "RRab-Blazhko", "RRD"], ["ROT", "EA", "ACEP"])
    assert labels == ["EA", "ROT"] and info == dict(only_in_fit=["RRD"], only_in_score=["ACEP"])


# ----------------------------------------------------------------------------------- the hand baseline

GRID = ["--grid", '{"n_estimators": [10], "max_depth": [3, null]}', "--n-jobs", "2"]


def test_hand_baseline(roots, tmp_path):
    # fit on ZTF + ASAS-SN, test on ATLAS: one row per star and survey
    res = rf_xsurvey.main(["--data", roots[1], "--fit-surveys", "ZTF", "ASASSN", "--score-survey", "ATLAS", "--out", str(tmp_path / "x")] + GRID)
    n_fit = sum(len(load_data(data_ns(roots[1], surveys=[s]))["train"]) for s in ("ZTF", "ASASSN"))
    assert res["n"]["train_rows"] == n_fit and res["n"]["test_class_not_scored"] == 2  # the two ACEP test stars
    assert res["labels"] == list(CLASSES) and res["classes"]["only_in_score"] == ["ACEP"]
    r = res["results"]["hand"]
    assert r["dim"] == 34 and len(r["seeds"]) == 3 and 0.0 <= r["f1_mean"] <= 1.0 and r["validation_macro_f1"] is not None
    assert np.isfinite(res["logp"]["mean_std"]["r2"][0]) and 0.0 <= res["logp"]["mean_std"]["rec10"][0] <= 1.0
    for name in ("results.json", "confusion_hand.png", "report_hand.csv"):
        assert (tmp_path / "x" / name).is_file(), name
    # one survey against itself, with the per-band features of classify_rf
    res = rf_xsurvey.main(["--data", roots[0], "--fit-surveys", "ATLAS", "--score-survey", "ATLAS", "--layout", "band", "--skip-hpo", "--no-period", "--n-jobs", "2", "--out", str(tmp_path / "y")])
    assert res["results"]["hand"]["dim"] == 4 + 10 * 2 and "logp" not in res
    with pytest.raises(SystemExit):
        rf_xsurvey.main(["--data", roots[0], "--fit-surveys", "ZTF", "--score-survey", "ATLAS", "--layout", "band", "--out", str(tmp_path / "z")])
    # the features do not name a band: an ATLAS record and the same record under ZTF band ids give the same numbers
    rec = load_data(data_ns(roots[0], surveys=["ATLAS"]))["train"][0]
    from dataclasses import replace

    assert np.array_equal(rf_xsurvey.slot_features(rec), rf_xsurvey.slot_features(replace(rec, band=rec.band - 3)))


# ---- the fair table: encode --bands / --half and experiments.eval.retrieval_pairs


def test_subset_points_bands_and_halves(roots):
    rec = load_data(data_ns(roots[0]), splits=("test",))["test"][0]
    g, r = PC_BANDS.index("g_ZTF"), PC_BANDS.index("r_ZTF")
    only = encode.subset_points(rec, [g])
    assert set(only.band.tolist()) == {g} and len(only.t) == int((rec.band == g).sum())
    assert np.array_equal(only.y, rec.y[rec.band == g])  # the values are not scaled again
    odd, even = encode.subset_points(rec, [g, r], "odd"), encode.subset_points(rec, [g, r], "even")
    assert len(odd.t) + len(even.t) == int(np.isin(rec.band, [g, r]).sum())
    for b in (g, r):  # the halves share no point, and each is every second point in time order
        to, te = np.sort(odd.t[odd.band == b]), np.sort(even.t[even.band == b])
        assert not set(to.tolist()) & set(te.tolist())
        assert np.array_equal(np.sort(np.concatenate([to, te])), np.sort(rec.t[rec.band == b]))
        assert to[0] < te[0] and abs(len(to) - len(te)) <= 1
    with pytest.raises(ValueError):
        encode.subset_points(rec, None, "third")


def test_fair_table_end_to_end(roots, ckpt, tmp_path):
    from experiments.eval import retrieval_pairs as rp

    def cache(name, *flags):
        out = tmp_path / f"{name}.pt"
        encode.main(["--ckpt", str(ckpt), "--data", str(roots[0]), "--surveys", "all", "--splits", "test", "--out", str(out), "--device", "cpu", *flags])
        return str(out)

    g = cache("g", "--bands", "g_ZTF")
    meta = torch.load(g, weights_only=False)["meta"]
    assert meta["bands"] == ["g_ZTF"] and meta["half"] is None
    odd, even = cache("odd", "--bands", "r_ZTF", "--half", "odd"), cache("even", "--bands", "r_ZTF", "--half", "even")
    assert torch.load(odd, weights_only=False)["meta"]["half"] == "odd"
    res = rp.main(["--pair", "ceiling", odd, even, "--pair", "same", g, g, "--name", "t", "--out", str(tmp_path)])
    assert res["same_stars"] and res["n_common"] >= 2
    rows = res["pairs"]
    assert rows["ceiling"]["n"] == rows["same"]["n"] == res["n_common"]  # every row on the same stars
    assert rows["same"]["raw"]["top1"] == 1.0 and rows["same"]["centred"]["median_rank"] == 1.0  # a cache against itself
    assert (tmp_path / "t_pairs.json").exists()
    with pytest.raises(SystemExit):
        encode.main(["--ckpt", str(ckpt), "--data", str(roots[0]), "--splits", "test", "--out", str(tmp_path / "x.pt"), "--device", "cpu", "--bands", "g_NOPE"])


def test_side_probe_and_centring():
    from experiments.eval import retrieval_pairs as rp

    rng = np.random.default_rng(0)
    a = rng.standard_normal((200, 8))
    assert abs(rp.side_probe(a, a + 0.01 * rng.standard_normal(a.shape)) - 0.5) < 0.12  # the same vectors: chance
    assert rp.side_probe(a, a + 3.0) > 0.95                                               # a constant shift: told apart at once
    row = rp.pair_row(a, a + 3.0)
    assert row["centred"]["top1"] == 1.0 and row["n"] == 200                              # and centring takes it off


def test_joined_data_gives_the_records_of_the_merged_set(roots, tmp_path):
    """``--data A+B+C``: three sets with one survey each, joined star by star, give the records of the set
    that holds all three; with --surveys only those bands; a single path is read as before."""
    import datasets

    from experiments.data import data_sources, load_data

    whole = datasets.load_from_disk(roots[0])
    paths = []
    for survey in ("ZTF", "ATLAS", "ASASSN"):
        def only(row, survey=survey):
            for b, v in row["lightcurve"].items():
                if b.rsplit("_", 1)[1] != survey:
                    row["lightcurve"][b] = {k: ([] if isinstance(x, list) else 0) for k, x in v.items()}
            return row

        whole.map(only).save_to_disk(str(tmp_path / survey))
        paths.append(str(tmp_path / survey))
    joined = "+".join(paths)
    assert data_sources(roots[0]) == [roots[0]] and data_sources(joined) == paths
    for kw in ({}, dict(surveys=["ZTF", "ASASSN"]), dict(norm="asinh", norm_soft=0.05)):
        a = load_data(data_ns(roots[0], **kw), splits=("train", "validation", "test"))
        b = load_data(data_ns(joined, **kw), splits=("train", "validation", "test"))
        assert a.classes == b.classes
        for split in ("train", "validation", "test"):
            x = {r.meta["id"]: r for r in a[split]}
            y = {r.meta["id"]: r for r in b[split]}
            assert x.keys() == y.keys() and len(x) > 0
            for i, r in x.items():
                q = y[i]
                assert np.array_equal(r.band, q.band) and np.array_equal(r.t, q.t) and np.array_equal(r.y, q.y) and np.array_equal(r.err, q.err)
                assert (r.label, r.period, r.meta["t0"]) == (q.label, q.period, q.meta["t0"])
