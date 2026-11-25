"""The sparse test on the period side: the points reader, the reference methods, the detection
limit, the tables by N, and the GPU fall-back per method."""

from __future__ import annotations

import json
import math

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from period import check_gpu, reference, run_baselines, run_points, score
from period.grid import frequency_grid
from period.io import META_KEY, PartWriter, make_row, read_candidates, read_meta, schema
from period.methods import Result, run_method
from period.points import merge_bands, n_obs_key, read_points, split_bands

from .conftest import band_cell, shape, write_dataset

WINDOW = 250.0


def window_star(kind: str, period: float, n: int, seed: int, noise: float = 0.02, amp: float = 1.0):
    """Flat point lists of one 250-day window in two bands with different means."""
    rng = np.random.default_rng(seed)
    t = np.sort(rng.uniform(0.0, WINDOW, n)) + 59000.0
    band = np.where(rng.uniform(size=n) < 0.5, "g_ZTF", "r_ZTF")
    mag = 15.0 + 0.4 * (band == "r_ZTF") + amp * shape(kind, np.mod(t / period, 1.0)) + noise * rng.normal(size=n)
    return t, mag, np.full(n, noise), band


STARS = (  # (id, kind, period, class, superclass, noise)
    ("1", "sine", 0.737, "RRC", "RR", 0.02),
    ("2", "eclipse", 1.613, "EA", "ECL", 0.02),
    ("3", "sine", 2.9, "ROT", "ROT", 0.02),
    ("4", "sine", 0.412, "RRC", "RR", 1.0),  # buried in noise: no method can find it
)
NS = ("16", "32", "64", "all")


def write_points(path, stars=STARS, ns=NS, n_all=200, data=None):
    """A points file as ``experiments.eval.period_windows`` writes it: nested subsets, sorted in time."""
    rows = []
    for k, (gid, kind, period, fine, coarse, noise) in enumerate(stars):
        t, mag, err, band = window_star(kind, period, n_all, seed=20 + k, noise=noise)
        perm = np.random.default_rng(k).permutation(n_all)
        for label in ns:
            i = np.sort(perm[: n_all if label == "all" else int(label)])
            rows.append(dict(gaia_id=gid, class_str=fine, superclass_str=coarse, period_true=period, survey="ZTF",
                             n_obs=label, n_points=len(i), n_window=n_all, window_start=59000.0, window=WINDOW,
                             mjd=t[i].tolist(), mag=mag[i].tolist(), mag_err=err[i].tolist(), band=band[i].tolist()))
    table = pa.Table.from_pylist(rows)
    meta = {"data": data, "split": "test", "p_min": 0.02, "p_max": 500.0}
    pq.write_table(table.replace_schema_metadata({META_KEY.decode(): json.dumps(meta)}), str(path))
    return path


@pytest.fixture(scope="module")
def train_root(tmp_path_factory):
    """A train split with labels only (empty light curves): many RR near 0.55 d, ECL near 1.6 d and 0.35 d."""
    rng = np.random.default_rng(3)
    rows = []
    for coarse, fine, centre, n in (("RR", "RRAB", 0.55, 60), ("ECL", "EW", 0.35, 90), ("ECL", "EA", 1.6, 40)):
        for p in centre * np.exp(0.01 * rng.normal(size=n)):
            cell = band_cell([], [], [], clean=[])
            rows.append({"gaia_dr3_source_id": str(len(rows)), "period": float(p), "class_str": fine,
                         "superclass_str": coarse, "lightcurve": {"g_ZTF": cell, "r_ZTF": cell, "o_ATLAS": None}})
    rows.append({"gaia_dr3_source_id": "x", "period": None, "class_str": "?", "superclass_str": "?",
                 "lightcurve": {"g_ZTF": None, "r_ZTF": None, "o_ATLAS": None}})
    return write_dataset(tmp_path_factory.mktemp("train"), rows, split="train")


@pytest.fixture(scope="module")
def points_file(tmp_path_factory, train_root):
    return write_points(tmp_path_factory.mktemp("points") / "points_test_ZTF.parquet", data=str(train_root))


# --- the reader ---------------------------------------------------------------


def test_points_reader(points_file):
    rows, meta = read_points(points_file)
    assert len(rows) == len(STARS) * len(NS) and meta["split"] == "test"
    assert [r.n_obs for r in rows[:4]] == list(NS) and [r.n_points for r in rows[:4]] == [16, 32, 64, 200]
    r = rows[3]
    assert (r.gaia_id, r.period, r.class_str, r.superclass_str, r.survey) == ("1", 0.737, "RRC", "RR", "ZTF")
    assert set(r.bands) == {"g_ZTF", "r_ZTF"} and 240 < r.baseline <= WINDOW
    for t, y, e in r.bands.values():
        assert np.all(np.diff(t) >= 0) and t.dtype == np.float64 and np.all(e == 0.02) and 14 < y.mean() < 16
    # the points of a smaller N are among the points of a larger N
    times = [set(np.concatenate([b[0] for b in x.bands.values()]).tolist()) for x in rows[:4]]
    assert times[0] < times[1] < times[2] < times[3]
    with pytest.raises(ValueError, match="not a points file"):
        pq.write_table(pa.table({"gaia_id": ["1"]}), str(points_file.parent / "bad.parquet"))
        read_points(points_file.parent / "bad.parquet")
    assert sorted(["all", "128", "", "16", "64"], key=n_obs_key) == ["16", "64", "128", "all", ""]


def test_split_and_merge_bands():
    bands = split_bands([3.0, 1.0, 2.0, 4.0], [10.0, 12.0, 20.0, 22.0], [0.1, 0.1, 0.2, 0.2], ["g", "g", "r", "r"])
    assert list(bands) == ["g", "r"] and bands["g"][0].tolist() == [1.0, 3.0] and bands["g"][1].tolist() == [12.0, 10.0]
    merged = merge_bands(bands)
    assert list(merged) == ["g+r"]
    t, y, e = merged["g+r"]
    assert t.tolist() == [1.0, 2.0, 3.0, 4.0] and np.allclose(y, [1.0, -1.0, -1.0, 1.0]) and e.tolist() == [0.1, 0.2, 0.1, 0.2]
    assert merge_bands({"g": bands["g"]}) == {"g": bands["g"]}  # one band stays as it is


# --- ls_double ----------------------------------------------------------------


def _series(kind, period, n, seed):
    t, mag, err, band = window_star(kind, period, n, seed)
    return merge_bands(split_bands(t, mag, err, band))


def test_ls_double_doubles_an_eclipsing_shape_and_not_a_sine():
    grid = frequency_grid(WINDOW)
    # two dips of different depth: Lomb-Scargle puts half the period first
    bands = _series("eclipse", 1.613, 240, seed=5)
    ls = run_method("nifty_ls", bands, grid, 5)
    assert abs(ls.periods[0] - 1.613 / 2) < 0.01 * 1.613 / 2
    t, y, e = next(iter(bands.values()))
    periods, scores, info = reference.ls_double(ls.periods, ls.scores, t, y, e, p_max=grid.p_max)
    assert info["doubled"] and info["stat"] > reference.DOUBLE_THRESHOLD
    assert abs(periods[0] - 1.613) < 0.01 * 1.613 and len(periods) == len(ls.periods) == len(scores)
    assert np.allclose(periods[1:], ls.periods[:-1])  # the other candidates follow
    res = run_points.run_ls_double(bands, grid, 5, "cpu", True, reference.DOUBLE_THRESHOLD, ls)
    assert res.method == "ls_double" and np.allclose(res.periods, periods) and res.seconds >= ls.seconds
    # a sine: the two halves of the double cycle agree, the first candidate stays
    n_doubled = 0
    for seed in range(20):
        bands = _series("sine", 0.737, 240, seed=100 + seed)
        ls = run_method("nifty_ls", bands, grid, 5)
        t, y, e = next(iter(bands.values()))
        periods, _, info = reference.ls_double(ls.periods, ls.scores, t, y, e, p_max=grid.p_max)
        assert abs(ls.periods[0] - 0.737) < 0.01
        n_doubled += info["doubled"]
        assert info["doubled"] or np.array_equal(periods, ls.periods)
    assert n_doubled <= 1
    # the threshold is a parameter
    assert not reference.ls_double([1.613 / 2], [1.0], *next(iter(_series("eclipse", 1.613, 240, 5).values())), threshold=1e9)[2]["doubled"]


def test_ls_double_guards():
    rng = np.random.default_rng(0)
    t = np.sort(rng.uniform(0, WINDOW, 200))
    e = np.full(200, 0.02)
    y = 0.3 * np.sin(2 * np.pi * t / 90.0) + 0.001 * t + e * rng.normal(size=200)  # a slow sine with a drift
    # 2 x 90 d does not fit twice into 250 d: no test, the list stays
    periods, _, info = reference.ls_double([90.0, 10.0], [1.0, 0.5], t, y, e)
    assert not info["doubled"] and periods.tolist() == [90.0, 10.0] and math.isnan(info["stat"])
    assert not reference.ls_double([300.0], [1.0], t, y, e, p_max=500.0)[2]["doubled"]  # 2 x P0 above the range
    assert reference.ls_double([], [], t, y, e)[0].size == 0
    assert math.isnan(reference.halves_differ(t[:3], y[:3], e[:3], 1.0)["stat"])  # too few points


# --- priors -------------------------------------------------------------------


def test_common_periods():
    rng = np.random.default_rng(0)
    p = np.concatenate([np.full(100, 0.5), np.full(60, 2.0), np.full(30, 0.52), np.full(10, 30.0), [1e-3, 1e4, np.nan]])
    got = reference.common_periods(p * np.exp(1e-4 * rng.normal(size=p.size)), k=3)
    assert np.allclose(got, [0.5, 2.0, 30.0], rtol=1e-2)  # 0.52 is in the bin next to 0.5: not a candidate of its own
    assert reference.common_periods(p, k=10).size == 3 and reference.common_periods([], k=3).size == 0
    assert np.allclose(reference.common_periods(p, k=3, min_sep_bins=1), [0.5, 2.0, 0.52], rtol=1e-2)


def test_prior_from_the_train_split(train_root):
    labels = reference.read_labels(train_root, "train")
    assert labels["period"].size == 190 and set(labels["superclass_str"]) == {"RR", "ECL"}  # the star without a period is left out
    prior = reference.Prior.from_root(train_root, "train", k=5)
    assert prior.n_train == 190 and abs(prior.all[0] - 0.35) < 0.02  # the most common period of all stars
    assert abs(prior.candidates("RR")[0] - 0.55) < 0.02 and abs(prior.candidates("ECL")[0] - 0.35) < 0.02
    assert any(abs(p - 1.6) < 0.05 for p in prior.candidates("ECL"))
    assert np.array_equal(prior.candidates("no such class"), prior.all) and np.array_equal(prior.candidates(None), prior.all)
    fine = reference.Prior.from_root(train_root, "train", k=5, class_field="class_str")
    assert abs(fine.candidates("EA")[0] - 1.6) < 0.05


# --- the detection limit ------------------------------------------------------


def test_n_min_formulas():
    m = reference.n_independent(250.0)
    assert abs(m - 250.0 * (50.0 - 0.002)) < 1e-6
    assert reference.n_min(1.0, 1.0, m) == pytest.approx(4 * math.log(m / 0.01))  # about 56
    assert reference.n_min(2.0, 1.0, m) == pytest.approx(math.log(m / 0.01))
    assert reference.n_min(0.0, 1.0, m) == math.inf and math.isnan(reference.n_min(float("nan"), 1.0, m))
    # the form for few points: the same for a weak signal (plus 3), larger for a strong one
    weak = reference.n_min_finite(0.1, 1.0, m)
    assert weak == pytest.approx(reference.n_min(0.1, 1.0, m) + 3, rel=0.01)
    assert 15 < reference.n_min_finite(4.0, 1.0, m) < 17 and reference.n_min(4.0, 1.0, m) < 4


def test_sinusoid_fit_and_limits_per_star(points_file):
    rows, _ = read_points(points_file)
    fit = reference.sinusoid_fit(rows[3].bands, 0.737)  # the clean sine, 200 points: amplitude 0.3, noise 0.02
    assert fit["amp_err"] == pytest.approx(0.3, rel=0.03) and fit["amp_resid"] == pytest.approx(0.3, rel=0.03) and fit["n"] == 200
    assert fit["sigma_err"] == pytest.approx(0.02) and fit["sigma_resid"] == pytest.approx(0.02, rel=0.3)
    few = reference.sinusoid_fit({"g": tuple(np.arange(4.0) + 1 for _ in range(3))}, 1.0)  # too few points
    assert math.isnan(few["amp_err"]) and math.isnan(few["sigma_resid"]) and few["sigma_err"] == 2.5
    limits = reference.detection_limits(rows)
    assert len(limits) == len(rows)
    # the amplitude and both noise values are those of the largest row, for every N of the star
    assert len({tuple(limits[("1", n)][k] for k in ("amp_err", "amp_resid", "sigma_err", "sigma_resid")) for n in NS}) == 1
    assert limits[("1", "all")]["n_min"] < 2 and limits[("1", "16")]["n"] == 16
    assert limits[("4", "all")]["n_min"] > 200  # the star buried in noise needs far more points than it has
    assert limits[("4", "all")]["n_min_resid"] > 200
    assert limits[("2", "all")]["harmonic"] == 2  # the eclipsing star has its sinusoid at half the period
    # a sine: the residuals are the noise, so the two limits agree
    one = limits[("1", "all")]
    assert one["sigma_err"] == pytest.approx(0.02) and one["n_min_resid"] == pytest.approx(one["n_min"], rel=0.6)
    # an eclipse is not a sinusoid: its residuals hold signal, so the residual form asks for far more points
    ecl = limits[("2", "all")]
    assert ecl["sigma_err"] == pytest.approx(0.02) and ecl["sigma_resid"] > 2 * ecl["sigma_err"]
    assert ecl["n_min_resid"] > 4 * ecl["n_min"] and ecl["n_min_finite_resid"] > ecl["n_min_finite"]


def test_lomb_scargle_finds_a_sine_above_n_min_and_not_far_below():
    """A sine with amplitude = noise in a 250-day window. N_min is about 56."""
    grid = frequency_grid(WINDOW)
    n_min = reference.n_min(1.0, 1.0, reference.n_independent(WINDOW))
    assert 50 < n_min < 60

    def found(n: int, trials: int = 30) -> float:
        hits = 0
        for seed in range(trials):
            rng = np.random.default_rng([n, seed])
            period = float(np.exp(rng.uniform(np.log(0.1), np.log(20.0))))
            t = np.sort(rng.uniform(0.0, WINDOW, n))
            y = np.sin(2 * np.pi * t / period) + rng.normal(size=n)
            res = run_method("nifty_ls", {"x": (t, y, np.ones(n))}, grid, 1)
            hits += bool(res.ok and abs(res.periods[0] - period) < 0.01 * period)
        return hits / trials

    assert found(int(2 * n_min)) >= 0.8
    assert found(int(n_min / 4)) <= 0.2


# --- the run and the tables by N ----------------------------------------------


def test_run_points_and_the_tables_by_n(points_file, tmp_path, capsys):
    out = tmp_path / "classical.parquet"
    args = ["--points", str(points_file), "--methods", "nifty_ls,ls_double,prior,prior_class", "--k", "5",
            "--no-warm-up", "--out", str(out), "--part-stars", "2"]
    assert run_points.main(args) == 0
    table = read_candidates(out)
    assert len(table["method"]) == len(STARS) * len(NS) * 4 and not any(table["error"])
    assert sorted(set(table["n_obs"]), key=n_obs_key) == list(NS)
    meta = read_meta(out)
    assert meta["bands"] == "merge" and meta["p_max"] == 500.0 and meta["n_stars"] == len(STARS)
    row = lambda gid, m, n: next(i for i in range(len(table["method"])) if (table["gaia_id"][i], table["method"][i], table["n_obs"][i]) == (gid, m, n))
    i = row("1", "nifty_ls", "all")
    assert table["n_points"][i] == 200 and table["band"][i] == "g_ZTF+r_ZTF" and abs(table["periods"][i][0] - 0.737) < 0.005
    assert 50_000 < table["n_freq"][i] < 70_000  # the grid of a 250-day baseline
    assert table["n_points"][row("1", "nifty_ls", "16")] == 16  # every point of the row is used
    assert abs(table["periods"][row("2", "nifty_ls", "all")][0] - 1.613 / 2) < 0.01  # half the period ...
    assert abs(table["periods"][row("2", "ls_double", "all")][0] - 1.613) < 0.02  # ... and the fold test doubles it
    # the priors: the same list for every row; per class another one
    assert table["periods"][row("1", "prior", "16")] == table["periods"][row("3", "prior", "all")]
    assert abs(table["periods"][row("1", "prior_class", "16")][0] - 0.55) < 0.02
    assert abs(table["periods"][row("2", "prior_class", "16")][0] - 0.35) < 0.02
    # --bands split: a single-band method sees only the larger band
    split = tmp_path / "split.parquet"
    assert run_points.main(["--points", str(points_file), "--methods", "nifty_ls", "--bands", "split", "--no-warm-up",
                            "--max-stars", "1", "--out", str(split)]) == 0
    t2 = read_candidates(split)
    assert len(t2["method"]) == len(NS) and t2["band"][3] in ("g_ZTF", "r_ZTF") and t2["n_points"][3] < 200
    capsys.readouterr()

    summary = tmp_path / "sparse.json"
    assert score.main([str(out), "--points", str(points_file), "--out", str(summary)]) == 0
    text = capsys.readouterr().out
    assert "First candidate against N" in text and "Classical detection limit" in text and "N < N_min" in text
    res = json.loads(summary.read_text())
    rows = res["by_n"]["0.01"]
    assert list(dict.fromkeys(r["N"] for r in rows)) == list(NS)
    assert [r["method"] for r in rows if r["N"] == "16"] == ["nifty_ls", "ls_double", "prior", "prior_class", "(random)"]
    assert all(r["n"] == len(STARS) for r in rows)
    get = lambda n, m, key, block=rows: next(r[key] for r in block if (r["N"], r["method"]) == (n, m))
    assert get("all", "nifty_ls", "strict@1") == 0.5 and get("all", "nifty_ls", "ratio@1") == 0.75  # the eclipse is at P/2, star 4 is lost
    assert get("all", "ls_double", "strict@1") == 0.75
    assert get("all", "nifty_ls", "strict@1") >= get("16", "nifty_ls", "strict@1")
    per_class = res["by_n_per_class"]
    assert {r["class"] for r in per_class} == {"RR", "ECL", "ROT"} and get("all", "ls_double", "strict@1", [r for r in per_class if r["class"] == "ECL"]) == 1.0
    lim = res["detection_limit"]
    assert len(lim["rows"]) == len(STARS) * len(NS)
    assert "sigma = the reported error" in text and "sigma = the scatter of the fit residuals" in text
    assert lim["sigma_resid_over_err"]["stars"] == len(STARS) and lim["sigma_resid_over_err"]["max"] > 2
    for end in ("", "_resid"):  # never fewer rows below the limit with the larger noise
        assert lim["n_min_finite" + end]["counts"][-1]["below"] >= lim["n_min" + end]["counts"][-1]["below"]
    for form in ("n_min", "n_min_finite"):
        assert lim[form + "_resid"]["counts"][-1]["below"] >= lim[form]["counts"][-1]["below"]
    for key in ("n_min", "n_min_finite", "n_min_resid", "n_min_finite_resid"):
        counts = {r["N"]: r for r in lim[key]["counts"]}
        assert counts["(every N)"]["rows"] == 16 and counts["all"]["below"] == 1  # the star buried in noise
        assert counts["16"]["below"] + counts["16"]["at_or_above"] + counts["16"]["no_limit"] == 4
        sides = {(r["rows"], r["method"]): r for r in lim[key]["recall"]}
        assert sides[("N < N_min", "nifty_ls")]["strict@1"] == 0.0
        assert sides[("N >= N_min", "nifty_ls")]["ratio@1"] > 0.8
    assert lim["n_min_finite"]["counts"][0]["below"] >= lim["n_min"]["counts"][0]["below"]
    assert summary.with_suffix(".png").is_file() and res["figure"].endswith(".png")
    assert {r["N"] for r in res["top1_relation"]} == set(NS)
    # without the points file: the tables by N, no limit
    assert score.main([str(out), "--no-classes", "--fig", "none"]) == 0
    assert "detection-limit table is skipped" in capsys.readouterr().out


def test_run_points_goes_on_after_a_stop(points_file, tmp_path, capsys):
    out = tmp_path / "c.parquet"
    args = ["--points", str(points_file), "--methods", "nifty_ls", "--no-warm-up", "--out", str(out), "--part-stars", "1"]
    assert run_points.main(args + ["--max-stars", "2"]) == 0
    # pieces of a run with other settings stop the next run
    writer = PartWriter(out, {"methods": ["nifty_ls"], "k": 3}, 1, 600.0)
    writer.add_star([make_row("1", "nifty_ls", 0.737, [0.7], n_obs="16")])
    writer.checkpoint()
    assert run_points.main(args) == 2 and "other settings" in capsys.readouterr().out
    assert run_points.main(args + ["--fresh"]) == 0
    assert len(read_candidates(out)["method"]) == len(STARS) * len(NS)


def test_files_without_n_keep_the_old_tables(tmp_path, capsys):
    """A candidates file of whole light curves (no N) is scored as before, also when its pieces are older than the column."""
    rows = [make_row(str(i), "m", 1.0, [1.0, 2.0]) for i in range(3)]
    assert all(r["n_obs"] == "" for r in rows)
    old = pa.Table.from_pylist(rows, schema=schema()).drop_columns(["n_obs"])
    path = tmp_path / "old.parquet"
    pq.write_table(old, str(path))
    table = read_candidates(path)
    assert table["n_obs"] == ["", "", ""] and score.n_labels(table) == []
    assert score.main([str(path), "--no-classes"]) == 0
    text = capsys.readouterr().out
    assert "Recall at k, tolerance" in text and "Sparse test" not in text
    # a piece written before the column existed is joined with new pieces
    out = tmp_path / "run.parquet"
    writer = PartWriter(out, {"a": 1}, part_stars=1)
    writer.add_star([rows[0]])
    piece = writer.parts[0]
    kept = pq.read_table(str(piece))
    pq.write_table(kept.drop_columns(["n_obs"]).replace_schema_metadata(kept.schema.metadata), str(piece))
    writer.add_star([make_row("9", "m", 1.0, [1.0], n_obs="16")])
    writer.close()
    assert read_candidates(out)["n_obs"] == ["", "16"]


# --- the GPU fall-back per method ---------------------------------------------


def test_check_gpu_answers_per_backend(monkeypatch, capsys):
    """The two-term nifty-ls backend fails alone; the plain one keeps the GPU."""
    monkeypatch.setattr(check_gpu, "check_cupy", lambda: True)
    monkeypatch.setattr(check_gpu, "check_methods", lambda names, label: "nifty_ls_n2" not in names)
    assert check_gpu.main(["--shell"]) == 1
    assert capsys.readouterr().out.strip().splitlines()[-1] == "CUPERIOD_GPU=1 NIFTY_GPU=1 NIFTY_CHI2_GPU=0"
    monkeypatch.setattr(check_gpu, "check_methods", lambda names, label: True)
    assert check_gpu.main(["--shell"]) == 0
    monkeypatch.setattr(check_gpu, "check_cupy", lambda: False)
    assert check_gpu.main(["--shell"]) == 1
    assert capsys.readouterr().out.strip().splitlines()[-1] == "CUPERIOD_GPU=0 NIFTY_GPU=0 NIFTY_CHI2_GPU=0"


def test_run_baselines_backend_per_method(tiny_root, tmp_path, monkeypatch):
    used = {}

    def fake(name, bands, grid, k=10, backend="cpu", refine=True):
        used[name] = backend
        return Result(method=name, periods=np.array([1.0]), scores=np.array([1.0]), seconds=0.0, backend=backend)

    monkeypatch.setattr(run_baselines, "run_method", fake)
    args = ["--root", str(tiny_root), "--surveys", "ZTF", "--methods", "nifty_ls,nifty_ls_mb,nifty_ls_n2,nifty_ls_n3,gls",
            "--no-warm-up", "--max-stars", "1"]
    assert run_baselines.main(args + ["--backend", "gpu", "--nifty-chi2-backend", "cpu", "--out", str(tmp_path / "a.parquet")]) == 0
    assert used == {"nifty_ls": "gpu", "nifty_ls_mb": "gpu", "nifty_ls_n2": "cpu", "nifty_ls_n3": "cpu", "gls": "gpu"}
    assert read_meta(tmp_path / "a.parquet")["nifty_chi2_backend"] == "cpu"
    assert run_baselines.main(args + ["--backend", "cpu", "--nifty-backend", "gpu", "--out", str(tmp_path / "b.parquet")]) == 0
    assert used == {"nifty_ls": "gpu", "nifty_ls_mb": "gpu", "nifty_ls_n2": "gpu", "nifty_ls_n3": "gpu", "gls": "cpu"}
    assert "nifty_chi2_backend" not in read_meta(tmp_path / "b.parquet")  # the notes of a plain run did not change
