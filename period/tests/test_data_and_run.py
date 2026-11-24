"""The data reader on a tiny arrow dataset, and the runner and score.py end to end."""

from __future__ import annotations

import json

import numpy as np
import pytest

from period import metrics, run_baselines, score
from period.data import iter_stars, split_files
from period.data import count_rows
from period.io import PartWriter, make_row, parts_dir, read_candidates, read_meta, write_candidates

from .conftest import PERIODS, band_cell, write_dataset


@pytest.fixture()
def messy_root(tmp_path):
    """Three rows that need cleaning."""
    nan = float("nan")
    rows = [
        {   # star A: a point flagged unclean, a NaN magnitude, a null band, an error of 0
            "gaia_dr3_source_id": "11", "period": 0.5, "class_str": "EW", "superclass_str": "ECL",
            "lightcurve": {
                "g_ZTF": band_cell([3.0, 1.0, 2.0, 4.0], [10.0, 11.0, nan, 13.0],
                                   [0.1, 0.1, 0.1, 0.1], clean=[True, True, True, False]),
                "r_ZTF": None,
                "o_ATLAS": band_cell([5.0, 6.0, 7.0], [9.0, 9.1, 9.2], [0.3, 0.0, nan]),
            },
        },
        {   # star B: no catalogue period -> skipped
            "gaia_dr3_source_id": "12", "period": None, "class_str": "X", "superclass_str": "X",
            "lightcurve": {"g_ZTF": band_cell([1.0], [1.0], [0.1], clean=[True]),
                           "r_ZTF": None, "o_ATLAS": None},
        },
        {   # star C: an empty band, and a band with no clean point
            "gaia_dr3_source_id": "13", "period": 2.0, "class_str": "RRAB", "superclass_str": "RR",
            "lightcurve": {
                "g_ZTF": band_cell([], [], [], clean=[]),
                "r_ZTF": band_cell([1.0, 2.0], [5.0, 6.0], [0.2, 0.2], clean=[False, False]),
                "o_ATLAS": band_cell([8.0, 9.0], [7.0, 7.5], [0.05, 0.07]),
            },
        },
    ]
    return write_dataset(tmp_path / "messy", rows, n_files=2)


def test_reader_cleans_like_the_main_loader(messy_root):
    assert len(split_files(messy_root, "test")) == 2
    stars = list(iter_stars(messy_root, "test"))
    assert [s.gaia_id for s in stars] == ["11", "13"]
    a, c = stars
    assert a.period == 0.5 and a.class_str == "EW" and a.superclass_str == "ECL"
    assert set(a.bands) == {"g_ZTF", "o_ATLAS"}                    # the null band is gone
    t, y, e = a.bands["g_ZTF"]
    assert t.tolist() == [1.0, 3.0] and y.tolist() == [11.0, 10.0]  # cleaned, sorted by time
    # errors 0 and NaN are replaced by the median error of the star: median(0.1, 0.1, 0.3)
    assert a.bands["o_ATLAS"][2].tolist() == [0.3, 0.1, 0.1]
    assert a.n_points == 5 and a.baseline == 6.0
    assert set(c.bands) == {"o_ATLAS"} and c.bands["o_ATLAS"][0].tolist() == [8.0, 9.0]
    assert all(arr.dtype == np.float64 for band in a.bands.values() for arr in band)


def test_reader_surveys_and_limits(messy_root, tiny_root):
    ztf = list(iter_stars(messy_root, "test", surveys=["ZTF"]))
    assert [s.gaia_id for s in ztf] == ["11"] and set(ztf[0].bands) == {"g_ZTF"}
    atlas = list(iter_stars(messy_root, "test", surveys=["ATLAS"]))
    assert [s.gaia_id for s in atlas] == ["11", "13"]
    assert len(list(iter_stars(messy_root, "test", need_period=False))) == 3
    assert [s.gaia_id for s in iter_stars(tiny_root, "test", max_stars=4)] == ["1000", "1001", "1002", "1003"]
    with pytest.raises(FileNotFoundError):
        list(iter_stars(messy_root, "train"))
    with pytest.raises(ValueError):
        list(iter_stars(messy_root, "test", surveys=[]))


def test_candidates_file_round_trip(tmp_path):
    rows = [make_row("1", "mine", 2.0, [2.0, 4.0], scores=[0.9, 0.5], class_str="EW"),
            make_row("2", "mine", 3.0, [], error="it failed")]
    path = tmp_path / "c.parquet"
    write_candidates(path, rows, meta={"note": "hello"})
    got = read_candidates(path)
    assert got["gaia_id"] == ["1", "2"] and got["periods"] == [[2.0, 4.0], []]
    assert got["error"] == ["", "it failed"] and got["period_true"].tolist() == [2.0, 3.0]
    assert read_meta(path)["note"] == "hello"
    with pytest.raises(ValueError):
        make_row("1", "m", 1.0, [1.0, 2.0], scores=[1.0])

    # a file with only the four needed columns (what another tool might write) is scored too
    import pyarrow as pa
    import pyarrow.parquet as pq

    small = tmp_path / "small.parquet"
    pq.write_table(pa.table({"gaia_id": ["1"], "method": ["x"], "period_true": [2.0],
                             "periods": [[4.0, 2.0]]}), small)
    rows = metrics.score_file([path, small], show=False)
    by = {r["method"]: r for r in rows}
    assert by["mine"]["strict@1"] == 0.5 and by["mine"]["failed"] == 1
    assert by["x"]["strict@1"] == 0.0 and by["x"]["ratio@1"] == 1.0 and by["x"]["strict@3"] == 1.0


def test_runner_and_score_end_to_end(tiny_root, tmp_path, capsys):
    out = tmp_path / "res" / "all.parquet"
    args = ["--root", str(tiny_root), "--surveys", "ZTF", "--methods", "nifty_ls,gls_mb,pdm",
            "--k", "5", "--p-min", "0.1", "--p-max", "50"]
    assert run_baselines.main(args + ["--out", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "the frequency cap was not hit" in printed and "warm-up nifty_ls" in printed

    table = read_candidates(out)
    assert len(table["method"]) == len(PERIODS) * 3
    assert sorted(set(table["method"])) == ["gls_mb", "nifty_ls", "pdm"]
    assert all(not e for e in table["error"])
    assert all(len(p) == 5 == len(s) for p, s in zip(table["periods"], table["scores"]))
    assert set(table["band"]) == {"r_ZTF", "g_ZTF+r_ZTF"}          # ATLAS was not used
    for p_true, cands in zip(table["period_true"], table["periods"]):
        assert metrics.match(np.array(cands[:3]), p_true, 0.01).any()
    meta = read_meta(out)
    assert meta["n_stars"] == len(PERIODS) and set(meta["warmup_seconds"]) == {"nifty_ls", "gls_mb", "pdm"}

    # two shards together hold every star once
    parts = []
    for i in range(2):
        part = tmp_path / f"shard{i}.parquet"
        assert run_baselines.main(args + ["--methods", "nifty_ls", "--no-warm-up",
                                          "--shard", f"{i}/2", "--out", str(part)]) == 0
        parts.append(part)
    ids = [read_candidates(p)["gaia_id"] for p in parts]
    assert ids[0] == ["1000", "1002", "1004"] and ids[1] == ["1001", "1003", "1005"]

    # the frequency cap is reported clearly
    capped = tmp_path / "capped.parquet"
    run_baselines.main(args + ["--methods", "nifty_ls", "--no-warm-up", "--max-freq", "500",
                               "--max-stars", "2", "--out", str(capped)])
    printed = capsys.readouterr().out
    assert "FREQUENCY CAP HIT for 2 stars" in printed and "CAP HIT:" in printed
    assert all(read_candidates(capped)["grid_capped"])

    # score.py: the tables and the JSON file
    summary = tmp_path / "summary.json"
    assert score.main([str(out), "--fold", "--out", str(summary)]) == 0
    printed = capsys.readouterr().out
    for text in ("Recall at k, tolerance 1.0%", "per class", "Timing", "Fold tightness", "stars_per_s"):
        assert text in printed
    result = json.loads(summary.read_text())
    recall = {r["method"]: r for r in result["recall"]["0.01"]}
    assert recall["nifty_ls"]["n"] == len(PERIODS) and recall["nifty_ls"]["strict@1"] == 1.0
    assert recall["pdm"]["strict@3"] == 1.0 and recall["gls_mb"]["ratio@1"] == 1.0
    classes = {(r["method"], r["class"]): r["n"] for r in result["recall_per_class"]}
    assert classes[("pdm", "ECL")] == 3 and classes[("pdm", "RR")] == 3
    timing = {r["method"]: r for r in result["timing"]}
    assert timing["pdm"]["stars"] == len(PERIODS) and timing["pdm"]["median_s"] > 0
    fold = {r["method"]: r for r in result["fold"]}
    assert fold["nifty_ls"]["theta_pred"] < 0.2 and fold["nifty_ls"]["theta_true"] < 0.2
    assert 0.0 <= fold["nifty_ls"]["as_tight"] <= 1.0 and fold["nifty_ls"]["n"] == len(PERIODS)
    # the grid limit: half a step of this grid is 1e-4 c/d, so 0.1 % is reached at 10 d
    assert "Grid limit" in printed and "The candidates were refined" in printed
    limit = {r["tolerance"]: r for r in result["grid_limit"]["rows"]}
    assert limit["0.1%"]["stars_above"] == 0 and 9.0 < limit["0.1%"]["period_above_d"] < 11.0
    # the shards are scored together
    assert score.main([str(p) for p in parts] + ["--no-classes"]) == 0
    assert f"{len(PERIODS)} stars" in capsys.readouterr().out


def test_a_killed_run_keeps_its_stars_and_goes_on(tiny_root, tmp_path, capsys, monkeypatch):
    assert count_rows(tiny_root, "test") == len(PERIODS)
    out = tmp_path / "long.parquet"
    args = ["--root", str(tiny_root), "--surveys", "ZTF", "--methods", "nifty_ls,gls",
            "--k", "3", "--p-min", "0.1", "--p-max", "50", "--no-warm-up",
            "--part-stars", "2", "--out", str(out)]
    real = run_baselines.run_method
    calls = {"n": 0}

    def dies_in_star_four(*a, **kw):  # two methods per star: call 8 is the end of star four
        calls["n"] += 1
        if calls["n"] == 8:
            raise run_baselines.Stopped("SIGTERM")
        return real(*a, **kw)

    monkeypatch.setattr(run_baselines, "run_method", dies_in_star_four)
    assert run_baselines.main(args) == 130
    printed = capsys.readouterr().out
    assert "STOPPED" in printed and "3 stars are safe" in printed
    parts = parts_dir(out)
    assert not out.exists() and len(list(parts.glob("part-*.parquet"))) == 2
    # the pieces are complete files: read them and score them as they are
    got = read_candidates(parts)
    assert got["gaia_id"] == ["1000", "1000", "1001", "1001", "1002", "1002"]
    assert score.main([str(parts), "--no-classes"]) == 0
    assert "3 stars" in capsys.readouterr().out

    # other settings do not mix with these pieces
    assert run_baselines.main(args + ["--k", "4"]) == 2
    assert "other settings (k)" in capsys.readouterr().out

    # the same command goes on after star three and joins the pieces
    monkeypatch.setattr(run_baselines, "run_method", real)
    (parts / "part-00009.parquet.tmp").write_bytes(b"PAR1")      # left by a kill: ignored
    assert run_baselines.main(args) == 0
    printed = capsys.readouterr().out
    assert "RESUME: 3 stars" in printed and "done: 6 stars, 12 rows" in printed
    assert out.exists() and not parts.exists()
    got = read_candidates(out)
    assert got["gaia_id"] == [str(1000 + i) for i in range(6) for _ in range(2)]
    assert read_meta(out)["n_stars"] == 6 and read_meta(out)["refine"] is True

    # --fresh throws old pieces away
    monkeypatch.setattr(run_baselines, "run_method", dies_in_star_four)
    calls["n"] = 0
    assert run_baselines.main(args) == 130
    monkeypatch.setattr(run_baselines, "run_method", real)
    assert run_baselines.main(args + ["--fresh", "--k", "4"]) == 0
    assert "RESUME" not in capsys.readouterr().out
    assert len(read_candidates(out)["gaia_id"]) == 12


def test_part_writer_by_time(tmp_path):
    writer = PartWriter(tmp_path / "t.parquet", {"k": 1}, part_stars=1000, part_seconds=0.0)
    for i in range(3):
        writer.add_star([make_row(str(i), "m", 1.0, [1.0])], capped=i == 1, oversample_eff=2.5)
    assert len(writer.parts) == 3 and writer.done["n_capped"] == 1
    again = PartWriter(tmp_path / "t.parquet", {"k": 1})
    assert again.stars_done == 3 and again.worst_oversample == 2.5
    again.close()
    assert read_candidates(tmp_path / "t.parquet")["gaia_id"] == ["0", "1", "2"]


def test_shard_text():
    assert run_baselines.parse_shard(None) == (0, 1)
    assert run_baselines.parse_shard("3/8") == (3, 8)
    for bad in ("8/8", "x", "1-2"):
        with pytest.raises(ValueError):
            run_baselines.parse_shard(bad)
