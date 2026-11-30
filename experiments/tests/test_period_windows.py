"""CPU tests of the sparse period test, model side (``experiments.eval.period_windows``).

The data is the tiny fake copy of the min2 layout from ``test_xsurvey``. Two toy encoders with a
spectral layer are trained for two steps, with different window lengths.
"""

from __future__ import annotations

import json
import os
import subprocess
import types
from pathlib import Path

import numpy as np
import pytest
import torch

from experiments import train
from experiments.eval import period_windows as pw
from experiments.tests._args import MAE_ARGS
from experiments.tests.test_xsurvey import make_root
from src.model import spectral_frequency

REPO = Path(__file__).resolve().parents[2]
NS = ["3", "8", "16", "32", "all"]
ARGS = ["--surveys", "ZTF", "--window", "100", "--ns", *NS, "--cap", "48", "--device", "cpu", "--batch-size", "7", "--k", "5"]


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    return make_root(tmp_path_factory.mktemp("min2") / "a")


def _train(root, out, window):
    flags = [f for f in MAE_ARGS if f not in ("sim", "--n-sim", "48")]
    flags[flags.index("--window") + 1] = str(window)
    train.main(["--data", root] + flags[1:] + ["--spectral", "--spectral-rel", "0.005", "--spectral-p", "0.1", "100", "--steps", "2", "--out", str(out)])
    return out / "mae.pt"


@pytest.fixture(scope="module")
def runs(root, tmp_path_factory):
    """Two checkpoints (windows of 30 and 40 days) and what the command wrote for each, in two folders."""
    d = tmp_path_factory.mktemp("runs")
    out = {}
    for name, window in (("toy_a", 30), ("toy_b", 40)):
        ck = _train(root, d / name, window)
        res = d / ("res_" + name)
        files = pw.main(["--ckpts", str(ck), "--out-dir", str(res)] + ARGS)
        out[name] = dict(ckpt=ck, points=files[0], cands=files[1])
    return out


def _rows(path):
    return pw.read_parquet(path)[0]


def test_pick_window_most_points_then_earliest():
    # 20 points in [0, 10), 30 in [100, 110), 30 in [300, 310): windows of 100 d start every 25 d
    t = np.concatenate([np.linspace(0, 9, 20), np.linspace(100, 109, 30), np.linspace(300, 309, 30), [400.0]])
    start, mask = pw.pick_window(t, 100.0, 0.25)
    assert start == 25.0 and mask.sum() == 30  # the first window with 30 points (25, 50, 75, 100 all hold them)
    start, mask = pw.pick_window(np.arange(10.0), 100.0, 0.25)  # shorter than one window: the one window from the start
    assert start == 0.0 and mask.all()


def test_same_points_for_two_checkpoints(runs):
    a, b = _rows(runs["toy_a"]["points"]), _rows(runs["toy_b"]["points"])
    assert a == b and len(a) > 0
    meta = pw.read_parquet(runs["toy_a"]["points"])[1]
    assert meta["window"] == 100.0 and meta["surveys"] == ["ZTF"] and meta["ns"] == NS
    assert all(r["survey"] == "ZTF" and set(r["band"]) <= {"g_ZTF", "r_ZTF", "i_ZTF"} for r in a)
    assert all(r["window_start"] <= min(r["mjd"]) and max(r["mjd"]) < r["window_start"] + 100.0 for r in a)
    assert all(58000 <= x <= 58400 for r in a[:5] for x in r["mjd"]) and all(14 < x < 17 for r in a[:5] for x in r["mag"])  # raw units


def test_subsets_are_nested_and_seeded(root, runs):
    rows = _rows(runs["toy_a"]["points"])
    by_star: dict = {}
    for r in rows:
        by_star.setdefault(r["gaia_id"], {})[r["n_obs"]] = r
    assert len(by_star) >= 10
    for star in by_star.values():
        pts = {n: set(zip(r["mjd"], r["band"], r["mag"])) for n, r in star.items()}
        for n in ("3", "8", "16", "32"):
            assert star[n]["n_points"] == int(n) == len(pts[n])
        assert star["all"]["n_points"] == min(star["all"]["n_window"], 48)
        assert pts["3"] < pts["8"] < pts["16"] < pts["32"] <= pts["all"]
        assert all(r["mjd"] == sorted(r["mjd"]) for r in star.values())
    assert any(s["all"]["n_window"] > 48 for s in by_star.values())  # the cap was used
    again = pw.build_points(root, "test", ("ZTF",), 100.0, 0.25, NS, 48, 0, None, 8)
    other = pw.build_points(root, "test", ("ZTF",), 100.0, 0.25, NS, 48, 1, None, 8)
    assert again == rows
    assert [r["window_start"] for r in other] == [r["window_start"] for r in rows]  # the seed does not move the window
    assert [r["mjd"] for r in other] != [r["mjd"] for r in rows]
    # a star keeps its points when fewer stars are read
    few = pw.build_points(root, "test", ("ZTF",), 100.0, 0.25, NS, 48, 0, 4, 8)
    assert few == rows[: len(few)] and 0 < len(few) < len(rows)
    # a window with fewer than N points gives no row for that N
    assert set(pw.nested_subsets(10, ["8", "16", "all"], 48, [0, 1])) == {"8", "all"}


def test_model_saw_exactly_the_points_of_the_file(runs):
    """Tokens are rebuilt here from the file alone and compared with what the encoder got."""
    rows = _rows(runs["toy_a"]["points"])
    seen: list = []
    cands, notes = pw.model_candidates(runs["toy_a"]["ckpt"], rows, k=5, batch_size=7, keep_tokens=seen)
    assert len(seen) == len(rows) == len(cands)
    spec = torch.load(runs["toy_a"]["ckpt"], weights_only=False)["spec"]
    scale, (mu, sd) = spec["tokenize"]["time_scale"], spec["err_stats"]
    for i, values, positions in seen:
        r = rows[i]
        order = np.argsort(np.asarray(r["mjd"]), kind="stable")
        t = (np.asarray(r["mjd"]) - r["window_start"])[order]
        y, e, band = -np.asarray(r["mag"])[order], np.asarray(r["mag_err"])[order], np.asarray(r["band"])[order]
        assert values.shape[0] == r["n_points"]
        assert np.allclose((positions[0].numpy() - 1.0) * scale, t, atol=1e-3)
        want_y, want_e = np.zeros_like(y), np.zeros_like(e)
        for b in set(band):
            g = band == b
            med = np.median(y[g])
            s = 1.4826 * np.median(np.abs(y[g] - med))
            s = s if s > 1e-6 else (y[g].std() if y[g].std() > 1e-6 else 1.0)
            want_y[g], want_e[g] = (y[g] - med) / s, e[g] / s
        assert np.allclose(values[:, 0].numpy(), want_y, atol=2e-3)
        assert np.allclose(values[:, 1].numpy(), (np.log(want_e) - mu) / sd, atol=2e-3)
    # the rows of the candidates file line up with the rows of the points file
    for r, c in zip(rows, cands):
        assert (c["gaia_id"], c["n_obs"], c["n_points"], c["period_true"]) == (r["gaia_id"], r["n_obs"], r["n_points"], r["period_true"])
        assert c["below_min_tokens"] == (r["n_points"] < 4) and c["method"] == "model:toy_a"
    assert any(c["below_min_tokens"] for c in cands)
    assert notes["p_min"] == 0.1 and notes["p_max"] == 100.0
    # without the floor between peaks: never fewer candidates, the same first one
    free, free_notes = pw.model_candidates(runs["toy_a"]["ckpt"], rows, k=5, batch_size=7, min_rayleigh=0.0)
    assert free_notes["min_rayleigh"] == 0.0 and notes["min_rayleigh"] == 3.0
    assert all(len(f["periods"]) >= len(c["periods"]) for f, c in zip(free, cands))
    assert np.allclose([f["periods"][0] for f in free], [c["periods"][0] for c in cands], rtol=1e-5)
    assert pw.row_baseline(rows[0]) == max(rows[0]["mjd"]) - min(rows[0]["mjd"]) > 0
    # the pooled normalisation: another method name, other tokens, the same points
    pooled, _ = pw.model_candidates(runs["toy_a"]["ckpt"], rows[:6], k=5, norm="pooled")
    assert pooled[0]["method"] == "model:toy_a:pooled" and [c["n_points"] for c in pooled] == [r["n_points"] for r in rows[:6]]


def test_candidates_file(runs):
    rows, meta = pw.read_parquet(runs["toy_a"]["cands"])
    assert meta["method"] == "model:toy_a" and meta["norm"] == "points" and meta["points"] == runs["toy_a"]["points"]
    # the notes say which points the file was made from, and the rule between two peaks
    prows, pmeta = pw.read_parquet(runs["toy_a"]["points"])
    assert meta["points_id"] == pw.points_id(prows) == pmeta["points_id"] and meta["min_rayleigh"] == 3.0
    changed = [dict(r) for r in prows]
    changed[3] = dict(changed[3], mag=[changed[3]["mag"][0] + 1e-6] + changed[3]["mag"][1:])
    assert pw.points_id(changed) != meta["points_id"] and pw.points_id(prows[:-1]) != meta["points_id"]
    for c in rows:
        p = np.asarray(c["periods"])
        assert 1 <= len(p) <= 5 and len(c["scores"]) == len(c["probs"]) == len(p)
        assert np.all((p > 0.099) & (p < 100.1))
        assert c["scores"] == sorted(c["scores"], reverse=True)  # best first
        f = np.sort(1.0 / p)
        assert np.all(np.diff(f) / f[1:] > 1e-3)  # distinct
        assert 0 < c["conf_max_prob"] <= 1 and 0 <= c["conf_entropy"] <= 1.0001 and c["conf_max_prob"] == c["probs"][0]
        assert c["seconds"] > 0 and c["n_freq"] == meta["n_bins"] and c["error"] == ""
    # the two checkpoints differ, their rows line up
    other = _rows(runs["toy_b"]["cands"])
    assert [(c["gaia_id"], c["n_obs"]) for c in other] == [(c["gaia_id"], c["n_obs"]) for c in rows]
    assert [c["periods"] for c in other] != [c["periods"] for c in rows]


def test_top_peaks_are_distinct_and_refined():
    step, n_bins = float(np.log1p(5e-4)), 4000
    layer = types.SimpleNamespace(step=step, log_f0=float(np.log(1 / 500.0)), n_bins=n_bins, last_logits=None)
    idx = torch.arange(n_bins, dtype=torch.float32)
    bump = lambda centre, height, width=2.0: height * torch.exp(-0.5 * ((idx - centre) / width) ** 2)
    # row 0: peaks at 1000.3 (highest), 1006 (too close: inside 10 bins), 2500, 3999 (the last bin). Row 1: one peak.
    lg = torch.stack([bump(1000.3, 9.0) + bump(1006.0, 6.0, 1.0) + bump(2500.0, 7.0) + bump(3999.0, 5.0), bump(40.0, 4.0)])
    layer.last_logits = lg
    periods, logit, prob, mass = pw.top_peaks(lg, layer, k=4, min_sep=0.005)
    coord = (torch.log(1.0 / periods) - layer.log_f0) / step
    assert torch.allclose(coord[0, :3], torch.tensor([1000.3, 2500.0, 3999.0], dtype=torch.float64), atol=0.6)
    assert abs(float(coord[0, 0]) - 1006.0) > 3  # the close peak was not taken as a second candidate
    assert (logit[0, :3].diff() < 0).all() and torch.isnan(periods[0, 3])  # best first; there is no fourth peak
    assert torch.isnan(periods[1, 1:]).all() and torch.isnan(logit[1, 1:]).all()  # a row with one peak has one candidate
    # the first candidate is what the model's own read-out gives
    f_local = spectral_frequency(layer, None, "local")
    assert torch.allclose(1.0 / periods[:, 0], f_local.double(), rtol=1e-5)
    assert torch.allclose(prob[:, 0], torch.softmax(lg, -1).max(-1).values.double()) and (mass[:, 0] >= prob[:, 0]).all()
    # the floor of the classical picker: 3 / baseline cycles per day. The peaks are at 0.0033, 0.0070 and
    # 0.0148 c/d. With 300 days (floor 0.010) the second is too close to the first and the third is not;
    # with 1000 days (floor 0.003) all three stay; with 250 days (floor 0.012) only the first is left.
    two = torch.stack([lg[0], lg[0], lg[0]])
    per, logit3, *_ = pw.top_peaks(two, layer, k=4, min_sep=0.005, baseline=torch.tensor([300.0, 1000.0, 250.0]))
    c3 = (torch.log(1.0 / per) - layer.log_f0) / step
    assert torch.allclose(c3[0, :2], torch.tensor([1000.3, 3999.0], dtype=torch.float64), atol=0.6) and torch.isnan(per[0, 2:]).all()
    assert torch.allclose(c3[1, :3], coord[0, :3]) and torch.isnan(per[2, 1:]).all() and torch.allclose(per[:, 0], periods[0, 0])
    for row, base in zip(per, (300.0, 1000.0, 250.0)):  # the rule of period/peaks.py holds for every pair
        f = 1.0 / row[torch.isfinite(row)]
        d = (f[:, None] - f[None, :]).abs() + torch.eye(len(f))
        assert (d >= torch.maximum(1e-3 * torch.maximum(f[:, None], f[None, :]), torch.tensor(3.0 / base)) - 1e-9).all()
    off = pw.top_peaks(two, layer, k=4, min_sep=0.005, baseline=250.0, min_rayleigh=0.0)[0]
    assert torch.allclose(off[0], periods[0], equal_nan=True)  # no floor: as without a baseline
    # a smaller distance lets the close peak in
    periods2, logit2, *_ = pw.top_peaks(lg, layer, k=4, min_sep=0.001)
    assert torch.isfinite(periods2[0]).all() and (logit2[0] - float(lg[0, 1006])).abs().min() < 1e-6


def test_points_file_is_reused_and_checked(runs, tmp_path, capsys):
    res = Path(runs["toy_a"]["points"]).parent
    with pytest.raises(SystemExit):  # other settings under the default name
        pw.main(["--ckpts", str(runs["toy_a"]["ckpt"]), "--out-dir", str(res), "--surveys", "ZTF", "--window", "100", "--ns", "8", "--device", "cpu"])
    capsys.readouterr()
    # a file named by hand with other settings (here the window and the N list): --strict-points stops
    with pytest.raises(SystemExit):
        pw.main(["--ckpts", str(runs["toy_b"]["ckpt"]), "--points", runs["toy_a"]["points"], "--strict-points", "--out-dir", str(tmp_path), "--device", "cpu"])
    err = capsys.readouterr().err
    assert "other settings" in err and "window" in err and not list(tmp_path.glob("model_*"))
    # the same file named by hand, with the second checkpoint: read, not made again
    files = pw.main(["--ckpts", str(runs["toy_b"]["ckpt"]), "--points", runs["toy_a"]["points"], "--out-dir", str(tmp_path), "--device", "cpu", "--k", "5", "--batch-size", "7"])
    assert "read " in capsys.readouterr().out and files[0] == runs["toy_a"]["points"]
    first = lambda path: np.array([c["periods"][0] for c in _rows(path)])
    assert np.allclose(first(files[1]), first(runs["toy_b"]["cands"]), rtol=1e-4)


def test_period_side_reads_the_files(runs, tmp_path):
    """``period.score`` (the other environment) scores the model's file and reads the points file."""
    python = REPO / "period" / ".venv" / "bin" / "python"
    if not python.is_file():
        pytest.skip("no period/.venv")
    out = tmp_path / "sparse.json"
    env = dict(os.environ, OPENBLAS_NUM_THREADS="4", OMP_NUM_THREADS="4", NUMBA_NUM_THREADS="4")
    env.pop("PYTHONPATH", None)
    done = subprocess.run([str(python), "-m", "period.score", runs["toy_a"]["cands"], runs["toy_b"]["cands"], "--points", runs["toy_a"]["points"],
                           "--out", str(out)], cwd=REPO, env=env, capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr[-2000:]
    res = json.loads(out.read_text())
    rows = res["by_n"]["0.01"]
    assert {r["method"] for r in rows} == {"model:toy_a", "model:toy_b", "(random)"}
    assert [n for n in dict.fromkeys(r["N"] for r in rows)] == NS
    n_stars = len({r["gaia_id"] for r in _rows(runs["toy_a"]["points"])})
    assert all(r["n"] == n_stars for r in rows if r["N"] == "8")
    assert len(res["detection_limit"]["rows"]) == len(_rows(runs["toy_a"]["points"])) and out.with_suffix(".png").is_file()
    # the two environments work out the same hash of the points, so the files pass the like-for-like check
    assert "2 of 2 candidates file(s) carry this points_id" in done.stdout and "OTHER POINTS" not in done.stdout
    assert res["like_for_like"]["points_id"] == pw.read_parquet(runs["toy_a"]["cands"])[1]["points_id"]
    assert res["like_for_like_rows"]["same"] is True
    # other points (another seed) under another name: the model's file is refused
    rows, meta = pw.read_parquet(runs["toy_a"]["points"])
    other = pw.build_points(meta["data"], "test", ("ZTF",), 100.0, 0.25, NS, 48, 1, None, 8)
    pw.write_parquet(tmp_path / "points_other.parquet", other, pw.points_schema(), dict(meta, seed=1, points_id=pw.points_id(other)))
    done = subprocess.run([str(python), "-m", "period.score", runs["toy_a"]["cands"], "--points", str(tmp_path / "points_other.parquet"),
                           "--fig", "none"], cwd=REPO, env=env, capture_output=True, text=True, timeout=300)
    assert done.returncode == 2 and "OTHER POINTS" in done.stdout and "STOP" in done.stdout


def test_whole_light_curve_rules_to_combine_windows():
    import torch
    from experiments.eval.period_whole import combine

    logits = torch.tensor([[0.0, 4.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [5.0, 0.0, 0.0]])
    owner = torch.tensor([0, 0, 0, 1])  # star 0 has three windows, star 1 has one
    out = combine(logits, owner, 2)
    assert set(out) == {"avg", "avgp", "best"} and all(v.shape == (2, 3) for v in out.values())
    assert torch.allclose(out["avg"][0], torch.tensor([0.0, 4 / 3, 2 / 3], dtype=torch.float64))
    assert torch.allclose(out["avgp"][0].exp(), torch.softmax(logits[:3].double(), -1).mean(0))
    assert torch.equal(out["best"][0], logits[0].double())  # the window with the largest peak probability
    for v in out.values():  # a star with one window: every rule gives that window's first choice
        assert int(v[1].argmax()) == 0
