"""CPU tests of the evaluation helpers (experiments/eval): the shared scores, the forecast modes, the
summary table. The cards themselves are not run here: an end-to-end run
on the toy simulator takes minutes (``python -m experiments.eval.test_card --ckpt ... --data sim``)."""

import numpy as np

from experiments.eval import summary
from experiments.eval.card_forecast import CARD_MODES, TEST_CARD, Mode
from experiments.eval.common_eval import fourier_forecast, period_hits, run_name, zstats


def test_period_hits_strict_and_alias():
    p = np.array([1.0, 2.0, 4.0, 5.0, np.nan])
    p_hat = np.array([1.05, 4.0, 2.0, np.nan, 3.0])  # close, double, half, no estimate, no truth
    n, strict, alias = period_hits(p_hat, p)
    assert n == 3
    assert strict == [1 / 3, 0.0, 0.0, 0.0]
    assert alias == [1.0, 2 / 3, 2 / 3, 2 / 3]


def test_zstats():
    s = zstats(np.array([-3.0, -0.5, 0.5, 1.5]))
    assert s == dict(n=4, median_abs_z=1.0, within_1=0.5, within_2=0.75, mean_z=-0.375)
    assert zstats(np.array([]))["n"] == 0 and np.isnan(zstats(np.array([]))["within_2"])


def test_fourier_forecast_recovers_a_sine():
    rng = np.random.default_rng(0)
    t = np.sort(rng.uniform(0, 30, 80))
    f = 0.31
    curve = lambda x: 0.3 + 0.8 * np.sin(2 * np.pi * f * x + 0.4) + 0.2 * np.cos(4 * np.pi * f * x)
    t_new = np.linspace(30, 40, 20)
    y = fourier_forecast(t, curve(t), np.full(len(t), 0.1), f, t_new, 4)
    assert np.allclose(y, curve(t_new), atol=1e-6)


def test_forecast_modes():
    tail, gap, pgap = (Mode(**CARD_MODES[k]) for k in ("tail10", "gap0.3", "pgap0.2"))
    assert (tail.gap, gap.gap, pgap.gap) == (False, True, True) and (tail.pgap, gap.pgap, pgap.pgap) == (False, False, True)
    assert (tail.suffix, gap.suffix, pgap.suffix) == ("", "_gap0.3", "_pgap0.2")
    assert tail.dt_bins == [(0.5, 2.0), (2.0, 5.0), (5.0, 10.0)]
    assert Mode(tail=60.0, dt=(0.5, 60.0)).dt_bins[-1] == (40.0, 60.0)
    assert gap.dt_bins == pgap.dt_bins == [(0.0, 0.5), (0.5, 2.0), (2.0, 5.0), (5.0, 60.0)]
    assert TEST_CARD == dict(split="test", fit_split="validation", n_fit=1000, n_stars=0, stride=1.0)
    assert run_name("experiments/runs/enc_x/mae.pt") == "enc_x"


def test_summary_table(tmp_path):
    import json

    row = lambda v: {"all": dict(within_2=v)}
    cards = {
        "class": {"class/attn": dict(mean_std=dict(macro_f1=[0.6, 0.01], acc=[0.8, 0.0], val_best=[0.65, 0.0])),
                  "class/mean": dict(mean_std=dict(macro_f1=[0.58, 0.02], acc=[0.8, 0.0], val_best=[0.63, 0.0]))},
        "period": {"logp": {"logp/attn": dict(mean_std=dict(r2=[0.9, 0.0], rec1=[0.1, 0.0], rec10=[0.7, 0.0], med_dex=[0.0, 0.0]))},
                   "peak": dict(strict=[0.5, 0.4, 0.3, 0.2], alias=[0.8, 0.7, 0.6, 0.5])},
        "phase": {"h+cls | mlp": [0.4, 0.7], "raw | mlp": [0.0, 0.5], "h+cls shuffled | mlp (control)": [0.0, 0.0]},
        "forecast": {"tail10": {"predicted latent [mlp]": row(0.7), "recon head": row(0.72), summary.FOURIER: row(0.5), "window mean": row(0.2)}},
    }  # fmt: skip
    h = summary.headline(cards)
    assert h["class_f1_attn"] == 0.6 and h["class_f1_attn_val"] == 0.65 and h["logp_r2"] == 0.9
    assert h["peak_10_strict"] == 0.5 and h["peak_0.01_alias"] == 0.5 and h["phase_cos_r2"] == 0.4
    assert h["tail10_pred_within2"] == 0.7 and h["tail10_fourier_within2"] == 0.5 and "gap0.3_pred_within2" not in h
    assert summary.headline({}) == {}
    (tmp_path / "enc_a.json").write_text(json.dumps(dict(run="enc_a", step=20, cards=cards)))
    (tmp_path / "enc_b.json").write_text(json.dumps(dict(run="enc_b", step=5, cards={})))
    rs = summary.rows(tmp_path)
    text = summary.table(rs)
    assert [r["run"] for r in rs] == ["enc_a", "enc_b"]
    assert "| enc_a | 20 | 0.600 ± 0.010 | 0.580 ± 0.020 | 0.900 | 0.700 | 0.500 / 0.800 | 0.400 / 0.700 | 0.400 | 0.700 |" in text
    assert "gap0.3" not in text and "RF F1" not in text  # empty columns are left out
    assert summary.rows(tmp_path, ["enc_b", "missing"])[0]["run"] == "enc_b"


def test_band_mode_hides_one_band_and_scores_only_it():
    import torch

    from experiments.eval.card_forecast import band_coordinates, band_ids, band_mask
    from experiments.windows import TokenSpec
    from src.data import PC_BANDS
    from src.tokenize import wavelengths_for

    m = Mode(hide_bands=("g_ASASSN",), see_bands=("g_ZTF", "r_ZTF"))
    assert m.bands and m.gap and not m.pgap and m.suffix == "_hide-g_ASASSN_see-g_ZTF+r_ZTF"
    assert Mode(hide_bands=("o_ATLAS",)).suffix == "_hide-o_ATLAS" and not Mode().bands
    assert band_ids(["g_ZTF", "g_ASASSN"]) == [0, 5]
    spec = TokenSpec(dict(band_wavelengths=wavelengths_for(PC_BANDS), time_scale=1.0), (0.0, 1.0))
    g, r, a = band_ids(["g_ZTF", "r_ZTF", "g_ASASSN"])
    coords = band_coordinates(spec, [g, r, a])
    assert len(set(coords.tolist())) == 3  # ZTF g and ASAS-SN g are close in wavelength but not the same
    # two windows: the first has 3 ASAS-SN points among 7, the second has none among 4 (3 pads)
    frames = [(np.arange(7, dtype=np.float32), np.zeros(7, np.float32), np.array([g, a, r, a, g, a, r]), np.ones(7, np.float32)),
              (np.arange(4, dtype=np.float32), np.zeros(4, np.float32), np.array([g, r, g, r]), np.ones(4, np.float32))]  # fmt: skip
    tok = spec.tokens(frames)
    torch.manual_seed(0)
    mask, scored = band_mask(tok.positions[:, 1].float(), tok.pad_mask, coords[2:])
    assert scored[0].tolist() == [False, True, False, True, False, True, False] and not scored[1].any()
    assert mask.sum(1).tolist() == [3, 3]  # the same hidden count in every row
    assert (mask[0] == scored[0]).all() and mask[1, 4:].all()  # the row without the band is topped up with its pads
    # a row that holds only the hidden band keeps one visible token
    only = spec.tokens([(np.arange(3, dtype=np.float32), np.zeros(3, np.float32), np.array([a, a, a]), np.ones(3, np.float32))])
    _, s2 = band_mask(only.positions[:, 1].float(), only.pad_mask, coords[2:])
    assert not s2.any()


def test_band_records_keeps_stars_with_both_surveys():
    from experiments.eval.card_forecast import band_ids, band_records
    from experiments.windows import TokenSpec
    from src import Record
    from src.data import PC_BANDS
    from src.tokenize import wavelengths_for
    import pytest

    g, r, a, o = band_ids(["g_ZTF", "r_ZTF", "g_ASASSN", "o_ATLAS"])
    spec = TokenSpec(dict(band_wavelengths=wavelengths_for(PC_BANDS), time_scale=1.0), (0.0, 1.0))

    def rec(bands):
        n = len(bands)
        return Record(t=np.arange(n, dtype=np.float32), y=np.zeros(n, np.float32), err=np.ones(n, np.float32), band=np.array(bands), label=0, period=1.0)

    data = {"validation": [rec([g] * 5 + [r] * 5 + [a] * 4 + [o] * 6), rec([g] * 10), rec([g] * 2 + [a] * 9)]}
    out = band_records(data, ("validation",), Mode(hide_bands=("g_ASASSN",), see_bands=("g_ZTF", "r_ZTF")), spec, 8)
    assert len(out["validation"]) == 1  # the second star has no hidden point, the third too few visible ones
    assert sorted(set(out["validation"][0].band.tolist())) == [g, r, a] and out["validation"][0].n == 14
    every = band_records(data, ("validation",), Mode(hide_bands=("g_ASASSN",)), spec, 8)
    assert every["validation"][0].n == 20  # without --see-bands every other band stays visible
    with pytest.raises(SystemExit, match="both hidden and visible"):
        band_records(data, ("validation",), Mode(hide_bands=("g_ZTF",), see_bands=("g_ZTF",)), spec, 8)


def test_band_mode_hide_share_is_the_same_band_reference():
    import torch

    from experiments.eval.card_forecast import band_coordinates, band_ids, band_mask, band_records
    from experiments.windows import TokenSpec
    from src import Record
    from src.data import PC_BANDS
    from src.tokenize import wavelengths_for

    m = Mode(hide_bands=("g_ZTF",), see_bands=("g_ZTF",), hide_share=0.5)
    assert m.bands and m.suffix == "_hide-g_ZTF_see-g_ZTF_share0.5"
    spec = TokenSpec(dict(band_wavelengths=wavelengths_for(PC_BANDS), time_scale=1.0), (0.0, 1.0))
    (g,) = band_ids(["g_ZTF"])
    frames = [(np.arange(n, dtype=np.float32), np.zeros(n, np.float32), np.full(n, g), np.ones(n, np.float32)) for n in (10, 6)]
    tok = spec.tokens(frames)
    torch.manual_seed(0)
    mask, scored = band_mask(tok.positions[:, 1].float(), tok.pad_mask, band_coordinates(spec, [g]), share=0.5)
    assert scored.sum(1).tolist() == [5, 3] and not (scored & tok.pad_mask).any()
    assert mask.sum(1).tolist() == [5, 5] and (mask[0] == scored[0]).all()  # the short row is topped up with pads
    rec = lambda n: Record(t=np.arange(n, dtype=np.float32), y=np.zeros(n, np.float32), err=np.ones(n, np.float32), band=np.full(n, g), label=0, period=1.0)
    out = band_records({"validation": [rec(40), rec(20), rec(1)]}, ("validation",), m, spec, 16)
    assert [r.n for r in out["validation"]] == [40]  # 20 points leave 10 visible, fewer than 16


def test_explained_share_is_0_for_the_window_mean_and_1_at_the_noise_limit():
    from experiments.eval.card_forecast import explained

    rng = np.random.default_rng(0)
    n = 200000
    sig = rng.uniform(0.01, 0.2, n)  # errors of very different size: the share must not depend on them
    truth = rng.normal(0, 0.5, n)  # the true curve around the window mean (0)
    y = truth + sig * rng.normal(size=n)  # what was measured
    zb = (0.0 - y) / sig
    assert abs(explained(zb, zb)["explained"]) < 1e-9  # the window mean itself
    assert abs(explained((truth - y) / sig, zb)["explained"] - 1.0) < 0.01  # the true curve: right up to the noise
    assert explained((y - y) / sig, zb)["explained"] > 1.0  # the measured value itself: only a row that has seen it
    half = explained((0.5 * truth - y) / sig, zb)["explained"]
    assert 0.2 < half < 0.9
    # ten times larger stated errors and ten times larger misses: the same share
    assert abs(explained((truth * 10 - (truth * 10 + 10 * sig * rng.normal(size=n))) / (10 * sig), (0 - (truth * 10 + 10 * sig * rng.normal(size=n))) / (10 * sig))["explained"] - 1.0) < 0.02


def test_mag_units_take_the_asinh_scaling_back_to_magnitudes():
    from experiments.eval.card_forecast import decode_1d, mag_units
    from src.data import Record, normalize

    rng = np.random.default_rng(0)
    n = 200
    y = (15.0 + 1.5 * np.sin(np.linspace(0, 20, n)) + 0.02 * rng.standard_normal(n)).astype(np.float32)
    err = (0.02 + 0.05 * rng.random(n)).astype(np.float32)
    rec = Record(t=np.linspace(0, 300, n), y=y, err=err, band=np.zeros(n, dtype=np.int64), label=0, period=1.0)
    out = normalize(rec, scale="asinh", soft=0.05)
    mag, sig = mag_units(out.y, out.err, 0.05)
    assert np.allclose(mag, y - np.median(y), atol=2e-4) and np.allclose(sig, err, rtol=2e-3)
    # the table decoder reads a one-number target back: here the target is a monotone function of the value
    v = rng.standard_normal(5000)
    assert np.abs(decode_1d(np.tanh(v), v, np.tanh(v[:500])) - v[:500]).mean() < 0.02


def test_supervised_baseline_trains_resumes_and_loads(tmp_path):
    import json

    import torch

    from experiments import train
    from experiments.checkpoint import load_encoder
    from experiments.tests.golden import TOY

    toy = list(TOY)
    toy[toy.index("--n-frames") + 1] = "1"
    toy += ["--recipe", "experiments/recipes/bl_sup.toml", "--spectral-rel", "0.005", "--spectral-p", "0.1", "100", "--phase-rope", "1",
            "--lr", "3e-3", "--warmup", "2", "--out", str(tmp_path)]  # fmt: skip
    train.main(toy + ["--steps", "30"])
    rows = [json.loads(line) for line in (tmp_path / "log.jsonl").read_text().splitlines()]
    losses = [r["loss"] for r in rows if r.get("kind") == "train" and np.isfinite(r["loss"])]
    assert losses[-1] < losses[0]  # the labels are learned
    ckpt = torch.load(tmp_path / "mae.pt", map_location="cpu", weights_only=False)
    assert ckpt["args"]["supervised"] and ckpt["cls_head"]["weight"].shape[0] == len(ckpt["classes"])
    enc, _ = load_encoder(tmp_path / "mae.pt")  # the head is not part of the model: it loads like any masked autoencoder
    assert enc.dim == ckpt["cls_head"]["weight"].shape[1]


def test_center_scaling_removes_only_the_median():
    from experiments.eval.card_forecast import mag_units
    from src.data import Record, normalize

    rng = np.random.default_rng(1)
    n = 120
    y = (14.0 + 2.0 * np.sin(np.linspace(0, 9, n))).astype(np.float32)
    err = (0.02 + 0.05 * rng.random(n)).astype(np.float32)
    rec = Record(t=np.linspace(0, 200, n), y=y, err=err, band=np.zeros(n, dtype=np.int64), label=0, period=1.0)
    out = normalize(rec, scale="center", soft=0.2)
    assert np.allclose(out.y, (y - np.median(y)) / 0.2, atol=1e-4) and np.allclose(out.err, err / 0.2, rtol=1e-5)
    mag, sig = mag_units(out.y, out.err, 0.2, "center")
    assert np.allclose(mag, y - np.median(y), atol=1e-4) and np.allclose(sig, err, rtol=1e-5)


def test_target_fold_tells_a_folded_target_from_a_one_to_one_one():
    from experiments.eval.target_fold import decode_share, turning_points

    rng = np.random.default_rng(0)
    x = np.linspace(-3, 3, 6001)
    y = rng.uniform(-3, 3, 5000)
    fold = lambda v: -np.abs(v - 1.0)  # rises to 1, then comes back: -1 and 3 share a target
    assert np.allclose(turning_points(x, fold(x)), [1.0], atol=0.01) and len(turning_points(x, x**3)) == 0
    same = lambda v: v
    one = decode_share(x, x[:, None], y, y[:, None], 0.01, 0.2, same, rng)
    bent = decode_share(x, fold(x)[:, None], y, fold(y)[:, None], 0.01, 0.2, same, rng)
    two = decode_share(x, np.c_[fold(x), x], y, np.c_[fold(y), y], 0.01, 0.2, same, rng)  # a second number undoes the fold
    assert one["wrong"] < 0.01 and two["wrong"] < 0.01 and bent["wrong"] > 0.2


def test_intersection_keeps_stars_in_the_same_split_of_both_sets():
    from experiments.make_intersection import common_ids

    a = dict(train=["1", "2", "3"], validation=["4"], test=["5", "6"])
    b = dict(train=["2", "3", "9"], validation=["5"], test=["6", "4"])
    keep, crossed = common_ids(a, b)
    assert keep == dict(train={"2", "3"}, validation=set(), test={"6"}) and crossed == 2  # 4 and 5 changed split


def test_the_fold_share_is_logged_and_does_not_change_training(tmp_path, monkeypatch):
    import json

    import torch

    from experiments import train
    from experiments.tests.test_tied import RECIPES, TOY

    def go(out):
        train.main(["--recipe", str(RECIPES / "enc_ln4pat.toml")] + TOY + ["--steps", "4", "--eval-every", "2", "--out", str(out)])
        rows = [json.loads(line) for line in (out / "log.jsonl").read_text().splitlines()]
        return torch.load(out / "mae.pt", map_location="cpu", weights_only=False)["state_dict"], [r for r in rows if r["kind"] == "eval"]

    w_on, ev_on = go(tmp_path / "on")
    monkeypatch.setattr(train, "target_fold_stats", lambda run: {})
    w_off, ev_off = go(tmp_path / "off")
    assert ev_on and all(0.0 <= r["fold_wrong"] <= 1.0 and r["fold_turns"] >= 0 for r in ev_on)
    assert all("fold_wrong" not in r for r in ev_off)
    assert all(torch.equal(w_on[k], w_off[k]) for k in w_on)  # the same weights, bit for bit
    same = ("val_loss", "probe_macro_f1", "logP_r2", "shuffle_score")
    assert [[r[k] for k in same] for r in ev_on] == [[r[k] for k in same] for r in ev_off]
