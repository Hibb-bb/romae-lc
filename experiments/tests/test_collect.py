"""CPU tests of ``experiments.eval.collect``: every kind of result file becomes rows with the right labels,
a file that is not understood is listed, and two machines' tables merge without doubles."""

from __future__ import annotations

import csv
import json

from experiments.eval import collect as C

NEW = "/work/hdd/bfrf/StarEmbed-shared/data/PC_matches"


def _write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj))


def _run(runs, name, **args):
    base = dict(data=f"{NEW}/ZTFxPC+{NEW}/CSSxPC", seed=3, steps=100, window=250.0, recipe="experiments/recipes/r.toml",
                jepa=True, supervised=False, spectral_aux=0.5, init_from=None)
    _write(runs / name / "args.json", dict(base, **args))


def _block(value):
    return dict(seeds=[{}, {}, {}], mean_std=dict(macro_f1=[value, 0.01]))


def _readout(run, score, fits, latents="latents_v2_ATLAS.pt", **extra):
    d = lambda s: dict(path=f"/x/{run}/latents_v2_{s}.pt", surveys="all", data=f"{NEW}/{s}xPC", ckpt=f"/x/{run}/mae.pt", splits=["train"])
    sc = dict(d(score), path=f"/x/{run}/{latents}", **extra)
    return dict(name="n", fit=[d(f) for f in fits], score=sc, score_split="validation", commit="abc", probe=dict(pools=["mean"]),
                n={"test_used": 50, "test_not_in:/x": 2, "probe_stars": {"class": {"test": 48}, "logp": {"test": 40}}},
                **{"class": {"mean": _block(0.5)}, "logp": {"mean": dict(seeds=[{}], mean_std=dict(rec10=[0.7, 0.0]))}})


def _rows(tmp_path, machine="delta"):
    rows, skipped = C.collect([tmp_path / "results"], [tmp_path / "runs"], machine)
    return rows, skipped


def _one(rows, **want):
    got = [r for r in rows if all(r.get(k) == v for k, v in want.items())]
    assert len(got) == 1, (want, len(got))
    return got[0]


def test_methods_from_the_settings_of_the_run(tmp_path):
    runs = tmp_path / "runs"
    _run(runs, "ours")
    _run(runs, "romae", jepa=False, spectral_aux=0.0)
    _run(runs, "romae_pl", jepa=False, spectral_aux=0.5)
    _run(runs, "sup", jepa=False, supervised=True)
    _run(runs, "ft", jepa=False, supervised=True, init_from="experiments/runs/romae_pl/mae.pt")
    r = C.Runs([runs])
    assert [r.get(n)["method"] for n in ("ours", "romae", "romae_pl", "sup", "ft")] == [
        "Ours", "RoMAE", "RoMAE + Period Loss", "Supervised", "RoMAE + Period Loss, fine-tuned"]
    assert r.get("ft")["finetuned"] == 1 and r.get("ours")["train_surveys"] == "ZTF+CSS"
    assert r.get("missing") == {}


def test_readout_card_own_strict_and_window(tmp_path):
    _run(tmp_path / "runs", "m")
    res = tmp_path / "results"
    _write(res / "windows" / "own.json", _readout("m", "ATLAS", ["ATLAS"], latents="latents_v2_ATLAS_w1000.pt"))
    _write(res / "linear" / "strict.json", dict(_readout("m", "ATLAS", ["ZTF", "CSS"]), probe=dict(kind="linear")))
    _write(res / "windows" / "new.json", _readout("m", "ZTF", ["ZTF", "CSS"], window=100.0, step=77))
    both = _readout("m", "ZTF", ["ZTF", "CSS"])
    both["score"]["data"] = f"{NEW}/ZTFxPC+{NEW}/CSSxPC"  # the scored set holds two surveys, the same two as the fit
    _write(res / "survey_table" / "both.json", both)
    rows, skipped = _rows(tmp_path)
    assert skipped == []
    assert _one(rows, file="survey_table/both.json", metric="macro_f1")["fit_kind"] == "own"
    own = _one(rows, file="windows/own.json", metric="macro_f1")
    assert (own["survey"], own["fit_kind"], own["window_days"], own["stars"], own["n"]) == ("ATLAS", "own", 1000.0, "common", 48)
    assert (own["method"], own["steps"], own["seed"], own["split"], own["split_version"]) == ("Ours", 100, 3, "validation", "new")
    assert "window from the file name" in own["note"] and own["std"] == 0.01 and own["n_repeat"] == 3
    strict = _one(rows, file="linear/strict.json", metric="rec10")
    assert (strict["fit_kind"], strict["fit_surveys"], strict["readout"], strict["task"]) == ("strict", "ZTF+CSS", "linear", "period")
    assert "run's default" in strict["note"] and strict["window_days"] == 250.0
    new = _one(rows, file="windows/new.json", metric="macro_f1")  # a card that carries its own window and step
    assert (new["window_days"], new["steps"], new["fit_kind"], new["note"]) == (100.0, 77, "joined", "")


def test_test_card_pair_reports_few_label_and_forecast(tmp_path):
    runs, res = tmp_path / "runs", tmp_path / "results"
    _run(runs, "m")
    fc = {"unit": "u", "protocol": {"split": "test"}, "predicted latent [mlp]": {"all": {"n": 9, "within_2": 0.6}, "dt 0-1 d": {"n": 4, "within_2": 0.7}},
          "window mean": {"all": {"n": 9, "within_2": 0.2}}, "n": 9}
    _write(runs / "m" / "test_card.json", dict(run="m", step=90, data=f"{NEW}/ZTFxPC", commit=None, cards={
        "class": {"split": "test", "class/attn": _block(0.6)},
        "period": {"logp": {"split": "test", "logp/mean": dict(seeds=[{}], mean_std=dict(rec10=[0.7, 0.0]))},
                   "peak": {"split": "validation", "n": 5, "tolerances": [0.1, 0.01], "strict": [0.8, 0.7], "alias": [0.9, 0.8]}},
        "forecast": {"tail10": fc}}))
    _write(res / "matched" / "m_rows30_validation_ZTF_CSS_errors.json", dict(a="ZTF", b="CSS", what={}, files={}, commit="c", **{
        "class": dict(n_stars=20, seeds=3, scores={"a": {"macro_f1": 0.6}, "b_strict": {"macro_f1": 0.4}},
                      costs={"shift": {"of": "b minus b_strict", "macro_f1": 0.1, "macro_f1_95": [0.05, 0.15]}})}))
    _write(res / "matched" / "m_validation_ZTF_CSS_period.json", dict(a="ZTF", b="CSS", ckpt="/x/m/mae.pt", step=90, split="validation",
           data={"a": f"{NEW}/ZTFxPC"}, commit="c", all={"n_both": 7, "tolerances": [0.1], "a_vs_catalogue": {"strict": [0.8]}, "a_vs_b": {"alias": [0.5]}},
           by_superclass={"RR": {"n_both": 2, "tolerances": [0.1], "b_vs_catalogue": {"strict": [0.3]}}}))
    _write(res / "few" / "results.json", dict(latents="/x/m/latents_v2_ATLAS.pt", test_latents="/x/m/t.pt", draws=5, methods=["logistic"],
           results={"mean": {"logistic": {"5": {"f1_mean": 0.3, "f1_std": 0.02, "accuracy_mean": 0.5, "n_labels": 30, "draws": 5}}}}))
    _write(res / "single_band" / "f.json", {"m_hide-r_ZTF_see-g_ZTF": fc})
    _write(res / "odd.json", {"something": 1})
    rows, skipped = _rows(tmp_path)
    assert len(skipped) == 1 and "odd.json" in skipped[0] and "shape not known" in skipped[0]
    assert _one(rows, card="test_card", metric="macro_f1")["pool"] == "attn"
    peak = _one(rows, card="test_card", metric="peak_10_alias")
    assert (peak["value"], peak["readout"], peak["split"], peak["survey"], peak["steps"]) == (0.9, "peak", "validation", "ZTF", 90)
    f = _one(rows, card="test_card", task="forecast:tail10", subset="predicted latent [mlp] | dt 0-1 d")
    assert (f["value"], f["readout"], f["n"]) == (0.7, "decoder", 4)
    assert _one(rows, card="test_card", subset="window mean")["readout"] == "none"
    e = _one(rows, card="pair_errors", survey="CSS", metric="macro_f1")
    assert (e["run"], e["smoke"], e["fit_kind"], e["split"], e["stars"], e["method"]) == ("m", 1, "strict", "validation", "common", "Ours")
    cost = _one(rows, card="pair_errors", task="cost")
    assert (cost["metric"], cost["lo"], cost["hi"]) == ("class:macro_f1", 0.05, 0.15)
    assert _one(rows, card="pair_period", metric="agree_10_alias")["survey"] == "ZTF|CSS"
    assert _one(rows, card="pair_period", subset="superclass RR pair ZTF-CSS")["value"] == 0.3
    few = _one(rows, card="few_label", metric="macro_f1")
    assert (few["survey"], few["subset"], few["readout"], few["std"], few["split"]) == ("ATLAS", "5 labels per class", "logistic", 0.02, "test")
    one = _one(rows, card="forecast", subset="window mean")
    assert (one["run"], one["survey"], one["task"]) == ("m", "ZTF", "forecast:hide-r_ZTF_see-g_ZTF")
    assert all(set(r) <= set(C.NAMES) for r in rows)


def test_merge_keeps_one_copy_and_writes_the_page_data(tmp_path):
    _run(tmp_path / "runs", "m")
    _write(tmp_path / "results" / "windows" / "own.json", _readout("m", "ATLAS", ["ATLAS"]))
    out = tmp_path / "tables"
    for machine in ("delta", "quest"):
        rows, _ = _rows(tmp_path, machine)
        C.write_csv(rows, out / f"{machine}.csv")
    merged = C.merge(out)
    assert len(merged) == len(rows)  # the same file seen on two machines counts once
    with (out / "all.csv").open() as f:
        assert next(csv.reader(f)) == C.NAMES
    text = (out / "all.js").read_text()
    assert text.startswith("window.RESULTS = ")
    data = json.loads(text[len("window.RESULTS = "):].rstrip().rstrip(";"))
    assert [c["name"] for c in data["columns"]] == C.NAMES and len(data["rows"]) == len(rows)


def test_the_sample_files_of_the_other_machine(tmp_path):
    """One real file of each format that was once skipped (experiments/tables/samples): each must give rows."""
    from pathlib import Path
    samples = Path(__file__).resolve().parents[1] / "tables" / "samples"
    _run(tmp_path / "runs", "enc_ln4pact_s02_p2_zac")
    _run(tmp_path / "runs", "ft_enc2_zac_ls01", jepa=False, supervised=True, init_from="experiments/runs/enc_ln4pact_s02_p2_zac/mae.pt")
    rows, skipped = C.collect([samples], [tmp_path / "runs"], "quest")
    assert skipped == []
    fs = _one(rows, card="frozen_share", metric="macro_f1", pool="mean")
    assert (fs["run"], fs["subset"], fs["n"], fs["n_repeat"], round(fs["value"], 4)) == ("ft_enc2_zac_ls01", "1 % of the labels, draw 0", 659, 3, 0.4934)
    assert (fs["split"], fs["survey"], fs["window_days"]) == ("test", "ZTF+ASASSN+CSS", 250.0)
    assert "encoder: finetuned, started from enc_ln4pact_s02_p2_zac, trained with 1 % of the labels" in fs["note"] and "not in the file" not in fs["note"]
    assert _one(rows, card="frozen_share", metric="val_best", pool="mean")["split"] == "validation"
    hs = _one(rows, card="head_score", metric="macro_f1", pool="logits", split="test")
    assert (hs["method"], hs["steps"], hs["readout"], hs["subset"], round(hs["value"], 4)) == ("Ours, fine-tuned", 3000, "own head", "1 % of the labels", 0.4321)
    fc = _one(rows, card="forecast", metric="within_2", subset="predicted latent [mlp]")
    assert (fc["run"], fc["survey"], fc["n"]) == ("pred_a1", "ZTF", 2536752)
    fold = _one(rows, card="target_fold", run="enc_ln4pact_s02_p2_zac165", metric="wrong", subset="noise 0.1 mag")
    assert fold["value"] == 0.0142


def test_the_paper_rule():
    """The real rule file: the final models are 'main', one-change runs 'variant', old recipes 'history'."""
    import json
    from pathlib import Path
    rules = json.loads((Path(__file__).resolve().parents[1] / "tables" / "paper_runs.json").read_text())["rules"]
    want = {"enc_ln4pact_s02_p2_zac165": "main", "enc_ln4pact_s02_p2_ztf": "main", "bl_romae2_zac_s1": "main", "bl_sup2_zac": "main",
            "ft_enc2_zac_ls01_s2": "few_label", "bl_sup2_zac_ls10": "few_label", "ft_mae2_zac": "few_label", "ft_mae2_zac_lr3e4": "tuning",
            "enc_ln4pact_s02_p2ts_zac165": "variant", "enc_ln4pact_s02_p2_union": "variant", "enc_ln4pact_s02_p2_isect_atlas": "variant",
            "enc_ln2k": "history", "enc_ln4pact_s02_ts_union": "history", "enc_ln4pat_s02_ztf": "history", "bl_mae_ztf": "history", "pred_a1": "history"}
    assert {r: C.paper_group(dict(run=r), rules) for r in want} == want
    assert C.paper_group(dict(run="", file="starembed/enc_ln4k_gr/few_all/results.json"), rules) == "history"
