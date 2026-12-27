"""Fine-tuning (``--init-from`` with ``--supervised``) and ``--label-share``: toy runs on the CPU."""

import json

import numpy as np
import torch

from experiments import train
from experiments.checkpoint import load_encoder
from experiments.tests import test_mix as tm


def toy_args() -> list[str]:
    toy = list(tm.TOY)
    i = toy.index("--star-proj")  # the toy of test_mix carries the star projector of its own recipe
    del toy[i : i + 4]
    return toy


def losses(out) -> list[float]:
    rows = [json.loads(line) for line in (out / "log.jsonl").read_text().splitlines()]
    return [r["loss"] for r in rows if r.get("kind") == "train" and np.isfinite(r["loss"])]


def run_pair(tmp_path, base: str, ft: str, extra=()):
    pre, out = tmp_path / "pre", tmp_path / "ft"
    train.main(["--recipe", str(tm.RECIPES / f"{base}.toml")] + toy_args() + ["--steps", "6", "--eval-every", "3", "--out", str(pre)])
    common = ["--recipe", str(tm.RECIPES / f"{ft}.toml")] + toy_args() + ["--init-from", str(pre / "mae.pt"), "--lr", "3e-3", "--warmup", "0.1",
                                                                         "--eval-every", "10", "--out", str(out), *extra]  # fmt: skip
    return pre, out, common


def test_finetune_ours_starts_from_the_checkpoint_trains_and_resumes(tmp_path, capsys):
    pre, out, common = run_pair(tmp_path, "enc_ln4pact_s02_p2", "ft_enc2")
    train.main(common + ["--steps", "20"])
    assert "fine-tuning from" in capsys.readouterr().out
    a = torch.load(pre / "mae.pt", map_location="cpu", weights_only=False)
    b = torch.load(out / "mae.pt", map_location="cpu", weights_only=False)
    assert b["kind"] == "jepa" and b["args"]["supervised"] and b["args"]["init_from"] == str(pre / "mae.pt")
    assert b["cls_head"]["weight"].shape[0] == len(b["classes"])
    assert b["spec"] == a["spec"] and b["ladder"] == a["ladder"]  # the token statistics and the ladder of the pretrained model
    moved = {k: bool((a["state_dict"][k] != v).any()) for k, v in b["state_dict"].items() if v.is_floating_point()}
    assert any(v for k, v in moved.items() if "transformer" in k)  # the whole encoder is trained
    assert not any(v for k, v in moved.items() if k.startswith("decoder"))  # the predictor gets no loss
    ls = losses(out)
    assert np.mean(ls[-5:]) < np.mean(ls[:5])  # the labels are learned
    enc, _ = load_encoder(out / "mae.pt")  # loads like any of our checkpoints
    assert enc.dim == b["cls_head"]["weight"].shape[1]
    train.main(common + ["--steps", "24"])  # resume: from last.pt, not from --init-from again
    c = torch.load(out / "mae.pt", map_location="cpu", weights_only=False)
    assert c["step"] == 24 and len(losses(out)) > len(ls)


def test_finetune_first_step_reads_the_pretrained_weights(tmp_path):
    pre, out, common = run_pair(tmp_path, "enc_ln4pact_s02_p2", "ft_enc2")
    train.main(common + ["--steps", "1", "--lr", "0"])
    a = torch.load(pre / "mae.pt", map_location="cpu", weights_only=False)["state_dict"]
    b = torch.load(out / "mae.pt", map_location="cpu", weights_only=False)["state_dict"]
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_finetune_a_masked_autoencoder(tmp_path):
    pre, out, common = run_pair(tmp_path, "bl_mae2", "ft_mae2")
    train.main(common + ["--steps", "80"])
    b = torch.load(out / "mae.pt", map_location="cpu", weights_only=False)
    assert b.get("kind") != "jepa" and b["args"]["supervised"] and "cls_head" in b
    ls = losses(out)
    assert np.mean(ls[-10:]) < np.mean(ls[:10])


def test_label_share_keeps_a_share_of_every_class():
    from types import SimpleNamespace

    recs = [SimpleNamespace(label=c, i=i) for i, c in enumerate([0] * 100 + [1] * 10 + [2] * 3)]
    kept = train.label_subset(recs, 0.1, seed=0)
    assert [sum(r.label == c for r in kept) for c in (0, 1, 2)] == [10, 1, 1]
    assert [r.i for r in kept] == sorted(r.i for r in kept)
    assert [r.i for r in kept] == [r.i for r in train.label_subset(recs, 0.1, seed=0)]
    assert len(train.label_subset(recs, 1.0, seed=0)) == len(recs)


def test_init_from_needs_supervised(tmp_path):
    import pytest

    with pytest.raises(SystemExit):
        train.main(["--recipe", str(tm.RECIPES / "enc_ln4pact_s02_p2.toml")] + toy_args() + ["--init-from", "x.pt", "--out", str(tmp_path)])
    with pytest.raises(SystemExit):
        train.main(["--recipe", str(tm.RECIPES / "enc_ln4pact_s02_p2.toml")] + toy_args() + ["--label-share", "0.5", "--out", str(tmp_path)])


def test_head_score_reads_the_trained_head(tmp_path):
    from experiments.eval import head_score, test_card

    pre, out, common = run_pair(tmp_path, "enc_ln4pact_s02_p2", "ft_enc2")
    train.main(common + ["--steps", "20"])
    lat, lat_test = test_card.make_latents(out / "mae.pt", 0)
    res = head_score.main(["--ckpt", str(out / "mae.pt"), "--out", str(tmp_path / "head.json")])
    for split in ("validation", "test"):
        assert res[split]["n_stars"] > 0 and 0.0 <= res[split]["logits"]["macro_f1"] <= 1.0
    # one star by hand: the head on the cached windows of the first scored validation star
    ck = torch.load(out / "mae.pt", map_location="cpu", weights_only=False)
    cache = torch.load(lat, map_location="cpu", weights_only=False)
    from experiments.eval.common_eval import star_tables

    _, _, tabs = star_tables(lat, lat_test)
    rows = torch.as_tensor(np.asarray(tabs["validation"]["rows"][0]))
    by_hand = (cache["z"][rows].float() @ ck["cls_head"]["weight"].T + ck["cls_head"]["bias"]).mean(0)
    got = head_score.star_outputs(cache["z"], [tabs["validation"]["rows"][0]], ck["cls_head"]["weight"].float(), ck["cls_head"]["bias"].float())
    assert np.allclose(got["logits"][0], by_hand.detach().numpy(), atol=1e-5)
    # the correction for class balance: the log share of the train stars is taken off every output
    sh = head_score.log_shares(tabs["train"]["fine"], list(ck["classes"]))
    assert abs(float(sh.exp().sum()) - 1) < 1e-5 and "probs_bal" in res["test"] and "logits_bal" in res["validation"]
    bal = head_score.star_outputs(cache["z"], [tabs["validation"]["rows"][0]], ck["cls_head"]["weight"].float(), ck["cls_head"]["bias"].float() - sh)
    assert np.allclose(bal["logits"][0], (by_hand - sh).detach().numpy(), atol=1e-5)
    # the caches of another run are refused
    import pytest

    with pytest.raises(SystemExit):
        head_score.run(str(pre / "mae.pt"), lat, lat_test)  # no class head
    empty = head_score.star_outputs(cache["z"], [[]], ck["cls_head"]["weight"].float(), ck["cls_head"]["bias"].float())
    assert np.isinf(empty["logits"]).all() and (empty["probs"] == 0).all()
