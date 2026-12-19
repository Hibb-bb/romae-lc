"""--target-stop with the tied target: the prediction loss sends no gradient into the tied targets."""

from __future__ import annotations

import json

import pytest
import torch

from experiments import train
from experiments.checkpoint import load_encoder
from experiments.recipe import read_recipe
from experiments.tests.test_chunk import spy_run
from experiments.tests.test_le2 import TOY
from experiments.tests.test_tied import RECIPES, token_batch


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    out = {}
    for name in ("enc_ln4pact_s02", "enc_ln4pact_s02_ts"):
        out[name] = tmp_path_factory.mktemp("stop") / name
        train.main(["--recipe", str(RECIPES / f"{name}.toml")] + TOY + ["--steps", "4", "--eval-every", "2", "--out", str(out[name])])
    return out


def test_the_recipe_differs_only_in_target_stop():
    a, b = read_recipe(RECIPES / "enc_ln4pact_s02.toml"), read_recipe(RECIPES / "enc_ln4pact_s02_ts.toml")
    assert {k for k in set(a) | set(b) if a.get(k) != b.get(k)} == {"target_stop"} and b["target_stop"] is True


def test_a_run_trains_and_saves_the_option(runs):
    rows = [json.loads(line) for line in (runs["enc_ln4pact_s02_ts"] / "log.jsonl").read_text().splitlines()]
    steps = [r for r in rows if "lejepa_pred_r2" in r]
    assert steps and all(torch.isfinite(torch.tensor(r["loss"])) for r in steps)
    assert any("fold_wrong" in r for r in rows)
    enc, _ = load_encoder(str(runs["enc_ln4pact_s02_ts"] / "mae.pt"), "cpu")
    assert enc.model.target_stop and enc.model.jepa_hparams["target_stop"] is True
    plain, _ = load_encoder(str(runs["enc_ln4pact_s02"] / "mae.pt"), "cpu")
    assert not plain.model.target_stop and "target_stop" not in plain.model.jepa_hparams


@pytest.mark.parametrize("name, cut", [("enc_ln4pact_s02", False), ("enc_ln4pact_s02_ts", True)])
def test_the_prediction_loss_reaches_the_tied_targets_only_without_the_option(runs, monkeypatch, name, cut):
    enc, meta = load_encoder(str(runs[name] / "mae.pt"), "cpu")
    model = enc.model.train()
    for p in model.parameters():
        p.requires_grad_(True)
    (l_pred, l_sig, *_), seen, _ = spy_run(model, monkeypatch, token_batch(meta.spec.n_channels), grad=True)
    tied = seen[0]  # the first call of the projection head: the tied targets
    l_pred.backward(retain_graph=True)
    got = 0.0 if tied.grad is None else float(tied.grad.abs().sum())
    assert (got == 0.0) if cut else (got > 0.0)
    # the projection head still learns from the prediction side, and SIGReg still reaches the targets
    assert any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in model.proj.parameters())
    l_sig.backward()
    assert float(tied.grad.abs().sum()) > 0.0
