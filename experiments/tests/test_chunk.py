"""CPU tests of the chunk target (``--target-chunk``, recipe enc_ln4pat_s02_p2c): the hidden points outside a local
view's stretch get a target from the encoder run on those points alone; the rest keep the tied target."""

from __future__ import annotations

import json

import pytest
import torch

from experiments import jepa, train
from experiments.checkpoint import load_encoder
from experiments.jepa import CHUNK_MIN, forward_views
from experiments.tests.test_le2 import TOY
from experiments.tests.test_tied import RECIPES, VIEWS, token_batch
from experiments.views import make_views


@pytest.fixture(scope="module")
def chunk_run(tmp_path_factory):
    out = tmp_path_factory.mktemp("chunk") / "run"
    train.main(["--recipe", str(RECIPES / "enc_ln4pat_s02_p2c.toml")] + TOY + ["--steps", "4", "--eval-every", "2", "--out", str(out)])
    return out


def test_spans_come_with_the_same_views():
    torch.manual_seed(0)
    b, n = 4, 60
    t = torch.sort(torch.rand(b, n) * 250.0, 1).values
    pos = torch.stack([t / 250.0 + 1.0, torch.randint(0, 2, (b, n)).float()], 1)
    pad = torch.zeros(b, n, dtype=torch.bool)
    pad[1, 40:] = True
    args = (t, pos, pad, 2, 2, 0.5, (60.0, 200.0), 0.2, 250.0)
    torch.manual_seed(3)
    plain = make_views(*args)
    torch.manual_seed(3)
    keeps, spans = make_views(*args, return_span=True)
    assert torch.equal(plain, keeps) and spans.shape == (2, b, n)  # the same draws with and without the spans
    assert not (spans & pad[None]).any()
    for v in range(2):  # a stretch is one interval of time: no real point outside it lies between two points inside it
        for r in range(b):
            inside = t[r][spans[v, r]]
            if len(inside):
                between = (~pad[r]) & (t[r] >= inside.min()) & (t[r] <= inside.max())
                assert torch.equal(between, spans[v, r])


def test_a_run_trains_with_chunk_targets_and_logs_the_watch_numbers(chunk_run):
    enc, meta = load_encoder(str(chunk_run / "mae.pt"), "cpu")
    assert enc.model.target_chunk and enc.model.jepa_hparams["target_chunk"] is True and meta.args["target_chunk"] is True
    rows = [json.loads(line) for line in (chunk_run / "log.jsonl").read_text().splitlines()]
    tr = [r for r in rows if r["kind"] == "train"][-1]
    keys = ("chunk_share", "pred_r2_chunk", "pred_r2_point", "chunk_std", "chunk_within", "chunk_mag_r2", "chunk_time_r2", "chunk_tied_r2")
    assert all(f"lejepa_{k}" in tr for k in keys), sorted(k for k in tr if "chunk" in k)
    assert 0.0 < tr["lejepa_chunk_share"] < 1.0 and abs(tr["lejepa_chunk_std"] - 1.0) < 0.05
    assert all(torch.isfinite(torch.tensor(float(tr[f"lejepa_{k}"]))) for k in keys)


def spy_run(model, monkeypatch, batch, grad=False):
    """One call of ``forward_views`` with fixed views. Returns ``(losses, calls of the projection head, spans)``.
    The calls come in this order: the tied targets, the chunk targets, then the predictions."""
    seen, got = [], {}
    proj, mv = model.proj, jepa.make_views

    class Proj(torch.nn.Module):
        def forward(self, x):
            seen.append(proj(x))
            if grad and seen[-1].requires_grad:
                seen[-1].retain_grad()
            return seen[-1]

    monkeypatch.setattr(model, "proj", Proj())
    monkeypatch.setattr(jepa, "make_views", lambda *a, **k: got.setdefault("views", mv(*a, **k)))
    torch.manual_seed(0)
    with torch.set_grad_enabled(grad):
        out = forward_views(model, *batch, **dict(VIEWS, predict="local"))
    monkeypatch.setattr(model, "proj", proj)
    monkeypatch.setattr(jepa, "make_views", mv)
    return out, seen, got["views"][1]


def test_the_prediction_loss_sends_no_gradient_into_the_chunk_targets_and_sigreg_does(chunk_run, monkeypatch):
    enc, meta = load_encoder(str(chunk_run / "mae.pt"), "cpu")
    model = enc.model.train()
    for p in model.parameters():
        p.requires_grad_(True)
    (l_pred, l_sig, *_), seen, _ = spy_run(model, monkeypatch, token_batch(meta.spec.n_channels), grad=True)
    chunk_out = seen[1]
    l_pred.backward(retain_graph=True)
    assert chunk_out.grad is None or float(chunk_out.grad.abs().sum()) == 0.0
    assert float(seen[0].grad.abs().sum()) > 0.0  # the tied targets keep the gradient of the prediction loss, as before
    l_sig.backward()
    assert float(chunk_out.grad.abs().sum()) > 0.0


def test_a_chunk_target_reads_its_own_chunk_and_no_point_inside_the_stretch(chunk_run, monkeypatch):
    enc, meta = load_encoder(str(chunk_run / "mae.pt"), "cpu")
    model = enc.model.eval()
    values, positions, pad, periods = token_batch(meta.spec.n_channels)
    _, seen, spans = spy_run(model, monkeypatch, (values, positions, pad, periods))
    base = seen[1]  # [n_loc b, kc, D], before the standardising
    cm = (~pad)[None] & ~spans
    cm = cm & (cm.sum(2, keepdim=True) >= CHUNK_MIN)
    b = pad.shape[0]
    rows = [(v, r) for v in range(spans.shape[0]) for r in range(b) if cm[v, r].any() and (spans[v, r] & ~pad[r]).any()]
    assert rows, f"no (view, row) of the toy batch has both a chunk and a stretch: chunk sizes {cm.sum(2).tolist()}"
    v_, r = rows[0]
    inside, outside = int(spans[v_, r].nonzero()[0]), int(cm[v_, r].nonzero()[0])
    k, row = int(cm[v_, r].sum()), v_ * b + r  # the row of that view and star in the chunk pass
    for idx, moves in ((inside, False), (outside, True)):
        v = values.clone()
        v[r, idx, 0] += 1.0
        _, seen2, spans2 = spy_run(model, monkeypatch, (v, positions, pad, periods))
        assert torch.equal(spans, spans2)
        same = torch.allclose(base[row, :k], seen2[1][row, :k], atol=1e-6)
        assert same != moves
    # the error and any other value channel are not read
    v = values.clone()
    v[..., 1:] += 0.5
    _, seen3, _ = spy_run(model, monkeypatch, (v, positions, pad, periods))
    assert torch.allclose(base, seen3[1], atol=1e-6)
