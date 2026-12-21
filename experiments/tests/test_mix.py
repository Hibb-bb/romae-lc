"""--mix-kernel: the kernel mix of the input layer (src.model.KernelMix) and the mixed targets.

The checks that matter are the leak checks: a target holds no kept point, an encoder input holds no hidden
point, and a point outside a set never moves a point inside it."""

from __future__ import annotations

import json

import pytest
import torch

from experiments import train
from experiments.checkpoint import load_encoder
from experiments.jepa import forward_views
from experiments.recipe import read_recipe
from experiments.tests.test_le2 import TOY
from experiments.tests.test_tied import RECIPES, token_batch
from src.model import KernelMix

BASE, MIX = "enc_ln4pact_s02_p2", "enc_ln4pact_s02_p2k"


def toy(b=3, n=12, d=5, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(b, n, d, generator=g)
    t = torch.sort(torch.rand(b, n, generator=g) * 40.0, dim=1).values  # days
    lam = torch.randint(0, 3, (b, n), generator=g).float() * 0.25
    return x, torch.stack([t, lam], 1)


def open_gate(mix, raw=1.5):
    with torch.no_grad():
        mix.gate_raw.fill_(raw)
        mix.scale_logits.copy_(torch.tensor([0.3, -0.2, 0.5, 0.1]))
    return mix


# ------------------------------------------------------------------------------------------ the layer


def test_the_gate_starts_at_zero_and_the_layer_is_then_the_identity():
    x, pos = toy()
    mix = KernelMix(time_scale=1.0)
    assert float(mix.gate) == 0.0 and torch.equal(mix(x, pos), x)
    assert mix.numbers()["w0"] == pytest.approx(0.25)


def test_the_gate_is_bounded_and_the_time_scales_are_not_learned():
    mix = KernelMix(time_scale=1.0)
    with torch.no_grad():
        mix.gate_raw.fill_(50.0)
    assert float(mix.gate) == pytest.approx(0.5)
    with torch.no_grad():
        mix.gate_raw.fill_(-50.0)
    assert float(mix.gate) == pytest.approx(-0.5)
    assert "taus" not in dict(mix.named_parameters()) and "taus" in dict(mix.named_buffers())
    assert sorted(dict(mix.named_parameters())) == ["gate_raw", "log_ell", "scale_logits"]
    with torch.no_grad():
        mix.log_ell.fill_(99.0)
    assert float(mix.ell) == pytest.approx(3.0)  # the wavelength scale cannot run away either


def test_the_weights_sum_to_one_and_near_points_count_more():
    x, pos = toy()
    mix = open_gate(KernelMix(time_scale=1.0))
    pad = torch.zeros(3, 12, dtype=torch.bool)
    pad[:, 9:] = True
    w = mix.weights(pos, pad)
    assert torch.allclose(w.sum(-1), torch.ones(3, 12), atol=1e-5)
    assert float(w[:, :9, 9:].abs().max()) == 0.0  # no weight on a point outside the set
    assert bool((w[:, :9].argmax(-1) == torch.arange(9)[None]).all())  # a point's own weight is the largest
    const = torch.ones_like(x) * 3.0
    assert torch.allclose(mix(const, pos, pad), const, atol=1e-5)  # a mean of equal values is that value
    # a point with no other point in its set stays as it is
    alone = torch.ones(3, 12, dtype=torch.bool)
    alone[:, 4] = False
    assert torch.allclose(mix(x, pos, alone)[:, 4], x[:, 4], atol=1e-6)


def test_a_point_outside_the_set_never_moves_a_point_inside():
    x, pos = toy()
    mix = open_gate(KernelMix(time_scale=1.0))
    pad = torch.zeros(3, 12, dtype=torch.bool)
    pad[:, ::3] = True
    out = mix(x, pos, pad)
    assert not torch.allclose(out[~pad], x[~pad], atol=1e-3)  # the gate is open: the points did move
    x2, pos2 = x.clone(), pos.clone()
    x2[pad] = 1e3 * torch.randn_like(x2[pad])  # other values, other times and other bands outside the set
    pos2[:, 0][pad] += 7.0
    pos2[:, 1][pad] += 1.0
    assert torch.equal(mix(x2, pos2, pad)[~pad], out[~pad])


def test_time_scale_and_wavelength_enter_the_weights():
    mix = open_gate(KernelMix(time_scale=2.0))
    pos = torch.tensor([[[0.0, 0.004, 5.0], [0.0, 0.0, 0.0]]])  # position units; days = 2 x
    w = mix.weights(pos)[0]
    assert w[0, 1] > 5 * w[0, 2]  # 0.008 d away against 10 d away (only the 10-day kernel reaches that far)
    far_band = torch.tensor([[[0.0, 0.004, 5.0], [0.0, 2.0, 0.0]]])
    assert mix.weights(far_band)[0][0, 1] < 0.1 * w[0, 1]  # the same time gap, a far wavelength


# --------------------------------------------------------------------------------- the recipe and a run


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    out = {}
    for name in (BASE, MIX):
        out[name] = tmp_path_factory.mktemp("mix") / name
        train.main(["--recipe", str(RECIPES / f"{name}.toml")] + TOY + ["--steps", "4", "--eval-every", "2", "--out", str(out[name])])
    return out


def test_the_recipe_differs_only_in_the_mix():
    a, b = read_recipe(RECIPES / f"{BASE}.toml"), read_recipe(RECIPES / f"{MIX}.toml")
    assert {k for k in set(a) | set(b) if a.get(k) != b.get(k)} == {"mix_kernel"} and b["mix_kernel"] is True


def test_a_run_trains_logs_and_saves_the_option(runs):
    rows = [json.loads(line) for line in (runs[MIX] / "log.jsonl").read_text().splitlines()]
    steps = [r for r in rows if "lejepa_mix_gate" in r]
    assert steps and all(torch.isfinite(torch.tensor(r["loss"])) for r in steps)
    for k in ("mix_w0", "mix_w3", "mix_ell", "mix_std", "mix_shift", "mix_within", "mix_mag_r2", "mix_time_r2", "mix_band_r2"):
        assert f"lejepa_{k}" in steps[-1]
    assert abs(steps[-1]["lejepa_mix_gate"]) <= 0.5
    enc, _ = load_encoder(str(runs[MIX] / "mae.pt"), "cpu")
    assert enc.model.context.mix is not None and enc.model.hparams["mix"]["taus"] == pytest.approx([0.01, 0.1, 1.0, 10.0])
    plain, _ = load_encoder(str(runs[BASE] / "mae.pt"), "cpu")
    assert plain.model.context.mix is None and "mix" not in plain.model.hparams
    assert not any(k.startswith("lejepa_mix_") for r in (json.loads(x) for x in (runs[BASE] / "log.jsonl").read_text().splitlines()) for k in r)


def _model(runs, raw=1.5):
    enc, meta = load_encoder(str(runs[MIX] / "mae.pt"), "cpu")
    model = enc.model
    open_gate(model.context.mix, raw)
    return model, meta


def test_with_the_gate_at_zero_the_mixed_target_is_the_tied_target(runs):
    model, meta = _model(runs, raw=0.0)
    model.eval()
    values, positions, pad, _ = token_batch(meta.spec.n_channels)
    group = ~pad & (torch.rand(pad.shape, generator=torch.Generator().manual_seed(1)) < 0.5)
    with torch.no_grad():
        assert torch.allclose(model.mixed_target(values, positions, group)[group], model.tied_target(values)[group], atol=1e-6)


def test_a_target_holds_no_kept_point_and_no_error_bar(runs):
    """The leak check of the targets: change everything about the points outside the hidden set (their
    brightness, error bars, times and bands), and the error bars of the hidden points: no target moves."""
    model, meta = _model(runs)
    model.eval()
    values, positions, pad, _ = token_batch(meta.spec.n_channels)
    group = ~pad & (torch.rand(pad.shape, generator=torch.Generator().manual_seed(2)) < 0.5)
    with torch.no_grad():
        t0 = model.mixed_target(values, positions, group)
        assert not torch.allclose(t0[group], model.tied_target(values)[group], atol=1e-3)  # the mix is on
        v2, p2 = values.clone(), positions.clone()
        v2[~group] = torch.randn_like(v2[~group]) * 5.0
        v2[..., 1:] = torch.randn_like(v2[..., 1:])  # every channel but the brightness, hidden points too
        p2[:, 0][~group] += 3.0
        p2[:, 1][~group] += 0.7
        assert torch.equal(model.mixed_target(v2, p2, group)[group], t0[group])
        # and a hidden neighbour does move it: the target is not the point alone
        v3 = values.clone()
        i = group[0].nonzero()[0, 0]
        v3[0, i, 0] += 2.0
        moved = (model.mixed_target(v3, positions, group)[0] - t0[0]).abs().sum(-1) > 1e-6
        assert int((moved & group[0]).sum()) > 1


def test_an_encoder_input_holds_no_padded_point(runs):
    """The leak check of the encoder side: the points outside a view are padding in its packed rows; nothing
    about them reaches the embeddings of the view's points."""
    model, meta = _model(runs)
    enc = model.context.eval()
    values, positions, pad, _ = token_batch(meta.spec.n_channels)
    out = pad.clone()
    out[:, ::2] = True  # every second point is outside the view
    with torch.no_grad():
        e0 = enc.embed(values, positions, out)
        v2, p2 = values.clone(), positions.clone()
        v2[out] = torch.randn_like(v2[out]) * 5.0
        p2[:, 0][out] += 3.0
        assert torch.equal(enc.embed(v2, p2, out)[~out], e0[~out])
        assert not torch.allclose(e0[~out], enc.projection(values)[~out], atol=1e-4)  # the mix is on


def test_the_loss_uses_the_mixed_targets_and_the_gate_gets_a_gradient(runs):
    model, meta = _model(runs, raw=0.0)
    model.train()
    for p in model.parameters():
        p.requires_grad_(True)
    values, positions, pad, _ = token_batch(meta.spec.n_channels)
    torch.manual_seed(0)
    l_pred, l_sig, _, stats, _ = forward_views(model, values, positions, pad, n_glob=2, n_loc=2, keep=0.5, keep_glob=0.8, predict="local", window=250.0,
                                               local_span=(60.0, 200.0))  # fmt: skip
    assert stats["mix_gate"] == 0.0 and stats["mix_shift"] == pytest.approx(0.0, abs=1e-10) and stats["mix_std"] > 0
    (l_pred + l_sig).backward()
    g = model.context.mix.gate_raw.grad
    assert g is not None and torch.isfinite(g) and float(g.abs()) > 0.0
