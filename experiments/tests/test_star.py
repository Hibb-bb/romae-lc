"""CPU tests of the star-level LeJEPA term (experiments/star.py, ``--star-weight``)."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path

import pytest
import torch

from experiments import train
from experiments.checkpoint import load_encoder
from experiments.jepa import forward_views
from experiments.star import SlicedEppsPulley, pool_views, star_loss, star_mlp
from experiments.tests._args import MAE_ARGS

#: hchen38's implementation, the code that experiments/star.py ports. It is only read.
REFERENCE = Path("/projects/bfrf/hchen38/romae-lc/Paper2/Evidence/loss_implementation.py")
#: A toy no-EMA run (as test_jepa.test_jepa_no_ema_views).
NOEMA = MAE_ARGS + ["--jepa", "--jepa-no-ema", "--jepa-proj", "16", "--jepa-proj-hidden", "16", "--sig-slices", "64",
                    "--spectral", "--spectral-aux", "0.5", "--phase-rope", "1", "--dec-width", "48", "--n-frames", "1", "--mask-ratio", "0.85",
                    "--view-keep", "0.3", "--local-span", "1", "3"]  # fmt: skip
STAR = ["--star-weight", "1.0", "--star-proj", "32", "32", "16", "--star-slices", "64"]
STAR_KEYS = ("star_inv", "star_sig", "star_z_std", "star_pool_std", "star_view_tokens")


def reference():
    if not os.access(REFERENCE, os.R_OK):
        pytest.skip(f"the reference file {REFERENCE} cannot be read")
    spec = importlib.util.spec_from_file_location("star_reference", REFERENCE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def rows(out, kind):
    return [r for r in map(json.loads, open(out / "log.jsonl")) if r["kind"] == kind]


def test_sigreg_equals_the_reference():
    ref = reference()
    ours, theirs = SlicedEppsPulley(64), ref.SlicedEppsPulley(64)
    torch.manual_seed(0)
    for x in (torch.randn(6, 40, 16), 0.3 * torch.randn(50, 16) + 1.0, torch.randn(3, 8, 16).double().float()):
        a, b = ours(x), theirs(x)
        assert torch.equal(a, b), (float(a), float(b))  # the same directions (same step counter), the same scale
    assert int(ours.step) == int(theirs.step) == 3
    # the projector has the same layers, and the whole loss is the same number
    torch.manual_seed(1)
    p_ours = star_mlp([24, 32, 32, 16])
    torch.manual_seed(1)
    p_ref = ref.mlp([24, 32, 32, 16])
    assert [type(m).__name__ for m in p_ours] == [type(m).__name__ for m in p_ref]
    assert all(torch.equal(v, p_ref.state_dict()[k]) for k, v in p_ours.state_dict().items())
    pooled = torch.randn(6, 10, 24)
    inv, sig, _ = star_loss(p_ours, SlicedEppsPulley(64), pooled, 2)
    z = p_ref(pooled.reshape(60, 24)).view(6, 10, 16)  # LeJEPA.loss_on_views without cross heads
    assert torch.allclose(inv, (z[:2].mean(0)[None] - z).square().mean()) and torch.allclose(sig, ref.SlicedEppsPulley(64)(z))


def test_sigreg_small_for_gaussian_large_for_collapsed():
    torch.manual_seed(0)
    sig = SlicedEppsPulley(256)
    gauss = torch.randn(4, 256, 16)
    collapsed = torch.randn(4, 1, 16).expand(4, 256, 16) + 1e-3 * torch.randn(4, 256, 16)  # every star the same
    a, b = float(sig(gauss)), float(sig(collapsed))
    assert a < 0.05 * b and b > 10, (a, b)
    assert int(sig.step) == 2
    g0 = torch.get_rng_state()
    sig(gauss)
    assert torch.equal(g0, torch.get_rng_state())  # the directions do not use the global random stream
    # the mean over a view's tokens leaves the padding out
    tok, pad = torch.randn(4, 5, 3), torch.zeros(4, 5, dtype=torch.bool)
    pad[1, 2:] = True
    pooled, cnt = pool_views(tok, pad, 2)
    assert pooled.shape == (2, 2, 3) and cnt.tolist() == [5, 2, 5, 5] and torch.allclose(pooled[0, 1], tok[1, :2].mean(0))


def test_star_term_trains_saves_and_resumes(tmp_path):
    out = tmp_path / "star"
    train.main(NOEMA + STAR + ["--steps", "4", "--out", str(out)])
    tr, ev = rows(out, "train"), rows(out, "eval")
    assert tr and all(k in r for r in tr for k in STAR_KEYS) and all(k in ev[-1] for k in STAR_KEYS)
    assert all(torch.isfinite(torch.tensor([r["loss"]] + [r[k] for k in STAR_KEYS])).all() for r in tr)
    ckpt = torch.load(out / "mae.pt", map_location="cpu", weights_only=False)
    assert ckpt["jepa"]["star_proj"] == [32, 32, 16] and ckpt["jepa"]["star_slices"] == 64 and ckpt["args"]["star_weight"] == 1.0
    assert int(ckpt["state_dict"]["star_sig.step"]) == 4  # one call per training step
    # the checkpoint loads; the probes read the encoder width, not the projector
    enc, meta = load_encoder(str(out / "mae.pt"), "cpu")
    model = enc.model
    assert model.star_proj is not None and enc.dim == model.embed_dim == 24 and model.star_proj[-1].out_features == 16
    values = torch.randn(4, 12, meta.spec.n_channels)
    positions = torch.cat([torch.sort(torch.rand(4, 1, 12) * 5, -1).values + 1, torch.full((4, 1, 12), 472.0)], 1)
    pad, periods = torch.zeros(4, 12, dtype=torch.bool), torch.tensor([0.7, 3.0, 1.1, 2.0])
    assert enc.backbone(values, positions, pad).shape == (4, 24)
    model.requires_grad_(True).train()
    for amp in (False, True):  # the GPU run trains under bf16 autocast
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
            l_pred, l_sig, _, _, star = forward_views(model, values, positions, pad, periods, keep=0.3, local_span=(1.0, 3.0), window=5.0)
            loss = l_pred + l_sig + star["inv"] + 0.02 * star["sig"]
        assert torch.isfinite(loss) and star["inv"].dtype == star["sig"].dtype == torch.float32
        assert set(star["stats"]) == {"z_std", "pool_std", "view_tokens"} and star["stats"]["view_tokens"] >= 8
        model.zero_grad()
        loss.backward()
        assert model.star_proj[0].weight.grad.abs().sum() > 0 and model.context.projection.weight.grad.abs().sum() > 0
    # a resume goes on from the saved projector and step counter
    os.remove(out / "DONE")
    train.main(NOEMA + ["--steps", "6", "--out", str(out)])  # the star flags come from the checkpoint
    again = torch.load(out / "mae.pt", map_location="cpu", weights_only=False)
    assert again["step"] == 6 and int(again["state_dict"]["star_sig.step"]) == 6 and again["args"]["star_weight"] == 1.0
    assert again["state_dict"]["star_proj.1.num_batches_tracked"] == 6
    assert not torch.equal(again["state_dict"]["star_proj.0.weight"], ckpt["state_dict"]["star_proj.0.weight"])


def test_star_weight_zero_changes_nothing(tmp_path):
    a, b = tmp_path / "plain", tmp_path / "zero"
    train.main(NOEMA + ["--steps", "3", "--out", str(a)])
    train.main(NOEMA + ["--star-weight", "0", "--star-proj", "32", "16", "--steps", "3", "--out", str(b)])
    ca, cb = (torch.load(p / "mae.pt", map_location="cpu", weights_only=False) for p in (a, b))
    assert list(ca["state_dict"]) == list(cb["state_dict"]) and not any("star" in k for k in cb["state_dict"])
    assert all(torch.equal(v, cb["state_dict"][k]) for k, v in ca["state_dict"].items())
    assert sorted(ca) == sorted(cb) and ca["jepa"] == cb["jepa"] and "star_proj" not in cb["jepa"]
    for ra, rb in zip(rows(a, "train") + rows(a, "eval"), rows(b, "train") + rows(b, "eval")):
        assert set(ra) == set(rb) and not any(k.startswith("star") for k in rb)
    # an old checkpoint has no star flags at all: it loads, and the term is off
    for k in ("star_weight", "star_lambda", "star_proj", "star_slices"):
        ca["args"].pop(k)
    enc, _ = load_encoder(ca, "cpu")
    assert enc.model.star_proj is None


def test_star_weight_needs_no_ema(capsys):
    with pytest.raises(SystemExit):
        train.main(MAE_ARGS + ["--jepa", "--star-weight", "1.0", "--out", "/nonexistent/never_made"])
    assert "--star-weight needs" in capsys.readouterr().err


def test_enc_ls1_recipe_is_enc_le1_plus_the_star_term():
    from experiments.recipe import apply_recipe

    recipes = Path(train.__file__).parent / "recipes"
    le1, ls1 = (vars(apply_recipe(train.build_parser(), ["--recipe", str(recipes / f"{n}.toml")])) for n in ("enc_le1", "enc_ls1"))
    assert {k for k in le1 if le1[k] != ls1[k]} == {"recipe", "star_weight"}
    assert (ls1["star_weight"], ls1["star_lambda"], list(ls1["star_proj"]), ls1["star_slices"]) == (1.0, 0.02, [2048, 2048, 512], 1024)
    assert ls1["wandb_group"] == "lejepa" and ls1["spectral_aux"] == 0.5 and ls1["phase_rope"] == 4 and ls1["jepa_proj"] == 16
