"""CPU tests of the enc_le2 options of the no-EMA recipe: dense global views (``--view-keep-global``), thin views
(``--views-thin``), local views as the only predictors (``--views-predict local``) and the CLS output as the
star vector (``--star-pool cls``)."""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path

import pytest
import torch

from experiments import jepa, train
from experiments.checkpoint import load_encoder
from experiments.jepa import TokenJEPA, forward_views
from experiments.recipe import apply_recipe
from experiments.star import cls_views
from experiments.views import make_views

RECIPES = Path(train.__file__).parent / "recipes"
#: The enc_le2 recipe with toy sizes: simulated stars, a tiny model, a coarse period grid, CPU.
TOY = ["--data", "sim", "--n-sim", "60", "--width", "24", "--depth", "2", "--heads", "2", "--dec-width", "48", "--dec-heads", "2", "--dec-depth", "1",
       "--jepa-proj-hidden", "16", "--sig-slices", "64", "--star-proj", "32", "32", "16", "--star-slices", "64", "--phase-rope", "1",
       "--spectral-rel", "0.005", "--spectral-p", "0.1", "100", "--min-tokens", "4", "--max-tokens", "64", "--batch-size", "4",
       "--eval-every", "4", "--ckpt-every", "2", "--log-every", "2", "--probe-train", "16", "--probe-val", "8", "--val-objects", "16",
       "--shuffle-objects", "6", "--ladder-curves", "8", "--workers", "0", "--device", "cpu"]  # fmt: skip
NEW_FLAGS = dict(view_keep_global=0.8, views_predict="local", views_thin=4, view_keep_thin=0.12, star_pool="cls")
VIEWS = dict(n_glob=2, n_loc=2, keep=0.5, local_span=(1.0, 3.0), window=5.0)


def rows(out, kind):
    return [r for r in map(json.loads, open(out / "log.jsonl")) if r["kind"] == kind]


def old_make_views(t_days, positions, pad, n_glob, n_loc, keep, local_span, band_drop, window, min_tokens=8):
    """``make_views`` as it was before the enc_le2 options (commit 51be83f), to compare the random draws."""
    b, n = pad.shape
    dev = pad.device
    real = ~pad
    n_real = real.sum(1).float()
    out = []
    for v in range(n_glob + n_loc):
        r = torch.rand(b, n, device=dev)
        anchor_idx = torch.where(real, torch.rand(b, n, device=dev), torch.full((b, n), -1.0, device=dev)).argmax(1)
        anchor = t_days.gather(1, anchor_idx[:, None])
        if v < n_glob:
            kv = real & (r < keep)
            dist = torch.rand(b, n, device=dev)
        else:
            L = local_span[0] + (local_span[1] - local_span[0]) * torch.rand(b, 1, device=dev)
            s = anchor - L * torch.rand(b, 1, device=dev)
            span = real & (t_days >= s) & (t_days < s + L)
            p_keep = (keep * n_real / span.sum(1).clamp(min=1)).clamp(0.3, 0.9)
            kv = span & (r < p_keep[:, None])
            dist = (t_days - (s + L / 2)).abs()
        drop = torch.rand(b, device=dev) < band_drop
        pick = torch.where(kv, torch.rand(b, n, device=dev), torch.full((b, n), -1.0, device=dev)).argmax(1)
        band_pick = positions[:, 1].gather(1, pick[:, None])
        kv = kv & ~(drop[:, None] & (positions[:, 1] == band_pick))
        few = kv.sum(1) < min_tokens
        if few.any():
            near = torch.where(real, dist, torch.full_like(dist, 1e9)).argsort(1).argsort(1) < min_tokens
            kv = torch.where(few[:, None], near & real, kv)
        out.append(kv)
    return torch.stack(out)


def window_batch(b=6, n=200, seed=0):
    """A window batch for ``make_views``: times over 250 days, three bands, some padding."""
    g = torch.Generator().manual_seed(seed)
    t_days = torch.sort(torch.rand(b, n, generator=g) * 250.0, -1).values
    bands = torch.tensor([472.0, 620.0, 750.0])[torch.randint(0, 3, (b, n), generator=g)]
    pad = torch.zeros(b, n, dtype=torch.bool)
    pad[1, 150:] = True
    pad[2, 20:] = True
    return t_days, torch.stack([t_days / 250.0 + 1.0, bands], 1), pad


@pytest.fixture(scope="module")
def le2_run(tmp_path_factory):
    """A toy training run of the enc_le2 recipe: 4 steps on simulated stars."""
    out = tmp_path_factory.mktemp("le2") / "run"
    train.main(["--recipe", str(RECIPES / "enc_le2.toml")] + TOY + ["--steps", "4", "--out", str(out)])
    return out


@pytest.fixture()
def toy(le2_run):
    """``(model with the star head, values, positions, pad, periods)``: the toy enc_le2 model and one token batch."""
    enc, meta = load_encoder(str(le2_run / "mae.pt"), "cpu")
    g = torch.Generator().manual_seed(3)
    values = torch.randn(4, 40, meta.spec.n_channels, generator=g)
    positions = torch.cat([torch.sort(torch.rand(4, 1, 40, generator=g) * 5, -1).values + 1, torch.full((4, 1, 40), 472.0)], 1)
    pad = torch.zeros(4, 40, dtype=torch.bool)
    pad[1, 30:] = True
    return enc.model, values, positions, pad, torch.tensor([0.7, 3.0, 1.1, 2.0])


def run_views(model, batch, seed=0, **kw):
    torch.manual_seed(seed)
    with torch.no_grad():
        return forward_views(model, *batch, **dict(VIEWS, **kw))


# ---------------------------------------------------------------------------------------------- the views


def test_make_views_defaults_draw_as_before():
    t_days, positions, pad = window_batch()
    for seed, (n_glob, n_loc, keep, span) in enumerate([(2, 4, 0.15, (30.0, 80.0)), (2, 2, 0.5, (60.0, 200.0)), (1, 3, 0.3, (10.0, 40.0))]):
        torch.manual_seed(seed)
        old = old_make_views(t_days, positions, pad, n_glob, n_loc, keep, span, 0.2, 250.0)
        state = torch.get_rng_state()
        torch.manual_seed(seed)
        new = make_views(t_days, positions, pad, n_glob, n_loc, keep, span, 0.2, 250.0)
        assert torch.equal(old, new) and torch.equal(state, torch.get_rng_state())  # the same masks, the same number of draws
        # the thin views are drawn last: the views before them do not change
        torch.manual_seed(seed)
        thin = make_views(t_days, positions, pad, n_glob, n_loc, keep, span, 0.2, 250.0, n_thin=3, keep_thin=0.12)
        assert thin.shape[0] == n_glob + n_loc + 3 and torch.equal(thin[: n_glob + n_loc], old)
        # another keep rate for the global views changes them and leaves the local views alone
        torch.manual_seed(seed)
        dense = make_views(t_days, positions, pad, n_glob, n_loc, keep, span, 0.0, 250.0, keep_glob=0.8)
        torch.manual_seed(seed)
        plain = make_views(t_days, positions, pad, n_glob, n_loc, keep, span, 0.0, 250.0)
        assert torch.equal(dense[n_glob:], plain[n_glob:]) and dense[:n_glob].sum() > plain[:n_glob].sum()


def test_make_views_keep_rates():
    t_days, positions, pad = window_batch(b=64, n=200, seed=1)
    pad[:] = False
    torch.manual_seed(0)
    kv = make_views(t_days, positions, pad, 2, 2, 0.5, (60.0, 200.0), 0.0, 250.0, keep_glob=0.8, n_thin=4, keep_thin=0.12)
    share = kv.float().mean((1, 2))
    assert ((share[:2] - 0.8).abs() < 0.02).all() and ((share[4:] - 0.12).abs() < 0.02).all()
    assert 0.3 < share[2] < 0.55 and 0.3 < share[3] < 0.55  # a local view: at most half of the window
    # a thin view covers the whole window, a local view only its stretch
    t_first = torch.where(kv, t_days[None], torch.full_like(t_days, 1e9)[None]).min(2).values
    t_last = torch.where(kv, t_days[None], torch.full_like(t_days, -1e9)[None]).max(2).values
    width = (t_last - t_first).mean(1)
    assert (width[4:] > 215).all() and (width[2:4] < 205).all()
    # band dropout and the top-up to min_tokens act on thin views as on global views
    pad[0, 6:] = True
    torch.manual_seed(1)
    kv = make_views(t_days, positions, pad, 1, 1, 0.5, (60.0, 200.0), 1.0, 250.0, n_thin=2, keep_thin=0.12, min_tokens=5)
    assert not (kv & pad[None]).any() and (kv.sum(2) >= 5).all()
    one_band_less = [len(set(positions[5, 1][kv[v, 5]].tolist())) for v in (2, 3)]
    assert max(one_band_less) <= 2


# ------------------------------------------------------------------------------------------- forward_views


def test_forward_views_defaults_are_the_old_call(toy):
    model, *batch = toy
    model.star_pool = "mean"
    a = run_views(model, batch)
    b = run_views(model, batch, keep_glob=VIEWS["keep"], n_thin=0, keep_thin=0.5, predict="all")
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]) and torch.equal(a[2], b[2])
    assert a[3] == b[3] and "view_tokens_thin" not in a[3]
    assert set(a[4]["stats"]) == {"z_std", "pool_std", "view_tokens"}


def test_thin_views_only_feed_the_star_term(toy, monkeypatch):
    model, *batch = toy
    seen = dict(sig=[], star=[], decode=[])
    sigreg, star_loss, decode = jepa.sigreg, jepa.star_loss, model._decode
    monkeypatch.setattr(jepa, "sigreg", lambda z, **kw: (seen["sig"].append(z.clone()), sigreg(z, **kw))[1])
    monkeypatch.setattr(jepa, "star_loss", lambda proj, sig, pooled, n_glob: (seen["star"].append(pooled.clone()), star_loss(proj, sig, pooled, n_glob))[1])
    monkeypatch.setattr(model, "_decode", lambda x, *a: (seen["decode"].append(x.shape[0]), decode(x, *a))[1])
    for pool in ("mean", "cls"):
        model.star_pool = pool
        for v in seen.values():
            v.clear()
        plain = run_views(model, batch)
        thin = run_views(model, batch, n_thin=3, keep_thin=0.25)
        # the token-level side is the same: the prediction loss, the predictor's rows and the SIGReg input
        assert torch.equal(plain[0], thin[0]) and seen["decode"] == [8, 8, 8, 8]  # 2 global and 2 local views of 4 stars, twice
        assert torch.equal(seen["sig"][0], seen["sig"][1])
        drop = ("view_tokens_thin", "sig_n")  # sig_n follows the random directions of SIGReg, which the thin views shift
            assert {k: v for k, v in thin[3].items() if k not in drop} == {k: v for k, v in plain[3].items() if k not in drop}
        assert 8 <= thin[3]["view_tokens_thin"] < plain[3]["view_tokens_global"]
        # the star-level side has three more views; the first four are the same vectors
        assert seen["star"][0].shape[0] == 4 and seen["star"][1].shape[0] == 7
        assert torch.equal(seen["star"][0], seen["star"][1][:4])
        assert not torch.equal(plain[4]["inv"], thin[4]["inv"]) and torch.isfinite(thin[4]["inv"]) and torch.isfinite(thin[4]["sig"])
    # thin views without the star head are an error
    bare = copy.deepcopy(model)
    bare.star_proj = bare.star_sig = None
    with pytest.raises(ValueError, match="star head"):
        run_views(bare, batch, n_thin=2)


def test_star_pool_cls_is_index_0_of_the_encoder_output(toy, monkeypatch):
    model, *batch = toy
    assert model.star_pool == "cls" and model.use_cls
    ckpt = dict(backbone=model.hparams, mae=dict(decoder=model.dec_cfg, mask_ratio=model.mask_ratio), jepa=dict(model.jepa_hparams))
    assert ckpt["jepa"]["star_pool"] == "cls"
    x = torch.randn(6, 5, 3)
    assert torch.equal(cls_views(x, 2), x[:, 0].view(2, 3, 3))
    outputs, pooled = [], []
    run_transformer, star_loss = model.context.run_transformer, jepa.star_loss
    monkeypatch.setattr(model.context, "run_transformer", lambda *a, **kw: (outputs.append(run_transformer(*a, **kw)), outputs[-1])[1])
    monkeypatch.setattr(jepa, "star_loss", lambda proj, sig, p, n_glob: (pooled.append(p.clone()), star_loss(proj, sig, p, n_glob))[1])
    out = run_views(model, batch, n_thin=3, keep_thin=0.25)
    assert [o.shape[0] for o in outputs] == [8, 8, 12]  # the global, the local and the thin views
    expect = torch.cat([o[:, 0].float().view(-1, 4, o.shape[-1]) for o in outputs])
    assert pooled[0].shape == (7, 4, model.embed_dim) and torch.equal(pooled[0], expect)
    assert out[4]["stats"]["pool_std"] == pytest.approx(float(expect[:2].std(1).mean()))  # the global views
    # the mean of the token latents is another vector
    model.star_pool = "mean"
    run_views(model, batch, n_thin=3, keep_thin=0.25)
    assert pooled[1].shape == pooled[0].shape and not torch.allclose(pooled[1], pooled[0])
    # the option needs the star head and the CLS token
    with pytest.raises(ValueError, match="CLS token"):
        TokenJEPA(**dict(ckpt["backbone"], use_cls=False), **ckpt["mae"], **ckpt["jepa"])
    with pytest.raises(ValueError, match="star-level head"):
        TokenJEPA(**ckpt["backbone"], **ckpt["mae"], **dict(ckpt["jepa"], star_proj=()))
    with pytest.raises(ValueError, match="star_pool"):
        TokenJEPA(**ckpt["backbone"], **ckpt["mae"], **dict(ckpt["jepa"], star_pool="max"))


class ZeroTargets(torch.nn.Module):
    """The token projection with zero outputs for its first two calls (the global and the local tokens, so every
    target is 0). Later calls (the predictions) go through and are kept."""

    def __init__(self, proj):
        super().__init__()
        self.proj, self.calls, self.preds = proj, 0, []

    def forward(self, x):
        self.calls += 1
        out = self.proj(x)
        if self.calls <= 2:
            return torch.zeros_like(out)
        self.preds.append(out)
        return out


def test_views_predict_local_counts_only_the_local_views(toy, monkeypatch):
    model, *batch = toy
    decode, qpads = model._decode, []
    monkeypatch.setattr(model, "_decode", lambda x, pc, padc, q_pos, qpad, f=None: (qpads.append(qpad), decode(x, pc, padc, q_pos, qpad, f))[1])
    result = {}
    for predict, n_loc in (("all", 2), ("local", 2), ("local", 3)):
        model.proj = wrap = ZeroTargets(model.proj)
        qpads.clear()
        out = run_views(model, batch, predict=predict, n_loc=n_loc)
        model.proj = wrap.proj
        views = [2, n_loc] if predict == "all" else [n_loc]
        assert [q.shape[0] for q in qpads] == [4 * v for v in views]  # only these views went through the predictor
        w = (~qpads[0][:4]).float()
        pred = torch.cat(wrap.preds).view(sum(views), 4, -1, wrap.preds[0].shape[-1])
        per_view = ((pred**2).mean(-1) * w[None]).sum((1, 2)) / w.sum()  # the targets are 0
        assert torch.allclose(out[0], per_view.mean(), rtol=1e-5)  # a mean over the views that predict
        result[predict, n_loc] = per_view
    # the same seed gives the same local views: their errors are the last two of "all"
    assert torch.allclose(result["all", 2][2:], result["local", 2], rtol=1e-5)
    # the token SIGReg still reads the global and the local tokens
    seen, sigreg = [], jepa.sigreg
    monkeypatch.setattr(jepa, "sigreg", lambda z, **kw: (seen.append(z.shape[0]), sigreg(z, **kw))[1])
    a, b = run_views(model, batch, predict="all"), run_views(model, batch, predict="local")
    assert seen[0] == seen[1] and a[3]["z_std"] == b[3]["z_std"] and not torch.equal(a[0], b[0])
    with pytest.raises(ValueError, match="local view"):
        run_views(model, batch, predict="local", n_loc=0)
    with pytest.raises(ValueError, match="predict"):
        run_views(model, batch, predict="global")


# ------------------------------------------------------------------------------- recipe, training, checkpoint


def test_enc_le2_recipe():
    le1, le2 = (vars(apply_recipe(train.build_parser(), ["--recipe", str(RECIPES / f"{n}.toml")])) for n in ("enc_le1", "enc_le2"))
    changed = {k for k in le1 if le1[k] != le2[k]}
    assert changed == {"recipe", "views", "view_keep", "local_span", "star_weight", "batch_size", "steps", *NEW_FLAGS} - {"view_keep_thin"}  # 0.12 is the default
    assert (list(le2["views"]), le2["view_keep"], list(le2["local_span"])) == ([2, 2], 0.5, [60.0, 200.0])
    assert {k: le2[k] for k in NEW_FLAGS} == NEW_FLAGS and (le2["star_weight"], le2["star_lambda"]) == (1.0, 0.02)
    assert le2["wandb_group"] == "lejepa" and le2["spectral_aux"] == 0.5 and le2["phase_rope"] == 4 and le2["jepa_proj"] == 16
    # GPU memory: the spectral reader needs about 55 MB per view row. enc_ls1 (1,536 rows) fills the 95 GB card,
    # and 2,048 rows ran out of memory (job 3643917). The dense views of enc_le2 need room on top of the reader.
    view_rows = lambda a: (sum(a["views"]) + a["views_thin"]) * a["batch_size"]
    assert view_rows(le1) == 1536 and view_rows(le2) <= 1280
    assert 200 * 42871 / le2["batch_size"] <= le2["steps"] < 201 * 42871 / le2["batch_size"]  # 200 epochs
    # enc_le1 has the new options at the values that mean "as before"
    assert {k: le1[k] for k in NEW_FLAGS} == train.VIEW_OPTION_DEFAULTS


def test_new_flags_need_the_star_term(capsys):
    noema = ["--jepa", "--jepa-no-ema", "--jepa-proj", "16", "--out", "/nonexistent/never_made"]
    for flags, message in ((["--views-thin", "2"], "--views-thin needs"), (["--star-pool", "cls"], "--star-pool cls needs"),
                           (["--views-predict", "local", "--views", "2", "0"], "--views-predict local needs")):  # fmt: skip
        with pytest.raises(SystemExit):
            train.main(noema + flags)
        assert message in capsys.readouterr().err


def test_enc_le2_toy_run_saves_loads_and_resumes(le2_run):
    out = le2_run
    tr, ev = rows(out, "train"), rows(out, "eval")
    keys = ("lejepa_pred", "lejepa_sig", "lejepa_view_tokens_global", "lejepa_view_tokens_local", "lejepa_view_tokens_thin",
            "star_inv", "star_sig", "star_z_std", "star_pool_std", "star_view_tokens")  # fmt: skip
    assert tr and all(k in r for r in tr for k in keys) and all(k in ev[-1] for k in keys)
    assert all(torch.isfinite(torch.tensor([r["loss"]] + [r[k] for k in keys])).all() for r in tr)
    last = tr[-1]
    assert last["lejepa_view_tokens_thin"] < last["lejepa_view_tokens_local"] < last["lejepa_view_tokens_global"]
    ckpt = torch.load(out / "mae.pt", map_location="cpu", weights_only=False)
    assert ckpt["step"] == 4 and ckpt["jepa"]["star_pool"] == "cls" and ckpt["backbone"]["use_cls"]
    assert {k: ckpt["args"][k] for k in NEW_FLAGS} == NEW_FLAGS and "enc_le2.toml" in ckpt["recipe"]
    # save -> load: the model comes back with the CLS as its star vector; the probes read the encoder width
    enc, meta = load_encoder(str(out / "mae.pt"), "cpu")
    model = enc.model
    assert model.star_pool == "cls" and model.jepa_hparams["star_pool"] == "cls" and model.star_proj[-1].out_features == 16
    again = TokenJEPA.from_checkpoint(ckpt)
    assert again.star_pool == "cls" and all(torch.equal(v, again.state_dict()[k]) for k, v in model.state_dict().items())
    values = torch.randn(4, 12, meta.spec.n_channels)
    positions = torch.cat([torch.sort(torch.rand(4, 1, 12) * 5, -1).values + 1, torch.full((4, 1, 12), 472.0)], 1)
    assert enc.backbone(values, positions, torch.zeros(4, 12, dtype=torch.bool)).shape == (4, 24)
    # a checkpoint of the mean pooling does not store the option, and loads as "mean"
    old = dict(ckpt, jepa={k: v for k, v in ckpt["jepa"].items() if k != "star_pool"})
    mean = TokenJEPA.from_checkpoint(old)
    assert mean.star_pool == "mean" and "star_pool" not in mean.jepa_hparams
    # the loss has a gradient to the star projector and to the CLS token, also under bf16 autocast
    model.requires_grad_(True).train()
    for amp in (False, True):
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
            l_pred, l_sig, _, _, star = forward_views(model, values, positions, torch.zeros(4, 12, dtype=torch.bool), torch.tensor([0.7, 3.0, 1.1, 2.0]),
                                                      **dict(VIEWS, keep_glob=0.8, n_thin=4, predict="local"))  # fmt: skip
            loss = star["inv"] + 0.02 * star["sig"]
        assert torch.isfinite(l_pred + l_sig + loss) and loss.dtype == torch.float32
        model.zero_grad()
        loss.backward()
        assert model.star_proj[0].weight.grad.abs().sum() > 0 and model.context.cls.grad.abs().sum() > 0
        assert model.proj[0].weight.grad is None  # the star term does not go through the token projection
    # a resume without the recipe goes on with the checkpoint's flags
    os.remove(out / "DONE")
    train.main(TOY + ["--steps", "6", "--out", str(out)])
    more = torch.load(out / "mae.pt", map_location="cpu", weights_only=False)
    assert more["step"] == 6 and int(more["state_dict"]["star_sig.step"]) == 6 and more["jepa"]["star_pool"] == "cls"
    assert {k: more["args"][k] for k in NEW_FLAGS} == NEW_FLAGS and more["recipe"] == ckpt["recipe"]
    assert all("lejepa_view_tokens_thin" in r and torch.isfinite(torch.tensor(r["loss"])) for r in rows(out, "train")[len(tr):])
    assert not torch.equal(more["state_dict"]["context.cls"], ckpt["state_dict"]["context.cls"])


def test_resume_of_an_older_checkpoint_keeps_the_new_options_off(tmp_path):
    from experiments.tests.test_star import NOEMA as BASE, STAR

    out = tmp_path / "old"
    NOEMA = BASE + ["--spectral-rel", "0.005", "--spectral-p", "0.1", "100"]  # a coarse period grid, to be quick
    train.main(NOEMA + STAR + ["--steps", "2", "--out", str(out)])
    last = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
    assert "star_pool" not in last["jepa"]
    for k in NEW_FLAGS:  # as a checkpoint from before these flags
        last["args"].pop(k)
    torch.save(last, out / "last.pt")
    os.remove(out / "DONE")
    new = ["--views-thin", "4", "--star-pool", "cls", "--views-predict", "local", "--view-keep-global", "0.8", "--view-keep-thin", "0.3"]
    train.main(NOEMA + STAR + new + ["--steps", "4", "--out", str(out)])
    again = torch.load(out / "mae.pt", map_location="cpu", weights_only=False)
    assert again["step"] == 4 and {k: again["args"][k] for k in NEW_FLAGS} == train.VIEW_OPTION_DEFAULTS
    assert "star_pool" not in again["jepa"] and not any("view_tokens_thin" in r for r in rows(out, "train"))
