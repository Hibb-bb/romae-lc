"""CPU tests of the tied target (``--target-tied``, recipes enc_lt1 and enc_lts1): the target of a point is a
small network on the point's own values, SIGReg is on these targets, and the prediction loss counts only the
points that the predicting view did not keep."""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from experiments import jepa, train
from experiments.checkpoint import load_encoder
from experiments.jepa import TokenJEPA, forward_views, sigreg
from experiments.recipe import apply_recipe
from experiments.star import cls_views, pool_views, star_loss
from experiments.tests.test_le2 import TOY
from experiments.views import make_views, pack, take
from src.model import spectral_frequency
from src.spectral import spectral_aux_loss

RECIPES = Path(train.__file__).parent / "recipes"
VIEWS = dict(n_glob=2, n_loc=2, keep=0.5, local_span=(1.0, 3.0), window=5.0)
TIED_KEYS = ("lejepa_pred", "lejepa_sig", "lejepa_tied_std", "lejepa_pred_std", "lejepa_hidden_share", "lejepa_pred_r2",
             "lejepa_view_tokens_global", "lejepa_view_tokens_local", "lejepa_target_share")  # fmt: skip
STAR_KEYS = ("star_inv", "star_sig", "star_z_std", "star_pool_std", "star_view_tokens")


def rows(out, kind):
    return [r for r in map(json.loads, open(out / "log.jsonl")) if r["kind"] == kind]


# ``forward_views`` as it was before the tied target (commit 4165d98), to compare the numbers with the option off.
def old_forward_views(model: TokenJEPA, values, positions, pad, periods=None, n_glob=2, n_loc=4, keep=0.15,
                  local_span=(30.0, 80.0), band_drop=0.2, window=250.0, sig_max_n=4096, keep_glob=None, n_thin=0,
                  keep_thin=0.12, predict="all"):
    """The no-EMA multi-view loss (LeJEPA at the token level). Returns ``(pred, sigreg, spectral_aux, stats, star)``;
    the caller weights them. ``periods [b]`` (training-time catalogue period) feeds the spectral aux loss on the
    global views; the phase rope uses the encoder's own frequency from the first global view.
    ``star`` is None without the star-level head. With it, ``star`` is ``dict(inv, sig, stats)``: the two terms
    of :func:`experiments.star.star_loss` on the star vector of every view, and numbers to log. The star vector
    is the mean token latent of the view, or its CLS output with ``model.star_pool == "cls"``.

    The options below are off by default.

    - ``keep_glob``: the keep rate of the global views (None: ``keep``, as for the local views).
    - ``predict``: ``"all"``: every view predicts the targets. ``"local"``: only the local views predict, and
      the global views only give the targets. The prediction loss is a mean over the views that predict.
    - ``n_thin``, ``keep_thin``: thin views (:func:`experiments.views.make_views`). The encoder encodes them, and
      they add rows to the star-level term. They are not targets, the predictor never sees them, and their
      tokens are not in the token SIGReg. They need the star-level head."""
    enc = model.context
    b, n = pad.shape
    if predict not in ("all", "local"):
        raise ValueError(f"predict must be 'all' or 'local', got {predict!r}")
    if predict == "local" and n_loc < 1:
        raise ValueError("predict='local' needs at least one local view")
    if n_thin and model.star_proj is None:
        raise ValueError("thin views only feed the star-level term: the model has no star head (star_proj)")
    ts = enc.spectral.time_scale if enc.spectral is not None else 1.0
    t_days = (positions[:, 0].float() - 1.0) * ts
    keeps = make_views(t_days, positions, pad, n_glob, n_loc, keep, local_span, band_drop, window,
                       keep_glob=keep_glob, n_thin=n_thin, keep_thin=keep_thin)
    V = n_glob + n_loc  # the views of the token-level loss; the thin views come after them in ``keeps``

    def encode(kv):  # kv [m, b, n] -> per view-row packed outputs
        m = kv.shape[0]
        kk = kv.reshape(m * b, n)
        order, vpad = pack(kk)
        vals, pos = take(values.repeat(m, 1, 1), positions.repeat(m, 1, 1), order)
        x = enc.embed(vals, pos)
        x, pos_c, pad_c = enc.add_cls(x, pos, vpad)
        x = enc.run_transformer(x, pos_c, pad_c, vals)
        return x, pos_c, pad_c, order, vpad

    xg, pg, padg, og, vpg = encode(keeps[:n_glob])
    aux = None
    if periods is not None and enc.spectral is not None:
        aux = spectral_aux_loss(enc.spectral, periods.repeat(n_glob))
    f_g = spectral_frequency(enc.spectral, None, model.phase_freq).view(n_glob, b) if enc.spectral is not None else None
    f = f_g[0] if model.phase_rope else None
    xl, pl, padl, ol, vpl = encode(keeps[n_glob:V])
    f_l = spectral_frequency(enc.spectral, None, model.phase_freq).view(n_loc, b) if enc.spectral is not None and n_loc else None

    def hits(fv):  # share of views whose frequency is within 2 % / 10 % of the catalogue's (monitoring only)
        if periods is None or fv is None:
            return {}
        ok = torch.isfinite(periods) & (periods > 0)
        if not ok.any():
            return {}
        rel = (fv[:, ok].float() * periods[ok].float()[None] - 1.0).abs()
        return dict(hit2=float((rel < 0.02).float().mean()), hit10=float((rel < 0.1).float().mean()))
    tok_g = xg[:, 1:] if enc.use_cls else xg
    tok_l = xl[:, 1:] if enc.use_cls else xl
    zg = model.proj(tok_g.float()).float()  # [G b, kg, D]; float32 under autocast too
    zl = model.proj(tok_l.float()).float()
    D = zg.shape[-1]
    # targets in the window layout: the mean of the global views' projected latents
    zsum = zg.new_zeros(b, n, D)
    cnt = zg.new_zeros(b, n)
    for g in range(n_glob):
        rows = slice(g * b, (g + 1) * b)
        w = (~vpg[rows]).float()
        zsum.scatter_add_(1, og[rows][..., None].expand(-1, -1, D), zg[rows] * w[..., None])
        cnt.scatter_add_(1, og[rows], w)
    has_t = cnt > 0
    T = zsum / cnt.clamp(min=1)[..., None]
    qo, qpad = pack(has_t)
    q_pos = positions.gather(2, qo[:, None].expand(-1, positions.shape[1], -1))
    Tq = T.gather(1, qo[..., None].expand(-1, -1, D))
    # predictor from every view that predicts (all of them, or the local ones) to every target position
    sources = ((xg, pg, padg, n_glob), (xl, pl, padl, n_loc))[1 if predict == "local" else 0:]
    n_pred = sum(m for *_, m in sources)
    preds = []
    for x, pc, padc, m in sources:
        hid = model._decode(x, pc, padc, q_pos.repeat(m, 1, 1), qpad.repeat(m, 1), None if f is None else f.repeat(m))
        preds.append(model.proj(enc.head(hid).float()).float())
    pred = torch.cat(preds).view(n_pred, b, -1, D)
    w = (~qpad).float()
    l_pred = (((pred - Tq[None]) ** 2).mean(-1) * w[None]).sum() / (w.sum() * n_pred).clamp(min=1)
    z_all = torch.cat([zg[~vpg], zl[~vpl]])
    l_sig = sigreg(z_all.float(), num_slices=model.sig_slices, max_n=sig_max_n)
    with torch.no_grad():
        stats = dict(view_tokens_global=float((~vpg).sum(1).float().mean()), view_tokens_local=float((~vpl).sum(1).float().mean()), target_share=float(has_t.sum() / (~pad).sum()),
                     z_std=float(z_all.std(0).mean()), pred_std=float(pred[:, w > 0].std(1).mean()))
        stats.update({f"period_{k}_global": v for k, v in hits(f_g).items()})
        stats.update({f"period_{k}_local": v for k, v in hits(f_l).items()})
    star = None
    if model.star_proj is not None:
        # one vector per (view, star), before any projection: the mean of the view's token latents, or its CLS output
        rows = [(xg, tok_g, vpg, n_glob), (xl, tok_l, vpl, n_loc)]
        if n_thin:
            # The thin views are encoded here, after everything that reads the spectral layer's last output.
            # They go nowhere but into the star-level term.
            xt, _, _, _, vpt = encode(keeps[V:])
            rows.append((xt, xt[:, 1:] if enc.use_cls else xt, vpt, n_thin))
            stats["view_tokens_thin"] = float((~vpt).sum(1).float().mean())
        if model.star_pool == "cls":
            vecs, cnts = [cls_views(x, m) for x, _, _, m in rows], [(~vp).float().sum(1) for _, _, vp, _ in rows]
        else:
            vecs, cnts = zip(*(pool_views(tok, vp, m) for _, tok, vp, m in rows))
        inv, s_sig, s_stats = star_loss(model.star_proj, model.star_sig, torch.cat(list(vecs)), n_glob)
        star = dict(inv=inv, sig=s_sig, stats=dict(s_stats, view_tokens=float(torch.cat(list(cnts)).mean())))
    return l_pred, l_sig, aux, stats, star


# ------------------------------------------------------------------------------------------------ fixtures


@pytest.fixture(scope="module")
def lt1_run(tmp_path_factory):
    """A toy training run of the enc_lt1 recipe: 4 steps on simulated stars."""
    out = tmp_path_factory.mktemp("lt1") / "run"
    train.main(["--recipe", str(RECIPES / "enc_lt1.toml")] + TOY + ["--steps", "4", "--out", str(out)])
    return out


@pytest.fixture(scope="module")
def lts1_run(tmp_path_factory):
    """The same for enc_lts1 (the tied target plus the star-level term)."""
    out = tmp_path_factory.mktemp("lts1") / "run"
    train.main(["--recipe", str(RECIPES / "enc_lts1.toml")] + TOY + ["--steps", "4", "--out", str(out)])
    return out


def token_batch(n_channels, seed=3):
    """``(values, positions, pad, periods)``: 4 windows of 40 points, one of them with padding."""
    g = torch.Generator().manual_seed(seed)
    values = torch.randn(4, 40, n_channels, generator=g)
    positions = torch.cat([torch.sort(torch.rand(4, 1, 40, generator=g) * 5, -1).values + 1, torch.full((4, 1, 40), 472.0)], 1)
    pad = torch.zeros(4, 40, dtype=torch.bool)
    pad[1, 30:] = True
    return values, positions, pad, torch.tensor([0.7, 3.0, 1.1, 2.0])


@pytest.fixture()
def toy(lt1_run):
    """``(tied-target model, values, positions, pad, periods)``."""
    enc, meta = load_encoder(str(lt1_run / "mae.pt"), "cpu")
    return (enc.model, *token_batch(meta.spec.n_channels))


def run_views(model, batch, seed=0, **kw):
    torch.manual_seed(seed)
    with torch.no_grad():
        return forward_views(model, *batch, **dict(VIEWS, **kw))


def spy(monkeypatch, model):
    """Record what ``forward_views`` gives to SIGReg, to the token projection and to the predictor."""
    seen = dict(sig=[], proj=[], qpad=[])
    sig, proj, decode = jepa.sigreg, model.proj, model._decode

    class Proj(torch.nn.Module):
        def forward(self, x):
            seen["proj"].append(proj(x))
            return seen["proj"][-1]

    monkeypatch.setattr(jepa, "sigreg", lambda z, **kw: (seen["sig"].append(z.clone()), sig(z, **kw))[1])
    monkeypatch.setattr(model, "proj", Proj())
    monkeypatch.setattr(model, "_decode", lambda x, pc, padc, q_pos, qpad, f=None: (seen["qpad"].append(qpad), decode(x, pc, padc, q_pos, qpad, f))[1])
    return seen


# ---------------------------------------------------------------------------------------------- the target


def test_the_model_has_a_target_network_on_the_value_channels(toy):
    model, values, *_ = toy
    c = values.shape[-1]
    assert model.target_tied and model.jepa_hparams["target_tied"] is True and model.proj_dim == 2
    lin = [m for m in model.tied if isinstance(m, torch.nn.Linear)]
    assert [(m.in_features, m.out_features) for m in lin] == [(c, 16), (16, 16), (16, 2)]  # n_channels -> hidden -> hidden -> proj_dim
    assert [type(m).__name__ for m in model.tied] == ["Linear", "GELU", "Linear", "GELU", "Linear"]
    for amp in (False, True):  # float32, also under bf16 autocast
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
            t = model.tied_target(values)
        assert t.dtype == torch.float32 and t.shape == (4, 40, 2)
    # the option needs the no-EMA form and a projection
    ckpt = dict(backbone=model.hparams, mae=dict(decoder=model.dec_cfg, mask_ratio=model.mask_ratio), jepa=dict(model.jepa_hparams))
    with pytest.raises(ValueError, match="target_tied"):
        TokenJEPA(**ckpt["backbone"], **ckpt["mae"], **{k: v for k, v in ckpt["jepa"].items() if k not in ("no_ema", "sig_slices")})
    with pytest.raises(ValueError, match="target_tied"):
        TokenJEPA(**ckpt["backbone"], **ckpt["mae"], **dict(ckpt["jepa"], proj_dim=0))


def test_target_depends_only_on_the_points_own_values(toy, monkeypatch):
    model, values, positions, pad, periods = toy
    seen = spy(monkeypatch, model)
    run_views(model, (values, positions, pad, periods))
    base = seen["sig"][0]
    # SIGReg reads the tied targets of the real points of the window, and nothing else
    assert len(seen["sig"]) == 1 and torch.equal(base, model.tied(values)[~pad])
    assert len(seen["proj"]) == 2  # the token projection only runs on the predictions (global and local views)
    # other times, another band, other views, no periods: the same targets
    moved = positions.clone()
    moved[:, 0] = torch.sort(torch.rand(4, 40) * 5, -1).values + 1
    moved[:, 1] = 620.0
    run_views(model, (values, moved, pad, None), seed=5, keep=0.3)
    assert torch.equal(seen["sig"][1], base)
    # a new value at one point changes the target of that point only
    changed = values.clone()
    changed[2, 7] += 1.0
    run_views(model, (changed, positions, pad, periods))
    row = int((~pad)[:2].sum()) + 7
    diff = (seen["sig"][2] != base).any(1)
    assert diff[row] and int(diff.sum()) == 1
    # a point alone gives the same target as the point inside its window
    assert torch.allclose(model.tied_target(values[2, 7]), model.tied_target(values)[2, 7], atol=1e-6)


def test_targets_are_not_detached(toy):
    model, *batch = toy
    model.requires_grad_(True).train()
    for amp in (False, True):  # the GPU run trains under bf16 autocast
        torch.manual_seed(0)
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
            l_pred, l_sig, aux, stats, star = forward_views(model, *batch, **VIEWS)
        assert star is None and l_pred.dtype == l_sig.dtype == torch.float32 and torch.isfinite(l_pred + l_sig + aux)
        for loss in (l_pred, l_sig):  # both terms reach the target network
            model.zero_grad()
            loss.backward(retain_graph=True)
            assert model.tied[0].weight.grad.abs().sum() > 0
        assert model.proj[0].weight.grad is None  # SIGReg is not on the encoder tokens or on the predictions
        model.zero_grad()
        l_pred.backward()
        assert model.proj[0].weight.grad.abs().sum() > 0 and model.context.projection.weight.grad.abs().sum() > 0
        assert set(stats) >= {"tied_std", "pred_std", "hidden_share", "pred_r2", "target_share"} and "z_std" not in stats


# ------------------------------------------------------------------------------------------------ the loss


def fixed_views(monkeypatch, keeps):
    monkeypatch.setattr(jepa, "make_views", lambda *a, **kw: keeps.clone())


def test_kept_points_do_not_count_in_the_loss(toy, monkeypatch):
    model, values, positions, pad, periods = toy
    real = ~pad
    g = torch.Generator().manual_seed(1)
    keeps = (torch.rand(4, 4, 40, generator=g) < 0.5) & real[None]  # 2 global and 2 local views
    fixed_views(monkeypatch, keeps)
    seen = spy(monkeypatch, model)
    for predict, views in (("all", keeps), ("local", keeps[2:])):
        for v in seen.values():
            v.clear()
        out = run_views(model, (values, positions, pad, periods), predict=predict)
        has_t = keeps[:2].any(0)  # the query points: in at least one global view
        qo, qpad = pack(has_t)
        assert all(torch.equal(q[:4], qpad) for q in seen["qpad"])
        D = seen["proj"][0].shape[-1]
        pred = torch.cat(seen["proj"]).view(len(views), 4, -1, D)
        target = model.tied(values).gather(1, qo[..., None].expand(-1, -1, D))
        err = ((pred - target[None]) ** 2).mean(-1)
        kept = views.gather(2, qo[None].expand(len(views), -1, -1))
        count = (~qpad)[None] & ~kept
        assert 0 < count.sum() < (~qpad).sum() * len(views)
        assert torch.allclose(out[0], err[count].mean(), rtol=1e-5)
        assert not torch.allclose(out[0], err[(~qpad)[None].expand_as(count)].mean(), rtol=1e-3)  # not the mean over all pairs
        st = out[3]
        assert st["hidden_share"] == pytest.approx(float(count.sum() / ((~qpad).sum() * len(views))))
        assert st["target_share"] == pytest.approx(float(has_t.sum() / real.sum()))
        t_cnt = target[None].expand_as(pred)[count]
        assert st["pred_r2"] == pytest.approx(1 - float(err[count].mean()) / float(t_cnt.var(0).mean()), rel=1e-4)
        assert st["tied_std"] == pytest.approx(float(model.tied(values)[real].std(0).mean()), rel=1e-5)
        # the error at a kept point does not matter: a wrong prediction there gives the same loss
        proj = model.proj

        class Wrong(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.i = 0

            def forward(self, x):
                out = proj(x)
                m = out.shape[0] // 4
                k = kept[self.i : self.i + m].reshape(m * 4, -1)
                self.i += m
                return out + 100.0 * k[..., None].float()

        monkeypatch.setattr(model, "proj", Wrong())
        again = run_views(model, (values, positions, pad, periods), predict=predict)
        monkeypatch.setattr(model, "proj", proj)
        assert torch.allclose(again[0], out[0], rtol=1e-5)


def test_no_nan_when_a_view_keeps_every_query(toy, monkeypatch):
    model, values, positions, pad, periods = toy
    real = ~pad
    model.requires_grad_(True).train()
    # every view is the whole window: no pair is left to predict
    fixed_views(monkeypatch, real[None].repeat(4, 1, 1))
    torch.manual_seed(0)
    l_pred, l_sig, aux, stats, _ = forward_views(model, values, positions, pad, periods, **VIEWS)
    assert float(l_pred.detach()) == 0.0 and torch.isfinite(l_sig) and stats["hidden_share"] == 0.0 and stats["pred_r2"] == 0.0
    assert all(torch.isfinite(torch.tensor(v)) for v in stats.values())
    model.zero_grad()
    (l_pred + l_sig).backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    # the local views keep every query and the global views do not: only the global views count
    g = torch.Generator().manual_seed(2)
    keeps = real[None].repeat(4, 1, 1)
    keeps[:2] &= torch.rand(2, 4, 40, generator=g) < 0.5
    fixed_views(monkeypatch, keeps)
    both = run_views(model, (values, positions, pad, periods), predict="all")
    local = run_views(model, (values, positions, pad, periods), predict="local")
    assert float(both[0]) > 0 and 0 < both[3]["hidden_share"] < 0.5
    assert float(local[0]) == 0.0 and local[3]["hidden_share"] == 0.0 and torch.isfinite(local[1])


def test_masked_forward_returns_the_tied_target(toy):
    model, values, positions, pad, _ = toy
    model.eval()
    g = torch.Generator().manual_seed(0)
    mask = torch.zeros_like(pad)
    for i in range(4):
        mask[i, torch.randperm(30, generator=g)[:12]] = True  # 12 real points hidden in every row
    with torch.no_grad():
        out = model(values, positions, pad, mask)
    hidden = values[mask].reshape(4, 12, -1)
    assert out.target.shape == out.pred.shape == (4, 12, 2) and torch.equal(out.target, model.tied(hidden))
    assert torch.isfinite(out.loss) and model.last_stats["target_std"] > 0
    # the target does not move with the visible points or the positions; the prediction does
    other = values.clone()
    other[~mask] += 1.0
    with torch.no_grad():
        out2 = model(other, positions, pad, mask)
    assert torch.equal(out2.target, out.target) and not torch.allclose(out2.pred, out.pred)
    # the prediction is the projected predictor output, as for a model without the option
    plain = TokenJEPA(**model.hparams, decoder=model.dec_cfg, mask_ratio=model.mask_ratio, **{k: v for k, v in model.jepa_hparams.items() if k != "target_tied"})
    plain.load_state_dict({k: v for k, v in model.state_dict().items() if not k.startswith("tied.")})
    plain.eval()
    with torch.no_grad():
        out3 = plain(values, positions, pad, mask)
    assert torch.equal(out3.pred, out.pred) and not torch.allclose(out3.target, out.target)


# ------------------------------------------------------------------------------------------ the option off


def test_option_off_gives_the_numbers_of_the_old_code(toy, lts1_run):
    _, *batch = toy
    for run in (lts1_run, None):  # with and without the star-level head
        tied = toy[0] if run is None else load_encoder(str(run / "mae.pt"), "cpu")[0].model
        hp = {k: v for k, v in tied.jepa_hparams.items() if k != "target_tied"}
        off = TokenJEPA(**tied.hparams, decoder=tied.dec_cfg, mask_ratio=tied.mask_ratio, **hp)
        off.load_state_dict({k: v for k, v in tied.state_dict().items() if not k.startswith("tied.")})
        assert off.tied is None and not off.target_tied and "target_tied" not in off.jepa_hparams
        assert not any(k.startswith("tied") for k in off.state_dict())
        for seed, kw in enumerate((dict(VIEWS), dict(VIEWS, predict="local", keep_glob=0.8), dict(VIEWS, n_loc=4, keep=0.3))):
            for periods in (batch[3], None):
                outs = []
                for fn in (old_forward_views, forward_views):
                    m = copy.deepcopy(off)  # the star SIGReg counts its calls
                    torch.manual_seed(seed)
                    with torch.no_grad():
                        outs.append(fn(m, *batch[:3], periods, **kw))
                    state = torch.get_rng_state()
                    outs.append(state)
                (a, sa), (b, sb) = (outs[0], outs[1]), (outs[2], outs[3])
                assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]) and torch.equal(sa, sb)  # bit for bit, the same random draws
                assert (a[2] is None and b[2] is None) or torch.equal(a[2], b[2])
                new = {k: v for k, v in b[3].items() if k not in ("target_within", "target_mag_r2", "target_time_r2", "target_band_r2", "sig_n")}  # a number that was added later, for the log only
                assert a[3] == new and list(a[3]) == list(new) and "tied_std" not in b[3] and 0.0 <= b[3]["target_within"] <= 1.0
                if run is not None:
                    assert torch.equal(a[4]["inv"], b[4]["inv"]) and torch.equal(a[4]["sig"], b[4]["sig"]) and a[4]["stats"] == b[4]["stats"]
                else:
                    assert a[4] is None and b[4] is None
        # the tied model on the same batch gives other numbers
        torch.manual_seed(0)
        with torch.no_grad():
            assert not torch.equal(forward_views(copy.deepcopy(tied), *batch, **VIEWS)[0], outs[2][0])


# ------------------------------------------------------------------------------- recipe, training, checkpoint


def test_recipes():
    le1, ls1, lt1, lts1 = (vars(apply_recipe(train.build_parser(), ["--recipe", str(RECIPES / f"{n}.toml")])) for n in ("enc_le1", "enc_ls1", "enc_lt1", "enc_lts1"))
    assert {k for k in le1 if le1[k] != lt1[k]} == {"recipe", "target_tied", "jepa_proj"}
    assert lt1["target_tied"] is True and lt1["jepa_proj"] == 2 and le1["target_tied"] is False and le1["jepa_proj"] == 16
    assert {k for k in lt1 if lt1[k] != lts1[k]} == {"recipe", "star_weight"}
    assert {k for k in ls1 if ls1[k] != lts1[k]} == {"recipe", "target_tied", "jepa_proj"}  # the star term of enc_ls1
    assert (lts1["star_weight"], lts1["star_lambda"], lts1["star_pool"]) == (1.0, 0.02, "mean")
    assert lt1["wandb_group"] == "lejepa" and lt1["spectral_aux"] == 0.5 and lt1["phase_rope"] == 4 and lt1["steps"] == le1["steps"]
    assert train.TARGET_OPTION_DEFAULTS == dict(target_tied=False, target_input="values", target_norm=False, target_err="log", sig_group="batch", pred_hidden=False, target_alone=False, target_stop=False, pred_norm="none",
                                                 pred_cond="none", freeze_encoder=False, pred_fresh=False, target_eps=1e-8)


def test_target_tied_needs_no_ema(capsys):
    for flags in (["--jepa"], []):
        with pytest.raises(SystemExit):
            train.main(flags + ["--target-tied", "--out", "/nonexistent/never_made"])
        assert "--target-tied needs --jepa --jepa-no-ema" in capsys.readouterr().err


@pytest.mark.parametrize("name", ["enc_lt1", "enc_lts1"])
def test_toy_run_trains_saves_loads_and_resumes(name, request):
    out = request.getfixturevalue("lt1_run" if name == "enc_lt1" else "lts1_run")
    star = name == "enc_lts1"
    keys = TIED_KEYS + (STAR_KEYS if star else ())
    tr, ev = rows(out, "train"), rows(out, "eval")
    assert tr and all(k in r for r in tr for k in keys) and all(k in ev[-1] for k in keys)
    assert all(torch.isfinite(torch.tensor([r["loss"]] + [r[k] for k in keys])).all() for r in tr)
    assert not any("lejepa_z_std" in r for r in tr) and star == any("star_inv" in r for r in tr)
    assert all(0 < r["lejepa_hidden_share"] < 1 and r["lejepa_pred_r2"] < 1 for r in tr)
    ckpt = torch.load(out / "mae.pt", map_location="cpu", weights_only=False)
    assert ckpt["step"] == 4 and ckpt["jepa"]["target_tied"] is True and ckpt["jepa"]["proj_dim"] == 2
    assert ckpt["args"]["target_tied"] is True and f"{name}.toml" in ckpt["recipe"] and "enc_lt1.toml" in ckpt["recipe"]
    assert ("star_proj" in ckpt["jepa"]) == star
    tied_keys = [k for k in ckpt["state_dict"] if k.startswith("tied.")]
    assert tied_keys == [f"tied.{i}.{p}" for i in (0, 2, 4) for p in ("weight", "bias")]
    # save -> load: the target network comes back; the probes read the encoder width
    enc, meta = load_encoder(str(out / "mae.pt"), "cpu")
    model = enc.model
    assert model.target_tied and all(torch.equal(v, ckpt["state_dict"][k]) for k, v in model.state_dict().items())
    values, positions, pad, _ = token_batch(meta.spec.n_channels)
    assert model.tied[0].in_features == meta.spec.n_channels and enc.backbone(values, positions, pad).shape == (4, 24)
    # the target network is trained: it is in the optimizer, and its weights moved from the start
    last = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
    n_opt = sum(len(g["params"]) for g in last["opt"]["param_groups"])
    assert n_opt == sum(p.requires_grad for p in TokenJEPA.from_checkpoint(ckpt).parameters())
    # a resume without the recipe goes on with the checkpoint's flags
    os.remove(out / "DONE")
    train.main(TOY + ["--steps", "6", "--out", str(out)])
    more = torch.load(out / "mae.pt", map_location="cpu", weights_only=False)
    assert more["step"] == 6 and more["jepa"] == ckpt["jepa"] and more["args"]["target_tied"] is True and more["recipe"] == ckpt["recipe"]
    assert all(k in r and torch.isfinite(torch.tensor(r["loss"])) for r in rows(out, "train")[len(tr):] for k in keys)
    assert all(not torch.equal(more["state_dict"][k], ckpt["state_dict"][k]) for k in tied_keys)
    if star:
        assert int(more["state_dict"]["star_sig.step"]) == 6


def test_resume_of_an_older_checkpoint_keeps_the_option_off(tmp_path):
    from experiments.tests.test_star import NOEMA as BASE

    out = tmp_path / "old"
    NOEMA = BASE + ["--spectral-rel", "0.005", "--spectral-p", "0.1", "100"]  # a coarse period grid, to be quick
    train.main(NOEMA + ["--steps", "2", "--out", str(out)])
    last = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
    assert "target_tied" not in last["jepa"] and last["args"].pop("target_tied") is False  # as a checkpoint from before the flag
    assert not any(k.startswith("tied") for k in last["state_dict"])
    torch.save(last, out / "last.pt")
    enc, _ = load_encoder(last, "cpu")  # the old checkpoint loads, and the option is off
    assert enc.model.tied is None and not enc.model.target_tied
    os.remove(out / "DONE")
    train.main(NOEMA + ["--target-tied", "--steps", "4", "--out", str(out)])
    again = torch.load(out / "mae.pt", map_location="cpu", weights_only=False)
    assert again["step"] == 4 and again["args"]["target_tied"] is False and "target_tied" not in again["jepa"]
    assert list(again["state_dict"]) == list(last["state_dict"])
    assert all("lejepa_z_std" in r and "lejepa_tied_std" not in r for r in rows(out, "train"))


# ------------------------------------------------------------------------------------------- token_spread


def test_token_spread_reports_the_target_network(lt1_run):
    from experiments.data import data_args_from, load_data
    from experiments.eval import token_spread
    from experiments.eval.common_eval import window_dataset

    enc, meta = load_encoder(str(lt1_run / "mae.pt"), "cpu")
    recs = load_data(data_args_from(meta.args), splits=("validation",))["validation"]
    ds = window_dataset("validation", recs, meta.cfg, 0.25)
    for keep in (1.0, 0.5):
        h, z, t, m, star, win = token_spread.embed(enc.model, ds, meta.spec, meta.cfg.min_tokens, len(recs), 2, keep, 0, "cpu")
        assert len(m) > 50 and t.shape == (len(m), 2) and z.shape == (len(m), 2) and h.shape == (len(m), 24)
        assert 0 < token_spread.within_share(t, win) <= 1.0
    # a model without the option has no "t"
    plain = TokenJEPA(**enc.model.hparams, decoder=enc.model.dec_cfg, mask_ratio=enc.model.mask_ratio,
                      **{k: v for k, v in enc.model.jepa_hparams.items() if k != "target_tied"})  # fmt: skip
    assert token_spread.embed(plain.eval(), ds, meta.spec, meta.cfg.min_tokens, len(recs), 2, 1.0, 0, "cpu")[2] is None


# ------------------------------------------------------------------------ the target reads only the magnitude


@pytest.fixture(scope="module")
def lm1_run(tmp_path_factory):
    """A toy training run of the enc_lm1 recipe (``target_input = "mag"``, 1-wide target)."""
    out = tmp_path_factory.mktemp("lm1") / "run"
    train.main(["--recipe", str(RECIPES / "enc_lm1.toml")] + TOY + ["--steps", "4", "--out", str(out)])
    return out


def test_mag_recipes_differ_from_their_parents_in_two_settings():
    load = lambda n: vars(apply_recipe(train.build_parser(), ["--recipe", str(RECIPES / f"{n}.toml")]))
    for child, parent in (("enc_lm1", "enc_lt1"), ("enc_lms1", "enc_lts1"), ("enc_lm2", "enc_lt2")):
        c, p = load(child), load(parent)
        assert {k for k in c if c[k] != p[k]} == {"recipe", "target_input", "jepa_proj"}
        assert (c["target_input"], c["jepa_proj"], p["target_input"], p["jepa_proj"]) == ("mag", 1, "values", 2)


def test_mag_target_ignores_the_error_channel(lm1_run, toy):
    enc, meta = load_encoder(str(lm1_run / "mae.pt"), "cpu")
    model = enc.model
    assert model.target_input == "mag" and model.proj_dim == 1 and model.tied[0].in_features == 1
    values, positions, pad, periods = token_batch(meta.spec.n_channels)
    assert values.shape[-1] >= 2
    t = model.tied_target(values)
    other_err = values.clone()
    other_err[..., 1:] = torch.randn_like(other_err[..., 1:])
    other_mag = values.clone()
    other_mag[..., 0] += 1.0
    assert t.shape == (4, 40, 1) and torch.equal(t, model.tied_target(other_err))
    assert not torch.allclose(t, model.tied_target(other_mag))
    # the old kind of model (the whole value row) does follow the error
    old = toy[0]
    assert old.target_input == "values" and not torch.allclose(old.tied_target(values), old.tied_target(other_err))
    # the views loss runs with a 1-wide target and reports the new number
    out = run_views(model, (values, positions, pad, periods))
    stats = out[3]
    assert all(torch.isfinite(torch.as_tensor(float(x))) for x in out[:2]) and 0.0 <= stats["tied_within"] <= 1.0 + 1e-9


def test_mag_run_logs_and_saves(lm1_run):
    tr = rows(lm1_run, "train")
    assert tr and all("lejepa_tied_within" in r and 0.0 <= r["lejepa_tied_within"] <= 1.0 + 1e-9 for r in tr)
    assert all(torch.isfinite(torch.tensor([r["loss"], r["lejepa_pred_r2"], r["lejepa_tied_std"]])).all() for r in tr)
    ckpt = torch.load(lm1_run / "mae.pt", map_location="cpu", weights_only=False)
    assert ckpt["jepa"]["target_input"] == "mag" and ckpt["jepa"]["proj_dim"] == 1 and ckpt["args"]["target_input"] == "mag"
    assert ckpt["state_dict"]["tied.0.weight"].shape[1] == 1


def test_old_checkpoints_have_no_target_input_key(lt1_run):
    ckpt = torch.load(lt1_run / "mae.pt", map_location="cpu", weights_only=False)
    assert "target_input" not in ckpt["jepa"]  # so older code still loads them


def test_within_share():
    from experiments.jepa import within_share
    g = torch.Generator().manual_seed(0)
    pad = torch.zeros(6, 30, dtype=torch.bool)
    pad[2, 20:] = True
    per_window = torch.randn(6, 1, 3, generator=g).expand(6, 30, 3).clone()
    per_window[pad] = 99.0  # padding must not count
    assert within_share(per_window, pad) < 1e-9
    inside = torch.randn(1, 30, 3, generator=g).expand(6, 30, 3).clone()
    pad0 = torch.zeros(6, 30, dtype=torch.bool)
    assert within_share(inside, pad0) > 1 - 1e-9
    assert within_share(torch.zeros(6, 30, 3), pad0) == 0.0


# --------------------------------------------------------------------------------- standardised targets


@pytest.fixture(scope="module")
def ln1_run(tmp_path_factory):
    """A toy training run of the enc_ln1 recipe (magnitude only, 1 wide, standardised targets)."""
    out = tmp_path_factory.mktemp("ln1") / "run"
    train.main(["--recipe", str(RECIPES / "enc_ln1.toml")] + TOY + ["--steps", "4", "--out", str(out)])
    return out


def test_norm_recipes_differ_from_their_parents_in_one_setting():
    load = lambda n: vars(apply_recipe(train.build_parser(), ["--recipe", str(RECIPES / f"{n}.toml")]))
    for child, parent in (("enc_ln1", "enc_lm1"), ("enc_lns1", "enc_lms1"), ("enc_ln2", "enc_lm2")):
        c, p = load(child), load(parent)
        assert {k for k in c if c[k] != p[k]} == {"recipe", "target_norm"} and c["target_norm"] is True


def test_standardised_targets(ln1_run, lm1_run):
    enc, meta = load_encoder(str(ln1_run / "mae.pt"), "cpu")
    model = enc.model
    assert model.target_norm and model.target_input == "mag" and model.proj_dim == 1
    values, positions, pad, periods = token_batch(meta.spec.n_channels)
    assert pad.any()
    model.train()
    before = model.tied_mean.clone()
    big = values.clone()
    big[pad] = 1e3  # padding must not be in the statistics
    t = model.tied_target(big, pad)[~pad]
    assert abs(float(t.mean())) < 1e-4 and abs(float(t.std()) - 1) < 1e-3
    assert not torch.equal(before, model.tied_mean)  # the running statistics moved
    model.eval()
    fixed = model.tied_mean.clone()
    a, b = model.tied_target(values, pad), model.tied_target(values)
    assert torch.equal(a, b) and torch.equal(fixed, model.tied_mean)  # outside training: the running statistics, unchanged
    # the log: the spread of the targets is 1 at every step, whatever the prediction loss does
    tr = rows(ln1_run, "train")
    assert tr and all(abs(r["lejepa_tied_std"] - 1) < 0.05 for r in tr)
    ckpt = torch.load(ln1_run / "mae.pt", map_location="cpu", weights_only=False)
    assert ckpt["jepa"]["target_norm"] is True and "tied_mean" in ckpt["state_dict"] and "tied_var" in ckpt["state_dict"]
    old = torch.load(lm1_run / "mae.pt", map_location="cpu", weights_only=False)
    assert "target_norm" not in old["jepa"] and "tied_mean" not in old["state_dict"]


# ------------------------------------------------------------------ the control without the error (--err-input zero)


def test_err_zero_channel_and_spec():
    import numpy as np
    from experiments.windows import TokenSpec, sigma_of

    rng = np.random.default_rng(0)
    frames = [(np.sort(rng.uniform(0, 250, n)).astype(np.float32), rng.normal(size=n).astype(np.float32),
               rng.integers(0, 2, n), rng.uniform(0.01, 0.1, n).astype(np.float32)) for n in (20, 31)]  # fmt: skip
    kw = dict(band_wavelengths={0: 4800.0, 1: 6400.0}, time_scale=1.0)
    on, off = TokenSpec(kw, (-3.0, 0.5)), TokenSpec(kw, (-3.0, 0.5), err_zero=True)
    a, b = on.tokens(frames), off.tokens(frames)
    assert a.values.shape == b.values.shape and a.values.shape[-1] == 2
    assert torch.equal(a.values[..., 0], b.values[..., 0])  # the brightness is untouched
    assert float(b.values[..., 1].abs().max()) == 0.0  # no error reaches the model
    assert float(a.values[..., 1].abs().max()) > 0.0
    assert torch.allclose(sigma_of(a, on)[~a.pad_mask], sigma_of(b, off)[~b.pad_mask], rtol=1e-4)  # the evaluation still has it
    assert "err_zero" not in on.to_dict()  # old checkpoints and new default ones look the same
    assert TokenSpec.from_dict(off.to_dict()).err_zero and not TokenSpec.from_dict(on.to_dict()).err_zero


def test_no_err_recipes_differ_only_in_err_input():
    from experiments.recipe import read_recipe

    for name, base in (("enc_j1x", "enc_j1"), ("enc_le2x", "enc_le2"), ("enc_ln2x", "enc_ln2")):
        new, old = read_recipe(f"experiments/recipes/{name}.toml"), read_recipe(f"experiments/recipes/{base}.toml")
        diff = {k for k in set(new) | set(old) if new.get(k) != old.get(k)}
        assert diff == {"err_input", "wandb_group"}, (name, diff)


# ------------------------------------------------------------------ drawing the stars balanced by period (--period-balance)


def test_period_weights():
    import numpy as np
    from experiments.windows import period_weights

    rng = np.random.default_rng(0)
    p = np.r_[10 ** rng.normal(-0.45, 0.1, 5000), 10 ** rng.uniform(1.5, 2.5, 20), np.nan, 0.0]  # many short, few long
    w = period_weights(p, cap=20.0)
    assert abs(w.mean() - 1) < 1e-9 and np.isfinite(w).all() and (w > 0).all()
    assert w.max() / w.min() <= 20.0 + 1e-9  # the cap holds
    assert w[5000:5020].min() > 5 * np.median(w[:5000])  # the rare long periods are drawn much more often
    assert w[-1] == w[-2] == np.median(w[:5020]) or abs(w[-1] - w[-2]) < 1e-12  # no period: a middle weight
    assert np.allclose(period_weights(p, cap=0.0), 1.0)  # off
    flat = period_weights(10 ** rng.uniform(-1, 2, 30000), cap=20.0)
    assert flat.max() / flat.min() < 1.3  # already even in log period: almost no change


def test_loader_extra_share_and_balance():
    import numpy as np
    from experiments.windows import TokenSpec, frame_loader
    from src import FrameConfig, Record

    rng = np.random.default_rng(0)

    def rec(period):
        n = 60
        return Record(np.sort(rng.uniform(0, 400, n)).astype(np.float32), rng.normal(size=n).astype(np.float32),
                      np.full(n, 0.1, np.float32), rng.integers(0, 2, n), 0, period)  # fmt: skip

    main = [rec(0.3) for _ in range(90)] + [rec(50.0) for _ in range(10)]
    extra = [rec(float(p)) for p in 10 ** rng.uniform(-1, 2, 40)]
    cfg = FrameConfig(n_frames=1, window=250.0, advance=(1.0, 1.0), min_tokens=4, max_tokens=64, with_err=True)
    spec = TokenSpec(dict(band_wavelengths={0: 4800.0, 1: 6400.0}, time_scale=1.0), (-2.3, 0.5))
    plain = frame_loader(main, cfg, spec, 16, train=True)
    assert plain.star_weights is None and plain.sampler.__class__.__name__ == "RandomSampler"  # off: as before
    ld = frame_loader(main + extra, cfg, spec, 16, train=True, period_balance=20.0, n_main=len(main), extra_share=0.25)
    w, idx = ld.star_weights, np.asarray(ld.dataset.indices)
    assert abs(w[idx >= len(main)].sum() / w.sum() - 0.25) < 1e-9  # the extra set gets its share
    assert np.allclose(w[idx >= len(main)], w[idx >= len(main)][0])  # each extra star equally often
    wm = w[idx < len(main)]
    assert wm[-1] > 5 * wm[0]  # inside the main set the rare long period is drawn more often
    assert ld.sampler.num_samples == len(main)  # an epoch keeps its length
    seen = np.concatenate([b["index"].numpy() for b in ld])
    assert (seen >= len(main)).mean() > 0.1 and seen.max() < len(main) + len(extra)


# ------------------------------------------------------------------ mixed window lengths (--windows)


def _long_record(rng, span=2100.0, n=900):
    import numpy as np
    from src import Record

    return Record(np.sort(rng.uniform(0, span, n)).astype(np.float32), rng.normal(size=n).astype(np.float32),
                  np.full(n, 0.1, np.float32), rng.integers(0, 2, n), 0, 1.0)  # fmt: skip


def test_windows_in_sample_frames():
    import numpy as np
    from src import FrameConfig
    from src.frames import sample_frames

    rng = np.random.default_rng(0)
    rec = _long_record(rng)
    base = FrameConfig(n_frames=1, window=250.0, advance=(1.0, 1.0), min_tokens=8, max_tokens=64, with_err=True)
    a, _ = sample_frames(rec, base, np.random.default_rng(5))
    b, _ = sample_frames(rec, FrameConfig(**{**base.__dict__, "windows": None}), np.random.default_rng(5))
    assert all(np.array_equal(x, y) for x, y in zip(a[0], b[0]))  # off: the same draw as before
    mixed = FrameConfig(**{**base.__dict__, "windows": (250.0, 500.0, 1000.0, 2000.0)})
    seen = set()
    for i in range(60):
        f, _ = sample_frames(rec, mixed, np.random.default_rng(i))
        w = sample_frames.last_window
        seen.add(w)
        assert f[0][0].max() < w and len(f[0][0]) <= 64  # times from the window start, inside it; the cap holds
    assert seen == {250.0, 500.0, 1000.0, 2000.0}
    short = _long_record(rng, span=600.0, n=300)
    lengths = set()
    for i in range(40):
        sample_frames(short, mixed, np.random.default_rng(i))
        lengths.add(sample_frames.last_window)
    assert lengths == {250.0, 500.0}  # only the lengths that fit in the star's time span


def test_local_views_scale_with_the_row():
    from experiments.views import make_views

    torch.manual_seed(0)
    b, n = 64, 200
    pad = torch.zeros(b, n, dtype=torch.bool)
    positions = torch.zeros(b, 2, n)
    spans = []
    for extent in (240.0, 1900.0):
        t = torch.sort(torch.rand(b, n) * extent, 1).values
        torch.manual_seed(1)
        keep = make_views(t, positions, pad, 0, 4, 0.5, (60.0, 200.0), 0.0, 250.0)
        width = torch.stack([(torch.where(k, t, t.new_full(t.shape, -1e9)).max(1).values - torch.where(k, t, t.new_full(t.shape, 1e9)).min(1).values) for k in keep])
        spans.append(float(width.median()))
    assert spans[0] < 200.0  # a base window: a stretch of 60 to 200 days, as before
    assert spans[1] > 3 * spans[0]  # a long row: longer by about the same factor


def test_frames_dict_keeps_old_layout():
    from experiments.checkpoint import frames_dict
    from src import FrameConfig

    base = FrameConfig(n_frames=1, window=250.0, advance=(1.0, 1.0), min_tokens=8, max_tokens=64, with_err=True)
    assert "windows" not in frames_dict(base)
    d = frames_dict(FrameConfig(**{**base.__dict__, "windows": (250.0, 500.0)}))
    assert FrameConfig(**d).windows == (250.0, 500.0)


def test_whole_curve_frames_at_several_lengths():
    import numpy as np
    from experiments.eval.period_whole import star_frames
    from src import PC_BANDS, FrameConfig

    rng = np.random.default_rng(0)
    n = 800
    mjd = np.sort(rng.uniform(58000, 59200, n))
    row = dict(mjd=mjd.tolist(), mag=rng.normal(15, 0.2, n).tolist(), mag_err=np.full(n, 0.02).tolist(),
               band=[PC_BANDS[0]] * n, window_start=float(mjd[0]), period_true=1.0)  # fmt: skip
    cfg = FrameConfig(n_frames=1, window=250.0, advance=(1.0, 1.0), min_tokens=16, max_tokens=256, with_err=True)
    one = star_frames(row, cfg, 0.25, 0, 0)
    more = star_frames(row, cfg, 0.25, 0, 0, windows=(250.0, 500.0, 1000.0, 2000.0))
    assert len(more) > len(one)  # 500 and 1000 days fit in 1200 days, 2000 does not
    assert max(float(f[0].max()) for f in one) < 250.0 and max(float(f[0].max()) for f in more) > 500.0
    assert max(float(f[0].max()) for f in more) < 1000.0 and all(len(f[0]) <= 256 for f in more)


# ------------------------------------------------------------------ SIGReg with a direction of length 0


def test_sigreg_survives_a_zero_direction(monkeypatch):
    from experiments import jepa

    z = torch.randn(300, 1)
    real = torch.randn

    def randn_with_zero(*shape, **kw):
        a = real(*shape, **kw)
        if len(shape) == 2 and shape[0] == 1:  # the directions of a 1-wide space
            a[0, 3] = 0.0
        return a

    torch.manual_seed(0)
    before = jepa.sigreg(z, num_slices=64)
    monkeypatch.setattr(torch, "randn", randn_with_zero)
    torch.manual_seed(0)
    z.requires_grad_(True)
    after = jepa.sigreg(z, num_slices=64)
    after.backward()
    assert torch.isfinite(after) and torch.isfinite(z.grad).all()  # it was NaN before the fix
    assert abs(float(after) - float(before)) < 0.05 * float(before) + 1e-6  # one direction of 64 changed


def test_sigreg_unchanged_for_normal_directions():
    from experiments import jepa

    for d in (1, 2, 16):
        z = torch.randn(200, d)
        torch.manual_seed(1)
        got = jepa.sigreg(z, num_slices=64)
        torch.manual_seed(1)
        A = torch.randn(d, 64)
        A = A / A.norm(dim=0, keepdim=True)
        tt = torch.linspace(0, 3.0, 17)
        x = (z @ A)[..., None] * tt
        err = (x.cos().mean(0) - torch.exp(-0.5 * tt**2)) ** 2 + x.sin().mean(0) ** 2
        want = torch.trapezoid(err * torch.exp(-0.5 * tt**2), tt, dim=-1).mean() * 10
        assert torch.equal(got, want)  # bit for bit the old formula


# ------------------------------------------------------------------ SIGReg inside every window (enc_ln3)


def test_sigreg_windows_is_sigreg_of_each_window():
    from experiments import jepa

    torch.manual_seed(0)
    z = torch.randn(3, 50, 1) * torch.tensor([1.0, 0.3, 2.0])[:, None, None] + torch.tensor([0.0, 1.5, -0.5])[:, None, None]
    pad = torch.zeros(3, 50, dtype=torch.bool)
    pad[1, 30:] = True
    got = jepa.sigreg_windows(z, pad, num_slices=64)
    want = torch.stack([jepa.sigreg(z[i][~pad[i]], num_slices=64) for i in range(3)]).mean()
    assert torch.allclose(got, want, atol=1e-6)  # with d = 1 every direction gives the same value
    z2 = torch.randn(3, 50, 4)
    torch.manual_seed(1)
    got2 = jepa.sigreg_windows(z2, pad, num_slices=64)
    want2 = []
    for i in range(3):
        torch.manual_seed(1)
        want2.append(jepa.sigreg(z2[i][~pad[i]], num_slices=64))
    assert torch.allclose(got2, torch.stack(want2).mean(), atol=1e-6)
    pad[2, 5:] = True  # a window with 5 points is left out
    assert torch.allclose(jepa.sigreg_windows(z, pad), torch.stack([jepa.sigreg(z[i][~pad[i]]) for i in range(2)]).mean(), atol=1e-6)


def test_sigreg_windows_sees_one_code_per_window_and_the_pooled_form_does_not():
    from experiments import jepa

    torch.manual_seed(0)
    b, n = 400, 60
    pad = torch.zeros(b, n, dtype=torch.bool)
    code = torch.randn(b, 1, 1).expand(b, n, 1).contiguous()  # the shortcut: every point of a window has the window's code
    spread = torch.randn(b, n, 1)  # what we want: the points of a window differ
    assert float(jepa.sigreg(code[~pad], max_n=10**9)) < 0.02  # pooled over the batch the shortcut looks fine
    assert float(jepa.sigreg_windows(code, pad)) > 20 * float(jepa.sigreg_windows(spread, pad))
    code.requires_grad_(True)
    jepa.sigreg_windows(code, pad).backward()
    assert torch.isfinite(code.grad).all() and code.grad.abs().sum() > 0


def test_ln3_recipes():
    from experiments.recipe import read_recipe

    old, new = read_recipe("experiments/recipes/enc_ln2.toml"), read_recipe("experiments/recipes/enc_ln3.toml")
    assert {k for k in set(new) | set(old) if new.get(k) != old.get(k)} == {"sig_group"} and new["sig_group"] == "window"
    for name, keys in (("enc_ln2b", {"period_balance"}), ("enc_ln2c", {"windows", "lam_max"}), ("enc_ln2d", {"extra_share"}),
                       ("enc_ln3cd", {"windows", "lam_max", "extra_share"})):
        r = read_recipe(f"experiments/recipes/{name}.toml")
        assert {k for k in set(r) | set(new) if r.get(k) != new.get(k)} - {"wandb_group"} == keys, name
        assert r["sig_group"] == "window"


@pytest.fixture(scope="module")
def ln3_run(tmp_path_factory):
    out = tmp_path_factory.mktemp("ln3") / "run"
    train.main(["--recipe", str(RECIPES / "enc_ln3.toml")] + TOY + ["--steps", "4", "--out", str(out)])
    return out


def test_ln3_trains_and_keeps_the_setting(ln3_run):
    enc, _ = load_encoder(str(ln3_run / "mae.pt"), "cpu")
    assert enc.model.sig_group == "window" and enc.model.jepa_hparams["sig_group"] == "window"
    tr = rows(ln3_run, "train")
    assert tr and all(torch.isfinite(torch.tensor([r["lejepa_sig"], r["loss"]])).all() for r in tr)


def test_old_checkpoints_have_no_sig_group_key(lt1_run):
    enc, _ = load_encoder(str(lt1_run / "mae.pt"), "cpu")
    assert enc.model.sig_group == "batch" and "sig_group" not in enc.model.jepa_hparams and "target_err" not in enc.model.jepa_hparams


# ------------------------------------------------------------------ draws balanced by class (enc_ln2k, enc_ln3k)


def test_class_weights():
    from experiments.windows import class_weights

    lab = ["ECL"] * 740 + ["RR"] * 190 + ["ROT"] * 45 + ["LPV"] * 12 + ["CEP"] * 3
    w = class_weights(lab, cap=20.0)
    lab = np.asarray(lab)
    share = {c: w[lab == c].sum() / w.sum() for c in set(lab)}
    assert abs(w.mean() - 1) < 1e-9 and abs(w.max() / w.min() - 20.0) < 1e-9
    assert abs(share["ECL"] - share["RR"]) < 1e-9 and abs(share["ECL"] - share["ROT"]) < 1e-9  # under the cap: equal shares
    assert share["CEP"] < share["LPV"] < share["ECL"]  # at the cap: 20 x as often as an ECL star, not more
    assert np.allclose(class_weights(lab, cap=0.0), 1.0)
    full = class_weights(lab, cap=1e9)
    assert np.allclose([full[lab == c].sum() for c in set(lab)], len(lab) / 5)


def test_class_balance_recipes_and_loader():
    from experiments.recipe import read_recipe
    from experiments.windows import frame_loader

    for name, base in (("enc_ln2k", "enc_ln2"), ("enc_ln3k", "enc_ln3")):
        new, old = read_recipe(f"experiments/recipes/{name}.toml"), read_recipe(f"experiments/recipes/{base}.toml")
        assert {k for k in set(new) | set(old) if new.get(k) != old.get(k)} - {"wandb_group"} == {"class_balance"}, name
    with pytest.raises(ValueError):
        frame_loader([], None, None, 4, train=True, period_balance=20.0, class_balance=20.0)


@pytest.fixture(scope="module")
def ln3k_run(tmp_path_factory):
    out = tmp_path_factory.mktemp("ln3k") / "run"
    train.main(["--recipe", str(RECIPES / "enc_ln3k.toml")] + TOY + ["--steps", "4", "--out", str(out)])
    return out


def test_ln3k_trains(ln3k_run):
    a = json.load(open(ln3k_run / "args.json"))
    assert a["class_balance"] == 20.0 and a["sig_group"] == "window" and a["period_balance"] == 0.0
    tr = rows(ln3k_run, "train")
    assert tr and all(torch.isfinite(torch.tensor(r["loss"])) for r in tr)


# ---------------------------------------------------------------- enc_le3: encoder targets without the error, SIGReg per window
def test_read_within():
    g = torch.Generator().manual_seed(0)
    b, n = 6, 40
    y = torch.randn(b, n, generator=g)
    pad = torch.zeros(b, n, dtype=torch.bool)
    pad[:, 30:] = True
    star = torch.randn(b, 1, 3, generator=g).expand(b, n, 3)  # one code per window: nothing about y inside a window
    assert jepa.read_within(star, y, pad) == pytest.approx(0.0, abs=1e-6)
    holds = torch.cat([star[..., :2], (2.0 * y + 5.0 * torch.arange(b)[:, None])[..., None]], -1)  # y, plus a shift per window
    assert jepa.read_within(holds, y, pad) == pytest.approx(1.0, abs=1e-6)
    noisy = torch.cat([star[..., :2], (y + torch.randn(b, n, generator=g))[..., None]], -1)
    assert 0.2 < jepa.read_within(noisy, y, pad) < 0.8
    assert jepa.read_within(holds, torch.ones(b, n), pad) == 0.0  # y does not vary inside the windows


def test_le3_recipe():
    from experiments.recipe import read_recipe

    ln3, le3, le2 = (read_recipe(f"experiments/recipes/{n}.toml") for n in ("enc_ln3", "enc_le3", "enc_le2"))
    assert {k for k in set(le3) | set(le2) if le3.get(k) != le2.get(k)} == {"target_err", "sig_group", "pred_hidden", "views_thin", "star_weight", "star_pool"}
    # against enc_ln3: only the target differs (and the unused star numbers that enc_le2 carries)
    assert {k for k in set(le3) | set(ln3) if le3.get(k) != ln3.get(k)} - {"star_lambda", "view_keep_thin", "star_weight", "star_pool", "views_thin"} == {
        "jepa_proj", "pred_hidden", "target_err", "target_input", "target_norm", "target_tied"}
    assert le3["star_weight"] == 0.0 and le3["sig_group"] == "window" and le3["target_err"] == "zero"


@pytest.fixture(scope="module")
def le3_run(tmp_path_factory):
    out = tmp_path_factory.mktemp("le3") / "run"
    train.main(["--recipe", str(RECIPES / "enc_le3.toml")] + TOY + ["--steps", "4", "--out", str(out)])
    return out


def test_le3_trains_and_keeps_the_setting(le3_run):
    enc, _ = load_encoder(str(le3_run / "mae.pt"), "cpu")
    h = enc.model.jepa_hparams
    assert h["sig_group"] == "window" and h["target_err"] == "zero" and h["pred_hidden"] is True and "target_tied" not in h
    assert enc.model.star_proj is None and enc.model.tied is None
    tr = rows(le3_run, "train")
    keys = ("loss", "lejepa_pred", "lejepa_sig", "lejepa_target_within", "lejepa_target_mag_r2", "lejepa_target_time_r2", "lejepa_pred_r2", "lejepa_hidden_share")
    assert tr and all(torch.isfinite(torch.tensor([r[k] for k in keys])).all() for r in tr)
    assert all(0.0 < r["lejepa_hidden_share"] < 1.0 for r in tr)  # a local view keeps some of the query points


def test_le3_options_need_the_no_ema_form():
    kw = dict(decoder=dict(d_model=16, nhead=2, depth=1), encoder=dict(d_model=16, nhead=2, depth=1), n_channels=4, n_axes=2, proj_dim=4)
    for bad in (dict(sig_group="window"), dict(pred_hidden=True), dict(no_ema=True, target_tied=True, pred_hidden=True)):
        with pytest.raises((ValueError, TypeError)):
            TokenJEPA(**kw, **bad)


def test_le4_recipe():
    from experiments.recipe import read_recipe

    le4, le3 = (read_recipe(f"experiments/recipes/{n}.toml") for n in ("enc_le4", "enc_le3"))
    assert {k for k in set(le4) | set(le3) if le4.get(k) != le3.get(k)} == {"target_alone", "target_err", "target_norm"}
    assert le4["target_alone"] is True and le4["target_err"] == "log"


@pytest.fixture(scope="module")
def le4_run(tmp_path_factory):
    out = tmp_path_factory.mktemp("le4") / "run"
    train.main(["--recipe", str(RECIPES / "enc_le4.toml")] + TOY + ["--steps", "4", "--out", str(out)])
    return out


def test_le4_trains_and_keeps_the_setting(le4_run):
    enc, _ = load_encoder(str(le4_run / "mae.pt"), "cpu")
    h = enc.model.jepa_hparams
    assert h["target_alone"] is True and h["target_norm"] is True and h["sig_group"] == "window" and h["pred_hidden"] is True and "target_err" not in h
    tr = rows(le4_run, "train")
    keys = ("loss", "lejepa_pred", "lejepa_sig", "lejepa_target_within", "lejepa_target_mag_r2", "lejepa_target_time_r2", "lejepa_pred_r2", "lejepa_target_band_r2")
    assert tr and all(torch.isfinite(torch.tensor([r[k] for k in keys])).all() for r in tr)


def test_alone_target_reads_the_point_only(le4_run):
    """The lone-point target does not change with the point's time, its error, or the other points of the window."""
    enc, _ = load_encoder(str(le4_run / "mae.pt"), "cpu")
    m = enc.model.eval()
    C = m.context.projection.in_features if hasattr(m.context.projection, "in_features") else 4
    A = m.context.rope.n_axes if hasattr(m.context, "rope") and hasattr(m.context.rope, "n_axes") else 2
    torch.manual_seed(0)
    v = torch.randn(2, 9, C)
    p = torch.rand(2, A, 9) * 50 + 1
    with torch.no_grad():
        t0 = m.alone_target(v, p)
        p2 = p.clone(); p2[:, 0] = torch.rand(2, 9) * 500 + 1        # other times
        v2 = v.clone(); v2[..., 1] = torch.randn(2, 9)               # other errors
        t1 = m.alone_target(v2, p2)
        v3 = v.clone(); v3[:, 5:] = torch.randn(2, 4, C)             # other neighbours: points 0..4 must not move
        t3 = m.alone_target(v3, p)
        v4 = v.clone(); v4[..., 0] += 1.0                            # another brightness must change the target
        t4 = m.alone_target(v4, p)
    assert torch.allclose(t0, t1, atol=1e-5) and torch.allclose(t0[:, :5], t3[:, :5], atol=1e-5)
    assert (t0 - t4).abs().max() > 1e-4


def test_target_alone_needs_encoder_targets():
    kw = dict(decoder=dict(d_model=16, nhead=2, depth=1), encoder=dict(d_model=16, nhead=2, depth=1), n_channels=4, n_axes=2, proj_dim=4)
    for bad in (dict(target_alone=True), dict(no_ema=True, target_tied=True, target_alone=True), dict(no_ema=True, target_alone=True, target_err="zero")):
        with pytest.raises((ValueError, TypeError)):
            TokenJEPA(**kw, **bad)


def test_le3s_recipes():
    from experiments.recipe import read_recipe

    le3, s, sa = (read_recipe(f"experiments/recipes/{n}.toml") for n in ("enc_le3", "enc_le3s", "enc_le3sa"))
    assert {k for k in set(s) | set(le3) if s.get(k) != le3.get(k)} == {"target_stop"} and s["target_stop"] is True
    assert {k for k in set(s) | set(sa) if s.get(k) != sa.get(k)} == {"norm"} and sa["norm"] == "asinh"


@pytest.fixture(scope="module")
def le3s_run(tmp_path_factory):
    out = tmp_path_factory.mktemp("le3s") / "run"
    train.main(["--recipe", str(RECIPES / "enc_le3s.toml")] + TOY + ["--steps", "4", "--out", str(out)])
    return out


def test_le3s_trains_and_keeps_the_setting(le3s_run):
    enc, _ = load_encoder(str(le3s_run / "mae.pt"), "cpu")
    assert enc.model.jepa_hparams["target_stop"] is True and enc.model.target_stop
    tr = rows(le3s_run, "train")
    keys = ("loss", "lejepa_pred", "lejepa_sig", "lejepa_target_mag_r2", "lejepa_target_time_r2", "lejepa_pred_r2")
    assert tr and all(torch.isfinite(torch.tensor([r[k] for k in keys])).all() for r in tr)


def test_target_stop_cuts_the_gradient_of_the_prediction_loss(le3s_run):
    """With target_stop the prediction loss has the same value and another gradient at the encoder (the path
    through the target is gone). SIGReg has the same value and the same gradient."""
    from experiments.jepa import forward_views

    enc, _ = load_encoder(str(le3s_run / "mae.pt"), "cpu")
    stop = enc.model.train()
    plain = TokenJEPA(**stop.hparams, decoder=stop.dec_cfg, mask_ratio=stop.mask_ratio, **{k: v for k, v in stop.jepa_hparams.items() if k != "target_stop"})
    plain.load_state_dict(stop.state_dict())
    plain.train()
    for m in (plain, stop):  # load_encoder freezes the model
        m.requires_grad_(True)
    C = stop.context.projection.in_features if hasattr(stop.context.projection, "in_features") else 4
    torch.manual_seed(0)
    v = torch.randn(3, 40, C)
    p = torch.rand(3, 2, 40) * 200 + 1
    p[:, 0] = p[:, 0].sort(-1).values
    pad = torch.zeros(3, 40, dtype=torch.bool)
    res = []
    for m in (plain, stop):
        torch.manual_seed(1)
        l_pred, l_sig = forward_views(m, v, p, pad, n_glob=2, n_loc=2, keep=0.5, local_span=(50.0, 150.0), band_drop=0.0, window=250.0)[:2]
        ps = [q for q in m.context.parameters() if q.requires_grad]
        flat = lambda g: torch.cat([torch.zeros_like(q).flatten() if x is None else x.flatten() for x, q in zip(g, ps)])
        res.append((float(l_pred.detach()), flat(torch.autograd.grad(l_pred, ps, allow_unused=True, retain_graph=True)),
                    float(l_sig.detach()), flat(torch.autograd.grad(l_sig, ps, allow_unused=True))))
    assert abs(res[0][0] - res[1][0]) < 1e-6 and abs(res[0][2] - res[1][2]) < 1e-6
    assert not torch.allclose(res[0][1], res[1][1], atol=1e-7)
    assert torch.allclose(res[0][3], res[1][3], atol=1e-6) and res[1][3].abs().max() > 0


def test_target_stop_needs_encoder_targets():
    kw = dict(decoder=dict(d_model=16, nhead=2, depth=1), encoder=dict(d_model=16, nhead=2, depth=1), n_channels=4, n_axes=2, proj_dim=4)
    for bad in (dict(target_stop=True), dict(no_ema=True, target_tied=True, target_stop=True)):
        with pytest.raises((ValueError, TypeError)):
            TokenJEPA(**kw, **bad)


# ------------------------------------------------------------------------ the target from the model's own input layer


def test_ln4_recipes():
    from experiments.recipe import read_recipe

    for new, old in (("enc_ln4", "enc_ln3"), ("enc_ln4k", "enc_ln3k")):
        a, b = (read_recipe(f"experiments/recipes/{n}.toml") for n in (new, old))
        assert {k for k in set(a) | set(b) if a.get(k) != b.get(k)} == {"target_input"} and a["target_input"] == "embed"


@pytest.fixture(scope="module")
def ln4_run(tmp_path_factory):
    out = tmp_path_factory.mktemp("ln4") / "run"
    train.main(["--recipe", str(RECIPES / "enc_ln4.toml")] + TOY + ["--steps", "4", "--out", str(out)])
    return out


def test_ln4_trains_and_has_no_target_network(ln4_run):
    enc, _ = load_encoder(str(ln4_run / "mae.pt"), "cpu")
    m = enc.model
    assert m.jepa_hparams["target_input"] == "embed" and m.tied is None and not any(k.startswith("tied.") for k in m.state_dict())
    tr = rows(ln4_run, "train")
    keys = ("loss", "lejepa_pred", "lejepa_sig", "lejepa_tied_within", "lejepa_pred_r2")
    assert tr and all(torch.isfinite(torch.tensor([r[k] for k in keys])).all() for r in tr)


def test_embed_target_reads_the_magnitude_only_and_shares_the_weights(ln4_run):
    """The target is the input layer on the magnitude alone, then the head of the prediction: it does not change
    with the other channels, it changes with the magnitude, and its gradient reaches the input layer."""
    enc, _ = load_encoder(str(ln4_run / "mae.pt"), "cpu")
    m = enc.model.eval()
    C = m.context.projection.in_features
    torch.manual_seed(0)
    v = torch.randn(2, 9, C)
    v2 = v.clone(); v2[..., 1:] = torch.randn(2, 9, C - 1)
    v3 = v.clone(); v3[..., 0] += 1.0
    with torch.no_grad():
        t0, t1, t3 = m.tied_target(v), m.tied_target(v2), m.tied_target(v3)
        only = torch.zeros_like(v); only[..., 0] = v[..., 0]
        want = m._standardise(m.proj(m.context.projection(only)), None)
    assert torch.allclose(t0, t1, atol=1e-6) and (t0 - t3).abs().max() > 1e-4 and torch.allclose(t0, want, atol=1e-6)
    m.requires_grad_(True)
    g = torch.autograd.grad(m.tied_target(v).sum(), m.context.projection.weight)[0]
    assert g[:, 0].abs().max() > 0 and g[:, 1:].abs().max() == 0


def test_sigreg_in_official_units():
    """The log number sig_n: the value of this file x n / 5, with no new random draw, and about 1 for Gaussian points."""
    torch.manual_seed(0)
    z = torch.randn(6, 200, 8)
    pad = torch.zeros(6, 200, dtype=torch.bool)
    pad[0, 150:] = True
    torch.manual_seed(1)
    plain = jepa.sigreg_windows(z, pad, num_slices=64)
    state = torch.get_rng_state()
    torch.manual_seed(1)
    loss, off = jepa.sigreg_windows(z, pad, num_slices=64, official=True)
    assert torch.equal(plain, loss) and torch.equal(state, torch.get_rng_state())
    assert 0.3 < off < 3.0  # Gaussian points: the floor of a finite sample, of the order of 1
    one = jepa.sigreg_windows(z[1:2], pad[1:2], num_slices=64, official=True)
    assert abs(one[1] - float(one[0]) * 200 / 5) < 1e-4
    flat = jepa.sigreg_windows(torch.zeros(2, 200, 8), pad[:2], num_slices=64, official=True)[1]
    assert flat > 20 * off  # one code for every point of a window: far from 1


def test_ln4ka_recipe():
    from experiments.recipe import read_recipe

    a, b = (read_recipe(f"experiments/recipes/{n}.toml") for n in ("enc_ln4ka", "enc_ln4k"))
    assert {k for k in set(a) | set(b) if a.get(k) != b.get(k)} == {"norm"} and a["norm"] == "asinh"


def test_ln4kp_recipes():
    from experiments.recipe import read_recipe

    k, ka, p, pa = (read_recipe(f"experiments/recipes/{n}.toml") for n in ("enc_ln4k", "enc_ln4ka", "enc_ln4kp", "enc_ln4kpa"))
    diff = lambda a, b: {x for x in set(a) | set(b) if a.get(x) != b.get(x)}  # noqa: E731
    assert diff(p, k) == {"sig_group"} and p["sig_group"] == "batch" and k["sig_group"] == "window"
    assert diff(pa, p) == {"norm"} and pa["norm"] == "asinh"
    assert diff(pa, ka) == {"sig_group"}


@pytest.fixture(scope="module")
def ln4kp_run(tmp_path_factory):
    out = tmp_path_factory.mktemp("ln4kp") / "run"
    train.main(["--recipe", str(RECIPES / "enc_ln4kpa.toml")] + TOY + ["--steps", "4", "--out", str(out)])
    return out


def test_ln4kpa_trains_with_batch_sigreg_and_the_embed_target(ln4kp_run):
    enc, meta = load_encoder(str(ln4kp_run / "mae.pt"), "cpu")
    m = enc.model
    assert m.jepa_hparams["target_input"] == "embed" and m.tied is None and m.jepa_hparams.get("sig_group", "batch") == "batch"
    assert meta.args["norm"] == "asinh"
    tr = rows(ln4kp_run, "train")
    keys = ("loss", "lejepa_pred", "lejepa_sig", "lejepa_sig_n", "lejepa_pred_r2")
    assert tr and all(torch.isfinite(torch.tensor([r[k] for k in keys])).all() for r in tr)


def test_window_variance_is_per_window_without_padding_and_has_a_floor():
    torch.manual_seed(0)
    T = torch.randn(3, 50, 4)
    T[1] *= 5.0  # a large-amplitude window
    T[2] *= 1e-4  # a window with almost no variation
    pad = torch.zeros(3, 50, dtype=torch.bool)
    pad[0, 30:] = True
    T[0, 30:] = 100.0  # padding must not count
    T.requires_grad_(True)
    v = jepa.window_variance(T, pad)
    assert not v.requires_grad and v.shape == (3,)
    assert torch.allclose(v[0], T[0, :30].var(0, unbiased=False).mean(), atol=1e-5)
    assert torch.allclose(v[1], T[1].var(0, unbiased=False).mean(), atol=1e-4) and v[1] > 15
    assert v[2] == jepa.WINDOW_VAR_FLOOR


def test_ln4kpaw_recipe():
    from experiments.recipe import read_recipe

    a, b = (read_recipe(f"experiments/recipes/{n}.toml") for n in ("enc_ln4kpaw", "enc_ln4kpa"))
    assert {k for k in set(a) | set(b) if a.get(k) != b.get(k)} == {"pred_norm"} and a["pred_norm"] == "window"


@pytest.fixture(scope="module")
def ln4kpaw_run(tmp_path_factory):
    out = tmp_path_factory.mktemp("ln4kpaw") / "run"
    train.main(["--recipe", str(RECIPES / "enc_ln4kpaw.toml")] + TOY + ["--steps", "4", "--out", str(out)])
    return out


def test_ln4kpaw_trains_and_keeps_the_setting(ln4kpaw_run):
    enc, _ = load_encoder(str(ln4kpaw_run / "mae.pt"), "cpu")
    assert enc.model.jepa_hparams["pred_norm"] == "window" and enc.model.pred_norm == "window"
    tr = rows(ln4kpaw_run, "train")
    keys = ("loss", "lejepa_pred", "lejepa_sig", "lejepa_pred_r2", "lejepa_pred_r2_window")
    assert tr and all(torch.isfinite(torch.tensor([r[k] for k in keys])).all() for r in tr)
    # the loss is 1 - the share predicted, per window
    assert all(abs(r["lejepa_pred"] - (1.0 - r["lejepa_pred_r2_window"])) < 1e-4 for r in tr)


def test_pred_norm_window_makes_every_window_count_the_same(ln4kpaw_run):
    """Scale the brightness of one window up: with pred_norm='none' its share of the loss grows, with 'window' the
    loss of each window is its error over its own variance."""
    enc, _ = load_encoder(str(ln4kpaw_run / "mae.pt"), "cpu")
    m = enc.model
    torch.manual_seed(0)
    T = torch.randn(2, 40, m.proj_dim)
    T[1] *= 10.0
    pad = torch.zeros(2, 40, dtype=torch.bool)
    pred = T + 0.5 * torch.randn_like(T) * T.std(dim=(1, 2), keepdim=True)  # the same relative error in both windows
    err = ((pred - T) ** 2).mean(-1)
    plain = err.mean(1)
    scaled = (err / jepa.window_variance(T, pad)[:, None]).mean(1)
    assert plain[1] > 50 * plain[0] and 0.5 < float(scaled[1] / scaled[0]) < 2.0


def test_pred_norm_needs_the_tied_target():
    with pytest.raises(SystemExit):
        train.main(["--recipe", str(RECIPES / "enc_le3.toml"), "--pred-norm", "window"] + TOY + ["--steps", "1", "--out", "/tmp/claude-91745/s/569022479668/scratchpad/never"])


# ---- the predictor alone on a frozen encoder (recipes pred_a1 .. pred_a4)


@pytest.fixture(scope="module")
def frozen_base(tmp_path_factory):
    out = tmp_path_factory.mktemp("pred_base") / "run"
    train.main(["--recipe", str(RECIPES / "enc_ln4ka.toml")] + TOY + ["--steps", "3", "--out", str(out)])
    return out


def _state(run):
    return torch.load(run / "mae.pt", map_location="cpu", weights_only=False)["state_dict"]


@pytest.mark.parametrize("name", ["pred_a1", "pred_a2", "pred_a4"])
def test_predictor_recipes_train_only_the_predictor(frozen_base, tmp_path, name):
    out = tmp_path / name
    # the toy flags set a small predictor; pred_a2 gets another size, so its predictor cannot be copied
    size = ["--dec-width", "64", "--dec-depth", "2", "--dec-heads", "2"] if name == "pred_a2" else []
    train.main(["--recipe", str(RECIPES / f"{name}.toml")] + TOY + size + ["--steps", "3", "--out", str(out), "--jepa-init", str(frozen_base / "mae.pt")])
    enc, _ = load_encoder(str(out / "mae.pt"), "cpu")
    m = enc.model
    base, new = _state(frozen_base), _state(out)
    pred = [k for k in new if m.is_predictor(k)]
    # "target." is the copy for the EMA form; the no-EMA form never reads it, and its predictor part follows the size
    rest = [k for k in new if not m.is_predictor(k) and not m.is_predictor(k.replace("target.", "context.", 1))]
    assert pred and rest and all(k in base and torch.equal(base[k], new[k]) for k in rest)  # the encoder side is as loaded
    moved = [k for k in pred if k not in base or base[k].shape != new[k].shape or not torch.equal(base[k], new[k])]
    assert len(moved) > len(pred) // 2  # the predictor started fresh and trained
    assert all(torch.isfinite(torch.tensor(r["loss"])) for r in rows(out, "train"))
    if name == "pred_a2":
        from experiments.recipe import read_recipe

        r = read_recipe(RECIPES / "pred_a2.toml")
        assert (r["dec_width"], r["dec_depth"], r["dec_heads"]) == (384, 4, 6) and read_recipe(RECIPES / "pred_a3.toml")["dec_depth"] == 6
        assert m.dec_cfg.d_model == 64 and m.dec_cfg.depth == 2
    if name == "pred_a4":
        assert m.jepa_hparams["pred_cond"] == "mean" and float(new["pred_cond_layer.weight"].abs().sum()) > 0
    else:
        assert "pred_cond" not in m.jepa_hparams and "pred_cond_layer.weight" not in new


def test_predictor_options_need_a_warm_start():
    for flag in ("--freeze-encoder", "--pred-fresh"):
        with pytest.raises(SystemExit):
            train.main(["--recipe", str(RECIPES / "enc_ln4ka.toml"), flag] + TOY + ["--steps", "1", "--out", "/tmp/claude-91745/s/569022479668/scratchpad/never2"])


def test_pred_cond_starts_as_the_plain_predictor(frozen_base):
    """The extra layer starts at zero, so a model with pred_cond='mean' and the same weights predicts the same."""
    enc, _ = load_encoder(str(frozen_base / "mae.pt"), "cpu")
    plain = enc.model
    cond = jepa.TokenJEPA(**plain.hparams, decoder=plain.dec_cfg, mask_ratio=plain.mask_ratio, **dict(plain.jepa_hparams, pred_cond="mean"))
    cond.load_state_dict(plain.state_dict(), strict=False)
    torch.manual_seed(0)
    x = torch.randn(2, 9, plain.proj[0].in_features)  # encoder outputs: the encoder width
    pos = torch.rand(2, 2, 9)
    pad = torch.zeros(2, 9, dtype=torch.bool)
    qpos = torch.rand(2, 2, 4)
    qpad = torch.zeros(2, 4, dtype=torch.bool)
    f = torch.full((2,), 0.5) if plain.phase_rope else None
    plain.eval(), cond.eval()
    with torch.no_grad():
        a, b = plain._decode(x, pos, pad, qpos, qpad, f), cond._decode(x, pos, pad, qpos, qpad, f)
    assert torch.allclose(a, b, atol=1e-6)


def test_target_eps_makes_the_standardisation_exact_for_tiny_targets(frozen_base):
    """Raw targets of size 1e-5 (variance 1e-10, below the old constant 1e-8): the old form gives spread 0.1, so
    the prediction loss can shrink the targets; with target_eps = 1e-30 the spread is 1. Old recipes keep 1e-8."""
    enc, _ = load_encoder(str(frozen_base / "mae.pt"), "cpu")
    old = enc.model
    assert old.target_eps == 1e-8 and "target_eps" not in old.jepa_hparams
    new = jepa.TokenJEPA(**old.hparams, decoder=old.dec_cfg, mask_ratio=old.mask_ratio, **dict(old.jepa_hparams, target_eps=1e-30))
    assert new.jepa_hparams["target_eps"] == 1e-30
    torch.manual_seed(0)
    t = 0.004 + 1e-5 * torch.randn(8, 50, old.proj_dim)
    pad = torch.zeros(8, 50, dtype=torch.bool)
    old.train(), new.train()
    a, b = old._standardise(t, pad), new._standardise(t, pad)
    assert 0.05 < float(a.std()) < 0.2 and abs(float(b.std()) - 1.0) < 0.01
    big = torch.randn(8, 50, old.proj_dim)  # targets of normal size: the two forms agree
    assert torch.allclose(old._standardise(big, pad), new._standardise(big, pad), atol=1e-5)


def test_band_task_view_is_the_whole_window_without_one_band():
    from experiments.views import make_views

    b, n = 6, 60
    g = torch.Generator().manual_seed(1)
    t = torch.sort(torch.rand(b, n, generator=g) * 250.0, dim=1).values
    band = torch.randint(0, 3, (b, n), generator=g).float()
    band[5] = 0.0  # one row with a single band: it has no other band to see, so it keeps its local view
    positions = torch.stack([t / 250.0 + 1.0, band], 1)
    pad = torch.zeros(b, n, dtype=torch.bool)
    pad[:, 50:] = True
    args = (t, positions, pad, 2, 2, 0.15, (30.0, 80.0), 0.2, 250.0)
    torch.manual_seed(0)
    old = make_views(*args)
    torch.manual_seed(0)
    assert torch.equal(old, make_views(*args, band_task=0.0))  # off: the same views
    torch.manual_seed(0)
    new = make_views(*args, band_task=1.0)
    assert torch.equal(new[0], old[0])  # the first global view is drawn before any band-task draw
    for v in (2, 3):
        for r in range(5):
            seen = set(band[r][new[v, r]].tolist())
            hidden = set(band[r][~pad[r]].tolist()) - seen
            assert len(hidden) == 1  # exactly one band is missing from the view
            assert int(new[v, r].sum()) == int(((band[r] != next(iter(hidden))) & ~pad[r]).sum())  # and every other real point is in
        assert not new[v, 5, 50:].any() and int(new[v, 5].sum()) < 50  # the one-band row: a local view as before


def test_band_task_recipe_trains_only_the_predictor(frozen_base, tmp_path):
    out = tmp_path / "pred_b1"
    train.main(["--recipe", str(RECIPES / "pred_b1.toml")] + TOY + ["--steps", "3", "--out", str(out), "--jepa-init", str(frozen_base / "mae.pt")])
    enc, _ = load_encoder(str(out / "mae.pt"), "cpu")
    m = enc.model
    base, new = _state(frozen_base), _state(out)
    rest = [k for k in new if not m.is_predictor(k) and not m.is_predictor(k.replace("target.", "context.", 1))]
    pred = [k for k in new if m.is_predictor(k)]
    assert all(torch.equal(base[k], new[k]) for k in rest) and any(not torch.equal(base[k], new[k]) for k in pred)
    assert all(torch.isfinite(torch.tensor(r["loss"])) for r in rows(out, "train"))
