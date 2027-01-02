"""Test card 4: can the masked JEPA predictor fill in hidden observations? Three modes.

Tail mode (the default, ``--tail``): every token in the last ``--tail`` days of a window is hidden; the
context encoder sees the rest. The predictor's placeholder tokens sit at the hidden times and bands, as in
training. Each hidden observation j is scored by its gap from the last visible token,
``dt = t_j - t_last`` (``--dt``, 0.5 to 10 days kept), with the z-score against its error,
``z = (m_hat - m_j) / sigma_j``.

Gap mode (``--gap-share P``): instead of the tail, hide a random share P of each window's real tokens
(filling in missing points inside the window, not a forecast). Every hidden real token is scored; dt is
then the distance to the nearest visible token, and the local density is the visible tokens within 15
days of the hidden one.

Phase-gap mode (``--phase-gap W``): hide every real token whose phase at the CATALOGUE period (evaluation
only) falls in a band W cycles wide at a random place in the cycle, the same band in every cycle of the
window. No same-phase point is left to copy: the predictor must know the shape of the curve. Scored as
gap mode; stars without a catalogue period are skipped.

Band mode (``--hide-bands NAMES``): hide every real token of these bands (for example ``g_ASASSN``) and show
the rest, or only ``--see-bands`` (for example the three ZTF bands). With bands of two surveys this is the
cross-survey prediction: see one survey, predict what the other one measured, at its own times. Scored as gap
mode. Every band is centred (and scaled) by itself, so what is predicted is the change of the hidden band, not
its offset from the visible one. Use a data set that holds both surveys (``--data .../ZTF-ATLAS-ASASSN-min2``).

Rows:
  recon head                 the predictor's own magnitude output (trained with --jepa-recon-weight)
  predicted latent [mlp]     an MLP decoder of the predicted latent (the projection), fitted on the TARGET
                             latents of the decoder stars' hidden tokens: is the predicted latent decodable?
  target latent [mlp]        the same decoder on the target encoder's own latent (it SAW m_j): the ceiling
                             (a tied-target model, --target-tied: the target is its target network on the
                             hidden point's own values, so the ceiling is how well that network keeps m_j)
  window mean                the mean magnitude of the visible tokens
  Fourier fit (f window)     4 harmonics at the context encoder's frequency estimate, fitted to the visible tokens
  Fourier fit (catalogue f)  the same at the catalogue frequency (a reference, evaluation only)

Also the latent error, mean squared (pred - target) over the target variance, and within 2 sigma by class.

Two protocols. Which stars fit the decoder and which are scored:
  the default        ``--n-stars 600`` stars of ``--split`` (validation), window stride 0.25; 70 % of the
                     stars fit the decoder, the other 30 % are scored. Used to compare runs.
  the test card      ``TEST_CARD`` below: every test star is scored, non-overlapping windows; the decoder is
                     fitted on 1,000 validation stars. ``experiments.eval.test_card`` uses it, as
                     ``--split test --fit-split validation --n-fit 1000 --n-stars 0 --stride 1.0``.

The masks draw from torch's random state, which is seeded with ``--seed`` at the start of every checkpoint and
mode (since 2027-01-02; before that nothing seeded it and the numbers moved a little from run to run). So the
same seed gives the same stars and the same masks, for every model scored on the same device.

    python -m experiments.eval.card_forecast --ckpts experiments/runs/R/mae.pt --out experiments/results/jepa_forecast/R.json
"""
from __future__ import annotations

import argparse, time
from dataclasses import dataclass, replace

import numpy as np
import torch

from experiments.checkpoint import load_encoder
from experiments.data import data_args_from, load_data, norm_kwargs
from experiments.eval.common_eval import ZTFXPC, eval_device, fourier_forecast, run_name, spectral_layers, window_dataset, window_loader, write_json, zstats
from experiments.windows import sigma_of
from experiments.eval.encode import subset_points
from experiments.masks import forecast_tail_mask
from src.data import PC_BANDS
from src.model import spectral_frequency

#: The protocol of the test card (the old test_forecast.sh).
TEST_CARD = dict(split="test", fit_split="validation", n_fit=1000, n_stars=0, stride=1.0)
#: The three modes of the test card, by the name they have in the card.
CARD_MODES = {"tail10": dict(tail=10.0), "gap0.3": dict(gap_share=0.3), "pgap0.2": dict(phase_gap=0.2)}


@dataclass
class Mode:
    """What is hidden and what is scored."""

    tail: float = 10.0  # days hidden at the end of every window (tail mode)
    dt: tuple = (0.5, 10.0)  # tail mode: gaps from the last visible token that are scored, days
    gap_share: float | None = None  # gap mode: share of real tokens hidden at random
    phase_gap: float | None = None  # phase-gap mode: width of the hidden band, cycles
    min_context: int = 16  # windows with fewer visible tokens are not scored
    harmonics: int = 4  # of the Fourier baselines
    hide_bands: tuple | None = None  # band mode: names of the bands whose tokens are hidden and scored
    see_bands: tuple | None = None  # band mode: names of the visible bands (None: every other band)
    hide_share: float | None = None  # band mode: hide only this share of the points of the hidden bands (at random);
    # the rest of those bands stays visible. With the same band hidden and visible this is the same-band reference.

    @property
    def bands(self) -> bool:
        return bool(self.hide_bands)

    @property
    def pgap(self) -> bool:
        return self.phase_gap is not None

    @property
    def gap(self) -> bool:
        return self.gap_share is not None or self.pgap or self.bands

    @property
    def dt_bins(self) -> list:
        if self.gap:
            return [(0.0, 0.5), (0.5, 2.0), (2.0, 5.0), (5.0, 60.0)]
        return [(lo, hi) for lo, hi in [(0.5, 2.0), (2.0, 5.0), (5.0, 10.0), (10.0, 20.0), (20.0, 40.0), (40.0, 60.0)] if lo < self.dt[1]]

    @property
    def local(self) -> str:
        return "visible tokens within 15 d" if self.gap else "context tokens in the last 30 d"

    @property
    def suffix(self) -> str:
        if self.bands:
            return ("_hide-" + "+".join(self.hide_bands) + ("_see-" + "+".join(self.see_bands) if self.see_bands else "")
                    + (f"_share{self.hide_share:g}" if self.hide_share else ""))
        return f"_pgap{self.phase_gap:g}" if self.pgap else f"_gap{self.gap_share:g}" if self.gap else ""


def gap_mask(t_days, pad, share):
    """Hide a random share of each row's real tokens; rows are topped up to the same hidden count (pads first),
    as the JEPA forward needs."""
    real = ~pad
    r = torch.rand(pad.shape, device=pad.device)
    n_hide = (real.sum(1).float() * share).round().clamp(min=1)
    rank = torch.where(real, r, torch.full_like(r, 2.0)).argsort(1).argsort(1)
    sel = real & (rank < n_hide[:, None])
    k = min(int(sel.sum(1).max()), pad.shape[1] - 1)
    score = torch.rand(pad.shape, device=pad.device) + 1.0 * pad.float() + 4.0 * sel.float()
    return torch.zeros_like(pad).scatter_(1, score.topk(k, dim=1).indices, True)


def phase_gap_mask(t_days, pad, period, width):
    """Hide the real tokens whose phase (t / P + u) mod 1 < width (u random per row); rows without a period
    hide nothing real. Rows are topped up to the same hidden count with pads, then random real tokens that are
    NOT scored (returned separately)."""
    real = ~pad
    ok = torch.isfinite(period) & (period > 0)
    u = torch.rand(len(period), device=pad.device)
    phi = torch.remainder(t_days / torch.where(ok, period, torch.ones_like(period))[:, None] + u[:, None], 1.0)
    band = real & ok[:, None] & (phi < width)
    band &= (real.sum(1) - band.sum(1) >= 1)[:, None]  # keep at least one visible token
    k = max(min(int(band.sum(1).max()), pad.shape[1] - 1), 1)
    score = torch.rand(pad.shape, device=pad.device) + 1.0 * pad.float() + 4.0 * band.float()
    return torch.zeros_like(pad).scatter_(1, score.topk(k, dim=1).indices, True), band


def band_ids(names) -> list:
    """Band names (``src.data.PC_BANDS``) -> band ids."""
    bad = sorted(set(names) - set(PC_BANDS))
    if bad:
        raise SystemExit(f"unknown bands {bad}; known: {', '.join(PC_BANDS)}")
    return [PC_BANDS.index(b) for b in names]


def band_coordinates(spec, ids) -> torch.Tensor:
    """The band coordinate (``positions[:, 1]``) that the tokenizer gives to each band id: a token's band is
    read back from it. Two bands with the same wavelength share a coordinate and cannot be told apart."""
    z = np.zeros(1, np.float32)
    return torch.stack([spec.tokens([(z, z, np.array([i], np.int64), np.ones(1, np.float32))]).positions[0, 1, 0] for i in ids])


def band_mask(coord, pad, hide, tol=1e-4, share=None):
    """Hide the real tokens whose band coordinate is one of ``hide`` (with ``share``: a random share of them,
    at least one in a row that has any). Rows are topped up to the same hidden
    count with pads, then random real tokens that are NOT scored (the scored set is returned separately).
    A row keeps at least one visible token."""
    real = ~pad
    band = real & ((coord[..., None] - hide.to(coord)[None, None]).abs() < tol).any(-1)
    if share is not None:
        r = torch.rand(pad.shape, device=pad.device)
        n_hide = (band.sum(1).float() * share).round().clamp(min=1)
        rank = torch.where(band, r, torch.full_like(r, 2.0)).argsort(1).argsort(1)
        band = band & (rank < n_hide[:, None])
    band &= (real.sum(1) - band.sum(1) >= 1)[:, None]
    k = max(min(int(band.sum(1).max()), pad.shape[1] - 1), 1)
    score = torch.rand(pad.shape, device=pad.device) + 1.0 * pad.float() + 4.0 * band.float()
    return torch.zeros_like(pad).scatter_(1, score.topk(k, dim=1).indices, True), band


def past_zero_points(recs, obj, start, cutoff, band, coords, scaling):
    """The zero point of every token ``[B, N]``: the median of its band over the points of the star's WHOLE light curve
    that were taken before ``start + cutoff`` (the moment the hidden tail begins), as an offset from the data loader's
    zero point (in magnitudes for the asinh scaling, else in scaled units). The loader's zero point is the median over
    the whole light curve, hidden tail and later years included, so it tells the model a little about the future; this
    one uses the past only. A band without a point before the cutoff keeps the loader's zero point (offset 0).
    ``coords``: band id -> band coordinate of a token (:func:`band_coordinates` of every band id)."""
    kind, soft = scaling.get("scale"), float(scaling.get("soft") or 1.0)
    shift = torch.zeros(band.shape, dtype=torch.float64, device=band.device)
    for r, (o, t0) in enumerate(zip(obj.tolist(), start.tolist())):
        rec = recs[int(o)]
        past = rec.t < t0 + cutoff
        d = soft * np.sinh(rec.y.astype(np.float64)) if kind == "asinh" else rec.y.astype(np.float64)
        for bid in np.unique(rec.band[past]):
            med = float(np.median(d[past & (rec.band == bid)]))
            shift[r] = torch.where((band[r] - coords[int(bid)]).abs() < 1e-4, torch.full_like(shift[r], med), shift[r])
    return shift


def recentre(values, sig, shift, scaling, spec):
    """Move the zero point of every token by ``shift`` (:func:`past_zero_points`): in magnitudes for the asinh scaling,
    then scaled again, with the error bar following the new slope. Returns ``(values, sig)``; ``values`` is changed in
    its value channel, and in its error channel when the tokens carry one."""
    kind, soft = scaling.get("scale"), float(scaling.get("soft") or 1.0)
    v = values[..., 0].double()
    d = soft * torch.sinh(v) if kind == "asinh" else v  # asinh: the offset in magnitudes; else: the scaled value itself
    d2 = d - shift
    if kind == "asinh":
        err = sig.double() * soft * torch.sqrt(1 + (d / soft) ** 2)  # the error bar in magnitudes
        v2, sig2 = torch.asinh(d2 / soft), err / (soft * torch.sqrt(1 + (d2 / soft) ** 2))
    else:
        v2, sig2 = d2, sig.double()
    values = values.clone()
    values[..., 0] = v2.to(values.dtype)
    if not spec.err_zero:
        mu, sd = spec.err_stats
        values[..., 1] = ((torch.log(sig2.clamp(min=1e-12)) - mu) / sd).to(values.dtype)
    return values, sig2.to(sig.dtype)


@torch.no_grad()
def collect(model, ds, spec, window, recs, mode, dev, scaling=None):
    """Per hidden scored token: star, window, t (days in window), dt, m, sigma, recon, predicted and target latent;
    per window: visible (t, m, sigma) for the baselines and the context encoder's frequency."""
    mu, sd = spec.err_stats
    ts = spec.tokenize["time_scale"]
    spec_layers = spectral_layers(model.context)
    loader = window_loader(ds, spec, 128)
    H = dict(star=[], win=[], t=[], dt=[], m=[], sig=[], recon=[], pred=[], target=[], nctx=[], n30=[])
    W = dict(t=[], m=[], sig=[], f=[], star=[])
    n_win = 0
    hide = band_coordinates(spec, band_ids(mode.hide_bands)).to(dev) if mode.bands else None
    coords = None
    for b in loader:
        tok = b["tokens"]
        values, positions, pad = tok.values.to(dev), tok.positions.to(dev), tok.pad_mask.to(dev)
        sig_all = sigma_of(tok, spec).to(dev)  # the true error, also when the model gets none
        t_days = (positions[:, 0].float() - 1.0) * ts
        if mode.bands:
            mask, tail = band_mask(positions[:, 1].float(), pad, hide, share=mode.hide_share)  # only the hidden bands are scored
        elif mode.pgap:
            per = torch.tensor([float(recs[int(o)].period or float("nan")) for o in b["obj"]], device=dev)
            mask, tail = phase_gap_mask(t_days, pad, per, mode.phase_gap)  # only the band is scored
        elif mode.gap:
            mask = gap_mask(t_days, pad, mode.gap_share)
            tail = mask & ~pad  # every hidden real token is scored
        else:
            mask, _ = forecast_tail_mask(torch.zeros_like(pad), t_days, pad, window, (mode.tail, mode.tail), 1.0)
            tail = (~pad) & (t_days > window - mode.tail)
            if scaling is not None:  # the zero point of each band from the star's past only: nothing of the tail or later leaks in
                if coords is None:
                    coords = band_coordinates(spec, list(range(len(PC_BANDS)))).to(dev)
                shift = past_zero_points(recs, b["obj"], b["start"], window - mode.tail, positions[:, 1].float(), coords, scaling)
                shift = shift.masked_fill(pad, 0.0)
                values, sig_all = recentre(values, sig_all, shift, scaling, spec)
        if mode.bands:  # only windows that hold enough visible points and a hidden point go through the model
            rows = (((~mask) & (~pad)).sum(1) >= mode.min_context) & tail.any(1)
            if not bool(rows.any()):
                continue
            values, positions, pad, sig_all, t_days = values[rows], positions[rows], pad[rows], sig_all[rows], t_days[rows]
            b = dict(b, obj=b["obj"][rows.cpu()])
            mask, tail = band_mask(positions[:, 1].float(), pad, hide, share=mode.hide_share)  # again: the hidden count must be the same in every row
        if int(mask.sum()) == 0:
            continue
        for m_ in spec_layers:
            m_.last_logits = None
        out = model(values, positions, pad, mask)
        f = spectral_frequency(spec_layers[0], None, "local").float() if spec_layers else torch.full((len(pad),), float("nan"), device=dev)
        bsz = pad.shape[0]

        def split(x):
            return x[mask].reshape(bsz, -1, *x.shape[2:])

        vis = (~mask) & (~pad)
        t_last = torch.where(vis, t_days, torch.full_like(t_days, -1e9)).max(1).values
        h_t, h_tail = split(t_days), split(tail)
        h_m = split(values[..., 0].float())
        h_sig = split(sig_all)
        if mode.gap:  # distance to the nearest visible token; visible tokens within 15 d
            dist = (h_t[:, :, None] - t_days[:, None, :]).abs().masked_fill(~vis[:, None, :], 1e9)
            h_dt = dist.min(2).values
            h_loc = (dist <= 15.0).sum(2).float()
            keep = h_tail & (vis.sum(1) >= mode.min_context)[:, None]
        else:
            h_dt = h_t - t_last[:, None]
            keep = h_tail & (vis.sum(1) >= mode.min_context)[:, None] & (h_dt >= mode.dt[0]) & (h_dt <= mode.dt[1])
        obj = torch.as_tensor(b["obj"].numpy(), device=dev)
        wid = torch.arange(bsz, device=dev) + n_win
        n_win += bsz
        nctx = vis.sum(1).float()  # visible (context) tokens of the window
        n30 = (vis & (t_days > (t_last - 30.0)[:, None])).sum(1).float()  # of them, in the last 30 days of the context
        n30 = h_loc if mode.gap else n30[:, None].expand_as(h_t)
        for k_, v_ in dict(nctx=nctx[:, None].expand_as(h_t), n30=n30, star=obj[:, None].expand_as(h_t), win=wid[:, None].expand_as(h_t), t=h_t, dt=h_dt, m=h_m, sig=h_sig,
                           recon=model.last_recon[..., 0] if model.recon_head is not None else torch.full_like(out.pred[..., 0], float("nan")),
                           pred=out.pred, target=out.target).items():
            H[k_].append(v_[keep].cpu() if k_ in ("star", "win") else v_[keep].float().cpu())
        tv, mv, sv = t_days.cpu().numpy(), values[..., 0].float().cpu().numpy(), sig_all.cpu().numpy()
        vv = vis.cpu().numpy()
        for r in range(bsz):
            W["t"].append(tv[r][vv[r]]); W["m"].append(mv[r][vv[r]]); W["sig"].append(sv[r][vv[r]])
        W["f"].append(f.cpu()); W["star"].append(obj.cpu())
    Hn = {k: torch.cat(v).numpy() for k, v in H.items()}
    W["f"], W["star"] = torch.cat(W["f"]).numpy(), torch.cat(W["star"]).numpy()
    return Hn, W


Z_CLIP = 5.0  # a miss counts at most as 5 errors in the explained share, so that a few bad points do not decide it


def explained(z: np.ndarray, z_base: np.ndarray) -> dict:
    """The share of the explainable variation, from the misses in units of the stated error.

    ``chi2 = mean(min(z^2, 25))``. The window mean has ``chi2_base``. A prediction that is right up to the noise of
    the hidden point has 1, since nobody can know that noise. ``explained = (chi2_base - chi2) / (chi2_base - 1)``:
    0 = the window mean, 1 = as good as the noise allows; above 1 = the row has seen the hidden value itself (the
    ceiling row). The ratio does not depend on how strict a survey's errors are, so surveys can be compared.
    ``mae_ratio``: the mean absolute miss over that of the window mean (below 1 = better; no error bars used)."""
    if len(z) == 0:
        return dict(explained=float("nan"), chi2=float("nan"), chi2_base=float("nan"))
    c, cb = float(np.mean(np.minimum(z**2, Z_CLIP**2))), float(np.mean(np.minimum(z_base**2, Z_CLIP**2)))
    return dict(explained=(cb - c) / (cb - 1.0) if cb > 1.0 else float("nan"), chi2=c, chi2_base=cb)


def mag_units(v, sig_v, soft, scale="asinh"):
    """Values and errors of the asinh scaling (:func:`src.data.normalize`: ``v = asinh((y - median) / soft)``,
    ``sig_v = err / (soft * sqrt(1 + ((y - median) / soft) ** 2))``) back in magnitudes: ``(y - median, err)``."""
    v = np.asarray(v, dtype=np.float64)
    if scale == "center":  # (y - median) / soft
        return soft * v, np.asarray(sig_v, dtype=np.float64) * soft
    return soft * np.sinh(v), np.asarray(sig_v, dtype=np.float64) * soft * np.cosh(v)


def decode_1d(x_fit, y_fit, x_new, bins=1000):
    """A decoder for a target that is one number wide: the median of ``y`` in ``bins`` equal-count bins of the
    target, read by linear interpolation. No network to fit: it cannot be the limit of a ceiling."""
    order = np.argsort(x_fit)
    parts = np.array_split(order, min(bins, max(len(order) // 20, 1)))
    bx = np.array([np.median(x_fit[q]) for q in parts])
    by = np.array([np.median(y_fit[q]) for q in parts])
    bx, first = np.unique(bx, return_index=True)
    return np.interp(x_new, bx, by[first])


def score(Hn, W, recs, star_train, label, rng, mode, save_npz=None, unit="model", soft=None, decoder_1d=False, decoder_err=False, scale="asinh"):
    """Fit the latent decoder on the tokens of the ``star_train`` stars and score every row on the others.

    ``unit="mag"`` with ``soft`` (a run with the asinh scaling): every row is scored in magnitudes with the real
    errors. The decoder is still fitted in the model's unit and its output is taken back to magnitudes; the
    window mean and the Fourier fits are made on the magnitudes. Without it the unit is the model's own: for
    the asinh scaling the window mean, the fits and every large miss then differ from those of a run with the
    standard scaling (for that scaling the two units give the same z, so ``unit`` changes nothing there).
    ``decoder_1d``: for a target one number wide, two more rows with :func:`decode_1d` as the decoder.
    ``decoder_err``: two more rows whose decoder is also given the error bar of the hidden point (its log, in
    the model's unit). The target is made from the point's value and its error; when it mixes the two, the
    value can only be read back by a decoder that knows the error. The error bar of a point is known without
    its value (the instrument and the star's mean brightness set it)."""
    from sklearn.neural_network import MLPRegressor
    from sklearn.preprocessing import StandardScaler
    K = mode.harmonics
    star, win, t, dt, m, sig = (Hn[k] for k in ("star", "win", "t", "dt", "m", "sig"))
    m_model = m  # the decoder is fitted on the values the model was given
    log_sig = np.log(np.clip(np.asarray(sig, dtype=np.float64), 1e-6, None))[:, None]  # in the model's unit
    in_mag = unit == "mag" and soft is not None
    back = (lambda v: mag_units(v, 0.0, soft, scale)[0]) if in_mag else (lambda v: v)
    if in_mag:
        m, sig = mag_units(m, sig, soft, scale)
        vis = [mag_units(mw, sw, soft, scale) for mw, sw in zip(W["m"], W["sig"])]
        W = dict(W, m=[a for a, _ in vis], sig=[b for _, b in vis])
    tr = star_train[star]
    te = ~tr
    print(f"[{label}] {int(te.sum())} {'hidden in-window' if mode.gap else 'forecast'} tokens on {len(np.unique(star[te]))} test stars ({int(tr.sum())} for the decoder), "
          f"{'distance to nearest visible' if mode.gap else 'gap'} median {np.median(dt[te]):.2f} d", flush=True)
    sub = rng.permutation(np.flatnonzero(tr))[:60000]
    sc = StandardScaler().fit(Hn["target"][sub])
    mlp = MLPRegressor(hidden_layer_sizes=(256, 256), max_iter=80, early_stopping=True, random_state=0).fit(sc.transform(Hn["target"][sub]), m_model[sub])
    idx = np.flatnonzero(te)
    rows = {"recon head": back(Hn["recon"][idx])} if np.isfinite(Hn["recon"][idx]).any() else {}
    rows.update({"predicted latent [mlp]": back(mlp.predict(sc.transform(Hn["pred"][idx]))),
            "target latent [mlp] (ceiling)": back(mlp.predict(sc.transform(Hn["target"][idx]))),
            "window mean": np.array([W["m"][w].mean() for w in win[idx]])})
    if decoder_err:
        # With the asinh scaling the error in the model's unit is err / (soft * sqrt(1 + x^2)), x the hidden value over
        # soft: it holds the size of the hidden value (not its sign). Alone that gives little, but next to a latent that
        # knows the sign it gives the value away. So with unit="mag" the same rows are also made with the error in
        # magnitudes, which says nothing of the hidden value: those are the rows to quote.
        kinds = [("error bar", log_sig)]
        if in_mag:
            kinds.append(("error bar in mag", np.log(np.clip(sig, 1e-6, None))[:, None]))
        for kind, ls in kinds:
            sc_e = StandardScaler().fit(np.c_[Hn["target"][sub], ls[sub]])
            mlp_e = MLPRegressor(hidden_layer_sizes=(256, 256), max_iter=80, early_stopping=True, random_state=0).fit(
                sc_e.transform(np.c_[Hn["target"][sub], ls[sub]]), m_model[sub])
            rows[f"predicted latent [mlp + {kind}]"] = back(mlp_e.predict(sc_e.transform(np.c_[Hn["pred"][idx], ls[idx]])))
            rows[f"target latent [mlp + {kind}] (ceiling)"] = back(mlp_e.predict(sc_e.transform(np.c_[Hn["target"][idx], ls[idx]])))
            sc_a = StandardScaler(with_mean=kind != "error bar", with_std=kind != "error bar").fit(ls[sub])  # the first kind as it was
            rows[f"{kind} alone [mlp]"] = back(MLPRegressor(hidden_layer_sizes=(64, 64), max_iter=40, early_stopping=True, random_state=0)
                                               .fit(sc_a.transform(ls[sub]), m_model[sub]).predict(sc_a.transform(ls[idx])))
    if decoder_1d and Hn["target"].shape[1] == 1:
        fit = np.flatnonzero(tr)
        rows["predicted latent [1-d]"] = back(decode_1d(Hn["target"][fit, 0], m_model[fit], Hn["pred"][idx, 0]))
        rows["target latent [1-d] (ceiling)"] = back(decode_1d(Hn["target"][fit, 0], m_model[fit], Hn["target"][idx, 0]))
    four, four_c = np.empty(len(idx)), np.empty(len(idx))
    near, noise = np.empty(len(idx)), np.empty(len(idx))  # band mode: the raw visible point nearest in time; the visible noise
    wi = win[idx]
    for w in np.unique(wi):  # one fit per window, evaluated at all its scored tokens
        sel = np.flatnonzero(wi == w)
        tw, mw, sw = W["t"][w], W["m"][w], W["sig"][w]
        fw = W["f"][w]
        p = recs[star[idx[sel[0]]]].period
        fc = 1.0 / p if p and np.isfinite(p) and p > 0 else fw
        tq = t[idx[sel]]
        four[sel] = fourier_forecast(tw, mw, sw, fw, tq, K) if np.isfinite(fw) else mw.mean()
        four_c[sel] = fourier_forecast(tw, mw, sw, fc, tq, K) if np.isfinite(fc) else mw.mean()
        if mode.bands:
            near[sel] = mw[np.abs(tq[:, None] - tw[None, :]).argmin(1)]
            noise[sel] = np.median(sw) / max(float(np.std(mw)), 1e-6)
    rows[f"Fourier fit ({K} harmonics, f of the window)"] = four
    rows[f"Fourier fit ({K} harmonics, catalogue f)"] = four_c
    if mode.bands:  # what the visible survey measured itself, taken as the answer: the raw point nearest in time
        rows["nearest visible point (raw)"] = near
    yj, sj, dtj = m[idx], sig[idx], dt[idx]
    out = {"unit": "magnitudes" if in_mag else "the model's own"}
    zb = (rows["window mean"] - yj) / sj
    mae_b = float(np.mean(np.abs(rows["window mean"] - yj)))
    for name, yhat in rows.items():
        z = (yhat - yj) / sj
        out[name] = dict(all=zstats(z), **{f"dt {lo:g}-{hi:g} d": zstats(z[(dtj >= lo) & (dtj < hi)]) for lo, hi in mode.dt_bins})
        out[name]["all"].update(explained(z, zb), mae_ratio=float(np.mean(np.abs(yhat - yj))) / max(mae_b, 1e-12))
        for lo, hi in mode.dt_bins:
            sel = (dtj >= lo) & (dtj < hi)
            out[name][f"dt {lo:g}-{hi:g} d"].update(explained(z[sel], zb[sel]))
        r = out[name]["all"]
        print(f"[{label}] {name:44s} explained {r['explained']:+.3f}  mae ratio {r['mae_ratio']:.3f}  median|z| {r['median_abs_z']:.2f}  |z|<1 {r['within_1']:.3f}  |z|<2 {r['within_2']:.3f}  mean z {r['mean_z']:+.2f} | |z|<2 by gap "
              + "  ".join(f"{k} {v['within_2']:.3f}" for k, v in out[name].items() if k != "all"), flush=True)
    v_t = float(np.mean(np.var(Hn["target"][idx], 0)))
    out["latent_err_over_var"] = float(np.mean((Hn["pred"][idx] - Hn["target"][idx]) ** 2) / v_t)
    cls = np.array([str(recs[o].meta.get("class_str", recs[o].label)) for o in star[idx]])
    out["by_class"] = {}
    MAIN = [r for r in ("recon head", "predicted latent [mlp]") if r in rows]
    for name in MAIN + [f"Fourier fit ({K} harmonics, f of the window)"]:
        az = np.abs((rows[name] - yj) / sj)
        out["by_class"][name] = {c: dict(n=int((cls == c).sum()), within_2=float(np.mean(az[cls == c] < 2)))
                                 for c in sorted(set(cls), key=lambda c: -(cls == c).sum())}
    print(f"[{label}] latent error / target variance {out['latent_err_over_var']:.3f} | within 2 sigma by class, {MAIN[0]}: "
          + ", ".join(f"{c} {v['within_2']:.2f}" for c, v in list(out["by_class"][MAIN[0]].items())[:8]), flush=True)
    out["by_density"] = {}
    groups = [("context tokens", Hn["nctx"][idx]), (mode.local, Hn["n30"][idx])]
    shown = MAIN + [f"Fourier fit ({K} harmonics, f of the window)"]
    if mode.bands:  # how noisy the visible survey is for this star: its median error over the spread of its points
        groups.append(("noise of the visible points (median error / spread)", noise))
        shown = shown + [f"Fourier fit ({K} harmonics, catalogue f)", "nearest visible point (raw)", "window mean"]
    for key, v in groups:
        qb = np.clip(np.searchsorted(np.quantile(v, [0.2, 0.4, 0.6, 0.8]), v, side="right"), 0, 4)
        out["by_density"][key] = {}
        for name in shown:
            zz = (rows[name] - yj) / sj
            az = np.abs(zz)
            out["by_density"][key][name] = {f"quintile {b + 1}": dict(n=int((qb == b).sum()), median=float(np.median(v[qb == b])),
                                                                     within_2=float(np.mean(az[qb == b] < 2)),
                                                                     explained=explained(zz[qb == b], zb[qb == b])["explained"]) for b in range(5)}
        print(f"[{label}] within 2 sigma by quintile of {key} (medians "
              + ", ".join(f"{x['median']:.2g}" for x in out["by_density"][key][MAIN[0]].values()) + "): "
              + " | ".join(f"{nm[:22]} " + " ".join(f"{x['within_2']:.2f}" for x in d.values()) for nm, d in out["by_density"][key].items()), flush=True)
    out["n"], out["gap_median_days"] = int(len(idx)), float(np.median(dtj))
    if save_npz:
        path = save_npz.replace(".npz", f"_{label}.npz")
        np.savez(path, dt=dtj, m_j=yj, sig_j=sj, row_names=np.array(list(rows)), yhat=np.stack([rows[k] for k in rows]), cls=cls, nctx=Hn["nctx"][idx], n30=Hn["n30"][idx], star=star[idx], win=wi)
        print("saved", path, flush=True)
    return out


def band_records(data, splits, mode, spec, min_points):
    """Band mode: every record cut to the visible and the hidden bands (the scaling is not done again). A star
    is kept when it has at least ``min_points`` visible points and one hidden point. Returns ``{split: records}``."""
    hide = band_ids(mode.hide_bands)
    see = band_ids(mode.see_bands) if mode.see_bands else None
    share = mode.hide_share
    if see is not None and set(see) & set(hide) and share is None:
        raise SystemExit("a band cannot be both hidden and visible (unless --hide-share hides only a part of it)")
    out = {}
    for s in splits:
        kept = []
        for r in data[s]:
            ids = sorted(set(hide) | (set(see) if see is not None else set(int(b) for b in r.bands)))
            cut = subset_points(r, ids)
            n_hide = int(np.isin(cut.band, hide).sum())
            if share is not None:  # only a share of the band is hidden; two points at least, one to hide and one to see
                n_hide = int(round(n_hide * share)) if n_hide >= 2 else 0
            if n_hide >= 1 and cut.n - n_hide >= min_points:
                kept.append(cut)
        shown = sorted({int(b) for r in kept[:500] for b in r.bands} - set(hide))
        coords = band_coordinates(spec, hide + shown)
        if share is None and len(shown) and (coords[: len(hide), None] - coords[None, len(hide):]).abs().min() < 1e-4:
            raise SystemExit("a hidden band has the same wavelength as a visible band: the two cannot be told apart")
        print(f"{s}: {len(kept)} of {len(data[s])} stars have at least {min_points} visible points and a hidden point "
              f"(hidden {list(mode.hide_bands)}, visible {[PC_BANDS[i] for i in shown]})", flush=True)
        out[s] = kept
    return out


def pick_stars(data, split, fit_split, n_stars, n_fit, rng):
    """The stars of one run, in a seeded random order: only stars with at least 64 points.

    Without ``fit_split``: ``n_stars`` stars of ``split`` (0 = all); a random 70 % fit the decoder and the
    rest are scored. With ``fit_split``: ``n_fit`` stars of that split fit the decoder and come first in
    the list, then the ``n_stars`` stars of ``split``, all scored. Returns ``(recs, star_train)``."""
    recs = [r for r in data[split] if r.n >= 64]
    rng.shuffle(recs)
    recs = recs[:n_stars] if n_stars > 0 else recs
    if fit_split is None:
        return recs, rng.random(len(recs)) < 0.7
    fit = [r for r in data[fit_split] if r.n >= 64]
    rng.shuffle(fit)
    fit = fit[:n_fit]
    recs = fit + recs
    return recs, np.r_[np.ones(len(fit), bool), np.zeros(len(recs) - len(fit), bool)]


def run(ckpt, mode, data=ZTFXPC, split="validation", fit_split=None, n_fit=1000, n_stars=600, stride=0.25, seed=0, save_npz=None, dev=None, window=None,
        unit="model", decoder_1d=False, decoder_err=False, whole_star_median=False):
    """One checkpoint, one mode. Returns ``(label, scores)``, or None when the checkpoint is not a JEPA.
    ``window``: a window length in days in place of the checkpoint's (for a run trained on several lengths)."""
    dev = dev or eval_device()
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)  # the masks draw from torch's random state: the same seed gives the same masks, for every model
    enc, meta = load_encoder(ckpt, dev)
    model = enc.model
    if not hasattr(model, "context"):
        print(f"{ckpt}: not a JEPA, skipped", flush=True)
        return None
    model.eval()
    cfg, spec = meta.cfg, meta.spec
    if window:
        cfg = replace(cfg, window=float(window), windows=None)
    dargs = data_args_from(meta.args)
    dargs.data = data
    splits = (split,) if fit_split is None else tuple(dict.fromkeys((split, fit_split)))
    loaded = load_data(dargs, splits=splits)
    if mode.bands:
        loaded = band_records(loaded, splits, mode, spec, cfg.min_tokens)
    recs, star_train = pick_stars(loaded, split, fit_split, n_stars, n_fit, rng)
    print(f"{split}: {int((~star_train).sum())} stars scored; decoder on {int(star_train.sum())} stars of {fit_split or split}", flush=True)
    ds = window_dataset(split, recs, cfg, stride)
    t0 = time.time()
    nk = norm_kwargs(dargs)
    tail_mode = not (mode.bands or mode.pgap or mode.gap)
    Hn, W = collect(model, ds, spec, cfg.window, recs, mode, dev, scaling=nk if tail_mode and not whole_star_median else None)
    label = run_name(ckpt) + mode.suffix + (f"_w{int(window)}" if window else "")
    res = score(Hn, W, recs, star_train, label, rng, mode, save_npz, unit=unit, soft=nk.get("soft") if nk.get("scale") in ("asinh", "center") else None, decoder_1d=decoder_1d, decoder_err=decoder_err,
                scale=nk.get("scale", "asinh"))
    res["seconds"] = round(time.time() - t0)
    if tail_mode:  # which zero point the values had: see recentre_on_visible
        res["zero_point"] = "whole light curve" if whole_star_median else "the star's points before the hidden tail"
    return label, res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--data", default=ZTFXPC)
    ap.add_argument("--n-stars", type=int, default=600, help="stars scored (0 = all of the split)")
    ap.add_argument("--split", default="validation", help="the split scored")
    ap.add_argument("--fit-split", default=None, help="fit the latent decoder on this split's stars (all of --split is scored); "
                    "default: 70 %% of --split's stars fit it, 30 %% are scored")
    ap.add_argument("--n-fit", type=int, default=1000, help="--fit-split: stars for the decoder")
    ap.add_argument("--stride", type=float, default=0.25, help="window advance, share of the window (1 = no overlap)")
    ap.add_argument("--tail", type=float, default=10.0, help="days hidden at the end of every window")
    ap.add_argument("--dt", type=float, nargs=2, default=(0.5, 10.0))
    ap.add_argument("--min-context", type=int, default=16)
    ap.add_argument("--harmonics", type=int, default=4)
    ap.add_argument("--gap-share", type=float, default=None, help="gap mode: hide this share of real tokens at random")
    ap.add_argument("--phase-gap", type=float, default=None, help="phase-gap mode: hide a band this many cycles wide (catalogue period)")
    ap.add_argument("--hide-bands", nargs="+", default=None, help="band mode: hide and score every token of these bands (e.g. g_ASASSN)")
    ap.add_argument("--see-bands", nargs="+", default=None, help="band mode: the visible bands (default: every other band of the data)")
    ap.add_argument("--hide-share", type=float, default=None, help="band mode: hide only this share of the points of --hide-bands; "
                    "the rest of them stays visible (same band hidden and visible: the same-band reference)")
    ap.add_argument("--window", type=float, nargs="+", default=[0.0], help="window lengths in days, one result each (0 = the checkpoint's)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--whole-star-median", action="store_true",
                    help="tail mode: keep the data loader's zero point (each band's median over the WHOLE light curve, hidden tail included), "
                    "as before 2027-01-02. Default: each band's median over the star's points BEFORE the hidden tail, so nothing of the tail or later leaks in")
    ap.add_argument("--unit", choices=("model", "mag"), default="model", help="mag: a run with the asinh scaling is scored in magnitudes "
                    "with the real errors, so it compares with a run with the standard scaling (for that scaling nothing changes)")
    ap.add_argument("--decoder-1d", action="store_true", help="for a target one number wide: two more rows with a decoder "
                    "that is a table of the target (no network), for the predicted latent and for the ceiling")
    ap.add_argument("--decoder-err", action="store_true", help="three more rows: the decoder is also given the error bar of the hidden "
                    "point (for the predicted latent and for the ceiling), and the error bar alone as a reference")
    ap.add_argument("--out", default=None)
    ap.add_argument("--save-npz", default=None)
    a = ap.parse_args(argv)
    mode = Mode(a.tail, tuple(a.dt), a.gap_share, a.phase_gap, a.min_context, a.harmonics,
                tuple(a.hide_bands) if a.hide_bands else None, tuple(a.see_bands) if a.see_bands else None, a.hide_share)
    results = {}
    for ck in a.ckpts:
        for w in a.window:
            r = run(ck, mode, a.data, a.split, a.fit_split, a.n_fit, a.n_stars, a.stride, a.seed, a.save_npz, window=w or None, unit=a.unit, decoder_1d=a.decoder_1d, decoder_err=a.decoder_err,
                    whole_star_median=a.whole_star_median)
            if r is not None:
                results[r[0]] = r[1]
    if a.out:
        write_json(a.out, results)
        print("wrote", a.out)
    return results


if __name__ == "__main__":
    main()
