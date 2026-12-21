"""Token-level JEPA: predict the latents of hidden tokens, not their values.

The context encoder (the same encoder as the masked autoencoder, spectral
layer included) sees the visible tokens of a window. An exponential moving
average (EMA) copy of it, the target encoder, sees the whole window; its
token outputs at the hidden positions, layer-normalised, are the targets.
The predictor is the autoencoder's light decoder with a mask token per
hidden position and a head that outputs the encoder width instead of a
brightness. Loss: smooth L1 (or MSE) between predicted and target latents
over the real hidden tokens. No reconstruction, no catalogue, no
Gaussianisation term: the EMA target, the stop-gradient and the asymmetric
predictor are what keeps the latents from collapsing (I-JEPA recipe).

Why token level: a next-window latent is predictable from anything constant
per star, so the encoder keeps the cheapest constant and drops the period;
a hidden point's latent depends on its brightness at that time, and with
hidden stretches of many days the predictor can only get it right by
knowing where the star is in its cycle.

No-EMA form (``no_ema``, LeJEPA): one encoder for both sides, gradients through the targets, and SIGReg on
the projected token latents keeps them from collapsing. Training then uses :func:`forward_views`:
2 global and 4 local views of a window, each with point and band dropout; the target of an observation is the
mean of the global views' projected latents of it; the predictor predicts it from every view.
With ``star_proj`` the model also has the star-level head of :mod:`experiments.star` (training only).
Options of :func:`forward_views` for the ``enc_le2`` recipe: dense global views (``keep_glob``), only the
local views predict (``predict="local"``), thin views that feed only the star-level term (``n_thin``),
and the CLS output as the star vector (``star_pool="cls"``).

Tied target (``target_tied``, off by default; the ``enc_lt1`` recipe): the target of a point is a small
network ``tied`` on the point's own value row (magnitude, error) and on nothing else. No encoder output is
in the target, so "one code per star" cannot make the prediction loss small. SIGReg is on these targets.
The prediction loss counts only the points that the predicting view did not keep.
``target_input`` says what the target network reads: ``"values"`` (the default) is the whole value row,
``"mag"`` is only channel 0, the magnitude. The error of a star's points is almost one number per star.
A target that reads it can be one code per star again. With ``"mag"`` it cannot read it.

The checkpoint has ``kind == "jepa"``; :func:`experiments.checkpoint.load_mae`
rebuilds it and every loader and probe treats it like ``mae.pt``. By default
the TARGET encoder is the one used downstream (``use_target``), as in
I-JEPA; ``encode`` / ``backbone`` follow that choice.
"""

from __future__ import annotations

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.model import MAEOutput, RoMAEForPreTraining, attention_mask, gen_mask, spectral_frequency
from src.spectral import spectral_aux_loss

from experiments.star import SlicedEppsPulley, cls_views, pool_views, star_loss, star_mlp
from experiments.views import make_views, pack, take


def sigreg(z: torch.Tensor, num_slices: int = 64, t_max: float = 3.0, n_t: int = 17, max_n: int = 2048) -> torch.Tensor:
    """LeJEPA's SIGReg: the sliced Epps-Pulley statistic of ``z [n, d]``
    against N(0, I) (from the test bed, unchanged)."""
    if z.shape[0] > max_n:
        z = z[torch.randperm(z.shape[0], device=z.device)[:max_n]]
    n, d = z.shape
    A = torch.randn(d, num_slices, device=z.device, dtype=z.dtype)
    # A direction of length 0 would be 0 / 0 = NaN. With d = 1 this happens: a float32 normal draw is
    # exactly 0 about once in 10 million, and a call draws num_slices of them (1024: about one call in
    # 11,000). One NaN direction makes the loss NaN. It ended every run with jepa_proj = 1 (enc_lm*,
    # enc_ln*). Such a direction is replaced by the unit vector along the diagonal; the others are unchanged.
    norm = A.norm(dim=0, keepdim=True)
    A = torch.where(norm > 0, A / norm.clamp_min(torch.finfo(A.dtype).tiny), torch.full_like(A, d ** -0.5))
    p = z @ A
    tt = torch.linspace(0, t_max, n_t, device=z.device, dtype=z.dtype)
    x = p[..., None] * tt
    re, im = x.cos().mean(0), x.sin().mean(0)
    target = torch.exp(-0.5 * tt ** 2)
    err = (re - target) ** 2 + im ** 2
    w = torch.exp(-0.5 * tt ** 2)
    return torch.trapezoid(err * w, tt, dim=-1).mean() * 10


def sigreg_windows(z: torch.Tensor, pad: torch.Tensor, num_slices: int = 64, t_max: float = 3.0, n_t: int = 17,
                   min_points: int = 8, chunk: int = 64, official: bool = False):
    """SIGReg inside every window: the statistic of :func:`sigreg` over the real points of ONE window
    (``z [b, n, d]``, ``pad [b, n]`` True at padding), then the mean over the windows.

    :func:`sigreg` pools the points of all windows of a batch, so it only asks for the right spread across
    the batch. Differences between stars alone can give that. Here every window must have the spread by
    itself, so what is the same for all points of a window (which star it is) cannot carry any of it.
    A window is one star's row of the batch. Windows with fewer than ``min_points`` real points are left out.
    The directions are the same for every window of a call. With ``d = 1`` every direction is +1 or -1 and
    gives the same value, so one direction is used. The scale (x 10) is that of :func:`sigreg`.

    ``official=True`` returns ``(loss, value)``: ``value`` (a float, no gradient) is the same statistic in the
    units of the official LeJEPA code (:func:`official_units`), the mean over the windows. No new random draw."""
    b, n, d = z.shape
    real = (~pad).to(z.dtype)
    cnt = real.sum(1)
    use = cnt >= min_points
    if not use.any():
        return (z.sum() * 0.0, 0.0) if official else z.sum() * 0.0
    if d == 1:
        A = torch.ones(1, 1, device=z.device, dtype=z.dtype)
    else:
        A = torch.randn(d, num_slices, device=z.device, dtype=z.dtype)
        norm = A.norm(dim=0, keepdim=True)
        A = torch.where(norm > 0, A / norm.clamp_min(torch.finfo(A.dtype).tiny), torch.full_like(A, d ** -0.5))
    tt = torch.linspace(0, t_max, n_t, device=z.device, dtype=z.dtype)
    target = w = torch.exp(-0.5 * tt ** 2)
    denom = cnt.clamp(min=1)[:, None, None]
    total = z.new_zeros(b)
    for a in range(0, A.shape[1], chunk):
        x = (z @ A[:, a : a + chunk])[..., None] * tt  # [b, n, S, n_t]
        m = real[:, :, None, None]
        re, im = (x.cos() * m).sum(1) / denom, (x.sin() * m).sum(1) / denom  # [b, S, n_t]
        total = total + torch.trapezoid(((re - target) ** 2 + im ** 2) * w, tt, dim=-1).sum(-1)
    per_window = total / A.shape[1] * 10
    loss = (per_window * use).sum() / use.sum()
    if not official:
        return loss
    with torch.no_grad():
        return loss, float((official_units(per_window, cnt) * use).sum() / use.sum())


def official_units(value, n):
    """A SIGReg value of this file in the units of the official LeJEPA code (rbalestr-lab/lejepa,
    ``EppsPulley.forward``), for ``n`` points. That code returns ``N x integral`` with the integral over
    both signs of t (twice the one over t >= 0); this file returns ``10 x`` the integral over t >= 0. So the
    official value is ``value x n / 5``. It does not go to 0 for Gaussian points: a finite sample leaves a
    floor of the order of 1, which is why the official value "should stay close to 1" after training."""
    return value * n / 5.0


def read_within(x: torch.Tensor, y: torch.Tensor, pad: torch.Tensor) -> float:
    """R^2 of the least-squares straight-line read of ``y [b, n]`` from ``x [b, n, d]`` over the real points
    (``pad`` True at padding), after the mean of every window is taken off ``x`` and ``y``. So it says what
    ``x`` holds about ``y`` INSIDE a window; what differs between windows cannot help. Fitted and scored on
    the same points (a number to watch, not a test). 0 when ``y`` does not vary inside the windows."""
    x, y = x.detach().double(), y.detach().double()
    real = (~pad).double()
    cnt = real.sum(1, keepdim=True).clamp(min=1)
    x = (x - (x * real[..., None]).sum(1, keepdim=True) / cnt[..., None])[~pad]
    y = (y - (y * real).sum(1, keepdim=True) / cnt)[~pad]
    tot = float((y * y).sum())
    if tot <= 0 or x.shape[0] <= x.shape[1]:
        return 0.0
    coef = torch.linalg.solve(x.T @ x + 1e-8 * torch.eye(x.shape[1], dtype=x.dtype, device=x.device), x.T @ y)
    return 1.0 - float(((y - x @ coef) ** 2).sum()) / tot


def within_share(x: torch.Tensor, pad: torch.Tensor) -> float:
    """Share of the variance of ``x [b, n, d]`` that is inside a window, over the real points (``pad [b, n]``
    is True at padding). It is 1 - variance of the per-window means / total variance, summed over the
    dimensions, each window weighted by its number of points. 0: one code per window. 1: every window has
    the same mean. 0 when there is no variance at all."""
    x = x.detach().double()
    real = (~pad).double()[..., None]
    n = real.sum()
    if n < 1:
        return 0.0
    mean = (x * real).sum((0, 1)) / n
    total = (((x - mean) ** 2) * real).sum()
    win = (x * real).sum(1, keepdim=True) / real.sum(1, keepdim=True).clamp(min=1)
    inside = (((x - win) ** 2) * real).sum()
    return float(inside / total) if float(total) > 0 else 0.0


class TokenJEPA(nn.Module):
    def __init__(
        self,
        decoder,
        mask_ratio: float,
        encoder: dict,
        n_channels: int,
        n_axes: int = 2,
        rope="axial",
        use_cls: bool = True,
        abs_timescales=None,
        spectral: dict | None = None,
        mix: dict | None = None,
        target_channels: int | None = None,
        ema: float = 0.996,
        ema_end: float = 1.0,
        loss: str = "smoothl1",
        use_target: bool = True,
        recon_weight: float = 0.0,
        clean_target: bool = False,
        proj_dim: int = 0,
        proj_hidden: int = 256,
        attn_pool: int = 0,
        phase_rope: int = 0,
        phase_freq: str = "local",
        no_ema: bool = False,
        sig_slices: int = 1024,
        star_proj=(),
        star_slices: int = 1024,
        star_pool: str = "mean",
        target_tied: bool = False,
        target_input: str = "values",
        target_norm: bool = False,
        target_err: str = "log",
        sig_group: str = "batch",
        pred_hidden: bool = False,
        target_alone: bool = False,
        target_stop: bool = False,
        target_chunk: bool = False,
        pred_norm: str = "none",
        pred_cond: str = "none",
        target_eps: float = 1e-8,
    ):
        super().__init__()
        d = encoder["d_model"] if isinstance(encoder, dict) else encoder.d_model
        if target_channels is not None and target_channels != d:
            raise ValueError(f"the JEPA head outputs the encoder width {d}, not {target_channels}")
        self.context = RoMAEForPreTraining(decoder=decoder, mask_ratio=mask_ratio, target_channels=d, encoder=encoder, n_channels=n_channels,
                                           n_axes=n_axes, rope=rope, use_cls=use_cls, abs_timescales=abs_timescales, spectral=spectral,
                                           attn_pool=attn_pool, phase_rope=phase_rope, phase_freq=phase_freq, **({"mix": mix} if mix else {}))  # fmt: skip
        # the predictor's rotary encoding gets the phase at the context encoder's own frequency as one more axis
        # (0 = off); the spectral layer's estimate, never the catalogue period
        self.phase_rope, self.phase_freq = int(phase_rope), str(phase_freq)
        self.no_ema, self.sig_slices = bool(no_ema), int(sig_slices)
        self.target = copy.deepcopy(self.context)  # unused (never updated) when no_ema
        self.target.requires_grad_(False)
        self.ema, self.ema_end, self.loss_kind, self.use_target = float(ema), float(ema_end), str(loss), bool(use_target) and not self.no_ema
        self.recon_weight = float(recon_weight)
        # clean_target (a denoising form) and attn_pool are options of older code. The arguments stay because
        # checkpoints store them; the JEPA forward no longer reads clean_target (its code is in legacy/).
        self.clean_target = bool(clean_target)
        # the alignment loss in a low-dimensional projection (BYOL / LeJEPA form): the encoder keeps what the
        # loss does not need, the projection discards it; the probes read the pre-projection latent
        self.proj_dim, self.proj_hidden = int(proj_dim), int(proj_hidden)
        if self.proj_dim > 0:
            self.proj = nn.Sequential(nn.Linear(d, proj_hidden), nn.GELU(), nn.Linear(proj_hidden, self.proj_dim))
            self.proj_target = copy.deepcopy(self.proj)
            self.proj_target.requires_grad_(False)
        else:
            self.proj = self.proj_target = None
        # the hybrid loss: a second head on the predictor's outputs reconstructs the hidden brightness, weighted by recon_weight
        self.recon_head = nn.Linear(self.context.dec_cfg.d_model, 1) if self.recon_weight > 0 else None
        self.last_stats: dict = {}
        # the star-level LeJEPA term (experiments.star): a projector on the star vector of a view, and its
        # SIGReg with a step counter. Training only. Off (no module, no state-dict name) when star_proj is empty.
        # Built last, so the weights above start the same with and without it.
        # star_pool: the star vector is the mean token latent of the view ("mean") or its CLS output ("cls").
        self.star_dims, self.star_slices = tuple(int(x) for x in star_proj or ()), int(star_slices)
        self.star_pool = str(star_pool)
        if self.star_pool not in ("mean", "cls"):
            raise ValueError(f"star_pool must be 'mean' or 'cls', got {star_pool!r}")
        if self.star_pool == "cls" and not self.star_dims:
            raise ValueError("star_pool='cls' needs the star-level head (star_proj)")
        if self.star_pool == "cls" and not use_cls:
            raise ValueError("star_pool='cls' needs the encoder's CLS token (use_cls=True)")
        if self.star_dims:
            self.star_proj = star_mlp([d, *self.star_dims])
            self.star_sig = SlicedEppsPulley(self.star_slices)
        else:
            self.star_proj = self.star_sig = None
        # the tied target (no-EMA form only): the target of a point is ``tied`` of the point's own value row
        # (magnitude, error). It reads no position, no time, no band and no other point. Off (no module, no
        # state-dict name) by default. Built after everything else, so the weights above start the same.
        self.target_tied = bool(target_tied)
        if self.target_tied and not (self.no_ema and self.proj_dim > 0):
            raise ValueError("target_tied needs the no-EMA form (no_ema=True) and a projection (proj_dim > 0)")
        # target_input: what ``tied`` reads. "values": the whole value row. "mag": only channel 0, the magnitude,
        # so the error channel (almost constant inside a star) cannot be in the target.
        self.target_input = str(target_input)
        # "embed": no target network at all. The target of a point is the model's own input layer (the value
        # projection) on the point's magnitude, with every other channel at 0 and no time and no band, and then
        # the same projection head as the prediction (``proj``). The form of LeNEPA: the model predicts its own
        # input token. ``tied`` is not built.
        self.target_input = str(target_input)
        if self.target_input not in ("values", "mag", "embed"):
            raise ValueError(f"target_input must be 'values', 'mag' or 'embed', got {target_input!r}")
        if self.target_input != "values" and not self.target_tied:
            raise ValueError("target_input='mag' or 'embed' needs the tied target (target_tied=True)")
        tied_in = 1 if self.target_input == "mag" else int(n_channels)
        self.tied = nn.Sequential(nn.Linear(tied_in, proj_hidden), nn.GELU(), nn.Linear(proj_hidden, proj_hidden), nn.GELU(),
                                  nn.Linear(proj_hidden, self.proj_dim)) if self.target_tied and self.target_input != "embed" else None  # fmt: skip
        # target_norm: the output of ``tied`` is standardised (mean 0, std 1 per dimension) with the statistics
        # of the real points of the batch, as in batch norm without weights. Running statistics serve outside
        # training. So the prediction loss cannot shrink the targets to one point. SIGReg alone did not stop
        # that: its gradient vanishes when the spread is near 0 (runs enc_lm1, enc_lms1, enc_lm2).
        self.target_norm = bool(target_norm)
        # target_eps: the constant added to the batch variance before the division. With 1e-8 (every run up to
        # enc_ln4pa_union) the standardisation is not exact while the raw targets are that small, which they are at
        # the start of training: the prediction loss can then shrink the targets, and the gradient is large
        # (clipped, so the predictor gets almost nothing). Every run dipped there in its first 600 steps (target
        # spread 0.72 to 0.99); enc_ln4pa_union did not come back and ended with constant targets (raw variance
        # 5e-18, pred_r2 never above 0). A value far below the raw variance (1e-30) makes the result spread 1
        # from the first step; the division is then done in float64.
        self.target_eps = float(target_eps)
        if not self.target_eps > 0:
            raise ValueError(f"target_eps must be positive, got {target_eps!r}")
        if self.target_norm and not (self.target_tied or target_alone):
            raise ValueError("target_norm needs the tied target or the lone-point target (target_tied or target_alone)")
        # target_err (encoder targets only, so not with target_tied): "zero" = the targets come from one more
        # encoder pass over the global views in which the error channel is 0. The views that predict, the
        # spectral layer's loss and every evaluation keep the error. The target then cannot hold the error.
        self.target_err = str(target_err)
        if self.target_err not in ("log", "zero"):
            raise ValueError(f"target_err must be 'log' or 'zero', got {target_err!r}")
        if self.target_err == "zero" and (self.target_tied or not self.no_ema):
            raise ValueError("target_err='zero' needs the no-EMA form with encoder targets (no_ema=True, target_tied=False)")
        # sig_group (no-EMA form): what SIGReg compares. "batch": the targets of all real points of the batch,
        # pooled (the first form). "window": the targets of one window (one star's row), each window by itself
        # (:func:`sigreg_windows`). The standardising of target_norm stays over the batch (it needs running
        # statistics for the evaluation); SIGReg then pulls every window to mean 0 and spread 1 by itself.
        self.sig_group = str(sig_group)
        if self.sig_group not in ("batch", "window"):
            raise ValueError(f"sig_group must be 'batch' or 'window', got {sig_group!r}")
        if self.sig_group == "window" and not self.no_ema:
            raise ValueError("sig_group='window' needs the no-EMA form (no_ema=True)")
        # With encoder targets (no tied target) "window" puts SIGReg on the targets of the points of one
        # window, each window by itself, and on nothing else. One code per star then fails in every window.
        # pred_hidden (encoder targets): the prediction loss counts a (view, point) pair only when the
        # predicting view did not keep the point. The tied target always does this.
        self.pred_hidden = bool(pred_hidden)
        if self.pred_hidden and (self.target_tied or not self.no_ema):
            raise ValueError("pred_hidden needs the no-EMA form with encoder targets (the tied target already counts hidden points only)")
        # target_alone (encoder targets): the target of a point is the encoder's output on that point ALONE: one
        # pass in which every point is its own sequence, with its time set to the window's start and its error
        # at 0. A point by itself cannot know when it was taken, so the target cannot hold the time (which the
        # predictor is told, and which enc_le3 filled its targets with). It holds the brightness and the band.
        self.target_alone = bool(target_alone)
        if self.target_alone and (self.target_tied or not self.no_ema or self.proj_dim <= 0 or self.target_err != "log"):
            raise ValueError("target_alone needs the no-EMA form with encoder targets, a projection, and target_err='log'")
        # target_stop (encoder targets): the prediction loss sends no gradient into the target. The loss can then
        # not reshape the target into what the predictor is told (the time in enc_le3, the band in enc_le4).
        # SIGReg still reads the targets with their gradient, so it still keeps their spread. No EMA copy.
        self.target_stop = bool(target_stop)
        # With the tied target too (2026-12-19): the prediction loss reads the tied targets without their gradient,
        # so it cannot bend the map from brightness to target toward what is easy to predict (the guess for the
        # fold: rare faint points mapped onto common values). The projection head still gets the gradient of the
        # prediction side (it is applied to the predictor's output too), and SIGReg shapes the targets as before.
        if self.target_stop and not self.no_ema:
            raise ValueError("target_stop needs the no-EMA form")
        # target_chunk (tied target with target_input="embed", views_predict="local"): the hidden points OUTSIDE the
        # stretch of a local view (the chunks before and after it) get a target made with their neighbours: the
        # encoder run on those points alone (brightness only, the other value channels at 0), then the shared
        # projection head, taken at the point. The points dropped inside the stretch keep the tied target. One
        # rule: the target of a hidden group is the encoder on that group alone; a single point is the group of
        # one. The prediction loss sends no gradient into the chunk targets; SIGReg reads them with their gradient.
        self.target_chunk = bool(target_chunk)
        # the kernel mix of the input layer (``mix``, see src.model.KernelMix): the target of a hidden point is then
        # the mix over the hidden points of the view that predicts it (:meth:`mixed_target`). Only with the tied
        # target that reads the input layer; not together with the chunk targets.
        if mix and not (target_tied and target_input == "embed" and no_ema):
            raise ValueError("the kernel mix needs the no-EMA form with the tied target and target_input='embed'")
        if mix and target_chunk:
            raise ValueError("the kernel mix and target_chunk are two answers to the same question: pick one")
        self._last_stats = None  # the mean and variance the last tied_target call scaled with (training)
        if self.target_chunk and not (self.target_tied and self.target_input == "embed" and self.no_ema):
            raise ValueError("target_chunk needs the no-EMA form with the tied target and target_input='embed'")
        # pred_norm (tied target): how the prediction error of a window is scaled before the windows are averaged.
        # "none": as it is (every hidden point counts the same). "window": divided by the variance of the window's
        # own targets (all its real points), so the loss of a window is the share of that star's variation that was
        # NOT predicted, and every star counts the same whatever its amplitude. The standard input scaling did this
        # without saying so (it divides every star by its own scatter); with --norm asinh the amplitude stays in
        # the input, large stars would lead the loss, and this option gives the even count back.
        self.pred_norm = str(pred_norm)
        if self.pred_norm not in ("none", "window"):
            raise ValueError(f"pred_norm must be 'none' or 'window', got {pred_norm!r}")
        if self.pred_norm == "window" and not self.target_tied:
            raise ValueError("pred_norm='window' needs the tied target (target_tied=True)")
        if self.target_norm:
            self.register_buffer("tied_mean", torch.zeros(self.proj_dim))
            self.register_buffer("tied_var", torch.ones(self.proj_dim))
        # pred_cond: what the predictor's query tokens are told besides their position. "none": nothing (every
        # query starts as the same mask token). "mean": the mean of the view's encoder outputs, through one linear
        # layer, is added to every query token, so the predictor is told what kind of star it answers for.
        # The layer starts at zero (the model starts as without it) and is built last (the weights above start
        # the same). Off: no module, no state-dict name.
        self.pred_cond = str(pred_cond)
        if self.pred_cond not in ("none", "mean"):
            raise ValueError(f"pred_cond must be 'none' or 'mean', got {pred_cond!r}")
        if self.pred_cond == "mean":
            self.pred_cond_layer = nn.Linear(d, self.context.dec_cfg.d_model)
            nn.init.zeros_(self.pred_cond_layer.weight)
            nn.init.zeros_(self.pred_cond_layer.bias)

    # ---- what the loaders, probes and the pretraining script read
    @property
    def jepa_hparams(self) -> dict:
        return dict(ema=self.ema, ema_end=self.ema_end, loss=self.loss_kind, use_target=self.use_target, recon_weight=self.recon_weight, clean_target=self.clean_target,
                    proj_dim=self.proj_dim, proj_hidden=self.proj_hidden,
                    **({"phase_rope": self.phase_rope, "phase_freq": self.phase_freq} if self.phase_rope else {}),
                    **({"no_ema": True, "sig_slices": self.sig_slices} if self.no_ema else {}),
                    **({"star_proj": list(self.star_dims), "star_slices": self.star_slices} if self.star_dims else {}),
                    # only when it is not the default, so older code still loads the checkpoints of older recipes
                    **({"star_pool": self.star_pool} if self.star_pool != "mean" else {}),
                    **({"target_tied": True} if self.target_tied else {}),
                    **({"target_input": self.target_input} if self.target_input != "values" else {}),
                    **({"target_norm": True} if self.target_norm else {}),
                    **({"target_eps": self.target_eps} if self.target_eps != 1e-8 else {}),
                    **({"target_err": self.target_err} if self.target_err != "log" else {}),
                    **({"sig_group": self.sig_group} if self.sig_group != "batch" else {}),
                    **({"pred_hidden": True} if self.pred_hidden else {}),
                    **({"target_alone": True} if self.target_alone else {}),
                    **({"target_stop": True} if self.target_stop else {}),
                    **({"target_chunk": True} if self.target_chunk else {}),
                    **({"pred_norm": self.pred_norm} if self.pred_norm != "none" else {}),
                    **({"pred_cond": self.pred_cond} if self.pred_cond != "none" else {}))

    @property
    def hparams(self) -> dict:
        return self.context.hparams

    @property
    def cfg(self):
        return self.context.cfg

    @property
    def dec_cfg(self):
        return self.context.dec_cfg

    @property
    def mask_ratio(self):
        return self.context.mask_ratio

    @property
    def target_channels(self):
        return self.context.target_channels

    @property
    def use_cls(self):
        return self.context.use_cls

    @property
    def rope_layout(self):
        return self.context.rope_layout

    @property
    def embed_dim(self):
        return self.context.embed_dim

    @property
    def transformer(self):
        return self.context.transformer

    @property
    def projection(self):
        return self.context.projection

    @property
    def spectral(self):
        return self.context.spectral

    @property
    def attn_pool(self):
        """The downstream encoder's attention-pooling head (None without one)."""
        return self.chosen.attn_pool

    @property
    def chosen(self) -> RoMAEForPreTraining:
        return self.target if self.use_target else self.context

    def encode(self, values, positions, pad_mask=None):
        return self.chosen.encode(values, positions, pad_mask)

    def backbone(self, pool: str = "cls"):
        return self.chosen.backbone(pool)

    @classmethod
    def from_checkpoint(cls, ckpt: dict) -> "TokenJEPA":
        model = cls(**ckpt["backbone"], **ckpt["mae"], **ckpt["jepa"])
        model.load_state_dict(ckpt["state_dict"])
        return model

    #: the predictor: everything between the encoder's outputs and the predicted latent (the projection after
    #: it is shared with the targets, so it belongs to the encoder side)
    PREDICTOR_PREFIXES = ("context.encoder_to_decoder.", "context.mask_token", "context.decoder.", "context.decoder_rope.", "context.head.", "pred_cond_layer.")

    def is_predictor(self, name: str) -> bool:
        return name.startswith(self.PREDICTOR_PREFIXES)

    def freeze_encoder(self) -> int:
        """Only the predictor trains from here on (:attr:`PREDICTOR_PREFIXES`); the encoder, the projection and
        so the targets are fixed. Returns the number of weights that still train."""
        n = 0
        for name, p_ in self.named_parameters():
            p_.requires_grad_(self.is_predictor(name))
            n += p_.numel() if p_.requires_grad else 0
        if n == 0:
            raise ValueError("freeze_encoder: no predictor weight found")
        self.encoder_frozen = True  # the running statistics of the targets (target_norm) stop moving too
        return n

    # ---- training
    def init_from_mae(self, ckpt: dict, fresh_predictor: bool = False) -> None:
        """Warm start: the context encoder's backbone (projection, transformer,
        spectral layer, CLS, absolute-time features) and the predictor's
        decoder from a masked-autoencoder checkpoint of the same shape; the
        target encoder starts as a copy. The MAE head (width 1) is not
        copied: the JEPA head outputs the encoder width."""
        sd = ckpt["state_dict"]
        if ckpt.get("kind") == "jepa":
            # a JEPA checkpoint (e.g. J1): every tensor of the same name and shape, context, target, projections and the
            # reconstruction head; a resized predictor starts fresh. (Before 11-06 this path copied nothing: the keys
            # carry a "context." prefix, so J3, J3b, J4 and the Phase 1 runs all trained from random weights.)
            own = self.state_dict()
            picked = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape and not (fresh_predictor and self.is_predictor(k))}
            missing = [k for k in own if k not in picked]
            self.load_state_dict(picked, strict=False)
            if fresh_predictor:
                print(f"the predictor starts fresh: {sum(self.is_predictor(k) for k in own)} tensors not copied", flush=True)
            print(f"warm start from the JEPA: {len(picked)} tensors copied, {len(missing)} left as initialised "
                  f"({', '.join(missing[:6])}{'...' if len(missing) > 6 else ''})", flush=True)
            if len(picked) == 0:
                raise ValueError("--jepa-init copied nothing")
            return
        own = self.context.state_dict()
        picked = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape and not k.startswith("head.")}
        missing = [k for k in own if k not in picked]
        self.context.load_state_dict(picked, strict=False)
        self.target.load_state_dict(self.context.state_dict())
        print(f"warm start from the autoencoder: {len(picked)} tensors copied, {len(missing)} left as initialised ({', '.join(missing[:6])}{'...' if len(missing) > 6 else ''})", flush=True)
        if len(picked) == 0:
            raise ValueError("--jepa-init copied nothing")

    def alone_target(self, values: torch.Tensor, positions: torch.Tensor, pad: torch.Tensor | None = None) -> torch.Tensor:
        """The lone-point target of every point (``target_alone``): ``values [b, n, C]``, ``positions [b, n_axes, n]``
        -> ``[b, n, proj_dim]``. Every point is its own sequence (after the CLS, when there is one), with its
        time set to the window's start and its error (channel 1) at 0. So the result depends on the point's
        brightness and band only: not on its time and not on any other point. No spectral layer in this pass:
        one point has no spectrum, and the layer's stored state stays as it is. Not detached.

        With ``target_norm`` the result is standardised over the real points of the call, as in
        :meth:`tied_target` (``pad [b, n]``, True at padding). Without it the targets can shrink to 0: the
        prediction loss falls with their size, and SIGReg did not stop it (short run of 12-11: SIGReg stayed
        at 2.01 for 4,000 steps, pred_r2 below 0)."""
        enc = self.context
        b, n = values.shape[:2]
        v1 = values.reshape(b * n, 1, -1).clone()
        if v1.shape[-1] > 1:
            v1[..., 1] = 0.0
        p1 = positions.permute(0, 2, 1).reshape(b * n, -1, 1).clone()
        p1[:, 0] = 1.0
        x1, pc1, _ = enc.add_cls(enc.embed(v1, p1), p1, None)
        x1 = enc.transformer(x1, enc.rotations(pc1), None)
        return self._standardise(self.proj(x1[:, -1].float()).float().view(b, n, -1), pad)

    def tied_target(self, values: torch.Tensor, pad: torch.Tensor | None = None) -> torch.Tensor:
        """The tied target of every point: ``tied`` of its own value row. ``values [..., n_channels]`` gives
        ``[..., proj_dim]``. Float32, also under bf16 autocast. Always pass the whole value row: with
        ``target_input == "mag"`` the cut to channel 0 (the magnitude) is made here.

        With ``target_norm`` the result is standardised. In training, when ``pad`` (True at padding, the
        shape of ``values`` without its last axis) is given, the mean and variance are those of the real
        points of this call, and the running statistics are updated. Otherwise the running statistics are used."""
        if self.target_input == "embed":  # the input layer on the magnitude alone, then the shared projection head
            with torch.autocast(values.device.type, enabled=False):
                v = torch.zeros_like(values, dtype=torch.float32)
                v[..., 0] = values[..., 0].float()
                return self._standardise(self.proj(self.context.projection(v)).float(), pad)
        if self.target_input == "mag":
            values = values[..., :1]
        with torch.autocast(values.device.type, enabled=False):
            return self._standardise(self.tied(values.float()).float(), pad)

    def mixed_target(self, values: torch.Tensor, positions: torch.Tensor, group: torch.Tensor, stats=None) -> torch.Tensor:
        """The target of every point of ``group`` with the kernel mix: the input layer on the magnitude alone,
        mixed over the points of ``group`` only (``group [b, n]``, True = a hidden point of this view), then the
        shared projection head. No point outside the group is in it. It is scaled with the mean and variance of
        the plain point targets: ``stats = (mean, var)``, by default the running statistics. So with the gate at
        0 it is the tied target, and a mix that shrinks the targets shows as a spread below 1."""
        with torch.autocast(values.device.type, enabled=False):
            v = torch.zeros_like(values, dtype=torch.float32)
            v[..., 0] = values[..., 0].float()
            t = self.proj(self.context.mix(self.context.projection(v), positions, ~group)).float()
            if not self.target_norm:
                return t
            mean, var = stats if stats is not None else (self.tied_mean, self.tied_var)
            if self.target_eps == 1e-8:
                return (t - mean) / (var + 1e-8).sqrt()
            return ((t.double() - mean.double()) / (var.double() + self.target_eps).sqrt()).float()

    def _standardise(self, t: torch.Tensor, pad: torch.Tensor | None) -> torch.Tensor:
        """``target_norm``: ``t [..., proj_dim]`` to mean 0 and spread 1 per dimension (see :meth:`tied_target`).
        Unchanged without the option."""
        if not self.target_norm:
            return t
        with torch.autocast(t.device.type, enabled=False):
            t = t.float()
            if self.training and pad is not None and int((~pad).sum()) > 1:
                real = t[~pad]
                mean, var = real.mean(0), real.var(0)
                if not getattr(self, "encoder_frozen", False):  # frozen: the stored statistics stay as loaded
                    with torch.no_grad():
                        self.tied_mean.lerp_(mean.detach(), 0.01)
                        self.tied_var.lerp_(var.detach(), 0.01)
            else:
                mean, var = self.tied_mean, self.tied_var
            self._last_stats = (mean, var)
            if self.target_eps == 1e-8:
                return (t - mean) / (var + 1e-8).sqrt()
            return ((t.double() - mean.double()) / (var.double() + self.target_eps).sqrt()).float()

    def _decode(self, x_enc, v_pos, v_pad, q_pos, q_pad, f=None):
        """The predictor: encoder outputs (CLS included) plus a mask token at each query position, with the
        phase at frequency ``f`` as one more rotary axis when the phase rope is on. Returns the query outputs."""
        enc = self.context
        b, k = x_enc.shape[0], q_pos.shape[2]
        x = enc.encoder_to_decoder(x_enc)
        q = enc.mask_token.expand(b, k, -1).to(x.dtype)
        if self.pred_cond == "mean":
            real = (~v_pad).to(x_enc.dtype)[..., None]
            q = q + self.pred_cond_layer((x_enc * real).sum(1) / real.sum(1).clamp_min(1.0))[:, None].to(x.dtype)
        x = torch.cat([x, q], dim=1)
        pos = torch.cat([v_pos, q_pos], dim=2)
        pad = torch.cat([v_pad, q_pad], dim=1)
        if self.phase_rope:
            t_days = (pos[:, 0].float() - 1.0) * enc.spectral.time_scale
            pos = torch.cat([pos, (f[:, None] * t_days)[:, None].to(pos.dtype)], 1)
        x = enc.decoder(x, enc.decoder_rope.prepare(pos), attention_mask(pad))
        return x[:, -k:]

    def momentum(self, step: int, total: int) -> float:
        """Linear schedule from ``ema`` to ``ema_end`` over the run."""
        f = min(max(step / max(total, 1), 0.0), 1.0)
        return self.ema + (self.ema_end - self.ema) * f

    @torch.no_grad()
    def ema_update(self, step: int, total: int) -> float:
        if self.no_ema:
            return 0.0
        m = self.momentum(step, total)
        for pt, pc in zip(self.target.parameters(), self.context.parameters()):
            pt.mul_(m).add_(pc.detach(), alpha=1.0 - m)
        for bt, bc in zip(self.target.buffers(), self.context.buffers()):
            bt.copy_(bc)
        if self.proj is not None:
            for pt, pc in zip(self.proj_target.parameters(), self.proj.parameters()):
                pt.mul_(m).add_(pc.detach(), alpha=1.0 - m)
        return m

    def forward(self, values, positions, pad_mask=None, mask=None, freq=None) -> MAEOutput:
        """``freq [B]`` (cycles per day, optional): the frequency of the predictor's phase rope. By default it is
        the context encoder's own frequency. Giving one asks "how well are the hidden points predicted if the
        period were this?" (:mod:`experiments.eval.period_energy`)."""
        enc = self.context
        b, n, _ = values.shape
        if pad_mask is None:
            pad_mask = torch.zeros(b, n, dtype=torch.bool, device=values.device)
        if mask is None:
            mask = gen_mask(enc.mask_ratio, pad_mask)
        pos_t = positions.transpose(1, 2)

        def split(t, m):
            return t[m].reshape(b, -1, *t.shape[2:])

        # the targets: the EMA encoder's token latents of the whole window at the hidden positions
        # (tied target: the tied network on the hidden points' own values; no encoder output)
        with torch.no_grad():
            if self.target_tied and enc.mix is not None:  # the hidden points mixed with each other only
                target = self.mixed_target(split(values, mask), split(pos_t, mask).transpose(1, 2), ~split(pad_mask, mask))
            elif self.target_tied:
                target = self.tied_target(split(values, mask))
            else:
                tg = self.context if self.no_ema else self.target
                xf = tg.embed(values, positions, pad_mask)
                xf, pf, pdf = tg.add_cls(xf, positions, pad_mask)
                xf = tg.run_transformer(xf, pf, pdf, values)
                toks = xf[:, 1:] if tg.use_cls else xf
                target = split(toks.float(), mask)
                ptg = self.proj if self.no_ema else self.proj_target
                if ptg is not None:
                    target = ptg(target)
                if not self.no_ema:
                    target = F.layer_norm(target, (target.shape[-1],))
        if target.shape[1] == 0:
            raise ValueError("mask selects no tokens; nothing to predict")
        m_pos, m_pad = split(pos_t, mask).transpose(1, 2), split(pad_mask, mask)
        v_pos, v_pad = split(pos_t, ~mask).transpose(1, 2), split(pad_mask, ~mask)
        v_values = split(values, ~mask)
        x = enc.embed(v_values, v_pos, v_pad)
        x, v_pos, v_pad = enc.add_cls(x, v_pos, v_pad)
        x = enc.run_transformer(x, v_pos, v_pad, v_values)
        enc_tokens = x
        x = enc.encoder_to_decoder(x)
        k = target.shape[1]
        x = torch.cat([x, enc.mask_token.expand(b, k, -1).to(x.dtype)], dim=1)
        pos = torch.cat([v_pos, m_pos], dim=2)
        pad = torch.cat([v_pad, m_pad], dim=1)
        if self.phase_rope:
            # as RoMAE's decoder does with phase_rope: the phase in cycles at the context encoder's own frequency
            f = spectral_frequency(enc.spectral, freq, self.phase_freq)
            t_days = (pos[:, 0].float() - 1.0) * enc.spectral.time_scale
            pos = torch.cat([pos, (f[:, None] * t_days)[:, None].to(pos.dtype)], 1)
        x = enc.decoder(x, enc.decoder_rope.prepare(pos), attention_mask(pad))
        hid = x[:, -k:]
        pred = enc.head(hid).float()
        if self.proj is not None:
            pred = self.proj(pred) if self.no_ema else F.layer_norm(self.proj(pred), (self.proj_dim,))
        real = (~m_pad).float()[..., None]
        err = F.smooth_l1_loss(pred, target, reduction="none") if self.loss_kind == "smoothl1" else F.mse_loss(pred, target, reduction="none")
        loss = (err * real).sum() / (real.sum() * target.shape[-1]).clamp_min(1e-8)
        if self.recon_head is not None:
            values_hidden = split(values[..., :1], mask).float()
            recon = self.recon_head(hid).float()
            loss_recon = (F.mse_loss(recon, values_hidden, reduction="none") * real).sum() / real.sum().clamp_min(1e-8)
            loss = loss + self.recon_weight * loss_recon
            self.last_stats_recon = float(loss_recon.detach())
            self.last_recon = recon.detach()  # the magnitude at the hidden spots, for experiments.eval.card_forecast
        with torch.no_grad():  # collapse watch: the spread of the targets and the predictions across tokens
            self.last_stats = dict(target_std=float(target[real[..., 0] > 0].std(0).mean()), pred_std=float(pred[real[..., 0] > 0].std(0).mean()))
            if self.recon_head is not None:
                self.last_stats["recon"] = self.last_stats_recon
        return MAEOutput(loss=loss, pred=pred, target=target, mask=mask, enc_tokens=enc_tokens, enc_positions=v_pos, enc_pad=v_pad)


WINDOW_VAR_FLOOR = 1e-2  # in units of the batch variance of the targets (1 with target_norm)
CHUNK_MIN = 8  # target_chunk: the fewest points of a chunk that is encoded as a group


def window_variance(T: torch.Tensor, pad: torch.Tensor, floor: float = WINDOW_VAR_FLOOR) -> torch.Tensor:
    """The variance of each window's own targets ``T [b, n, D]`` over its real points (``pad`` True at padding),
    averaged over the dimensions: ``[b]``. No gradient: it is a weight of the loss, as the scatter of the standard
    input scaling was. Never below ``floor``, so a window with almost no variation cannot lead the loss."""
    with torch.no_grad():
        real = (~pad).float()[..., None]
        n = real.sum(1).clamp(min=1)
        mean = (T * real).sum(1) / n
        var = (((T - mean[:, None]) ** 2) * real).sum(1) / n
        return var.mean(-1).clamp(min=floor)


def forward_views(model: TokenJEPA, values, positions, pad, periods=None, n_glob=2, n_loc=4, keep=0.15,
                  local_span=(30.0, 80.0), band_drop=0.2, window=250.0, sig_max_n=4096, keep_glob=None, n_thin=0,
                  keep_thin=0.12, predict="all", band_task=0.0):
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
    - ``band_task``: the chance that a local view is the whole window without one band (:func:`make_views`).
    - ``n_thin``, ``keep_thin``: thin views (:func:`experiments.views.make_views`). The encoder encodes them, and
      they add rows to the star-level term. They are not targets, the predictor never sees them, and their
      tokens are not in the token SIGReg. They need the star-level head.

    With ``model.target_tied`` (off by default) the targets and the loss change:

    - The target of a point is ``model.tied`` of the point's own value row. No encoder output is in it, and
      it is not detached.
    - The query points are the same: the points in at least one global view.
    - The prediction loss is the mean squared error over the (view, query point) pairs where the predicting
      view did NOT keep the point. A kept point's value is in the view's input, so predicting it is a copy.
      Zero when there is no such pair.
    - SIGReg is on the tied targets of the real points of the window. Not on encoder tokens or predictions.
    - ``stats`` has ``tied_std``, ``pred_std``, ``hidden_share`` (share of the pairs that count),
      ``pred_r2`` (1 - prediction error / target variance on the counted pairs; 0 = predicts the mean) and
      ``tied_within`` (:func:`within_share` of the targets: 0 = one code per window, the shortcut).
    - ``model.target_input == "mag"``: the target network reads only the magnitude (:meth:`TokenJEPA.tied_target`)."""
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
    chunk = bool(getattr(model, "target_chunk", False))
    keeps = make_views(t_days, positions, pad, n_glob, n_loc, keep, local_span, band_drop, window,
                       keep_glob=keep_glob, n_thin=n_thin, keep_thin=keep_thin, band_task=band_task, return_span=chunk)
    if chunk:
        keeps, spans = keeps
        if predict != "local" or model.pred_norm == "window" or model.sig_group == "window":
            raise ValueError("target_chunk needs predict='local', and neither pred_norm nor sig_group 'window'")
    V = n_glob + n_loc  # the views of the token-level loss; the thin views come after them in ``keeps``

    def encode(kv, vals_in=None):  # kv [m, b, n] -> per view-row packed outputs
        m = kv.shape[0]
        kk = kv.reshape(m * b, n)
        order, vpad = pack(kk)
        vals, pos = take((values if vals_in is None else vals_in).repeat(m, 1, 1), positions.repeat(m, 1, 1), order)
        x = enc.embed(vals, pos, vpad)
        x, pos_c, pad_c = enc.add_cls(x, pos, vpad)
        x = enc.run_transformer(x, pos_c, pad_c, vals)
        return x, pos_c, pad_c, order, vpad

    tok_t = None
    if model.target_err == "zero":
        # the targets: the global views again, with the error channel (1) at 0. This pass comes first, so the
        # spectral layer's state that the lines below read is the one of the pass with the error.
        v0 = values.clone()
        v0[..., 1] = 0.0
        xt = encode(keeps[:n_glob], v0)[0]
        tok_t = xt[:, 1:] if enc.use_cls else xt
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
    tied = model.target_tied
    mixk = enc.mix is not None
    if tied:
        # targets in the window layout: the tied network on every point's own values
        T = model.tied_target(values, pad)  # [b, n, D]
        D = T.shape[-1]
        if mixk:
            # the kernel mix: the target of a (local view, hidden point) pair is the mix over the points this view
            # did NOT keep, scaled with the mean and variance of the point targets above. No kept point is in it.
            if predict != "local" or model.pred_norm == "window" or model.sig_group == "window":
                raise ValueError("the kernel mix needs predict='local', and neither pred_norm nor sig_group 'window'")
            hid_m = (~pad)[None] & ~keeps[n_glob:V]  # [n_loc, b, n]: the points each local view did not keep
            Tm = model.mixed_target(values.repeat(n_loc, 1, 1), positions.repeat(n_loc, 1, 1), hid_m.reshape(n_loc * b, n),
                                    model._last_stats).view(n_loc, b, n, D)
        has_t = keeps[:n_glob].any(0)  # the points in at least one global view, as without the option
        if chunk:
            # The chunk of a local view: the real points outside its stretch. A chunk of fewer than CHUNK_MIN points
            # gives no chunk targets (its points keep the tied target); its row is encoded as the whole window so
            # that no row is empty, and the result is not used. This pass comes after everything that reads the
            # spectral layer's last output.
            cmask = (~pad)[None] & ~spans  # [n_loc, b, n]
            cmask = cmask & (cmask.sum(2, keepdim=True) >= CHUNK_MIN)
            c_on = cmask.any(2)  # [n_loc, b]
            v0 = torch.zeros_like(values)
            v0[..., 0] = values[..., 0]
            xc, _, _, oc, vpc = encode(torch.where(c_on[..., None], cmask, (~pad)[None].expand(n_loc, -1, -1)), v0)
            zc = model.proj((xc[:, 1:] if enc.use_cls else xc).float()).float()  # [n_loc b, kc, D]
            c_real = ~vpc & c_on.reshape(-1)[:, None]
            with torch.autocast(zc.device.type, enabled=False):  # mean 0 and spread 1 over the chunk targets of the batch
                zr = zc[c_real].double()
                if zr.shape[0] > 1:
                    zc = ((zc.double() - zr.mean(0)) / (zr.var(0) + model.target_eps).sqrt()).float()
            Tc = zc.new_zeros(n_loc * b, n, D).scatter(1, oc[..., None].expand(-1, -1, D), zc).view(n_loc, b, n, D)
    else:
        zg = model.proj((tok_g if tok_t is None else tok_t).float()).float()  # [G b, kg, D]; float32 under autocast too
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
        if model.target_alone:
            T = model.alone_target(values, positions, pad)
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
    if tied:
        # a (view, query point) pair counts when the predicting view did not keep the point
        kept = keeps[n_glob if predict == "local" else 0:V].gather(2, qo[None].expand(n_pred, -1, -1))
        count = ((~qpad)[None] & ~kept).float()  # [n_pred, b, k]
        z_all = T[~pad]
        Tpred = Tq[None]
        if chunk:
            # the target of a (local view, query point) pair: the chunk target outside the view's stretch (no
            # gradient from the prediction loss), the tied target inside it
            in_c = cmask.gather(2, qo[None].expand(n_pred, -1, -1))  # [n_pred, b, k]
            Tcq = Tc.gather(2, qo[None, ..., None].expand(n_pred, -1, -1, D))
            Tpred = torch.where(in_c[..., None], Tcq.detach(), Tq[None])
            z_all = torch.cat([z_all, zc[c_real]])  # SIGReg: the tied and the chunk targets, one pool
        if mixk:
            Tpred = Tm.gather(2, qo[None, ..., None].expand(n_pred, -1, -1, D))
            z_all = torch.cat([z_all, Tm[hid_m]])  # SIGReg: the point targets and the mixed targets, one pool
        if model.target_stop:  # the prediction loss reads the targets without their gradient (SIGReg keeps it)
            Tpred = Tpred.detach()
        with torch.autocast(pred.device.type, enabled=False):
            err = ((pred - Tpred) ** 2).mean(-1)  # [n_pred, b, k]
            mse = (err * count).sum() / count.sum().clamp(min=1)
            l_pred = mse
            if model.pred_norm == "window":
                l_pred = ((err / window_variance(T.detach() if model.target_stop else T, pad)[None, :, None]) * count).sum() / count.sum().clamp(min=1)
            if model.sig_group == "window":
                l_sig, sig_n = sigreg_windows(T, pad, num_slices=model.sig_slices, official=True)
            else:
                l_sig = sigreg(z_all, num_slices=model.sig_slices, max_n=sig_max_n)
                sig_n = float(official_units(l_sig.detach(), min(z_all.shape[0], sig_max_n)))
    else:
        count = w[None].expand(n_pred, -1, -1)
        if model.pred_hidden:  # only the pairs where the predicting view did not keep the point
            kept = keeps[n_glob if predict == "local" else 0:V].gather(2, qo[None].expand(n_pred, -1, -1))
            count = ((~qpad)[None] & ~kept).float()
        # target_stop: the prediction loss reads the targets without their gradient (SIGReg below keeps it)
        Tp = Tq.detach() if model.target_stop else Tq
        l_pred = (((pred - Tp[None]) ** 2).mean(-1) * count).sum() / count.sum().clamp(min=1)
        z_all = torch.cat([zg[~vpg], zl[~vpl]])
        if model.sig_group == "window":  # on the targets, inside every window
            with torch.autocast(pred.device.type, enabled=False):
                l_sig, sig_n = sigreg_windows(T.float(), pad | ~has_t, num_slices=model.sig_slices, official=True)
        else:
            l_sig = sigreg(z_all.float(), num_slices=model.sig_slices, max_n=sig_max_n)
            sig_n = float(official_units(l_sig.detach(), min(z_all.shape[0], sig_max_n)))
    with torch.no_grad():
        stats = dict(view_tokens_global=float((~vpg).sum(1).float().mean()), view_tokens_local=float((~vpl).sum(1).float().mean()), target_share=float(has_t.sum() / (~pad).sum()),
                     **({} if tied else {"z_std": float(z_all.std(0).mean())}), pred_std=float(pred[:, w > 0].std(1).mean()))
        stats["sig_n"] = sig_n  # SIGReg in the units of the official LeJEPA code (about 1 for Gaussian points)
        if not tied:  # 0 = one code per window (the shortcut), 1 = the targets differ from point to point
            stats["target_within"] = within_share(T, pad | ~has_t)
            # what a straight-line read of the target gives, inside a window (the window's mean taken off both
            # sides): the brightness of the point (wanted) and its time (the shortcut: the predictor is told it)
            stats["target_mag_r2"] = read_within(T, values[..., 0], pad | ~has_t)
            stats["target_time_r2"] = read_within(T, t_days, pad | ~has_t)
            if positions.shape[1] > 1:  # the band (its wavelength coordinate): the predictor is told it too
                stats["target_band_r2"] = read_within(T, positions[:, 1].float(), pad | ~has_t)
            if model.pred_hidden:
                t_cnt = Tq[None].expand(n_pred, -1, -1, -1)[count > 0]
                var = float(t_cnt.var(0).mean()) if t_cnt.shape[0] > 1 else 0.0
                stats.update(hidden_share=float(count.sum() / (w.sum() * n_pred).clamp(min=1)), pred_r2=1.0 - float(l_pred) / var if var > 0 else 0.0)
        if tied:
            t_cnt = Tpred.expand(n_pred, -1, -1, -1)[count > 0]  # the targets of the counted pairs
            var = float(t_cnt.var(0).mean()) if t_cnt.shape[0] > 1 else 0.0
            stats.update(tied_std=float(T[~pad].std(0).mean()), hidden_share=float(count.sum() / (w.sum() * n_pred).clamp(min=1)),
                         pred_r2=1.0 - float(mse) / var if var > 0 else 0.0, tied_within=within_share(T, pad))
            if chunk:
                def r2_of(sel):  # the prediction score over the counted pairs of one kind of target
                    cs = count * sel.float()
                    tt = Tpred.expand(n_pred, -1, -1, -1)[cs > 0]
                    vv = float(tt.var(0).mean()) if tt.shape[0] > 1 else 0.0
                    return 1.0 - float((err * cs).sum() / cs.sum().clamp(min=1)) / vv if vv > 0 else 0.0
                no_c = pad | ~cmask[0]  # the first local view's chunk, in the window layout
                stats.update(chunk_share=float((count * in_c.float()).sum() / count.sum().clamp(min=1)),
                             pred_r2_chunk=r2_of(in_c), pred_r2_point=r2_of(~in_c), chunk_std=float(zc[c_real].std(0).mean()),
                             chunk_within=within_share(Tc[0], no_c), chunk_mag_r2=read_within(Tc[0], values[..., 0], no_c),
                             chunk_time_r2=read_within(Tc[0], t_days, no_c), chunk_tied_r2=read_within(Tc[0], T[..., 0], no_c))
                if positions.shape[1] > 1:
                    stats["chunk_band_r2"] = read_within(Tc[0], positions[:, 1].float(), no_c)
            if model.pred_norm == "window":  # 1 - the loss: the mean share of a window's variation that is predicted
                stats["pred_r2_window"] = 1.0 - float(l_pred)
            if mixk:
                # the learned numbers of the mix, and what it did to the targets: their spread (1 = as the point
                # targets), how far they moved from the point targets, whether they still differ from point to
                # point inside a window (0 = one code per window), and what a straight-line read of them gives
                no_m = pad | ~hid_m[0]
                stats.update({f"mix_{k}": v for k, v in enc.mix.numbers().items()})
                stats.update(mix_std=float(Tm[hid_m].std(0).mean()), mix_shift=float(((Tm - T[None]) ** 2).mean(-1)[hid_m].mean()),
                             mix_within=within_share(Tm[0], no_m), mix_mag_r2=read_within(Tm[0], values[..., 0], no_m),
                             mix_time_r2=read_within(Tm[0], t_days, no_m))
                if positions.shape[1] > 1:
                    stats["mix_band_r2"] = read_within(Tm[0], positions[:, 1].float(), no_m)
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
