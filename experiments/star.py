"""The star-level LeJEPA term (``--star-weight``), next to the token-level loss.

Every view of a window gives one vector per star: the mean of its token
latents (``star_pool = "mean"``, the default) or the encoder's CLS output of
the view (``star_pool = "cls"``). A projector maps it to 512 numbers. Two
terms act there:

- invariance: every view's projection is pulled to the mean projection of the
  global views of the same star;
- SIGReg: per view, the projections of the stars in the batch are pushed
  towards a standard Gaussian (sliced Epps-Pulley test).

This is a port of ``mlp``, ``EppsPulley``, ``SlicedEppsPulley`` and
``LeJEPA.loss_on_views`` from hchen38's ``loss_implementation.py``, without the
cross heads, without the instrument predictor and without the multi-GPU code.
:func:`experiments.jepa.forward_views` calls :func:`star_loss`. The probes
never see the projector: they read the encoder's outputs.
"""

from __future__ import annotations

import torch
import torch.nn as nn


def star_mlp(dims) -> nn.Sequential:
    """``Linear -> BatchNorm1d -> ReLU`` blocks that end in a plain ``Linear`` (the reference's ``mlp``)."""
    dims = [int(d) for d in dims]
    layers: list[nn.Module] = []
    for i, (a, b) in enumerate(zip(dims[:-1], dims[1:])):
        layers.append(nn.Linear(a, b))
        if i < len(dims) - 2:
            layers.append(nn.BatchNorm1d(b))
            layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)


class EppsPulley(nn.Module):
    """The Epps-Pulley test of one-dimensional normality. Input ``[..., N, S]``
    (N samples of S slices), output ``[..., S]``."""

    def __init__(self, t_max: float = 3.0, n_points: int = 17):
        super().__init__()
        if n_points < 2:
            raise ValueError(f"n_points must be >= 2 (trapezoid rule), got {n_points}")
        t = torch.linspace(0, t_max, n_points)
        dt = t_max / (n_points - 1)
        phi = (-0.5 * t**2).exp()
        weights = torch.full((n_points,), 2 * dt)
        weights[[0, -1]] = dt
        self.register_buffer("t", t)
        self.register_buffer("phi", phi)
        self.register_buffer("weights", weights * phi)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n = x.size(-2)
        x_t = x.unsqueeze(-1) * self.t
        cos_mean, sin_mean = x_t.cos().mean(-3), x_t.sin().mean(-3)
        err = (cos_mean - self.phi).square() + sin_mean.square()
        return (err @ self.weights) * n


class SlicedEppsPulley(nn.Module):
    """SIGReg as in the reference: the mean Epps-Pulley statistic over random directions.

    ``x`` is ``[N, D]`` or ``[V, N, D]``. With views, the test runs per view over
    the N samples, and the result is the mean. The buffer ``step`` counts the
    calls and seeds the directions, so they do not use the global random stream.

    How this differs from the token-level :func:`experiments.jepa.sigreg`:

    - Scale. This one multiplies the statistic by N (the number of samples) and
      integrates over -t_max..t_max (twice the trapezoid weights). The token-level
      one integrates over 0..t_max and multiplies by a fixed 10. For the same
      directions: this = token-level * 2 N / 10.
    - Directions. Here they come from the step counter. There they come from the
      global random stream.
    - Samples. Here every sample is used, per view. There all tokens are pooled
      and at most ``max_n`` random ones are used.
    """

    def __init__(self, n_slices: int = 1024, t_max: float = 3.0, n_points: int = 17):
        super().__init__()
        self.n_slices = n_slices
        self.ep = EppsPulley(t_max, n_points)
        self.register_buffer("step", torch.zeros((), dtype=torch.long))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            g = torch.Generator(device=x.device).manual_seed(int(self.step))
            a = torch.randn(x.size(-1), self.n_slices, device=x.device, generator=g)
            a = a / a.norm(dim=0)
            self.step.add_(1)
        return self.ep(x @ a).mean()


def pool_views(tokens: torch.Tensor, pad: torch.Tensor, n_views: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The mean token latent of every view row, padding left out. ``tokens [n_views * b, k, D]`` and
    ``pad [n_views * b, k]`` give ``(pooled [n_views, b, D], tokens per row [n_views * b])``."""
    w = (~pad).float()
    cnt = w.sum(1)
    pooled = (tokens.float() * w[..., None]).sum(1) / cnt.clamp(min=1)[:, None]
    return pooled.view(n_views, -1, pooled.shape[-1]), cnt


def cls_views(x: torch.Tensor, n_views: int) -> torch.Tensor:
    """The CLS output of every view row: index 0 of the encoder output ``x [n_views * b, 1 + k, D]``, before
    any projection. Gives ``[n_views, b, D]``."""
    return x[:, 0].float().view(n_views, -1, x.shape[-1])


def star_loss(proj: nn.Module, sig: SlicedEppsPulley, pooled: torch.Tensor, n_glob: int):
    """``(invariance, SIGReg, stats)`` of the star vectors of the views ``pooled [V, b, D]`` (global views first).

    As the reference's ``loss_on_views``: all V * b rows go through the projector as one batch. The centre of a
    star is the mean projection of its global views (not detached). Float32 also under bf16 autocast."""
    V, b, D = pooled.shape
    with torch.autocast(pooled.device.type, enabled=False):
        z = proj(pooled.float().reshape(V * b, D)).float().view(V, b, -1)
        centers = z[:n_glob].mean(0)
        inv = (centers[None] - z).square().mean()
        l_sig = sig(z)
    with torch.no_grad():  # collapse watch: the spread over the stars, per dimension, on the global views
        stats = dict(z_std=float(z[:n_glob].std(1).mean()), pool_std=float(pooled[:n_glob].float().std(1).mean()))
    return inv, l_sig, stats
