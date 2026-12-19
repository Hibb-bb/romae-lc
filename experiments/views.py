"""Global, local and thin views of a window, for the no-EMA recipe (``--jepa-no-ema``).

:func:`make_views` draws the keep masks: global views are the whole window
thinned, local views are a short stretch thinned, and every view may drop
one band. Thin views (``n_thin``, off by default) are the whole window with
few points kept; they only feed the star-level term.
:func:`experiments.jepa.forward_views` encodes the views and computes the loss.
"""

from __future__ import annotations

import torch


def pack(keep: torch.Tensor):
    """Indices that move the kept tokens of every row to the front (original order) and the padding of the
    packed rows: ``(order [b, k], pad [b, k])``."""
    cnt = keep.sum(1)
    k = max(int(cnt.max()), 1)
    order = torch.sort((~keep).to(torch.int8), dim=1, stable=True).indices[:, :k]
    pad = torch.arange(k, device=keep.device)[None] >= cnt[:, None]
    return order, pad


def take(values, positions, order):
    v = values.gather(1, order[..., None].expand(-1, -1, values.shape[-1]))
    p = positions.gather(2, order[:, None].expand(-1, positions.shape[1], -1))
    return v, p


def make_views(t_days, positions, pad, n_glob, n_loc, keep, local_span, band_drop, window, min_tokens=8,
               keep_glob=None, n_thin=0, keep_thin=0.12, band_task=0.0, return_span=False):
    """Keep masks ``[(n_glob + n_loc + n_thin), b, n]`` of the views of one window batch, in that order.

    - Global views: the whole window, each real token kept with probability ``keep_glob`` (None: ``keep``).
    - Local views: a stretch of ``local_span`` days around a random real token, thinned so the view holds about
      ``keep`` of the window's tokens (kept share of the stretch between 0.3 and 0.9). ``window`` is the base
      window in days: a row whose points reach further (``--windows``) gets a stretch longer by that factor.
    - Thin views: the whole window, each real token kept with probability ``keep_thin``.

    Every view drops one band at random with probability ``band_drop``. A view with fewer than ``min_tokens``
    tokens takes ``min_tokens`` real tokens instead: random ones for a global or a thin view, the nearest to the
    stretch's centre for a local view. The thin views are drawn last, so the global and local views of a seed
    are the same with and without them.

    ``band_task``: with this probability a local view is instead the WHOLE window without one band: every real
    point of the other bands, none of that band (the band of a random real point, so a band with more points
    is taken more often). This is the question of the cross-survey card: see every band but one, predict that
    one. A row whose other bands hold fewer than ``min_tokens`` points keeps its local view as drawn. With 0
    nothing is drawn for it, so the views of a seed are unchanged.

    ``return_span``: also return ``spans [n_loc, b, n]``, the real points inside the stretch of every local view
    (kept or not). A local view that became the whole window (``band_task``) has every real point in it. Nothing
    more is drawn for it."""
    b, n = pad.shape
    dev = pad.device
    real = ~pad
    n_real = real.sum(1).float()
    keep_glob = keep if keep_glob is None else keep_glob
    out, spans = [], []
    for v in range(n_glob + n_loc + n_thin):
        r = torch.rand(b, n, device=dev)
        anchor_idx = torch.where(real, torch.rand(b, n, device=dev), torch.full((b, n), -1.0, device=dev)).argmax(1)
        anchor = t_days.gather(1, anchor_idx[:, None])
        if v < n_glob or v >= n_glob + n_loc:
            kv = real & (r < (keep_glob if v < n_glob else keep_thin))
            dist = torch.rand(b, n, device=dev)  # a sparse global or thin view tops up with random tokens, not a clump
        else:
            L = local_span[0] + (local_span[1] - local_span[0]) * torch.rand(b, 1, device=dev)
            if window:  # a row longer than the base window (--windows) gets a stretch longer by the same factor
                extent = torch.where(real, t_days, torch.zeros_like(t_days)).max(1, keepdim=True).values
                L = L * (extent / float(window)).clamp(min=1.0)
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
        if band_task > 0 and n_glob <= v < n_glob + n_loc:
            task = torch.rand(b, device=dev) < band_task
            one = torch.where(real, torch.rand(b, n, device=dev), torch.full((b, n), -1.0, device=dev)).argmax(1)
            others = real & (positions[:, 1] != positions[:, 1].gather(1, one[:, None]))
            task = task & (others.sum(1) >= min_tokens)
            kv = torch.where(task[:, None], others, kv)
            span = torch.where(task[:, None], real, span)
        if return_span and n_glob <= v < n_glob + n_loc:
            spans.append(span)
        out.append(kv)
    if return_span:
        return torch.stack(out), (torch.stack(spans) if spans else pad.new_zeros(0, b, n))
    return torch.stack(out)
