"""card_forecast: in the tail mode the zero point of each band comes from the star's past only."""
from types import SimpleNamespace

import numpy as np
import torch

from experiments.eval.card_forecast import past_zero_points, recentre

SPEC = SimpleNamespace(err_zero=False, err_stats=(-1.0, 0.5))
ASINH = dict(scale="asinh", soft=0.2)
COORDS = torch.tensor([0.0, 0.3])


def _star(seed=0, n=200, jump=0.0):
    """One star, two bands, 1000 days; ``jump`` is added to the brightness after day 600 (the future)."""
    rng = np.random.default_rng(seed)
    t = np.sort(rng.uniform(0, 1000, n)).astype(np.float32)
    band = rng.integers(0, 2, n)
    mag = rng.normal(0, 0.3, n) + 0.4 * band + jump * (t >= 600)
    return SimpleNamespace(t=t, y=np.arcsinh(mag / 0.2).astype(np.float32), band=band.astype(np.int64)), mag


def _window(rec, start=400.0, length=250.0):
    sel = (rec.t >= start) & (rec.t < start + length)
    band = torch.tensor(COORDS.numpy()[rec.band[sel]])[None]
    v = torch.tensor(rec.y[sel])[None]
    sig = torch.full_like(v, 0.1)
    values = torch.stack([v, (torch.log(sig) - SPEC.err_stats[0]) / SPEC.err_stats[1]], -1)
    return values, sig, band, torch.tensor(rec.t[sel] - start)[None]


def test_the_zero_point_is_the_median_of_the_past_of_each_band():
    rec, mag = _star()
    values, sig, band, t = _window(rec)
    shift = past_zero_points([rec], torch.tensor([0]), torch.tensor([400.0]), 200.0, band, COORDS, ASINH)
    for bid in (0, 1):
        want = np.median(mag[(rec.t < 600) & (rec.band == bid)])
        got = shift[0][(band[0] - COORDS[bid]).abs() < 1e-4]
        assert torch.allclose(got, torch.full_like(got, want), atol=1e-5)
    v2, sig2 = recentre(values, sig, shift, ASINH, SPEC)
    sel = (rec.t >= 400) & (rec.t < 650)
    assert np.allclose(0.2 * np.sinh(v2[0, :, 0].double().numpy()), mag[sel] - shift[0].numpy(), atol=1e-5)
    # the error bar keeps its size in magnitudes
    err_before = sig[0].double() * 0.2 * torch.sqrt(1 + torch.sinh(values[0, :, 0].double()) ** 2)
    err_after = sig2[0].double() * 0.2 * torch.sqrt(1 + torch.sinh(v2[0, :, 0].double()) ** 2)
    assert torch.allclose(err_before, err_after, atol=1e-6)


def test_the_future_does_not_move_the_input():
    """Two stars that differ only after day 600: the loader's whole-star median differs, the corrected input of the
    visible part (before day 600) does not."""
    out = []
    for jump in (0.0, 2.0):
        rec, mag = _star(jump=jump)
        for bid in (0, 1):  # what the data loader does: remove the median of the WHOLE light curve of each band
            sel = rec.band == bid
            m = mag.copy()
            m[sel] -= np.median(mag[sel])
            rec.y[sel] = np.arcsinh(m[sel] / 0.2)
        values, sig, band, t = _window(rec)
        shift = past_zero_points([rec], torch.tensor([0]), torch.tensor([400.0]), 200.0, band, COORDS, ASINH)
        v2, _ = recentre(values, sig, shift, ASINH, SPEC)
        out.append((values[0, t[0] < 200, 0], v2[0, t[0] < 200, 0]))
    assert not torch.allclose(out[0][0], out[1][0], atol=1e-3)  # the loader's input gives the future away
    assert torch.allclose(out[0][1], out[1][1], atol=1e-5)      # the corrected input does not


def test_a_band_without_a_past_point_keeps_its_zero_point():
    rec, _ = _star()
    rec.band[rec.t < 600] = 0
    values, sig, band, t = _window(rec)
    shift = past_zero_points([rec], torch.tensor([0]), torch.tensor([400.0]), 200.0, band, COORDS, ASINH)
    assert float(shift[0][(band[0] - 0.3).abs() < 1e-4].abs().max()) == 0.0
