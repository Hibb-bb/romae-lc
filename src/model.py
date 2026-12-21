"""RoMAE models for light curves (Zivanovic et al. 2025, arXiv:2505.20535).

A light curve is a set of observations; each observation is one token with a
value vector ``[C]`` (flux, optionally per-band descriptors) and a continuous
position vector ``[n_axes]`` (time, then wavelength coordinates), see
:mod:`src.tokenize`. Batches are padded to ``N`` tokens with a boolean
``pad_mask`` (True = padding).

* :class:`RoMAE` - encoder-only backbone returning a pooled embedding; the
  model to probe.
* :class:`RoMAEForPreTraining` - the paper's masked-autoencoding recipe:
  the encoder sees the visible tokens, a light decoder reconstructs the
  values of the masked tokens from MASK tokens at their positions.
* :class:`MaskedDecoder` - the decoder side of that recipe alone, as a head
  over an encoder owned by another model (a reconstruction term next to a
  world-model or JEPA loss on the same backbone).
* :class:`RoMAEForClassification` - encoder plus a linear head.
"""

from __future__ import annotations

from dataclasses import dataclass

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import rope as rope_lib
from .rope import BlockRope, Rotation
from .spectral import SpectralLayer
from .transformer import Transformer, TransformerConfig, attention_mask, config


def gen_mask(
    mask_ratio: float,
    pad_mask: torch.Tensor,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Random token mask for masked pretraining; True = masked.

    Each row masks ``ceil(n_real * mask_ratio)`` uniformly chosen real tokens.
    Rows are then equalised to the batch maximum by additionally masking
    trailing (padding) tokens, so boolean-index reshapes stay rectangular; the
    reconstruction loss ignores those padding targets.

    Args:
        mask_ratio: Fraction of real tokens to mask, in [0, 1].
        pad_mask: Bool ``[B, N]``, True where the token is padding (real
            tokens come first in every row).
        generator: Optional CPU generator for reproducible masks.
    """
    if not 0 <= mask_ratio <= 1:
        raise ValueError(f"mask_ratio must be in [0, 1], got {mask_ratio}")
    b, n = pad_mask.shape
    n_real = (~pad_mask).sum(1)
    k = (n_real * mask_ratio).ceil().long()
    scores = torch.rand(b, n, generator=generator).to(pad_mask.device)
    scores[pad_mask] = 2.0  # padding sorts last
    rank = scores.argsort(1).argsort(1)
    mask = rank < k[:, None]
    extra = k.max() - k  # equalise with trailing tokens
    idx = torch.arange(n, device=pad_mask.device)[None, :]
    return mask | (idx >= (n - extra)[:, None])


class KernelMix(nn.Module):
    """A kernel average over the points of one set, added to each point's own embedding.

    ``out_i = x_i + gate * (avg_i - x_i)``, where ``avg_i`` is a weighted mean of the ``x_j`` of the same set
    (the point itself included) and the weights of every kernel sum to 1::

        w_k(i, j)  ~  exp(-|t_i - t_j| / tau_k) * exp(-|lam_i - lam_j| / ell)
        avg_i = sum_k pi_k * sum_j w_k(i, j) x_j

    - ``taus``: the time scales in days. They are FIXED (a buffer). A learned time scale could grow until every
      point gets the average of its window, which is one code per window.
    - ``pi`` (learned): how much each time scale counts (softmax of ``scale_logits``, uniform at the start).
    - ``ell`` (learned, kept within 0.03 .. 3): the scale of the wavelength gap, in the units of the wavelength
      position (log wavelength).
    - ``gate`` (learned): ``gate_max * tanh(gate_raw)``, 0 at the start, never beyond ``gate_max``. At 0 the
      layer returns its input unchanged. With ``gate_max = 0.5`` a point always keeps at least half of itself.

    No error bar is in the weights: faint points have larger error bars, so such a mean leans to the bright
    part of the cycle. ``pad`` (True = not in the set) points get no weight in any other point's mean."""

    def __init__(self, time_scale: float, taus=(0.01, 0.1, 1.0, 10.0), ell: float = 0.25, gate_max: float = 0.5):
        super().__init__()
        self.time_scale, self.ell0, self.gate_max = float(time_scale), float(ell), float(gate_max)
        taus = [float(v) for v in taus]
        if not taus or min(taus) <= 0 or self.ell0 <= 0 or not 0 < self.gate_max <= 1:
            raise ValueError("KernelMix: taus and ell must be positive, gate_max within (0, 1]")
        self.register_buffer("taus", torch.tensor(taus, dtype=torch.float32))
        self.gate_raw = nn.Parameter(torch.zeros(()))
        self.scale_logits = nn.Parameter(torch.zeros(len(taus)))
        self.log_ell = nn.Parameter(torch.tensor(math.log(self.ell0)))

    @property
    def hparams(self) -> dict:
        return dict(time_scale=self.time_scale, taus=self.taus.tolist(), ell=self.ell0, gate_max=self.gate_max)

    @property
    def gate(self) -> torch.Tensor:
        return self.gate_max * torch.tanh(self.gate_raw)

    @property
    def ell(self) -> torch.Tensor:
        return self.log_ell.clamp(math.log(0.03), math.log(3.0)).exp()

    def numbers(self) -> dict:
        """The learned numbers, to log: the gate, the wavelength scale and the share of every time scale."""
        with torch.no_grad():
            pi = torch.softmax(self.scale_logits.float(), 0)
            out = dict(gate=float(self.gate), ell=float(self.ell))
            out.update({f"w{k}": float(p) for k, p in enumerate(pi)})
            return out

    def weights(self, positions: torch.Tensor, pad: torch.Tensor | None = None) -> torch.Tensor:
        """``[B, N, N]``: row i holds the weights of point i's mean (each row sums to 1)."""
        t = positions[:, 0].float() * self.time_scale
        logit = -(t[:, :, None] - t[:, None, :]).abs()[:, None] / self.taus.view(1, -1, 1, 1)  # [B, K, N, N]
        if positions.shape[1] > 1:
            lam = positions[:, 1].float()
            logit = logit - ((lam[:, :, None] - lam[:, None, :]).abs() / self.ell)[:, None]
        if pad is not None:
            n = pad.shape[1]
            off = pad[:, None, :] & ~torch.eye(n, dtype=torch.bool, device=pad.device)[None]  # a point always sees itself
            logit = logit.masked_fill(off[:, None], float("-inf"))
        pi = torch.softmax(self.scale_logits.float(), 0)
        return (torch.softmax(logit, -1) * pi.view(1, -1, 1, 1)).sum(1)

    def forward(self, x: torch.Tensor, positions: torch.Tensor, pad: torch.Tensor | None = None) -> torch.Tensor:
        """``x [B, N, D]``, ``positions [B, n_axes, N]`` (time axis 0, wavelength axis 1), ``pad [B, N]``."""
        with torch.autocast(x.device.type, enabled=False):
            xf = x.float()
            avg = self.weights(positions, pad) @ xf
            out = xf + self.gate * (avg - xf)
        return out.to(x.dtype)


def _init_weights(m: nn.Module) -> None:
    if isinstance(m, nn.Linear):
        nn.init.trunc_normal_(m.weight, std=0.02)
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    elif isinstance(m, nn.RMSNorm):
        nn.init.ones_(m.weight)


def _layouts(rope) -> list[list[dict]]:
    """A layout (list of block dicts) or a per-layer list of layouts as a
    list of layouts."""
    rope = list(rope)
    if not rope:
        raise ValueError("an explicit rope layout needs at least one block")
    if isinstance(rope[0], dict):
        return [rope]
    return [list(lay) for lay in rope]


class RoMAEBase(nn.Module):
    """Layers shared by all RoMAE models: value projection, CLS token,
    rotary layout and the transformer encoder.

    Args:
        encoder: Size name (see :data:`~src.transformer.SIZES`), dict of
            :class:`~src.transformer.TransformerConfig` fields, or a
            config.
        n_channels: Value channels per token.
        n_axes: Position axes per token (rows of ``positions``).
        rope: ``"axial"`` (equal p-RoPE split over the axes), ``"simplex"``
            (time axial + nD-RoPE simplex over the other axes), an explicit
            layout list (see :class:`~src.rope.BlockRope`), or a list
            of ``depth`` such layouts, one per encoder layer, so that the
            layers (and, through per-head ladders, the heads) resolve
            different timescales. :attr:`rope` is the first layer's block
            and :attr:`rope_layout` the description that rebuilds them all.
        rope_base: Rotary base of the time axis (axis 0) for the string
            layouts. Together with the time unit of the positions it sets the
            band of resolvable timescales, see :mod:`src.analysis`.
        p_rope: p-RoPE fraction for the string layouts.
        rope_timescales: Explicit time ladder for the string layouts, in
            position units and any spacing (overrides ``rope_base`` and the
            time block's ``p_rope``), e.g. ``TimeEncodingReport.timescales``.
        use_cls: Prepend a learned CLS token at position 0.
        attn_pool: Learned queries of an attention-pooling head over the
            encoder's outputs (:class:`AttnPool`); 0 = none. When present it,
            not the CLS, makes the window vector (:class:`RoMAE` with
            ``pool="attn"``, ``experiments.checkpoint.PooledEncoder``).
    """

    def __init__(
        self,
        encoder: str | dict | TransformerConfig = "small",
        n_channels: int = 1,
        n_axes: int = 2,
        rope: str | list[dict] | list[list[dict]] = "axial",
        rope_base: float = 10000.0,
        p_rope: float = 0.75,
        use_cls: bool = True,
        rope_timescales=None,
        abs_timescales=None,
        spectral: dict | None = None,
        attn_pool: int = 0,
        mix: dict | None = None,
    ):
        super().__init__()
        self.cfg = config(encoder)
        self.n_channels, self.n_axes, self.use_cls = n_channels, n_axes, use_cls
        if isinstance(rope, str):
            frac = None if rope == "axial" else 0.5
            layouts = [
                rope_lib.layout(
                    self.cfg.head_dim,
                    n_axes,
                    rope,
                    time_frac=frac,
                    time_base=rope_base,
                    p=p_rope,
                    time_timescales=rope_timescales,
                )
            ]
        else:
            if rope_timescales is not None:
                raise ValueError("rope_timescales only applies to the string layouts")
            layouts = _layouts(rope)
            if len(layouts) not in (1, self.cfg.depth):
                raise ValueError(
                    f"{len(layouts)} per-layer rope layouts for depth {self.cfg.depth}"
                )
        self.rope_layers = nn.ModuleList(
            BlockRope(self.cfg.head_dim, self.cfg.nhead, lay) for lay in layouts
        )
        for block in self.rope_layers:
            if block.n_axes > n_axes:
                raise ValueError(
                    f"rope layout uses {block.n_axes} axes, n_axes={n_axes}"
                )
        self.projection = nn.Linear(n_channels, self.cfg.d_model)
        # the kernel mix (off by default): each point's value embedding is mixed with those of its neighbours in
        # time and wavelength, see KernelMix. The callers of ``embed`` must then pass the padding.
        self.mix = KernelMix(**mix) if mix else None
        # Absolute time features (NeRF-style): sines and cosines of the time
        # since the window's start (position units, the CLS sits at 0) at
        # every timescale in ``abs_timescales``, projected and added to the
        # token embedding. The rotary blocks only ever see time differences,
        # so without this the token content is translation invariant and the
        # pooled latent has no way to hold the phase of the window.
        self.abs_proj = None
        if abs_timescales is not None:
            ts = torch.as_tensor([float(v) for v in abs_timescales], dtype=torch.float32)
            if ts.numel() == 0 or not torch.isfinite(ts).all() or (ts <= 0).any():
                raise ValueError("abs_timescales must be positive finite values")
            self.register_buffer("abs_timescales", ts)
            self.abs_proj = nn.Linear(2 * ts.numel(), self.cfg.d_model, bias=False)
        self.transformer = Transformer(self.cfg)
        # the spectral layer (a learned periodogram over the tokens, see
        # src.spectral) between encoder blocks, its summary on the CLS
        self.spectral = SpectralLayer(self.cfg.d_model, **spectral) if spectral else None
        if self.spectral is not None and not (0 <= self.spectral.after_layer <= self.cfg.depth):
            raise ValueError(f"spectral after_layer {self.spectral.after_layer} must be within 0..{self.cfg.depth}")
        self.cls = nn.Parameter(torch.zeros(self.cfg.d_model)) if use_cls else None
        self.n_attn_pool = int(attn_pool)
        self.attn_pool = AttnPool(self.cfg.d_model, self.n_attn_pool, self.cfg.nhead) if self.n_attn_pool > 0 else None
        self.apply(_init_weights)
        if self.cls is not None:
            nn.init.trunc_normal_(self.cls, std=0.02)

    @property
    def embed_dim(self) -> int:
        return self.cfg.d_model

    @property
    def rope(self) -> BlockRope:
        """The rotary block of the first layer (of every layer when shared)."""
        return self.rope_layers[0]

    @property
    def per_layer_rope(self) -> bool:
        """Whether every encoder layer has its own rotary block."""
        return len(self.rope_layers) > 1

    @property
    def rope_layout(self) -> list:
        """The layout (shared) or the per-layer list of layouts that rebuilds
        :attr:`rope_layers`; the ``rope`` entry of :attr:`hparams`."""
        if self.per_layer_rope:
            return [block.layout for block in self.rope_layers]
        return self.rope.layout

    @property
    def hparams(self) -> dict:
        """Constructor arguments that rebuild this backbone."""
        return dict(
            encoder=self.cfg,
            n_channels=self.n_channels,
            n_axes=self.n_axes,
            rope=self.rope_layout,
            use_cls=self.use_cls,
            abs_timescales=None if self.abs_proj is None else self.abs_timescales.tolist(),
            spectral=None if self.spectral is None else self.spectral.hparams,
            # only when present, so the constructors that take hparams but predate the head still work
            **({"attn_pool": self.n_attn_pool} if self.n_attn_pool > 0 else {}),
            **({"mix": self.mix.hparams} if self.mix is not None else {}),
        )

    def pool_vector(self, x: torch.Tensor, pad_mask: torch.Tensor | None) -> torch.Tensor:
        """The window vector ``[B, D]`` of encoder outputs ``x`` (CLS first when
        enabled): the attention-pooling head when present, else the CLS."""
        if self.attn_pool is not None:
            return self.attn_pool(x, pad_mask)
        return pool_tokens(x, pad_mask, "cls", self.use_cls)

    def run_transformer(self, x, positions, pad_mask, values=None):
        """The encoder blocks on ``x [B, L, d_model]``, with the spectral
        layer (when present) after block ``after_layer``; ``values [B, N,
        C]`` are the raw token values (no CLS row) it also reads."""
        rot, mask = self.rotations(positions), attention_mask(pad_mask)
        if self.spectral is None:
            return self.transformer(x, rot, mask)
        rots = list(rot) if isinstance(rot, (list, tuple)) else [rot] * len(self.transformer.layers)
        k = self.spectral.after_layer
        for layer, r in zip(self.transformer.layers[:k], rots[:k]):
            x = layer(x, r, mask)
        x = self.spectral(x, positions, pad_mask, has_cls=self.use_cls, values=values)
        for layer, r in zip(self.transformer.layers[k:], rots[k:]):
            x = layer(x, r, mask)
        return x

    def embed(self, values: torch.Tensor, positions: torch.Tensor, pad_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Token embeddings ``[B, N, d_model]`` of ``values [B, N, C]``: the
        value projection plus, with ``abs_timescales``, the absolute time
        features of ``positions [B, n_axes, N]`` (time axis 0, whose origin
        1.0 is the window's start). With the kernel mix, the value embeddings
        of the real points (``pad_mask`` False) are mixed with each other first."""
        x = self.projection(values)
        if self.mix is not None:
            x = self.mix(x, positions, pad_mask)
        if self.abs_proj is not None:
            ang = (positions[:, 0].float() - 1.0)[..., None] / self.abs_timescales
            feats = torch.cat([torch.sin(ang), torch.cos(ang)], -1)
            x = x + self.abs_proj(feats.to(x.dtype))
        return x

    def rotations(self, positions: torch.Tensor) -> Rotation | list[Rotation]:
        """The rotary tables for ``positions [B, n_axes, N]``: one
        :class:`~src.rope.Rotation` shared by the layers, or one per
        layer, as :class:`~src.transformer.Transformer` takes them."""
        if self.per_layer_rope:
            return [block.prepare(positions) for block in self.rope_layers]
        return self.rope.prepare(positions)

    def add_cls(self, x, positions, pad_mask):
        """Prepend the CLS token (position 0, never padding) if enabled."""
        if self.cls is None:
            return x, positions, pad_mask
        b = x.shape[0]
        x = torch.cat([self.cls.expand(b, 1, -1).to(x.dtype), x], dim=1)
        positions = torch.cat(
            [positions.new_zeros(b, positions.shape[1], 1), positions], 2
        )
        if pad_mask is not None:
            pad_mask = torch.cat([pad_mask.new_zeros(b, 1), pad_mask], dim=1)
        return x, positions, pad_mask

    def encode(self, values, positions, pad_mask=None):
        """Project, add CLS, run the encoder. Returns ``(tokens, pad_mask)``
        with ``tokens [B, 1 + N, d_model]`` (CLS first if enabled). Without a
        CLS token a batch with no tokens at all (``N == 0``) raises
        ``ValueError``."""
        x, positions, pad_mask = self.add_cls(
            self.embed(values, positions, pad_mask), positions, pad_mask
        )
        if x.shape[1] == 0:
            raise ValueError(
                "empty token batch: with use_cls=False the encoder needs at least "
                "one token in some row (an all-empty frame window; see FrameConfig)"
            )
        x = self.run_transformer(x, positions, pad_mask, values)
        return x, pad_mask


class AttnPool(nn.Module):
    """Attention pooling: ``n_queries`` learned queries attend over a window's
    token outputs (the CLS included as one more key, so a window with no
    real token still has something to read), and a linear map turns their
    concatenated answers into one ``[B, d_model]`` vector. The read-out of
    I-JEPA / V-JEPA's attentive probe, here trained with the encoder."""

    def __init__(self, d_model: int, n_queries: int = 4, nhead: int = 8):
        super().__init__()
        self.n_queries = int(n_queries)
        self.queries = nn.Parameter(torch.randn(self.n_queries, d_model) * 0.02)
        self.norm = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, nhead, batch_first=True)
        self.out = nn.Linear(self.n_queries * d_model, d_model)

    def forward(self, x: torch.Tensor, pad_mask: torch.Tensor | None = None) -> torch.Tensor:
        b = x.shape[0]
        k = self.norm(x)
        q = self.queries.to(k.dtype).expand(b, -1, -1)
        if pad_mask is not None and pad_mask.all(1).any():  # a row with no key at all: let it see everything (its output is ignored anyway)
            pad_mask = pad_mask & ~pad_mask.all(1, keepdim=True)
        y, _ = self.attn(q, k, k, key_padding_mask=pad_mask, need_weights=False)
        return self.out(y.reshape(b, -1))


def _check_pool(pool: str, use_cls: bool) -> None:
    if pool not in ("cls", "mean", "attn"):
        raise ValueError(f"pool must be 'cls', 'mean' or 'attn', got {pool!r}")
    if pool == "cls" and not use_cls:
        raise ValueError("pool='cls' requires use_cls=True")


def pool_tokens(
    x: torch.Tensor, pad_mask: torch.Tensor | None, pool: str, has_cls: bool
):
    """``"cls"`` returns token 0; ``"mean"`` averages the real non-CLS tokens."""
    if pool == "cls":
        return x[:, 0]
    tokens = x[:, 1:] if has_cls else x
    if pad_mask is None:
        return tokens.mean(1)
    real = (~pad_mask[:, 1:] if has_cls else ~pad_mask).to(x.dtype)
    return (tokens * real[..., None]).sum(1) / real.sum(1, keepdim=True).clamp(min=1)


class RoMAE(RoMAEBase):
    """RoMAE encoder as a pooled feature extractor ``[B, d_model]``.

    Args:
        pool: ``"cls"`` (needs ``use_cls``) or masked ``"mean"`` over tokens.
        **kwargs: See :class:`RoMAEBase`.
    """

    def __init__(self, pool: str = "cls", **kwargs):
        super().__init__(**kwargs)
        _check_pool(pool, self.use_cls)
        if pool == "attn" and self.attn_pool is None:
            raise ValueError("pool='attn' needs attn_pool > 0")
        self.pool = pool

    def forward(self, values, positions, pad_mask=None, return_tokens=False):
        """Encode a token batch.

        Args:
            values: ``[B, N, C]`` token values.
            positions: ``[B, n_axes, N]`` continuous positions.
            pad_mask: Optional bool ``[B, N]``, True = padding.
            return_tokens: Also return the per-token outputs ``[B, N, D]``
                (CLS dropped; padding rows are undefined).

        Returns:
            ``[B, D]`` pooled embedding, or ``(pooled, tokens)``.
        """
        x, pad = self.encode(values, positions, pad_mask)
        out = self.attn_pool(x, pad) if self.pool == "attn" else pool_tokens(x, pad, self.pool, self.use_cls)
        if return_tokens:
            return out, x[:, 1:] if self.use_cls else x
        return out


class RoMAEForClassification(RoMAEBase):
    """RoMAE encoder with a dropout + RMSNorm + linear head on the pooled token.

    Args:
        n_classes: Number of output logits.
        pool: ``"cls"`` (needs ``use_cls``) or masked ``"mean"`` over tokens.
        head_dropout: Dropout before the head norm.
        **kwargs: See :class:`RoMAEBase`.
    """

    def __init__(
        self, n_classes: int, pool: str = "cls", head_dropout: float = 0.0, **kwargs
    ):
        super().__init__(**kwargs)
        _check_pool(pool, self.use_cls)
        self.pool = pool
        self.head = nn.Sequential(
            nn.Dropout(head_dropout),
            nn.RMSNorm(self.cfg.d_model, eps=self.cfg.norm_eps),
            nn.Linear(self.cfg.d_model, n_classes),
        )
        self.head.apply(_init_weights)

    def forward(self, values, positions, pad_mask=None) -> torch.Tensor:
        """Logits ``[B, n_classes]``."""
        x, pad = self.encode(values, positions, pad_mask)
        return self.head(pool_tokens(x, pad, self.pool, self.use_cls))


@dataclass
class MAEOutput:
    """Masked-autoencoding forward result.

    Attributes:
        loss: Mean squared error over the real masked tokens.
        pred: Reconstructions ``[B, K, target_channels]`` of the masked tokens.
        target: Their true values, same shape.
        mask: The token mask ``[B, N]`` that was used (True = masked).
    """

    loss: torch.Tensor
    pred: torch.Tensor
    target: torch.Tensor
    mask: torch.Tensor
    #: the encoder's outputs ``[B, 1 + V, d_model]`` (CLS first) of the visible
    #: tokens, their positions ``[B, n_axes, 1 + V]`` and padding ``[B, 1 + V]``,
    #: for auxiliary heads on the encoder (per-token phase, the fold decoder)
    enc_tokens: "torch.Tensor | None" = None
    enc_positions: "torch.Tensor | None" = None
    enc_pad: "torch.Tensor | None" = None


def decoder_layout(enc_layout, enc_head_dim: int, dec_head_dim: int) -> list[dict]:
    """An encoder's rotary layout rescaled to a decoder head dimension.

    A per-layer list of layouts, or per-head ladders, are first folded into
    one shared layout by :func:`~src.rope.collapse_layout`. Every block
    after the first is rounded to its own channel unit (2 for axial, ``2 *
    (n_axes + 1)`` for a multi-axis simplex) and floored at the smallest
    size that keeps one active angle at its ``p``
    (:func:`~src.rope.min_axial_dim`,
    :func:`~src.rope.min_simplex_scales`); the first (time) block takes
    whatever is left. Explicit ladders (``timescales`` of an axial block,
    ``scales`` of a simplex block) are resampled in log space to the
    decoder block's number of active angles, ends kept
    (:func:`~src.rope.resample_ladder`).
    """
    enc, dec = enc_head_dim, dec_head_dim
    base = rope_lib.collapse_layout(enc_layout)
    blocks = [dict(spec) for spec in base]
    for spec in blocks[1:]:
        n, p = len(spec["axes"]), spec.get("p", 1.0)
        if spec["kind"] == "simplex" and n > 1:
            unit = 2 * (n + 1)
            floor = unit * rope_lib.min_simplex_scales(p)
        else:
            unit, floor = 2, rope_lib.min_axial_dim(p)
        spec["dim"] = max(floor, int(round(spec["dim"] * dec / enc / unit)) * unit)
    blocks[0]["dim"] = dec - sum(b["dim"] for b in blocks[1:])
    d_min = rope_lib.min_axial_dim(blocks[0].get("p", 1.0))
    if blocks[0]["dim"] < d_min or blocks[0]["dim"] % 2:
        raise ValueError(
            f"decoder head_dim {dec} too small for the rope layout at "
            f"p={blocks[0].get('p', 1.0)}"
        )
    for old, spec in zip(base, blocks):
        for key, unit in (("timescales", 2), ("scales", None)):
            if spec.get(key) is None:
                continue
            if unit is None:  # simplex: 2 (n + 1) channels per scale
                n = len(spec["axes"])
                unit = 2 * (n + 1) if n > 1 else 2
            slots_enc, slots_dec = old["dim"] // unit, spec["dim"] // unit
            n_new = max(1, int(round(len(spec[key]) * slots_dec / slots_enc)))
            spec[key] = rope_lib.resample_ladder(spec[key], min(n_new, slots_dec))
    return blocks


def _mae_head(enc_cfg: TransformerConfig, enc_layout, dec_cfg, target_channels: int):
    """The decoder-side modules of the masked-autoencoding recipe:
    ``(decoder, decoder_rope, encoder_to_decoder, mask_token, head)``."""
    decoder = Transformer(dec_cfg)
    decoder_rope = BlockRope(
        dec_cfg.head_dim,
        dec_cfg.nhead,
        decoder_layout(enc_layout, enc_cfg.head_dim, dec_cfg.head_dim),
    )
    encoder_to_decoder = nn.Linear(enc_cfg.d_model, dec_cfg.d_model)
    mask_token = nn.Parameter(torch.zeros(1, 1, dec_cfg.d_model))
    head = nn.Sequential(
        nn.RMSNorm(dec_cfg.d_model, eps=dec_cfg.norm_eps),
        nn.Linear(dec_cfg.d_model, target_channels),
    )
    for m in (decoder, encoder_to_decoder, head):
        m.apply(_init_weights)
    # Like the CLS token (and the MAE recipe): an exactly-zero MASK token
    # sits on the RMSNorm gradient singularity and is position-blind in
    # the first decoder layer.
    nn.init.trunc_normal_(mask_token, std=0.02)
    return decoder, decoder_rope, encoder_to_decoder, mask_token, head


def spectral_frequency(spectral, override: torch.Tensor | None = None, mode: str = "soft", local: int = 5) -> torch.Tensor:
    """``[B]`` cycles per day from the spectral layer's last logits
    (detached: see :class:`PhasorFeatures`), or ``override``. ``mode``:
    ``soft`` = the expectation of the softmax over all bins (blurred when
    the true peak, its aliases and harmonics are all lit); ``peak`` = the
    argmax bin; ``local`` = the softmax centroid within ``local`` bins of
    the argmax (sub-bin, and immune to the other peaks)."""
    if override is not None:
        return override.float()
    logits = spectral.last_logits
    if logits is None:
        raise RuntimeError("the spectral layer has not run yet")
    lg = logits.detach().float()
    idx = torch.arange(lg.shape[-1], device=lg.device, dtype=torch.float32)
    if mode == "soft":
        p = torch.softmax(lg, -1)
        coord = (p * idx).sum(-1)
    else:
        am = lg.argmax(-1)
        if mode == "peak":
            coord = am.float()
        else:
            k = int(local)
            offs = torch.arange(-k, k + 1, device=lg.device)
            pos = (am[:, None] + offs[None]).clamp(0, lg.shape[-1] - 1)  # [B, 2k+1]
            w = torch.softmax(lg.gather(1, pos), -1)
            coord = (w * pos.float()).sum(-1)
    return torch.exp(spectral.log_f0 + spectral.step * coord)


def phase_rope_layout(layout: list[dict], harmonics: int, axis: int) -> list[dict]:
    """The decoder layout with ``2 * harmonics`` channels of the time block
    given to a new axial block on position axis ``axis`` (the phase in
    cycles at the encoder's own frequency estimate): angle ``2 pi k phase``
    for ``k = 1..harmonics``, so tokens at the same phase of the star's
    cycle line up in attention without anything to learn."""
    out = [dict(b) for b in layout]
    d = 2 * int(harmonics)
    out[0]["dim"] -= d
    if out[0]["dim"] < 4:
        raise ValueError("the time block is too small for the phase rope")
    if out[0].get("timescales") is not None:
        ts = out[0]["timescales"]
        if len(ts) > out[0]["dim"] // 2:
            out[0]["timescales"] = rope_lib.resample_ladder(ts, out[0]["dim"] // 2)
    out.append({"kind": "axial", "axes": [axis], "dim": d, "timescales": [1.0 / (2 * math.pi * k) for k in range(1, harmonics + 1)]})
    return out


class PhasorFeatures(nn.Module):
    """Sine and cosine of every decoder token's time at the encoder's OWN
    period estimate (the soft peak of the spectral layer's reader over its
    frequency bins) and ``harmonics`` multiples of it, through a linear map
    with a small random start.
    Gives the decoder the phase of every hidden or query token as a lookup
    instead of modular arithmetic it would have to invent. The estimate is
    detached (see ``frequency``). Nothing outside the observations enters
    (label-free at inference)."""

    def __init__(self, harmonics: int, d_model: int, init_std: float = 0.02):
        super().__init__()
        self.harmonics = int(harmonics)
        self.proj = nn.Linear(2 * self.harmonics, d_model)
        # a small random start, not zero: with a zero map the decoder has to grow the map and learn to compare
        # the features at the same time, and in the sine test that transition came late or not at all
        nn.init.trunc_normal_(self.proj.weight, std=init_std)
        nn.init.zeros_(self.proj.bias)
        self.last_freq: torch.Tensor | None = None
        self.override: torch.Tensor | None = None  # ``[B]`` frequencies to use instead of the estimate (tests: the true one)

    def frequency(self, spectral) -> torch.Tensor:
        """``[B]`` cycles per day (see :func:`spectral_frequency`)."""
        return spectral_frequency(spectral, self.override, getattr(self, "mode", "soft"))

    def forward(self, x: torch.Tensor, t_days: torch.Tensor, spectral) -> torch.Tensor:
        """``x [B, L, d]`` + the features of ``t_days [B, L]``."""
        f = self.frequency(spectral)
        self.last_freq = f.detach()
        k = torch.arange(1, self.harmonics + 1, device=x.device, dtype=torch.float32)
        ph = (2 * math.pi) * t_days.float()[..., None] * f[:, None, None] * k  # [B, L, H]
        feats = torch.cat([torch.cos(ph), torch.sin(ph)], -1)
        return x + self.proj(feats).to(x.dtype)


def _mae_forward(
    encoder: RoMAEBase,
    parts,
    mask_ratio: float,
    target_channels: int,
    values,
    positions,
    pad_mask=None,
    mask=None,
    weight=None,
    target_values=None,
) -> MAEOutput:
    """Mask, encode the visible tokens with ``encoder``, decode the masked
    ones with the modules of ``parts`` (see :func:`_mae_head`). ``weight
    [B, N]`` (optional) weights every token's squared error in the loss
    (e.g. ``1 / sigma^2``); the loss is then the weighted mean over the
    real masked tokens. ``target_values [B, N]`` or ``[B, N, target_channels]``
    (optional) replaces the token values as the reconstruction target (e.g.
    a smooth fit of the window in place of the noisy observations); the
    encoder still sees the values."""
    b, n, _ = values.shape
    if pad_mask is None:
        pad_mask = torch.zeros(b, n, dtype=torch.bool, device=values.device)
    if mask is None:
        mask = gen_mask(mask_ratio, pad_mask)
    pos_t = positions.transpose(1, 2)  # [B, N, n_axes]

    def split(t, m):
        return t[m].reshape(b, -1, *t.shape[2:])

    if target_values is None:
        target = split(values[..., :target_channels], mask)
    else:
        tv = target_values if target_values.dim() == 3 else target_values[..., None]
        target = split(tv[..., :target_channels].to(values.dtype), mask)
    if target.shape[1] == 0:
        raise ValueError("mask selects no tokens; nothing to reconstruct")
    m_pos, m_pad = split(pos_t, mask).transpose(1, 2), split(pad_mask, mask)
    v_pos, v_pad = split(pos_t, ~mask).transpose(1, 2), split(pad_mask, ~mask)
    x = encoder.embed(split(values, ~mask), v_pos, v_pad)

    v_values = split(values, ~mask)
    x, v_pos, v_pad = encoder.add_cls(x, v_pos, v_pad)
    x = encoder.run_transformer(x, v_pos, v_pad, v_values)
    enc_tokens = x
    x = parts.encoder_to_decoder(x)

    k = target.shape[1]
    x = torch.cat([x, parts.mask_token.expand(b, k, -1).to(x.dtype)], dim=1)
    pos = torch.cat([v_pos, m_pos], dim=2)
    pad = torch.cat([v_pad, m_pad], dim=1)
    phasor = getattr(parts, "phasor", None)
    if phasor is not None:
        if getattr(encoder, "spectral", None) is None:
            raise RuntimeError("phasor features need the encoder's spectral layer")
        x = phasor(x, (pos[:, 0].float() - 1.0) * encoder.spectral.time_scale, encoder.spectral)
    if getattr(parts, "phase_rope", 0):
        # the phase in cycles at the encoder's own frequency as one more position axis of the decoder's rotary encoding
        f = spectral_frequency(encoder.spectral, getattr(parts, "phase_override", None), getattr(parts, "phase_freq", "soft"))
        t_days = (pos[:, 0].float() - 1.0) * encoder.spectral.time_scale
        pos = torch.cat([pos, (f[:, None] * t_days)[:, None].to(pos.dtype)], 1)
    x = parts.decoder(x, parts.decoder_rope.prepare(pos), attention_mask(pad))
    pred = parts.head(x[:, -k:])

    real = (~m_pad).to(pred.dtype)[..., None]
    if weight is not None:
        real = real * split(weight.to(pred.dtype)[..., None], mask)
    loss = (F.mse_loss(pred.float(), target.float(), reduction="none") * real.float()).sum()
    loss = loss / (real.float().sum() * target_channels).clamp(min=1e-8)
    return MAEOutput(loss=loss, pred=pred, target=target, mask=mask, enc_tokens=enc_tokens, enc_positions=v_pos, enc_pad=v_pad)


class RoMAEForPreTraining(RoMAEBase):
    """Masked autoencoding with a light decoder (the RoMAE pretraining recipe).

    The encoder sees only the visible tokens (plus CLS). Their outputs are
    projected to the decoder width and concatenated with a learned MASK token
    for every masked position; the decoder attends over all of them with the
    same continuous rotary encoding, and a linear head predicts the masked
    values. The paper masks 50% of the tokens for time series and uses the
    ``tiny-shallow`` decoder.

    Args:
        decoder: Decoder size name, dict or config.
        mask_ratio: Fraction of real tokens to mask when no mask is given,
            in (0, 1]; there must be something to reconstruct.
        target_channels: Leading value channels to reconstruct (1 = flux
            only, so appended band descriptors are never a target).
        **kwargs: See :class:`RoMAEBase`.
    """

    def __init__(
        self,
        decoder: str | dict | TransformerConfig = "tiny-shallow",
        mask_ratio: float = 0.5,
        target_channels: int = 1,
        phasor: int = 0,
        phase_rope: int = 0,
        phasor_init: float = 0.02,
        phase_freq: str = "soft",
        **kwargs,
    ):
        super().__init__(**kwargs)
        if not 0 < mask_ratio <= 1:
            raise ValueError(f"mask_ratio must be in (0, 1], got {mask_ratio}")
        self.mask_ratio, self.target_channels = mask_ratio, target_channels
        self.dec_cfg = config(decoder)
        (
            self.decoder,
            self.decoder_rope,
            self.encoder_to_decoder,
            self.mask_token,
            self.head,
        ) = _mae_head(self.cfg, self.rope_layout, self.dec_cfg, target_channels)
        # decoder tokens carry the phase at the encoder's own period estimate (see PhasorFeatures)
        if (phasor or phase_rope) and self.spectral is None:
            raise ValueError("phasor features and the phase rope need the spectral layer")
        self.phasor = PhasorFeatures(phasor, self.dec_cfg.d_model, phasor_init) if phasor else None
        self.phasor_init = float(phasor_init)
        # the phase at the encoder's own frequency as a rotary axis of the decoder (see phase_rope_layout)
        self.phase_rope, self.phase_override = int(phase_rope), None
        self.phase_freq = str(phase_freq)  # how the rope / the phasor read the frequency off the spectral logits
        if phase_rope:
            self.decoder_rope = BlockRope(self.dec_cfg.head_dim, self.dec_cfg.nhead, phase_rope_layout(self._decoder_layout(), phase_rope, self.n_axes))

    def _decoder_layout(self) -> list[dict]:
        """The encoder's layout rescaled to the decoder head dimension, see
        :func:`decoder_layout`."""
        return decoder_layout(
            self.rope_layout, self.cfg.head_dim, self.dec_cfg.head_dim
        )

    def forward(self, values, positions, pad_mask=None, mask=None, weight=None, target_values=None) -> MAEOutput:
        """Mask, encode the visible tokens, decode the masked ones.

        Args:
            values: ``[B, N, C]`` token values.
            positions: ``[B, n_axes, N]`` continuous positions.
            pad_mask: Optional bool ``[B, N]``, True = padding.
            mask: Optional bool ``[B, N]`` token mask with the same number of
                True entries per row, at least one (see :func:`gen_mask`);
                sampled from ``mask_ratio`` when omitted.
            weight: Optional ``[B, N]`` per-token loss weights (see
                :func:`_mae_forward`).
        """
        return _mae_forward(
            self,
            self,
            self.mask_ratio,
            self.target_channels,
            values,
            positions,
            pad_mask,
            mask,
            weight,
            target_values,
        )

    def backbone(self, pool: str = "cls") -> RoMAE:
        """A :class:`RoMAE` encoder initialised from the pretrained weights.
        With an attention-pooling head, ``"cls"`` means that head (it replaces
        the CLS as the window vector)."""
        if pool == "cls" and self.attn_pool is not None:
            pool = "attn"
        model = RoMAE(pool=pool, **self.hparams)
        model.projection.load_state_dict(self.projection.state_dict())
        if self.abs_proj is not None:
            model.abs_proj.load_state_dict(self.abs_proj.state_dict())
        model.transformer.load_state_dict(self.transformer.state_dict())
        if self.spectral is not None:
            model.spectral.load_state_dict(self.spectral.state_dict())
        if self.cls is not None:
            model.cls.data.copy_(self.cls.data)
        if self.attn_pool is not None:
            model.attn_pool.load_state_dict(self.attn_pool.state_dict())
        return model


class MaskedDecoder(nn.Module):
    """The decoder side of :class:`RoMAEForPreTraining` as a head over an
    encoder that belongs to another model.

    The encoder is not registered here (its parameters stay with their
    owner, e.g. the ``backbone`` of a world model),
    it is passed to :meth:`forward`, so a masked reconstruction loss can be
    added to any objective trained on the same backbone. The decoder's
    rotary layout is the encoder's, rescaled by :func:`decoder_layout`
    (per-head and per-layer ladders collapsed to one), so build it after the
    encoder and rebuild it from the same encoder with :attr:`hparams`.

    Args:
        encoder: The :class:`RoMAEBase` whose outputs are decoded.
        decoder: Decoder size name, dict or config.
        mask_ratio: Fraction of real tokens to mask when no mask is given.
        target_channels: Leading value channels to reconstruct.
    """

    def __init__(
        self,
        encoder: RoMAEBase,
        decoder: str | dict | TransformerConfig = "tiny-shallow",
        mask_ratio: float = 0.5,
        target_channels: int = 1,
    ):
        super().__init__()
        if not 0 < mask_ratio <= 1:
            raise ValueError(f"mask_ratio must be in (0, 1], got {mask_ratio}")
        self.mask_ratio, self.target_channels = mask_ratio, target_channels
        self.dec_cfg = config(decoder)
        (
            self.decoder,
            self.decoder_rope,
            self.encoder_to_decoder,
            self.mask_token,
            self.head,
        ) = _mae_head(encoder.cfg, encoder.rope_layout, self.dec_cfg, target_channels)

    @property
    def hparams(self) -> dict:
        """Constructor arguments after ``encoder``."""
        return dict(
            decoder=self.dec_cfg,
            mask_ratio=self.mask_ratio,
            target_channels=self.target_channels,
        )

    def forward(
        self, encoder: RoMAEBase, values, positions, pad_mask=None, mask=None
    ) -> MAEOutput:
        """Mask, encode the visible tokens with ``encoder``, decode the masked
        ones; arguments as :meth:`RoMAEForPreTraining.forward`."""
        return _mae_forward(
            encoder,
            self,
            self.mask_ratio,
            self.target_channels,
            values,
            positions,
            pad_mask,
            mask,
        )
