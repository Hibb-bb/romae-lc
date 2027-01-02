"""Test card 1: class macro F1 with the star-level attention probe.

Learned queries attend over a star's frozen window latents (instead of averaging them), then a small
head predicts the fine class (13 classes, the anomaly classes left out). Control: the same head on the
plain mean of the window latents ("mean"), so the table separates what attention adds from what a
trained head adds. The random forest on the mean (``experiments.eval.classify_rf``) is the reference number.

Splits: fit on train, pick the epoch on validation (macro F1), score on test; three seeds.

The same probe with one output predicts log10 of the catalogue period: that is half of test card 2
(``experiments.eval.card_period``), which calls ``star_probe`` here with ``task="logp"``.

    python -m experiments.eval.card_class --latents L.pt --test-latents L_test.pt --out DIR
"""
from __future__ import annotations

import argparse, json, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from experiments.data import ANOMALY_CLASSES
from experiments.eval.common_eval import eval_device, star_tables, write_json


def add_probe_args(p):
    """The settings of the star probe (shared with ``card_period`` and ``test_card``)."""
    p.add_argument("--pools", nargs="+", default=["attn", "mean"])
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 100, 200])
    p.add_argument("--epochs", type=int, default=60, help="the jobs use 40")
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--queries", type=int, default=4)
    p.add_argument("--max-windows", type=int, default=64, help="windows drawn per star and step in training (all of them at evaluation)")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=0.05)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--select", choices=("validation", "last"), default="validation",
                   help="which epoch of the star probe is scored. validation: the one that was best on the validation stars (uses their labels). "
                   "last: the last one, after a fixed number of --epochs; no validation label is used (the few-label table)")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--latents", required=True, help="cache with the train and validation splits (experiments.eval.encode)")
    p.add_argument("--test-latents", required=True, help="cache with the test split")
    p.add_argument("--out", required=True, help="folder; results.json is written there")
    add_probe_args(p)
    return p.parse_args(argv)


class StarProbe(nn.Module):
    """Window latents [B, W, D] (pad True = no window) -> [B, out]."""

    def __init__(self, d_in, n_out, hidden=256, queries=4, pool="attn", dropout=0.1):
        super().__init__()
        self.pool = pool
        self.inp = nn.Sequential(nn.Linear(d_in, hidden), nn.GELU(), nn.LayerNorm(hidden))
        if pool == "attn":
            self.q = nn.Parameter(torch.randn(queries, hidden) * 0.02)
            self.attn = nn.MultiheadAttention(hidden, 4, batch_first=True, dropout=dropout)
            d_pool = queries * hidden
        else:
            d_pool = hidden
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d_pool, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, n_out))

    def forward(self, z, pad):
        h = self.inp(z)
        if self.pool == "attn":
            y, _ = self.attn(self.q.expand(h.shape[0], -1, -1), h, h, key_padding_mask=pad, need_weights=False)
            v = y.reshape(h.shape[0], -1)
        else:
            real = (~pad).float()[..., None]
            v = (h * real).sum(1) / real.sum(1).clamp(min=1)
        return self.head(v)


def batches(Z, rows, idx, max_w, rng, train):
    """Pad the window sets of stars ``idx``; in training at most ``max_w`` random windows per star."""
    sets = []
    for i in idx:
        r = rows[i]
        if train and len(r) > max_w:
            r = rng.choice(r, max_w, replace=False)
        sets.append(r)
    W = max(len(r) for r in sets)
    z = torch.zeros(len(idx), W, Z.shape[1])
    pad = torch.ones(len(idx), W, dtype=torch.bool)
    for k, r in enumerate(sets):
        z[k, : len(r)] = Z[torch.as_tensor(np.asarray(r))]
        pad[k, : len(r)] = False
    return z, pad


def scores(task, pred, y, labels=None):
    if task == "class":
        from sklearn.metrics import accuracy_score, f1_score
        p = pred.argmax(1)
        return dict(macro_f1=float(f1_score(y, p, average="macro", labels=list(range(len(labels))), zero_division=0)), acc=float(accuracy_score(y, p)))
    p = pred[:, 0]
    rel = np.abs(10 ** (p - y) - 1)
    return dict(r2=float(1 - np.mean((p - y) ** 2) / np.var(y)), rec1=float(np.mean(rel < 0.01)), rec10=float(np.mean(rel < 0.1)),
                med_dex=float(np.median(np.abs(p - y))))


def probe_inputs(latents, test_latents):
    """What the star probe needs from the two caches: the star tables, the window latents standardised
    with the train statistics, and the class names (the train classes without the anomaly classes;
    a star marked by ``anom_flag`` wears a parent class, which is scored)."""
    cache, tcache, tabs = star_tables(latents, test_latents)
    labels = sorted(set(tabs["train"]["fine"].tolist()) - set(ANOMALY_CLASSES))
    Ztr = cache["z"].float()
    tr_rows = np.concatenate([np.asarray(r) for r in tabs["train"]["rows"]])
    mu, sd = Ztr[tr_rows].mean(0), Ztr[tr_rows].std(0) + 1e-6
    Z = {"train": (Ztr - mu) / sd, "test": (tcache["z"].float() - mu) / sd}
    Z["validation"] = Z["train"]
    return tabs, Z, labels


def star_probe(task, tabs, Z, labels, hp, dev=None, t0=None, preds=None):
    """Fit the probe for one task (``class`` or ``logp``), every pool and seed of ``hp``.
    Returns ``{"<task>/<pool>": dict(seeds=[...], mean_std={...})}`` with the TEST scores of the epoch
    that was best on validation (``val_best``).

    ``preds``: a dict that is filled with what the probe says for every test star, when given:
    ``preds["<task>/<pool>"] = dict(sel=the rows of tabs["test"] that are scored, y=their true value,
    pred=[one array per seed])``; ``pred`` is the class index (``class``) or log10 of the period (``logp``).
    The scores are the same with and without it."""
    dev = dev or eval_device()
    t0 = t0 or time.time()
    lab = {l: i for i, l in enumerate(labels)}
    results = {}
    sel, ys = {}, {}
    for s, t in tabs.items():
        if task == "class":
            # a star marked by anom_flag wears the label of a parent class and is scored as one
            # (decision of 2026-12-09); only a fine label of ANOMALY_CLASSES stays out, via `labels`
            keep = np.isin(t["fine"], labels)
            ys[s] = np.array([lab.get(c, -1) for c in t["fine"]])
        else:
            keep = np.isfinite(t["logp"])
            ys[s] = t["logp"].astype(np.float32)
        sel[s] = np.flatnonzero(keep)
    n_out = len(labels) if task == "class" else 1
    if task == "class":
        cnt = np.bincount(ys["train"][sel["train"]], minlength=n_out).astype(float)
        cw = torch.tensor((cnt.sum() / np.maximum(cnt, 1)) ** 0.5, dtype=torch.float32, device=dev)  # sqrt inverse frequency
        cw = cw / cw.mean()
    else:
        ymu, ysd = float(ys["train"][sel["train"]].mean()), float(ys["train"][sel["train"]].std())
    for pool in hp.pools:
        per_seed = []
        for seed in hp.seeds:
            torch.manual_seed(seed)
            rng = np.random.default_rng(seed)
            net = StarProbe(Z["train"].shape[1], n_out, hp.hidden, hp.queries, pool, hp.dropout).to(dev)
            opt = torch.optim.AdamW(net.parameters(), lr=hp.lr, weight_decay=hp.wd)
            n_tr = len(sel["train"])
            steps = hp.epochs * ((n_tr + hp.batch_size - 1) // hp.batch_size)
            sch = torch.optim.lr_scheduler.OneCycleLR(opt, hp.lr, total_steps=steps, pct_start=0.1)

            def predict(split):
                net.eval()
                outs = []
                with torch.no_grad():
                    for k in range(0, len(sel[split]), 512):
                        idx = sel[split][k : k + 512]
                        z, pad = batches(Z[split], tabs[split]["rows"], idx, 0, rng, False)
                        outs.append(net(z.to(dev), pad.to(dev)).float().cpu())
                net.train()
                o = torch.cat(outs).numpy()
                return o if task == "class" else o * ysd + ymu

            last = getattr(hp, "select", "validation") == "last"  # a fixed number of epochs, no validation label used
            best, best_state = -np.inf, None
            for ep in range(hp.epochs):
                perm = rng.permutation(sel["train"])
                for k in range(0, n_tr, hp.batch_size):
                    idx = perm[k : k + hp.batch_size]
                    z, pad = batches(Z["train"], tabs["train"]["rows"], idx, hp.max_windows, rng, True)
                    o = net(z.to(dev), pad.to(dev))
                    y = torch.as_tensor(ys["train"][idx], device=dev)
                    loss = F.cross_entropy(o, y.long(), weight=cw) if task == "class" else F.smooth_l1_loss(o[:, 0], (y.float() - ymu) / ysd, beta=0.1)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    opt.step()
                    sch.step()
                if last:
                    continue
                v = scores(task, predict("validation"), ys["validation"][sel["validation"]], labels)
                key = v["macro_f1"] if task == "class" else v["r2"]
                if key > best:
                    best, best_state = key, {k_: t_.detach().clone() for k_, t_ in net.state_dict().items()}
            if not last:
                net.load_state_dict(best_state)
            out_te = predict("test")
            te = scores(task, out_te, ys["test"][sel["test"]], labels)
            if preds is not None:
                slot = preds.setdefault(f"{task}/{pool}", dict(sel=sel["test"].copy(), y=ys["test"][sel["test"]].copy(), pred=[]))
                slot["pred"].append(out_te.argmax(1) if task == "class" else out_te[:, 0].copy())
            if not last:
                te["val_best"] = float(best)
            per_seed.append(te)
            print(f"[{task}/{pool}] seed {seed}: test {json.dumps({k: round(v, 4) for k, v in te.items()})}  ({time.time() - t0:.0f}s)", flush=True)
        agg = {k: [float(np.mean([p[k] for p in per_seed])), float(np.std([p[k] for p in per_seed]))] for k in per_seed[0]}
        results[f"{task}/{pool}"] = dict(seeds=per_seed, mean_std=agg)
        print(f"[{task}/{pool}] TEST " + "  ".join(f"{k} {m:.4f} ± {s:.4f}" for k, (m, s) in agg.items()), flush=True)
    return results


#: The strengths of the L2 penalty the linear probe tries; the one that is best on validation is kept.
LINEAR_L2 = (1e-5, 1e-4, 1e-3, 1e-2, 1e-1)


def linear_probe(task, tabs, labels, dev=None, t0=None, preds=None, l2s=LINEAR_L2):
    """The linear probe: ONE linear layer on the star vector (the mean of the star's valid window latents,
    ``tabs[split]["mean"]``, standardised with the train stars). No hidden layer and no random seed.

    ``class``: multinomial logistic regression with balanced class weights (L-BFGS on all train stars).
    ``logp``: ridge regression on log10 of the period (closed form). The L2 strength is the one of ``l2s``
    that is best on the validation stars (macro F1 / R2). Returns and fills ``preds`` as :func:`star_probe`,
    with the key ``"<task>/linear"`` and one "seed" (the fit has no randomness)."""
    dev = dev or eval_device()
    t0 = t0 or time.time()
    lab = {l: i for i, l in enumerate(labels)}
    sel, ys, X = {}, {}, {}
    for s, t in tabs.items():
        if task == "class":
            keep = np.isin(t["fine"], labels)
            ys[s] = np.array([lab.get(c, -1) for c in t["fine"]])
        else:
            keep = np.isfinite(t["logp"])
            ys[s] = t["logp"].astype(np.float32)
        sel[s] = np.flatnonzero(keep)
    tr = torch.as_tensor(np.asarray(tabs["train"]["mean"])[sel["train"]], dtype=torch.float64, device=dev)
    mu, sd = tr.mean(0), tr.std(0) + 1e-6
    for s in tabs:
        X[s] = (torch.as_tensor(np.asarray(tabs[s]["mean"])[sel[s]], dtype=torch.float64, device=dev) - mu) / sd
    n, d = X["train"].shape
    if task == "class":
        y = torch.as_tensor(ys["train"][sel["train"]], device=dev).long()
        cnt = torch.bincount(y, minlength=len(labels)).double()
        w = (len(y) / (len(labels) * cnt.clamp_min(1)))[y]  # balanced: every class weighs the same in total

        def fit(l2):
            W = torch.zeros(d + 1, len(labels), dtype=torch.float64, device=dev, requires_grad=True)
            opt = torch.optim.LBFGS([W], lr=1.0, max_iter=300, history_size=20, tolerance_grad=1e-7, tolerance_change=1e-10, line_search_fn="strong_wolfe")

            def closure():
                opt.zero_grad()
                loss = (F.cross_entropy(X["train"] @ W[:d] + W[d], y, reduction="none") * w).sum() / w.sum() + 0.5 * l2 * (W[:d] ** 2).sum()
                loss.backward()
                return loss

            opt.step(closure)
            W = W.detach()
            return lambda split: (X[split] @ W[:d] + W[d]).float().cpu().numpy()
    else:
        y = torch.as_tensor(ys["train"][sel["train"]], dtype=torch.float64, device=dev)
        ymu = y.mean()
        gram, xty = X["train"].T @ X["train"] / n, X["train"].T @ (y - ymu) / n

        def fit(l2):
            W = torch.linalg.solve(gram + l2 * torch.eye(d, dtype=torch.float64, device=dev), xty)
            return lambda split: ((X[split] @ W + ymu)[:, None]).float().cpu().numpy()

    best, best_l2, best_fn = -np.inf, None, None
    for l2 in l2s:
        fn = fit(l2)
        v = scores(task, fn("validation"), ys["validation"][sel["validation"]], labels)
        key = v["macro_f1"] if task == "class" else v["r2"]
        if key > best:
            best, best_l2, best_fn = key, l2, fn
    out_te = best_fn("test")
    te = scores(task, out_te, ys["test"][sel["test"]], labels)
    if preds is not None:
        preds[f"{task}/linear"] = dict(sel=sel["test"].copy(), y=ys["test"][sel["test"]].copy(), pred=[out_te.argmax(1) if task == "class" else out_te[:, 0].copy()])
    te["val_best"], te["l2"] = float(best), float(best_l2)
    agg = {k: [float(v), 0.0] for k, v in te.items()}
    print(f"[{task}/linear] test {json.dumps({k: round(v, 5) for k, v in te.items()})}  ({time.time() - t0:.0f}s)", flush=True)
    return {f"{task}/linear": dict(seeds=[te], mean_std=agg)}


def run(args, tasks=("class",), inputs=None):
    """The probe for ``tasks`` on the caches of ``args``. ``inputs``: the result of ``probe_inputs`` when
    the caller has loaded it already. Returns the results dict (also what results.json holds)."""
    t0 = time.time()
    dev = eval_device()
    tabs, Z, labels = inputs or probe_inputs(args.latents, args.test_latents)
    print(f"loaded in {time.time() - t0:.0f}s; {len(labels)} classes; stars {[(s, len(t['fine'])) for s, t in tabs.items()]}; device {dev}", flush=True)
    results = {"latents": args.latents, "labels": labels}
    for task in tasks:
        results.update(star_probe(task, tabs, Z, labels, args, dev, t0))
    return results


def main(argv=None):
    args = parse_args(argv)
    results = run(args)
    out = Path(args.out)
    write_json(out / "results.json", results)
    print("wrote", out / "results.json")
    return results


if __name__ == "__main__":
    main()
