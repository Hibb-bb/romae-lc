"""Score the class head of a supervised or fine-tuned run (``--supervised``, with or without ``--init-from``).

The usual class card throws the trained head away and fits a new probe on the frozen encoder. This script
scores the model as it was trained: the encoder with its own linear head (``cls_head`` in the checkpoint).
The head reads the pooled state of a window, which is what the latent caches hold, so the script only
applies the head to the two caches of the run (``experiments.eval.encode``; the test card makes them):

- a star's score is the mean over its valid windows of the head's output (``logits``), or of the class
  probabilities (``probs``); both are reported;
- the classes and the stars are those of the class card (the train classes without the anomaly classes),
  and the score is macro F1 and accuracy on validation and on test stars. Nothing is fitted here, so the
  labels the model saw are exactly those of its training run (``--label-share`` included);
- the head is trained with plain cross-entropy, which favours the common classes, while macro F1 counts every
  class the same. So each score is also given after the correction for class balance (``logits_bal``,
  ``probs_bal``): the log of a class's share of the train stars is taken off its output in every window.
  Nothing is fitted for it; the shares are counted on the train labels.

    python -m experiments.eval.head_score --ckpt experiments/runs/ft_enc2_zac/mae.pt
    -> experiments/results/head_score/ft_enc2_zac.json
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from experiments.data import ANOMALY_CLASSES
from experiments.eval.card_class import scores
from experiments.eval.common_eval import git_commit, star_tables, write_json


def log_shares(train_fine, classes: list) -> torch.Tensor:
    """The log of every head class's share of the train stars (a class without a train star counts as one star)."""
    fine = np.asarray(train_fine)
    n = torch.tensor([max(1, int((fine == c).sum())) for c in classes], dtype=torch.float32)
    return (n / n.sum()).log()


def star_outputs(z: torch.Tensor, rows: list, weight: torch.Tensor, bias: torch.Tensor) -> dict[str, np.ndarray]:
    """``{"logits", "probs"}``: per star, the mean over its windows (``rows`` into ``z``) of the head's output and
    of the class probabilities. A star without a valid window gets a row of ``-inf`` / zeros (it scores as wrong)."""
    n_out = weight.shape[0]
    logits, probs = np.full((len(rows), n_out), -np.inf, dtype=np.float32), np.zeros((len(rows), n_out), dtype=np.float32)
    for i, r in enumerate(rows):
        if len(r) == 0:
            continue
        out = z[torch.as_tensor(np.asarray(r))].float() @ weight.T + bias
        logits[i], probs[i] = out.mean(0).numpy(), out.softmax(1).mean(0).numpy()
    return dict(logits=logits, probs=probs)


def run(ckpt: str, latents: str | None = None, test_latents: str | None = None) -> dict:
    ckpt_path = Path(ckpt)
    saved = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if "cls_head" not in saved:
        raise SystemExit(f"{ckpt}: no class head (cls_head); this is not a --supervised run")
    weight, bias, classes, args = saved["cls_head"]["weight"].float(), saved["cls_head"]["bias"].float(), list(saved["classes"]), saved["args"]
    step = saved.get("step")
    del saved
    lat = latents or str(ckpt_path.parent / "latents.pt")
    lat_test = test_latents or str(ckpt_path.parent / "latents_test.pt")
    cache, tcache, tabs = star_tables(lat, lat_test)
    for c in (cache, tcache):  # the caches must be of this checkpoint: the head only fits its own encoder
        made = c["meta"].get("created", {}).get("encoder_step", step)
        if made != step or Path(str(c["meta"]["ckpt"])).parent.name != ckpt_path.parent.name or c["z"].shape[1] != weight.shape[1]:
            raise SystemExit(f"the caches are not of {ckpt} (run name, step or width differs); make them again")
    labels = sorted(set(tabs["train"]["fine"].tolist()) - set(ANOMALY_CLASSES))
    missing = [c for c in labels if c not in classes]
    if missing:
        raise SystemExit(f"the head has no output for the classes {missing}")
    cols = [classes.index(c) for c in labels]  # the head's outputs for the card's classes, in the card's order
    lab = {c: i for i, c in enumerate(labels)}
    shares = log_shares(tabs["train"]["fine"], classes)
    result = dict(ckpt=str(ckpt), step=step, commit=git_commit(), classes=labels, label_share=args.get("label_share", 1.0),
                  init_from=args.get("init_from"), latents=lat, test_latents=lat_test)
    for split, c in (("validation", cache), ("test", tcache)):
        t = tabs[split]
        keep = np.flatnonzero(np.isin(t["fine"], labels))
        y = np.array([lab[c_] for c_ in t["fine"][keep]])
        srows = [t["rows"][i] for i in keep]
        out = star_outputs(c["z"], srows, weight, bias)
        out.update({f"{k}_bal": v for k, v in star_outputs(c["z"], srows, weight, bias - shares).items()})
        result[split] = dict(n_stars=int(len(keep)), n_without_window=int(sum(len(t["rows"][i]) == 0 for i in keep)),
                             **{k: scores("class", torch.as_tensor(v[:, cols]), y, labels) for k, v in out.items()})
        print(f"[head] {split}: {len(keep)} stars | mean of outputs: macro F1 {result[split]['logits']['macro_f1']:.4f} acc "
              f"{result[split]['logits']['acc']:.4f} | mean of probabilities: macro F1 {result[split]['probs']['macro_f1']:.4f} "
              f"acc {result[split]['probs']['acc']:.4f} | corrected for class balance: macro F1 "
              f"{result[split]['logits_bal']['macro_f1']:.4f} / {result[split]['probs_bal']['macro_f1']:.4f}", flush=True)
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True, help="the checkpoint of a --supervised run (mae.pt)")
    p.add_argument("--latents", default=None, help="the train + validation cache (default <ckpt dir>/latents.pt)")
    p.add_argument("--test-latents", default=None, help="the test cache (default <ckpt dir>/latents_test.pt)")
    p.add_argument("--out", default=None, help="default experiments/results/head_score/<run>.json")
    a = p.parse_args(argv)
    result = run(a.ckpt, a.latents, a.test_latents)
    out = Path(a.out) if a.out else Path("experiments/results/head_score") / f"{Path(a.ckpt).parent.name}.json"
    write_json(out, result)
    print(f"[head] wrote {out}")
    return result


if __name__ == "__main__":
    main()
