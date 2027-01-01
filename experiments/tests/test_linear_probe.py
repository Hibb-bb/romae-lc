"""The linear probe (card_class.linear_probe, card_xsurvey --probe linear)."""
import json

import numpy as np

from experiments.eval import card_class, card_xsurvey
from experiments.tests.test_xsurvey import PROBE, caches, ckpt, roots  # noqa: F401  (fixtures)


def _tabs(rng, n, w, names):
    """Star tables whose class and log period are linear in the star vector."""
    out = {}
    for split, m in (("train", n), ("validation", n // 4), ("test", n // 4)):
        x = rng.normal(size=(m, w.shape[0])).astype(np.float32)
        cls = (x @ w).argmax(1)
        out[split] = dict(mean=x, fine=np.array([names[c] for c in cls]), logp=(0.3 * x[:, 0] - 0.2 * x[:, 1]).astype(np.float32))
    return out


def test_linear_probe_recovers_a_linear_rule():
    rng = np.random.default_rng(0)
    names = ["a", "b", "c"]
    tabs = _tabs(rng, 1200, rng.normal(size=(6, 3)), names)
    tabs["test"]["logp"][:5] = np.nan  # stars without a period are left out of the period probe
    preds = {}
    res = card_class.linear_probe("class", tabs, names, dev="cpu", preds=preds)
    assert set(res) == {"class/linear"}
    assert res["class/linear"]["mean_std"]["macro_f1"][0] > 0.93
    assert preds["class/linear"]["pred"][0].shape == (len(tabs["test"]["fine"]),)
    res = card_class.linear_probe("logp", tabs, names, dev="cpu", preds=preds)
    assert res["logp/linear"]["mean_std"]["r2"][0] > 0.99
    assert len(preds["logp/linear"]["sel"]) == len(tabs["test"]["fine"]) - 5
    # no randomness: a second fit gives the same numbers
    again = card_class.linear_probe("class", tabs, names, dev="cpu")
    assert again["class/linear"]["seeds"] == card_class.linear_probe("class", tabs, names, dev="cpu")["class/linear"]["seeds"]


def test_card_with_the_linear_probe(caches, tmp_path):  # noqa: F811
    out = tmp_path / "lin"
    flags = ["--fit", str(caches["ZTF"]), "--score", str(caches["ZTF_test"]), "--out", str(out)] + PROBE
    res = card_xsurvey.main(flags + ["--probe", "linear", "--name", "lin", "--save-pred", str(tmp_path / "lin.npz")])
    assert set(res["class"]) == {"linear"} and set(res["logp"]) == {"linear"}
    assert res["probe"]["kind"] == "linear"
    saved = np.load(tmp_path / "lin.npz")
    assert saved["class_pred"].shape == (1, len(saved["ids"]))
    assert json.loads((out / "lin.json").read_text())["class"]["linear"]["mean_std"]["macro_f1"][1] == 0.0
    # the default probe is unchanged by the new option
    mlp = card_xsurvey.main(flags + ["--name", "mlp"])
    assert set(mlp["class"]) == {"mean"} and "kind" not in mlp["probe"]
