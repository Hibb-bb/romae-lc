"""card_class.star_probe --select last: a fixed number of epochs, the last one scored, no validation label used."""
import argparse

import numpy as np

from experiments.eval import card_class
from experiments.tests.test_xsurvey import caches, ckpt, roots  # noqa: F401  (fixtures)


def _hp(**kw):
    p = argparse.ArgumentParser()
    card_class.add_probe_args(p)
    a = p.parse_args(["--epochs", "3", "--seeds", "1", "--pools", "mean", "--hidden", "16"])
    for k, v in kw.items():
        setattr(a, k, v)
    return a


def test_last_epoch_uses_no_validation_label(caches):  # noqa: F811
    tabs, Z, labels = card_class.probe_inputs(str(caches["ZTF"]), str(caches["ZTF_test"]))
    a = card_class.star_probe("class", tabs, Z, labels, _hp(select="last"), dev="cpu")["class/mean"]["seeds"][0]
    assert "val_best" not in a
    scrambled = dict(tabs, validation=dict(tabs["validation"], fine=tabs["validation"]["fine"][::-1].copy()))
    b = card_class.star_probe("class", scrambled, Z, labels, _hp(select="last"), dev="cpu")["class/mean"]["seeds"][0]
    assert a == b  # other validation labels, the same score


def test_the_default_is_unchanged(caches):  # noqa: F811
    tabs, Z, labels = card_class.probe_inputs(str(caches["ZTF"]), str(caches["ZTF_test"]))
    new = card_class.star_probe("class", tabs, Z, labels, _hp(), dev="cpu")["class/mean"]["seeds"][0]
    old_hp = _hp()
    del old_hp.select  # settings written before the option existed
    old = card_class.star_probe("class", tabs, Z, labels, old_hp, dev="cpu")["class/mean"]["seeds"][0]
    assert new == old and "val_best" in new
