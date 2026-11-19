"""Token-level JEPA pretraining and evaluation for light curves, built on ``src``.

:mod:`experiments.train` trains the encoder (one recipe file per run in
``experiments/recipes/``). ``experiments/eval/`` scores it: :mod:`experiments.eval.encode` caches the
window latents, the ``card_*`` scripts are the four test cards, and
:mod:`experiments.eval.test_card` runs them all for one run. Older code is in ``legacy/``. Run every script as
a module from the repository root, e.g.
``python -m experiments.train --help``.
"""
