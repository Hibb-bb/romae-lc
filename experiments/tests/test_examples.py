"""The examples in ``examples/`` still run.

One test trains the toy recipe with very small sizes through example 1, then runs examples 3 and 4
on that checkpoint. The others only check that every example parses.
"""

from __future__ import annotations

import importlib.util
import subprocess
from pathlib import Path

import pytest

from experiments.recipe import read_recipe
from experiments.train import build_parser

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"
PY_EXAMPLES = ["01_toy_train_and_test.py", "03_use_trained_encoder.py", "04_forecast_demo.py"]


@pytest.fixture(autouse=True)
def keep_plot_settings():
    """Example 4 imports ``experiments.eval.style``, which changes matplotlib's global settings.
    Put them back, so that plot tests that run later see the defaults."""
    mpl = pytest.importorskip("matplotlib")
    saved = mpl.rcParams.copy()
    yield
    mpl.rcParams.update(saved)


def load(name: str):
    """An example as a module. The file names start with a digit, so ``import`` cannot name them."""
    spec = importlib.util.spec_from_file_location("example_" + name[:2], EXAMPLES / name)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("name", PY_EXAMPLES)
def test_help(name, capsys):
    with pytest.raises(SystemExit) as stop:
        load(name).main(["--help"])
    assert stop.value.code == 0
    assert "How to run it" in capsys.readouterr().out


def test_shell_example_parses():
    script = EXAMPLES / "02_train_real_run.sh"
    assert subprocess.run(["bash", "-n", str(script)]).returncode == 0
    # without a step it only prints its header: no Slurm command runs
    out = subprocess.run(["bash", str(script)], capture_output=True, text=True, cwd=EXAMPLES.parent)
    assert out.returncode == 0 and "runs nothing" in out.stdout


def test_toy_recipe_has_only_known_flags():
    rec = read_recipe(EXAMPLES / "toy.toml")
    flags = {a.dest for a in build_parser()._actions}
    assert set(rec) <= flags and rec["data"] == "sim"


def test_examples_run_on_a_tiny_model(tmp_path, capsys):
    out = tmp_path / "out"
    rows = load(PY_EXAMPLES[0]).main(["--out", str(out), "--steps", "6", "--n-sim", "60", "--cards", "period"])
    ckpt = out / "toy" / "mae.pt"
    assert ckpt.is_file() and (out / "results" / "test_card" / "toy.json").is_file()
    assert len(rows) == 1 and rows[0]["run"] == "toy" and rows[0]["step"] == "6" and rows[0]["logP R2"]

    feats = load(PY_EXAMPLES[1]).main(["--ckpt", str(ckpt), "--n", "4"])
    assert tuple(feats.shape) == (4, 32)  # 4 stars, the toy width
    assert "est. P (d)" in capsys.readouterr().out

    png = load(PY_EXAMPLES[2]).main(["--ckpt", str(ckpt), "--out", str(out / "demo")])
    assert png.is_file() and png.stat().st_size > 10_000
