"""Tests of :func:`experiments.utils.resolve_old_path`: paths stored before ``project/`` became
``experiments/`` keep working."""

from __future__ import annotations

from pathlib import Path

import torch

from experiments import train
from experiments.checkpoint import load_mae
from experiments.utils import resolve_old_path

from ._args import MAE_ARGS


def test_old_prefix_moves_when_the_old_path_is_gone(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert resolve_old_path("project/runs/enc_j1/mae.pt") == "experiments/runs/enc_j1/mae.pt"
    assert resolve_old_path("project/runs/enc_j1") == "experiments/runs/enc_j1"
    assert resolve_old_path("project") == "experiments"
    got = resolve_old_path(Path("project/runs/x"))
    assert isinstance(got, Path) and got == Path("experiments/runs/x")


def test_old_path_that_still_exists_is_kept(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "project/runs/enc_j1").mkdir(parents=True)
    (tmp_path / "project/runs/enc_j1/mae.pt").write_bytes(b"")
    assert resolve_old_path("project/runs/enc_j1/mae.pt") == "project/runs/enc_j1/mae.pt"
    assert resolve_old_path("project/runs/other/mae.pt") == "experiments/runs/other/mae.pt"


def test_other_paths_are_unchanged(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    same = ["experiments/runs/a", "/tmp/project/runs/a", "runs/project/a", "projects/runs/a", "project_x/a",
            "./other/project/a", str(tmp_path / "project/runs/a"), ""]  # fmt: skip
    for p in same:
        assert resolve_old_path(p) == p
    assert resolve_old_path(None) is None


def test_train_and_loader_read_old_paths(tmp_path, monkeypatch):
    """A run given as ``project/runs/NAME`` lands in ``experiments/runs/NAME``. A second run warm-starts
    from it by its old path, as an old checkpoint or an old command line names it. The stored flag keeps
    the text it was given."""
    monkeypatch.chdir(tmp_path)
    jepa = ["--jepa", "--jepa-proj", "8", "--jepa-proj-hidden", "16", "--steps", "2", "--no-eval-at-start"]
    train.main(MAE_ARGS + jepa + ["--out", "project/runs/a"])
    assert (tmp_path / "experiments/runs/a/mae.pt").is_file() and not (tmp_path / "project").exists()
    model, meta = load_mae("project/runs/a/mae.pt")
    assert meta is not None

    train.main(MAE_ARGS + jepa + ["--out", "experiments/runs/b", "--jepa-init", "project/runs/a/mae.pt"])
    b = torch.load(tmp_path / "experiments/runs/b/mae.pt", map_location="cpu", weights_only=False)
    assert b["args"]["jepa_init"] == "project/runs/a/mae.pt" and b["args"]["out"] == "experiments/runs/b"
    assert not (tmp_path / "project").exists()
