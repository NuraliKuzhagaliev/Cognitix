"""Resuming a laptop checkpoint on Modal (scripts/modal_train.py): the saved paths are pointed at the container."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
pytest.importorskip("modal")
torch = pytest.importorskip("torch")
import modal_train as M  # noqa: E402


def test_a_checkpoint_from_another_machine_resumes_into_the_volume(tmp_path: Path) -> None:
    last = tmp_path / "last.pt"
    torch.save({"epoch": 32, "train_args": {"save_dir": r"D:\runs\m640\train", "project": r"D:\runs\m640",
                                            "name": "train", "data": r"D:\data.yaml", "batch": 16}}, last)
    out = tmp_path / "run"
    assert M.localize_checkpoint(last, out, tmp_path / "data.yaml")
    args = torch.load(last, weights_only=False)["train_args"]
    assert args["save_dir"] == str(out / "train") and args["project"] == str(out) and args["batch"] == 16
    assert not M.localize_checkpoint(last, out, tmp_path / "data.yaml")  # already local: left alone
