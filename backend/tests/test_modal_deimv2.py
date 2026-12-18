"""Resuming DEIMv2 on Modal (scripts/modal_deimv2.py): a checkpoint cut by a stop is never resumed from."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
pytest.importorskip("modal")
torch = pytest.importorskip("torch")
import modal_deimv2 as M  # noqa: E402


def test_a_cut_last_pth_falls_back_to_the_last_whole_copy(tmp_path: Path) -> None:
    last = tmp_path / "last.pth"
    assert M.resume_point(last) is None  # nothing yet: start from the pretrained weights
    torch.save({"model": {"w": torch.zeros(3)}, "last_epoch": 4}, last)
    M.keep_good(last)
    assert (tmp_path / "last.good.pth").is_file() and M.resume_point(last) == last
    last.write_bytes(last.read_bytes()[:100])  # a write cut by a stop
    assert M.resume_point(last) == tmp_path / "last.good.pth"
    M.keep_good(last)  # a cut file never replaces the whole copy
    assert torch.load(tmp_path / "last.good.pth", weights_only=False)["last_epoch"] == 4
