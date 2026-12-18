"""QA review 3 of stage V tooling: YOLO dispatch in kaggle_job, train_yolo resume bookkeeping, RFS edge cases."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
yaml = pytest.importorskip("yaml")
import kaggle_job as K  # noqa: E402
import train_yolo as T  # noqa: E402


@pytest.fixture
def kaggle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    (tmp_path / "input" / "code").mkdir(parents=True)
    (tmp_path / "input" / "code" / "kaggle_job.py").write_text("")
    monkeypatch.setattr(K, "INPUT", tmp_path / "input")
    (tmp_path / "working").mkdir()  # Kaggle provides it
    monkeypatch.setattr(K, "WORK", tmp_path / "working")
    monkeypatch.setattr(K, "prepare_data", lambda: tmp_path / "ds")
    monkeypatch.setattr(K.subprocess, "run", lambda *a, **k: None)  # no pip
    return tmp_path


def _dispatch(monkeypatch: pytest.MonkeyPatch, job: str) -> list[str]:
    seen: list[list[str]] = []
    monkeypatch.setattr(K, "run", lambda cmd, gpus=None: seen.append(cmd) or "finished")
    K.main(job)
    return seen[0]


@pytest.mark.parametrize("job", ["yolo11s_960", "yolo11s_640_rfs"])
def test_a_yolo_job_runs_train_yolo_with_data_and_out(kaggle: Path, monkeypatch: pytest.MonkeyPatch,
                                                      job: str) -> None:
    cmd = _dispatch(monkeypatch, job)
    assert Path(cmd[1]).name == "train_yolo.py"
    assert cmd[cmd.index("--data") + 1] == str(kaggle / "ds")
    assert cmd[cmd.index("--out") + 1] == str(kaggle / "working" / K.JOBS[job]["out"])
    assert "--resume" not in cmd


def test_a_restored_yolo_job_passes_a_bare_resume_flag(kaggle: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    prev = kaggle / "input" / "prev" / "yolo11s_960" / "train" / "weights"
    prev.mkdir(parents=True)
    (prev / "last.pt").write_bytes(b"pt")
    cmd = _dispatch(monkeypatch, "yolo11s_960")
    assert cmd[-1] == "--resume" and "--rfs" not in cmd
    assert json.loads((kaggle / "working" / "status.json").read_text())["resumed"] is True


class _FakeYOLO:
    calls: list[tuple[str, dict]] = []

    def __init__(self, weights: str) -> None:
        self.weights = weights

    def train(self, **kw: object) -> None:
        _FakeYOLO.calls.append((self.weights, kw))
        w = Path(str(kw.get("project", ""))) / "train" / "weights"
        if "project" in kw:
            w.mkdir(parents=True, exist_ok=True)
            (w / "last.pt").write_bytes(b"pt")
            (w / "best.pt").write_bytes(b"pt")

    def export(self, **kw: object) -> str:
        return str(Path(self.weights).with_suffix(".onnx"))


def _run_train_yolo(monkeypatch: pytest.MonkeyPatch, argv: list[str]) -> None:
    _FakeYOLO.calls = []
    monkeypatch.setitem(sys.modules, "ultralytics", types.SimpleNamespace(YOLO=_FakeYOLO))
    monkeypatch.setattr(sys, "argv", ["train_yolo.py", *argv])
    T.main()


def test_resume_without_a_last_pt_starts_fresh_and_must_not_report_resumed(tmp_path: Path,
                                                                           monkeypatch: pytest.MonkeyPatch) -> None:
    """kaggle_job passes --resume whenever restore() found any checkpoint mark (a *.ckpt, checkpoint-*, or a last.pt
    somewhere else). train_yolo then trains from scratch, which is right, but result.json says resumed=True because
    last.is_file() is evaluated after training wrote last.pt."""
    out = tmp_path / "out"
    _run_train_yolo(monkeypatch, ["--data", str(tmp_path), "--out", str(out), "--resume"])
    assert _FakeYOLO.calls[0][0] == "yolo11s.pt"  # a fresh run
    assert json.loads((out / "result.json").read_text())["resumed"] is False


def _dataset(tmp_path: Path, names: str, labels: dict[str, str | None]) -> Path:
    (tmp_path / "images" / "train").mkdir(parents=True)
    (tmp_path / "labels" / "train").mkdir(parents=True)
    (tmp_path / "data.yaml").write_text(f"path: x\ntrain: images/train\nval: images/val\nnames: {names}\n")
    for stem, rows in labels.items():
        (tmp_path / "images" / "train" / f"{stem}.jpg").write_bytes(b"x")
        if rows is not None:
            (tmp_path / "labels" / "train" / f"{stem}.txt").write_text(rows)
    return tmp_path


def test_rfs_keeps_unlabelled_images_once_and_accepts_names_as_a_list(tmp_path: Path) -> None:
    ds = _dataset(tmp_path, "[person, forklift]",
                  {"a": "0 0.5 0.5 0.1 0.1\n", "b": None, "c": "", "d": "0 0.5 0.5 0.1 0.1\n1 0.2 0.2 0.1 0.1\n"})
    _, s = T.repeat_factors(ds, 0.3)
    listed = (ds / "train_rfs.txt").read_text().splitlines()
    for stem in "bc":
        assert listed.count(str((ds / "images" / "train" / f"{stem}.jpg").resolve())) == 1
    assert set(s["repeat_by_class"]) == {"person", "forklift"}


def test_rfs_is_deterministic(tmp_path: Path) -> None:
    ds = _dataset(tmp_path, "{0: person, 1: forklift}",
                  {str(i): "0 0 0 0 0\n" + ("1 0 0 0 0\n" if i % 7 == 0 else "") for i in range(50)})
    T.repeat_factors(ds, 0.3)
    first = (ds / "train_rfs.txt").read_text()
    T.repeat_factors(ds, 0.3)
    assert (ds / "train_rfs.txt").read_text() == first


def test_rfs_with_a_class_id_outside_names_fails_with_a_clear_message(tmp_path: Path) -> None:
    """Ultralytics would drop such a label file as corrupt and train on; repeat_factors stops with the file named."""
    ds = _dataset(tmp_path, "{0: person}", {"a": "0 0 0 0 0\n", "b": "5 0 0 0 0\n"})
    with pytest.raises(ValueError, match=r"b\.jpg: class ids \[5\] are not in data.yaml names"):
        T.repeat_factors(ds, 0.3)


def test_a_finished_run_is_not_trained_again_on_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out = tmp_path / "out"
    (out / "train" / "weights").mkdir(parents=True)
    (out / "train" / "weights" / "last.pt").write_bytes(b"finished")
    (out / "result.json").write_text('{"resumed": false}')
    _run_train_yolo(monkeypatch, ["--data", str(tmp_path), "--out", str(out), "--resume"])
    assert _FakeYOLO.calls == [] and json.loads((out / "result.json").read_text()) == {"resumed": False}
