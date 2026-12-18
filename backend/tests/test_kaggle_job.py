"""The resumable Kaggle training job (scripts/kaggle_job.py), run against a fake /kaggle tree."""

from __future__ import annotations

import hashlib
import json
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import kaggle_job as K  # noqa: E402


@pytest.fixture
def kaggle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    inp = tmp_path / "input" / "datasets" / "u" / "cognitix-warehouse-v2"
    inp.mkdir(parents=True)
    files = {"images/train/a.jpg": b"img", "labels/train/a.txt": b"0 0.5 0.5 0.1 0.1\n", "manifest-loco.jsonl": b"{}"}
    with zipfile.ZipFile(inp / "warehouse_v2.zip", "w") as z:
        for rel, data in files.items():
            z.writestr(rel, data)
    (inp / "sha256.json").write_text(json.dumps({r: hashlib.sha256(d).hexdigest() for r, d in files.items()}))
    monkeypatch.setattr(K, "INPUT", tmp_path / "input")
    monkeypatch.setattr(K, "WORK", tmp_path / "working")
    monkeypatch.setattr(K, "DATA", tmp_path / "tmp" / "warehouse_v2")
    return tmp_path


def test_data_is_unpacked_checked_and_given_a_local_yaml(kaggle: Path) -> None:
    ds = K.prepare_data()
    assert (ds / "images" / "train" / "a.jpg").read_bytes() == b"img"
    yaml = (ds / "data.yaml").read_text()
    assert f"path: {ds}" in yaml and "  3: humanoid_robot" in yaml
    assert K.prepare_data() == ds  # a second call reuses the unpacked copy


def test_a_changed_file_stops_the_job(kaggle: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sums = kaggle / "input" / "datasets" / "u" / "cognitix-warehouse-v2" / "sha256.json"
    s = json.loads(sums.read_text())
    s["labels/train/a.txt"] = "0" * 64
    sums.write_text(json.dumps(s))
    with pytest.raises(SystemExit, match="1 of 3 files"):
        K.prepare_data()


def test_previous_output_is_restored_only_with_a_checkpoint(kaggle: Path) -> None:
    out = kaggle / "working" / "rfdetr_medium"
    assert not K.restore(out)
    prev = kaggle / "input" / "notebooks" / "u" / "cognitix-rfdetr-medium" / "rfdetr_medium"
    prev.mkdir(parents=True)
    (prev / "log.txt").write_text("x")
    assert not K.restore(out)  # no checkpoint: start over
    (prev / "last.ckpt").write_bytes(b"ckpt")
    assert K.restore(out) and (out / "last.ckpt").read_bytes() == b"ckpt"


def test_the_trainer_is_stopped_before_the_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    if sys.platform == "win32":
        pytest.skip("process groups: Kaggle runs Linux")
    monkeypatch.setattr(K, "LIMIT_S", 0.0)
    monkeypatch.setattr(K, "STARTED", K.time.time())
    t0 = K.time.time()
    assert K.run([sys.executable, "-c", "import time; time.sleep(600)"]) == "time_up"
    assert K.time.time() - t0 < 120


def test_an_archive_kaggle_extracted_itself_is_copied_to_a_writable_place(kaggle: Path) -> None:
    inp = kaggle / "input" / "datasets" / "u" / "cognitix-warehouse-v2"
    with zipfile.ZipFile(inp / "warehouse_v2.zip") as z:
        z.extractall(inp / "warehouse_v2")
    (inp / "warehouse_v2.zip").unlink()
    ds = K.prepare_data()
    assert ds == K.DATA and (ds / "labels" / "train" / "a.txt").read_bytes() == b"0 0.5 0.5 0.1 0.1\n"


def test_the_gpu_choice_reaches_the_trainer(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(K, "LIMIT_S", 600.0)
    monkeypatch.setattr(K, "STARTED", K.time.time())
    out = tmp_path / "env.txt"
    code = f"import os; open(r'{out}', 'w').write(os.environ.get('CUDA_VISIBLE_DEVICES', 'unset'))"
    if sys.platform == "win32":
        real = K.subprocess.Popen  # no process groups on Windows; Kaggle runs Linux
        monkeypatch.setattr(K.subprocess, "Popen", lambda cmd, start_new_session, env: real(cmd, env=env))
    assert K.run([sys.executable, "-c", code], "0") == "finished" and out.read_text() == "0"
    assert K.JOBS["dfine_medium"]["gpus"] == "0"


def test_with_several_previous_outputs_the_newest_checkpoint_wins(kaggle: Path) -> None:
    import os

    out = kaggle / "working" / "run"
    for name, t in (("v1", 1000), ("v2", 2000)):
        d = kaggle / "input" / name / "run"
        d.mkdir(parents=True)
        (d / "last.ckpt").write_bytes(name.encode())
        os.utime(d / "last.ckpt", (t, t))
    assert K.restore(out) and (out / "last.ckpt").read_bytes() == b"v2"


def test_rfdetr_resumes_from_last_ckpt_else_the_newest_periodic_one(tmp_path: Path) -> None:
    import os

    assert K.rfdetr_checkpoint(tmp_path) is None
    for name, t in (("checkpoint_4.ckpt", 1000), ("checkpoint_9.ckpt", 2000)):
        (tmp_path / name).write_bytes(b"c")
        os.utime(tmp_path / name, (t, t))
    assert K.rfdetr_checkpoint(tmp_path).name == "checkpoint_9.ckpt"
    (tmp_path / "last.ckpt").write_bytes(b"c")
    os.utime(tmp_path / "last.ckpt", (500, 500))  # older file, still what rfdetr writes every epoch
    assert K.rfdetr_checkpoint(tmp_path).name == "last.ckpt"


def test_the_run_clock_adds_up_every_attempt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    now = [1000.0]
    monkeypatch.setattr(K.time, "time", lambda: now[0])
    first = K.RunClock(tmp_path)
    now[0] += 3600
    first.save()
    second = K.RunClock(tmp_path)  # a retry or a restart of the same run
    now[0] += 1800
    assert second.spent() == 5400 and second.left(2.0) == 1800 and second.left(1.0) == 0


def test_a_yolo_run_resumes_from_its_last_pt(kaggle: Path) -> None:
    out = kaggle / "working" / "yolo11s_960"
    prev = kaggle / "input" / "notebooks" / "u" / "cognitix-yolo11s-960" / "yolo11s_960" / "train" / "weights"
    prev.mkdir(parents=True)
    (prev / "last.pt").write_bytes(b"pt")
    assert K.restore(out) and (out / "train" / "weights" / "last.pt").read_bytes() == b"pt"
    assert K.JOBS["yolo11s_960"]["family"] == "yolo" and "yolo" in K.PACKAGES
