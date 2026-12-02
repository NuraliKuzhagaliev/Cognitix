"""Guards for a local single-user server: DNS rebinding, cross-origin writes, injected class names."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from cognitix import config, db, export, service


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "t.sqlite3")
    db.init(tmp_path / "t.sqlite3")
    from cognitix.api import app

    with TestClient(app) as c:
        yield c


def test_foreign_host_is_rejected(client: TestClient) -> None:
    assert client.get("/api/projects", headers={"Host": "rebind.attacker.example:8000"}).status_code == 400


def test_cross_origin_write_is_rejected(client: TestClient) -> None:
    r = client.post("/api/projects", json={"name": "x", "prompt": "y"}, headers={"Origin": "https://evil.example"})
    assert r.status_code == 403
    ok = client.post("/api/projects", json={"name": "x", "prompt": "y"}, headers={"Origin": "http://localhost:5173"})
    assert ok.status_code == 200


def test_class_name_cannot_inject_yaml(client: TestClient) -> None:
    pid = client.post("/api/projects", json={"name": "x", "prompt": "y"}).json()["id"]
    bad = {"objects": [{"name": "forklift\nval: nope\ndownload: print(1)", "label_ru": "x", "description": ""}]}
    r = client.put(f"/api/projects/{pid}/spec", json=bad)
    assert r.status_code == 400
    with pytest.raises(service.Invalid):
        service.clean_spec(bad)


def test_export_refuses_unsafe_class(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        export.build_dataset(tmp_path / "ds", version=1, project={"id": "p", "name": "n", "prompt": ""},
                             classes=["a\ndownload: x"], frames=[], objects_by_frame={})
