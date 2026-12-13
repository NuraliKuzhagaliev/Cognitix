"""QA probes for rule lists through the HTTP API (TestClient on a temp database): defects found in review, now
regression tests."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from cognitix import agents, db, llm
from test_route import client  # noqa: F401  (fixture)
from test_rules_api import SPEC, _tracks


def _spec(**event: object) -> dict:
    return {**SPEC, "event": {**SPEC["event"], **event}}


def _project(client: TestClient, monkeypatch: pytest.MonkeyPatch, spec: dict, plan: bool = True,  # noqa: F811
             tracks: list | None = None) -> str:
    monkeypatch.setattr(agents, "plan", lambda *_: (spec, llm.CallResult(data=spec, cached=False, cost_usd=0.0,
                                                                         key_slot=1, model="stub")))
    p = client.post("/api/projects", json={"name": "qa", "prompt": "человек рядом с погрузчиком"}).json()["id"]
    if plan:
        r = client.post(f"/api/projects/{p}/plan")
        assert r.status_code == 200, r.text
    db.execute("INSERT INTO runs(id, project_id, kind, meta_json, tracks_json, created_at) VALUES(?,?,?,?,?,?)",
               db.new_id("run"), p, "tracks", db.dumps({}), db.dumps(tracks if tracks is not None else _tracks()),
               db.now())
    return p


def test_deleting_every_rule_leaves_no_rules(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    pid = _project(client, monkeypatch, SPEC)
    r = client.put(f"/api/projects/{pid}/rules", json={"rules": []})
    assert r.status_code == 200, r.text
    assert r.json()["project"]["rules"] == []


def test_nan_and_inf_in_the_body_are_a_clean_400(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    pid = _project(client, monkeypatch, SPEC)
    for body in ('{"rules":[{"type":"dwell","object_class":"person","min_seconds":NaN}]}',
                 '{"rules":[{"type":"dwell","object_class":"person","min_seconds":Infinity}]}',
                 '{"rules":[{"type":"line_cross","object_class":"person","line":[[NaN,0.5],[0.8,0.5]]}]}'):
        r = client.put(f"/api/projects/{pid}/rules", content=body, headers={"content-type": "application/json"})
        assert r.status_code in (400, 422), (body, r.status_code, r.text)


def test_bad_shapes_are_rejected(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    pid = _project(client, monkeypatch, SPEC)
    for body in ({"rules": "x"}, {"rules": [5]}, {"rules": [None]}, {}, {"rules": [{"type": "dwell"}]},
                 {"rules": [{"id": "a", "type": "count", "object_class": "person"},
                            {"id": "a", "type": "count", "object_class": "person"}]}):
        r = client.put(f"/api/projects/{pid}/rules", json=body)
        assert r.status_code in (400, 422), (body, r.status_code, r.text)
    r = client.put("/api/projects/nope/rules", json={"rules": []})
    assert r.status_code == 404


def test_missing_rule_with_an_unknown_required_class(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    pid = _project(client, monkeypatch, SPEC)
    r = client.put(f"/api/projects/{pid}/rules", json={"rules": [
        {"type": "missing", "object_class": "person", "required_class": "vest"}]})
    assert r.status_code == 400 and "vest" in r.text


def test_planner_numbers_out_of_range_do_not_break_the_project(client: TestClient,  # noqa: F811
                                                               monkeypatch: pytest.MonkeyPatch) -> None:
    pid = _project(client, monkeypatch, _spec(type="zone_entry", cooldown_s=900, min_outside_frames=0))
    assert client.get(f"/api/projects/{pid}").status_code == 200


def test_legacy_rule_json_out_of_range_still_opens(client: TestClient,  # noqa: F811
                                                   monkeypatch: pytest.MonkeyPatch) -> None:
    pid = _project(client, monkeypatch, SPEC)
    db.execute("UPDATE projects SET rules_json=NULL, rule_json=? WHERE id=?",
               db.dumps({"object_class": "person", "anchor": "bottom_center", "min_outside_frames": 2,
                         "min_inside_frames": 2, "min_motion": 0.01, "cooldown_s": 900.0}), pid)
    assert client.get(f"/api/projects/{pid}").status_code == 200


def test_legacy_project_and_legacy_events_keep_working(client: TestClient,  # noqa: F811
                                                       monkeypatch: pytest.MonkeyPatch) -> None:
    pid = _project(client, monkeypatch, _spec(type="zone_entry"))
    client.put(f"/api/projects/{pid}/zone", json={"points": [[0.6, 0.5], [1.0, 0.5], [1.0, 1.0], [0.6, 1.0]]})
    # Simulate a project from before rule lists: no rules_json, events without rule_id, one with a verdict.
    db.execute("UPDATE projects SET rules_json=NULL, rule_json=? WHERE id=?",
               db.dumps({"object_class": "person", "anchor": "bottom_center", "min_outside_frames": 2,
                         "min_inside_frames": 2, "min_motion": 0.01, "cooldown_s": 5.0}), pid)
    evs = client.get(f"/api/projects/{pid}/events").json()
    assert evs, "the zone save should have produced a zone-entry event"
    db.execute("UPDATE events SET rule_id=NULL, type=NULL, detail_json=NULL WHERE project_id=?", pid)
    client.post(f"/api/projects/{pid}/events/{evs[0]['id']}/verdict", json={"verdict": "false_positive"})
    project = client.get(f"/api/projects/{pid}").json()
    assert [r["type"] for r in project["rules"]] == ["zone_entry"] and project["rule"]["cooldown_s"] == 5.0
    listed = client.get(f"/api/projects/{pid}/events").json()
    assert listed[0]["rule_id"] == "r1" and listed[0]["type"] == "zone_entry" and listed[0]["detail"] == {}
    # The legacy endpoint edits the zone-entry rule, and the verdict survives the re-check.
    r = client.put(f"/api/projects/{pid}/rule", json={"cooldown_s": 6})
    assert r.status_code == 200, r.text
    after = client.get(f"/api/projects/{pid}/events").json()
    assert after[0]["verdict"] == "false_positive" and after[0]["rule_id"] == "r1"


def test_reused_rule_id_does_not_inherit_verdicts_of_a_deleted_rule(client: TestClient,  # noqa: F811
                                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    """Delete rule r1 and add a different rule under the same id: a verdict of the old rule does not attach to the
    new rule's event (the key holds the kind and the class too)."""
    pid = _project(client, monkeypatch, SPEC)
    r = client.put(f"/api/projects/{pid}/rules", json={"rules": [
        {"id": "r1", "type": "count", "object_class": "person", "min_count": 1, "area": "frame", "confirm_s": 0}]})
    ev = client.get(f"/api/projects/{pid}/events").json()[0]
    client.post(f"/api/projects/{pid}/events/{ev['id']}/verdict", json={"verdict": "false_positive"})
    r = client.put(f"/api/projects/{pid}/rules", json={"rules": [
        {"id": "r1", "type": "count", "object_class": "forklift", "min_count": 1, "area": "frame", "confirm_s": 0}]})
    assert r.status_code == 200
    ev2 = client.get(f"/api/projects/{pid}/events").json()[0]
    assert ev2["detail"]["track_ids"] == ["f1"]
    assert ev2["verdict"] is None


def test_proximity_pairs_at_one_frame_share_one_verdict_key(client: TestClient,  # noqa: F811
                                                            monkeypatch: pytest.MonkeyPatch) -> None:
    n = 12
    person = [{"frame": i, "t": i / 6, "box": [0.45, 0.6, 0.55, 0.8]} for i in range(n)]
    f1 = [{"frame": i, "t": i / 6, "box": [0.3, 0.6, 0.47, 0.85]} for i in range(n)]
    f2 = [{"frame": i, "t": i / 6, "box": [0.53, 0.6, 0.7, 0.85]} for i in range(n)]
    tracks = [{"id": "p1", "cls": "person", "points": person}, {"id": "f1", "cls": "forklift", "points": f1},
              {"id": "f2", "cls": "forklift", "points": f2}]
    pid = _project(client, monkeypatch, SPEC, tracks=tracks)
    client.put(f"/api/projects/{pid}/rules", json={"rules": [
        {"id": "x", "type": "proximity", "object_class": "person", "other_class": "forklift", "dedupe_radius": 0}]})
    evs = client.get(f"/api/projects/{pid}/events").json()
    assert len(evs) == 2 and evs[0]["frame_no"] == evs[1]["frame_no"]
    r = client.post(f"/api/projects/{pid}/events/{evs[0]['id']}/verdict", json={"verdict": "false_positive"})
    assert r.status_code == 200
    before = sorted(str(e["verdict"]) for e in client.get(f"/api/projects/{pid}/events").json())
    assert before == ["None", "false_positive"]
    client.put(f"/api/projects/{pid}/rules", json={"rules": [
        {"id": "x", "type": "proximity", "object_class": "person", "other_class": "forklift", "dedupe_radius": 0}]})
    after = {e["detail"]["other_track"]: e["verdict"] for e in client.get(f"/api/projects/{pid}/events").json()}
    marked = evs[0]["detail"]["other_track"]
    assert after[marked] == "false_positive" and list(after.values()).count(None) == 1, after


def test_renaming_a_class_in_the_spec_moves_the_rules(client: TestClient,  # noqa: F811
                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    pid = _project(client, monkeypatch, SPEC)
    spec = client.get(f"/api/projects/{pid}").json()["spec"]
    spec["objects"][0]["name"] = "worker"  # person -> worker
    assert client.put(f"/api/projects/{pid}/spec", json=spec).status_code == 200
    project = client.get(f"/api/projects/{pid}").json()
    assert project["rules"][0]["object_class"] == "worker"
    r = client.put(f"/api/projects/{pid}/rules", json={"rules": project["rules"]})
    assert r.status_code == 200, r.text
