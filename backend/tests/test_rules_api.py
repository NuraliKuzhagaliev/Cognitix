"""Rule lists through the HTTP API: several kinds at once, events per rule on cached tracks, verdicts kept across
a re-check, checks on classes and zones, and the original single-rule endpoint still working."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from cognitix import agents, db, llm
from test_route import client  # noqa: F401  (fixture)

SPEC = {
    "title": "Склад", "objects": [
        {"name": "person", "label_ru": "Человек", "description": "", "detector_prompts": ["person"]},
        {"name": "helmet", "label_ru": "Каска", "description": "", "detector_prompts": ["helmet"]},
        {"name": "forklift", "label_ru": "Погрузчик", "description": "", "detector_prompts": ["forklift"]}],
    "event": {"type": "proximity", "subject": "person", "other_class": "forklift", "min_seconds": None,
              "min_count": None, "zone_name": "Зона", "interpretation": "", "ignore": [], "anchor": "bottom_center",
              "min_outside_frames": 2, "min_inside_frames": 2, "cooldown_s": 5},
    "expected_output": "", "question": None, "assumptions": [], "task": "detection",
}
FPS = 6.0


def _box(x: float, y: float, w: float = 0.06, h: float = 0.2) -> list[float]:
    return [x - w / 2, y - h, x + w / 2, y]


def _tracks() -> list[dict]:
    """A person walks right past a parked forklift into the zone and stays 8 s, without a helmet."""
    n = 90
    person = [{"frame": i, "t": i / FPS, "box": _box(min(0.75, 0.1 + 0.02 * i), 0.8)} for i in range(n)]
    forklift = [{"frame": i, "t": i / FPS, "box": [0.3, 0.6, 0.42, 0.85]} for i in range(n)]
    return [{"id": "p1", "cls": "person", "points": person}, {"id": "f1", "cls": "forklift", "points": forklift}]


@pytest.fixture()
def pid(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> str:  # noqa: F811
    monkeypatch.setattr(agents, "plan", lambda *_: (SPEC, llm.CallResult(data=SPEC, cached=False, cost_usd=0.0,
                                                                         key_slot=1, model="stub")))
    p = client.post("/api/projects", json={"name": "r", "prompt": "человек рядом с погрузчиком"}).json()["id"]
    client.post(f"/api/projects/{p}/plan")
    db.execute("INSERT INTO runs(id, project_id, kind, meta_json, tracks_json, created_at) VALUES(?,?,?,?,?,?)",
               db.new_id("run"), p, "tracks", db.dumps({}), db.dumps(_tracks()), db.now())
    return p


def test_the_planners_rule_kind_becomes_the_first_rule(client: TestClient, pid: str) -> None:  # noqa: F811
    project = client.get(f"/api/projects/{pid}").json()
    assert project["rules"] == [{"id": "r1", "type": "proximity", "name": "", "object_class": "person",
                                 "other_class": "forklift", "max_distance": 0.05, "area": "frame",
                                 "anchor": "bottom_center", "confirm_s": 0.5, "cooldown_s": 10.0,
                                 "dedupe_radius": 0.08, "other_min_speed": 0.0}]


def test_several_rules_give_events_per_rule(client: TestClient, pid: str) -> None:  # noqa: F811
    zone = [[0.6, 0.5], [1.0, 0.5], [1.0, 1.0], [0.6, 1.0]]
    client.put(f"/api/projects/{pid}/zone", json={"points": zone})
    rules = [
        {"id": "near", "type": "proximity", "object_class": "person", "other_class": "forklift"},
        {"id": "stay", "type": "dwell", "object_class": "person", "min_seconds": 5},
        {"id": "gate", "type": "line_cross", "object_class": "person", "line": [[0.5, 0.6], [0.5, 1.0]]},
        {"id": "ppe", "type": "missing", "object_class": "person", "required_class": "helmet", "cooldown_s": 600},
        {"type": "count", "object_class": "person", "min_count": 1, "confirm_s": 1},  # gets a free id
    ]
    r = client.put(f"/api/projects/{pid}/rules", json={"rules": rules})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["recheck"]["per_rule"] == {"near": 1, "stay": 1, "gate": 1, "ppe": 1, "r1": 1}
    evs = client.get(f"/api/projects/{pid}/events").json()
    by_rule = {e["rule_id"]: e for e in evs}
    assert by_rule["near"]["type"] == "proximity" and by_rule["near"]["detail"]["other_track"] == "f1"
    assert by_rule["stay"]["detail"]["seconds"] >= 5 and by_rule["gate"]["detail"]["direction"] == "backward"
    assert by_rule["r1"]["track_id"] is None and by_rule["r1"]["detail"]["count"] == 1
    assert body["project"]["rule_version"] >= 1 and len(body["project"]["rules"]) == 5

    # A verdict stays with its event when the rules are saved again.
    ev = by_rule["gate"]
    client.post(f"/api/projects/{pid}/events/{ev['id']}/verdict", json={"verdict": "confirmed"})
    client.put(f"/api/projects/{pid}/rules", json={"rules": body["project"]["rules"]})
    again = {e["rule_id"]: e for e in client.get(f"/api/projects/{pid}/events").json()}
    assert again["gate"]["verdict"] == "confirmed" and again["near"]["verdict"] is None


def test_rule_checks_answer_in_plain_words(client: TestClient, pid: str) -> None:  # noqa: F811
    bad = [
        ([{"type": "proximity", "object_class": "person", "other_class": "truck"}], "not a class of this project"),
        ([{"type": "line_cross", "object_class": "person", "line": [[0, 0]]}], "line must be"),
        ([{"type": "count", "object_class": "person", "min_count": 0}], "min_count"),
    ]
    for rules, msg in bad:
        r = client.put(f"/api/projects/{pid}/rules", json={"rules": rules})
        assert r.status_code in (400, 422) and msg in r.text, (rules, r.text)
    r = client.put(f"/api/projects/{pid}/rules", json={"rules": [{"type": "count", "object_class": "person"}] * 21})
    assert r.status_code == 422
    # A zone rule saved before the zone is drawn waits for it.
    r = client.put(f"/api/projects/{pid}/rules", json={"rules": [{"type": "dwell", "object_class": "person"}]})
    assert r.status_code == 200 and r.json()["recheck"]["waiting_for_zone"] == ["r1"]
    assert r.json()["recheck"]["events"] == 0 and client.get(f"/api/projects/{pid}/events").json() == []


def test_rules_without_a_zone_run_before_one_is_drawn(client: TestClient, pid: str) -> None:  # noqa: F811
    r = client.put(f"/api/projects/{pid}/rules", json={"rules": [
        {"id": "near", "type": "proximity", "object_class": "person", "other_class": "forklift"}]}).json()
    assert r["recheck"]["events"] == 1
    # The original endpoint edits (or adds) the zone-entry rule and keeps the others.
    client.put(f"/api/projects/{pid}/zone", json={"points": [[0.6, 0.5], [1.0, 0.5], [1.0, 1.0], [0.6, 1.0]]})
    r = client.put(f"/api/projects/{pid}/rule", json={"object_class": "person", "cooldown_s": 7}).json()
    rules = r["project"]["rules"]
    assert [x["type"] for x in rules] == ["zone_entry", "proximity"] and rules[0]["cooldown_s"] == 7
    assert r["project"]["rule"]["cooldown_s"] == 7 and r["recheck"]["per_rule"][rules[0]["id"]] == 1
