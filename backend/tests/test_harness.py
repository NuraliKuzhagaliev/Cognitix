"""Agent harness loop with a scripted fake model (no API calls): tool results batching, human gate, finish,
step limit, history kept append-only."""

from __future__ import annotations

import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from cognitix import config, db, harness


class Block(SimpleNamespace):
    def model_dump(self, mode: str = "json", exclude_none: bool = True) -> dict:
        return {k: v for k, v in vars(self).items() if v is not None}


def turn(*blocks: Block, stop: str = "tool_use") -> SimpleNamespace:
    usage = SimpleNamespace(input_tokens=100, output_tokens=20, cache_read_input_tokens=0, cache_creation_input_tokens=0)
    return SimpleNamespace(content=list(blocks), stop_reason=stop, usage=usage, model=config.MODEL)


def use(uid: str, name: str, **inp: object) -> Block:
    return Block(type="tool_use", id=uid, name=name, input=inp)


@pytest.fixture()
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "h.sqlite3")
    db.init(tmp_path / "h.sqlite3")
    harness.init_schema()
    calls: list[list[dict]] = []

    def schema() -> dict:
        return {"type": "object", "properties": {}, "required": [], "additionalProperties": False}

    tools = [
        harness.Tool("ping", "", schema(), lambda a, c: harness.ToolResult(text="pong")),
        harness.Tool("boom", "", schema(), lambda a, c: (_ for _ in ()).throw(RuntimeError("broken"))),
        harness.Tool("ask", "", schema(), lambda a, c: harness.ToolResult(text="wait", gate={"title": "ok?", "detail": ""})),
        harness.Tool("finish", "", schema(), lambda a, c: harness.ToolResult(text="done", finish={"summary": "ok"})),
    ]
    script: list[SimpleNamespace] = []

    @harness.register("test_agent")
    def make(pid: str, params: dict):
        return harness.AgentSpec(name="test_agent", system="test", tools=tools, max_steps=5, budget_usd=5), "go"

    def fake_call(spec, messages, slot):
        calls.append([dict(m) for m in messages])
        return script.pop(0), slot

    monkeypatch.setattr(harness, "_call_model", fake_call)
    monkeypatch.setattr(harness.llm, "_record_usage", lambda *a, **k: 0.001)
    return SimpleNamespace(script=script, calls=calls)


def wait(rid: str, until: tuple[str, ...]) -> dict:
    for _ in range(200):
        r = harness.run_dict(harness._run_row(rid), with_steps_after=0)
        if r["status"] in until:
            return r
        time.sleep(0.02)
    raise AssertionError(r["status"])


def test_parallel_results_in_one_message_errors_flagged_then_finish(env) -> None:
    env.script += [turn(use("a", "ping"), use("b", "boom")), turn(use("c", "finish"))]
    rid = harness.start("p1", "test_agent")["id"]
    r = wait(rid, ("done", "failed"))
    assert r["status"] == "done" and r["result"] == {"summary": "ok"}
    second = env.calls[1]
    results = second[-1]["content"]
    assert second[-1]["role"] == "user" and [b["tool_use_id"] for b in results] == ["a", "b"]
    assert results[1]["is_error"] is True and "broken" in results[1]["content"][0]["text"]
    assert env.calls[0][0] == second[0]  # history only appended to


def test_human_gate_pauses_and_decision_resumes(env) -> None:
    env.script += [turn(use("g", "ask"), use("p", "ping")), turn(use("f", "finish"))]
    rid = harness.start("p2", "test_agent")["id"]
    r = wait(rid, ("waiting_human",))
    assert r["pending_approval"]["title"] == "ok?"
    harness.decide(rid, True, "fine")
    r = wait(rid, ("done", "failed"))
    assert r["status"] == "done"
    msg = env.calls[1][-1]["content"]
    assert {b["tool_use_id"] for b in msg} == {"g", "p"}  # gate answer and the other result in one message
    assert any("APPROVED" in str(b["content"]) for b in msg)


def test_step_limit_stops_run(env) -> None:
    env.script += [turn(use(f"x{i}", "ping")) for i in range(10)]
    rid = harness.start("p3", "test_agent")["id"]
    r = wait(rid, ("failed", "done"))
    assert r["status"] == "failed" and "Step limit" in (r["error"] or "")


def test_project_spend_limit_stops_agent_before_any_model_call(env) -> None:
    db.execute("INSERT INTO projects(id, name, prompt, stage, budget_limit_usd, created_at, updated_at) "
               "VALUES('p4','x','y','describe',0,0,0)")
    env.script.append(turn(use("a", "ping")))
    rid = harness.start("p4", "test_agent")["id"]
    r = wait(rid, ("failed", "done"))
    assert r["status"] == "failed" and env.calls == []


def test_failover_skips_slots_no_role_uses(monkeypatch) -> None:
    """A key taken out of use (no role points at it) is never tried, even when the assigned key fails."""
    import anthropic
    import httpx

    from cognitix import config, harness, llm

    monkeypatch.setattr(config, "key_slots", lambda: [config.KeySlot(i, f"K{i}", True, 100.0) for i in (1, 2, 3)])
    monkeypatch.setattr(llm, "role_slots", lambda: {"planner": 3, "labeler": 3, "engineer": 3, "copilot": 3})
    monkeypatch.setattr(llm, "remaining_for_slot", lambda s: 100.0)
    tried: list[int] = []

    class Refusing:
        def __init__(self, slot: int) -> None:
            tried.append(slot)
            self.messages = self

        def stream(self, **_: object):
            resp = httpx.Response(401, request=httpx.Request("POST", "https://api.anthropic.com"))
            raise anthropic.AuthenticationError("bad key", response=resp, body=None)

    monkeypatch.setattr(llm, "_client", Refusing)
    spec = harness.AgentSpec.__new__(harness.AgentSpec)
    for k, v in {"max_tokens": 10, "system": "", "tools": [], "effort": "low"}.items():
        object.__setattr__(spec, k, v)
    try:
        harness._call_model(spec, [], 3)
    except llm.LlmError as e:
        assert e.code == "no_key"
    assert tried == [3]
