"""Agent harness: one manual tool-use loop shared by every Cognitix agent.

Loop: model -> tool calls -> tool results (all in one user message) -> model ... until `finish`, a human gate,
the step limit, the per-run budget, cancellation or an error. Every step is persisted, so a run survives a crash
and continues from its stored history.

API rules followed (Claude Opus 5.5): adaptive thinking (never disabled), explicit effort, tool_choice "auto"
with strict tool schemas (forced tool choice returns 400), the assistant `response.content` is appended unchanged
(thinking blocks included) and history is only ever appended to, top-level prompt caching for the stable prefix,
streaming with get_final_message(), and handling of max_tokens / refusal / pause_turn.
"""

from __future__ import annotations

import json
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable

import anthropic

from . import config, db, llm

AGENT_SCHEMA = """
CREATE TABLE IF NOT EXISTS agent_runs (
  id TEXT PRIMARY KEY,
  project_id TEXT NOT NULL,
  agent TEXT NOT NULL,
  status TEXT NOT NULL,
  goal TEXT NOT NULL,
  model TEXT NOT NULL,
  effort TEXT NOT NULL,
  steps_count INTEGER NOT NULL DEFAULT 0,
  cost_usd REAL NOT NULL DEFAULT 0,
  budget_usd REAL NOT NULL,
  max_steps INTEGER NOT NULL,
  key_slot INTEGER NOT NULL,
  messages_json TEXT NOT NULL DEFAULT '[]',
  state_json TEXT NOT NULL DEFAULT '{}',
  result_json TEXT,
  error TEXT,
  pending_json TEXT,
  created_at REAL NOT NULL,
  updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS agent_steps (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  run_id TEXT NOT NULL,
  idx INTEGER NOT NULL,
  kind TEXT NOT NULL,
  tool TEXT,
  summary TEXT NOT NULL,
  input_json TEXT,
  output TEXT,
  images_json TEXT NOT NULL DEFAULT '[]',
  is_error INTEGER NOT NULL DEFAULT 0,
  cost_usd REAL NOT NULL DEFAULT 0,
  tokens_in INTEGER NOT NULL DEFAULT 0,
  tokens_out INTEGER NOT NULL DEFAULT 0,
  key_slot INTEGER NOT NULL DEFAULT 0,
  at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_agent_steps_run ON agent_steps(run_id, idx);
CREATE INDEX IF NOT EXISTS idx_agent_runs_project ON agent_runs(project_id);
"""

MAX_OUTPUT_CHARS = 6000


def init_schema() -> None:
    with db.tx() as c:
        c.executescript(AGENT_SCHEMA)


# ---------- tools ----------

@dataclass
class ToolResult:
    """What a tool hands back to the model. `content` may hold text and image blocks."""

    text: str
    images: list[tuple[bytes, str]] = field(default_factory=list)  # (jpeg bytes, public url for the UI feed)
    is_error: bool = False
    finish: dict | None = None  # set by the finish tool: ends the run with this result
    gate: dict | None = None  # set by a tool that needs a human decision before the run continues


@dataclass
class Tool:
    name: str
    description: str
    schema: dict  # JSON schema of the input (strict: additionalProperties false, all properties required)
    handler: Callable[[dict, "RunContext"], ToolResult]

    def definition(self) -> dict:
        return {"name": self.name, "description": self.description, "input_schema": self.schema, "strict": True}


@dataclass
class AgentSpec:
    name: str
    system: str
    tools: list[Tool]
    effort: str = "high"
    max_steps: int = 30
    budget_usd: float = 25.0
    max_tokens: int = 32000
    goal: str = ""


@dataclass
class RunContext:
    run_id: str
    project_id: str
    state: dict  # tool-owned persistent state (e.g. attempts counter), saved after every step


class RunStopped(Exception):
    pass


_registry: dict[str, Callable[[str, dict], tuple[AgentSpec, str]]] = {}
_cancel: set[str] = set()
_lock = threading.Lock()
_running: set[str] = set()


def register(agent: str) -> Callable:
    """Register a factory: (project_id, params) -> (AgentSpec, first user message text)."""

    def deco(fn: Callable[[str, dict], tuple[AgentSpec, str]]) -> Callable:
        _registry[agent] = fn
        return fn

    return deco


# ---------- persistence ----------

def _run_row(rid: str):
    row = db.one("SELECT * FROM agent_runs WHERE id=?", rid)
    if not row:
        raise KeyError(rid)
    return row


def run_dict(row, with_steps_after: int | None = None) -> dict:
    out = {
        "id": row["id"], "project_id": row["project_id"], "agent": row["agent"], "status": row["status"],
        "goal": row["goal"], "model": row["model"], "effort": row["effort"], "steps_count": row["steps_count"],
        "cost_usd": round(row["cost_usd"], 4), "budget_usd": row["budget_usd"], "max_steps": row["max_steps"],
        "key_slot": row["key_slot"], "result": db.loads(row["result_json"]), "error": row["error"],
        "pending_approval": _public_pending(db.loads(row["pending_json"])), "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }
    if with_steps_after is not None:
        steps = db.all_rows("SELECT * FROM agent_steps WHERE run_id=? AND idx>? ORDER BY idx", row["id"], with_steps_after)
        out["steps"] = [
            {"idx": s["idx"], "kind": s["kind"], "tool": s["tool"], "summary": s["summary"],
             "input": db.loads(s["input_json"]), "output": s["output"], "images": db.loads(s["images_json"]),
             "is_error": bool(s["is_error"]), "cost_usd": round(s["cost_usd"], 5), "tokens_in": s["tokens_in"],
             "tokens_out": s["tokens_out"], "key_slot": s["key_slot"], "at": s["at"]}
            for s in steps
        ]
    return out


def _public_pending(p: dict | None) -> dict | None:
    if not p:
        return None
    return {k: p.get(k) for k in ("title", "detail", "code", "path") if p.get(k) is not None}


def _log(rid: str, kind: str, summary: str, *, tool: str | None = None, input: Any = None, output: str | None = None,
         images: list[str] | None = None, is_error: bool = False, cost: float = 0.0, tokens_in: int = 0,
         tokens_out: int = 0, key_slot: int = 0) -> None:
    with db.tx() as c:
        idx = c.execute("SELECT COALESCE(MAX(idx), 0) + 1 FROM agent_steps WHERE run_id=?", (rid,)).fetchone()[0]
        c.execute(
            "INSERT INTO agent_steps(run_id, idx, kind, tool, summary, input_json, output, images_json, is_error, cost_usd, "
            "tokens_in, tokens_out, key_slot, at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (rid, idx, kind, tool, summary[:500], db.dumps(input) if input is not None else None,
             (output or "")[:MAX_OUTPUT_CHARS] if output is not None else None, db.dumps(images or []), int(is_error),
             cost, tokens_in, tokens_out, key_slot, db.now()),
        )


def _update(rid: str, **fields: Any) -> None:
    sets = ", ".join(f"{k}=?" for k in fields)
    db.execute(f"UPDATE agent_runs SET {sets}, updated_at=? WHERE id=?", *fields.values(), db.now(), rid)


# ---------- public API ----------

def start(project_id: str, agent: str, params: dict | None = None) -> dict:
    if agent not in _registry:
        raise KeyError(agent)
    active = db.one("SELECT id FROM agent_runs WHERE project_id=? AND agent=? AND status IN ('queued','running')",
                    project_id, agent)
    if active:
        return run_dict(_run_row(active["id"]))
    spec, first_message = _registry[agent](project_id, params or {})
    rid = db.new_id("run")
    slot = llm.role_slots().get("engineer" if agent == "ml_engineer" else "labeler", 1)
    messages = [{"role": "user", "content": first_message}]
    db.execute(
        "INSERT INTO agent_runs(id, project_id, agent, status, goal, model, effort, budget_usd, max_steps, key_slot, "
        "messages_json, state_json, created_at, updated_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        rid, project_id, agent, "queued", (spec.goal or spec.system.split("\n")[0])[:300], config.MODEL, spec.effort, spec.budget_usd,
        spec.max_steps, slot, db.dumps(messages), db.dumps(params or {}), db.now(), db.now(),
    )
    _log(rid, "system", f"Run started: {agent}, model {config.MODEL}, effort {spec.effort}, "
                        f"budget ${spec.budget_usd:.0f}, max {spec.max_steps} steps", key_slot=slot)
    _spawn(rid)
    return run_dict(_run_row(rid))


def cancel(rid: str) -> dict:
    row = _run_row(rid)
    if row["status"] in ("queued", "running"):
        _cancel.add(rid)
    elif row["status"] in ("waiting_human", "interrupted", "failed"):
        _update(rid, status="cancelled", pending_json=None)
        _log(rid, "human", "Run cancelled by the user")
    return run_dict(_run_row(rid))


def resume(rid: str) -> dict:
    row = _run_row(rid)
    if row["status"] not in ("interrupted", "failed"):
        raise ValueError("Only an interrupted or failed run can be resumed.")
    _update(rid, status="queued", error=None)
    _log(rid, "system", "Run resumed from the stored history")
    _spawn(rid)
    return run_dict(_run_row(rid))


def decide(rid: str, approved: bool, note: str) -> dict:
    """Answer a human gate: the decision goes back to the model as the result of the tool that asked for it."""
    row = _run_row(rid)
    pending = db.loads(row["pending_json"])
    if row["status"] != "waiting_human" or not pending:
        raise ValueError("This run is not waiting for a decision.")
    messages = db.loads(row["messages_json"])
    decision = "APPROVED" if approved else "REJECTED"
    text = f"Human decision: {decision}." + (f" Note: {note.strip()[:1000]}" if note.strip() else "")
    state = db.loads(row["state_json"]) or {}
    state["last_decision"] = {"approved": approved, "note": note, "gate": pending}
    # Results of other tool calls from the same turn travel in the same user message as the human's answer.
    messages.append({"role": "user", "content": list(pending.get("other_results") or []) + [
        {"type": "tool_result", "tool_use_id": pending["tool_use_id"], "content": text}]})
    _update(rid, messages_json=db.dumps(messages), state_json=db.dumps(state), pending_json=None, status="queued")
    _log(rid, "human", f"{decision}" + (f": {note.strip()[:200]}" if note.strip() else ""))
    _spawn(rid)
    return run_dict(_run_row(rid))


def mark_interrupted() -> None:
    db.execute("UPDATE agent_runs SET status='interrupted', updated_at=? WHERE status IN ('queued','running')", db.now())


def _spawn(rid: str) -> None:
    with _lock:
        if rid in _running:
            return
        _running.add(rid)
    threading.Thread(target=_run_safely, args=(rid,), daemon=True).start()


def _run_safely(rid: str) -> None:
    try:
        _loop(rid)
    except Exception as e:  # noqa: BLE001 - surface every failure in the run log
        traceback.print_exc()
        _update(rid, status="failed", error=str(e)[:1000])
        _log(rid, "error", f"Run failed: {e}"[:500], output=traceback.format_exc()[-3000:], is_error=True)
    finally:
        with _lock:
            _running.discard(rid)
        _cancel.discard(rid)


# ---------- the loop ----------

def _content_to_params(content: list) -> list[dict]:
    """Assistant content blocks -> request params, unchanged (thinking signatures preserved)."""
    out = []
    for block in content:
        d = block.model_dump(mode="json", exclude_none=True)
        d.pop("parsed_output", None)
        if d.get("type") == "text" and not d.get("citations"):
            d.pop("citations", None)
        out.append(d)
    return out


def _call_model(spec: AgentSpec, messages: list[dict], slot: int) -> tuple[Any, int]:
    """One model turn with key failover: on rate limit / auth / exhausted credits try the next slot.

    Only slots that some role is assigned to take part, so a key the user has taken out of use (Keys and budget:
    no role points at it) is never touched.
    """
    in_use = set(llm.role_slots().values())
    slots = [s.slot for s in config.key_slots() if s.configured and s.slot in in_use]
    order = [slot] + [s for s in slots if s != slot]
    last_error: Exception | None = None
    for s in order:
        if llm.remaining_for_slot(s) <= 0:
            last_error = llm.BudgetExceeded(f"Key slot {s} budget exhausted")
            continue
        client = llm._client(s)
        try:
            with client.messages.stream(
                model=config.MODEL,
                max_tokens=spec.max_tokens,
                system=spec.system,
                tools=[t.definition() for t in spec.tools],
                tool_choice={"type": "auto"},
                thinking={"type": "adaptive", "display": "summarized"},
                output_config={"effort": spec.effort},
                cache_control={"type": "ephemeral"},
                messages=messages,
            ) as stream:
                return stream.get_final_message(), s
        except (anthropic.RateLimitError, anthropic.AuthenticationError, anthropic.PermissionDeniedError) as e:
            last_error = e
            continue
        except anthropic.BadRequestError as e:
            msg = str(getattr(e, "message", e)).lower()
            if "credit" in msg or "balance" in msg:
                last_error = e
                continue
            raise
    raise llm.LlmError(f"No usable API key: {last_error}", code="no_key")


def _loop(rid: str) -> None:
    row = _run_row(rid)
    spec, _ = _registry[row["agent"]](row["project_id"], db.loads(row["state_json"]) or {})
    tools = {t.name: t for t in spec.tools}
    messages: list[dict] = db.loads(row["messages_json"])
    state: dict = db.loads(row["state_json"]) or {}
    ctx = RunContext(run_id=rid, project_id=row["project_id"], state=state)
    slot = row["key_slot"]
    _update(rid, status="running")

    # A crash right after the model asked for tools leaves an assistant turn without results: run them now.
    if messages and messages[-1]["role"] == "assistant":
        uses = [b for b in messages[-1]["content"] if isinstance(b, dict) and b.get("type") == "tool_use"]
        if uses:
            if _execute_tools(rid, uses, tools, ctx, messages):
                return

    while True:
        row = _run_row(rid)
        if rid in _cancel:
            _update(rid, status="cancelled")
            _log(rid, "human", "Run cancelled by the user")
            return
        if row["steps_count"] >= row["max_steps"]:
            _update(rid, status="failed", error=f"Step limit {row['max_steps']} reached")
            _log(rid, "error", f"Stopped: step limit {row['max_steps']} reached", is_error=True)
            return
        if row["cost_usd"] >= row["budget_usd"]:
            _update(rid, status="failed", error=f"Run budget ${row['budget_usd']:.2f} reached")
            _log(rid, "error", f"Stopped: run budget ${row['budget_usd']:.2f} reached", is_error=True)
            return

        try:  # project spend limit and key budget, checked before every paid model turn
            llm.check_budget("engineer" if row["agent"] == "ml_engineer" else "labeler", row["project_id"], 0.05)
        except llm.BudgetExceeded as e:
            _update(rid, status="failed", error=str(e))
            _log(rid, "error", f"Stopped: {e}", is_error=True)
            return
        started = time.perf_counter()
        response, used_slot = _call_model(spec, messages, slot)
        took = time.perf_counter() - started
        if used_slot != slot:
            _log(rid, "system", f"Switched API key slot {slot} -> {used_slot} (limit or exhausted credits)",
                 key_slot=used_slot)
            slot = used_slot
        cost = llm._record_usage(row["project_id"], "engineer" if row["agent"] == "ml_engineer" else "labeler",
                                 slot, getattr(response, "model", config.MODEL) or config.MODEL, response.usage)
        u = response.usage
        tin = int(u.input_tokens or 0) + int(getattr(u, "cache_read_input_tokens", 0) or 0) + int(
            getattr(u, "cache_creation_input_tokens", 0) or 0)
        tout = int(u.output_tokens or 0)
        messages.append({"role": "assistant", "content": _content_to_params(response.content)})
        _update(rid, messages_json=db.dumps(messages), steps_count=row["steps_count"] + 1,
                cost_usd=row["cost_usd"] + cost, key_slot=slot)

        first = True
        for block in response.content:
            c = cost if first else 0.0
            if block.type == "thinking" and getattr(block, "thinking", ""):
                _log(rid, "thinking", block.thinking.strip().split("\n")[0][:300], output=block.thinking,
                     cost=c, tokens_in=tin if first else 0, tokens_out=tout if first else 0, key_slot=slot)
                first = False
            elif block.type == "text" and block.text.strip():
                _log(rid, "text", block.text.strip()[:300], output=block.text, cost=c,
                     tokens_in=tin if first else 0, tokens_out=tout if first else 0, key_slot=slot)
                first = False
        if first:
            _log(rid, "system", f"Model turn {took:.1f}s", cost=cost, tokens_in=tin, tokens_out=tout, key_slot=slot)

        reason = response.stop_reason
        if reason == "refusal":
            _update(rid, status="failed", error="The model declined this request")
            _log(rid, "error", "Model refused the request", is_error=True)
            return
        if reason == "pause_turn":
            continue  # server paused a long turn: send the history back as is
        if reason == "max_tokens":
            messages.append({"role": "user", "content": "Your last answer was cut off by the token limit. "
                                                        "Continue, and keep tool inputs compact."})
            _update(rid, messages_json=db.dumps(messages))
            _log(rid, "system", "Output hit max_tokens: asked the model to continue")
            continue
        uses = [b for b in messages[-1]["content"] if b.get("type") == "tool_use"]
        if not uses:
            messages.append({"role": "user", "content": "Continue the task with your tools. "
                                                        "When you are done, call `finish`."})
            _update(rid, messages_json=db.dumps(messages))
            continue
        if _execute_tools(rid, uses, tools, ctx, messages):
            return


def _execute_tools(rid: str, uses: list[dict], tools: dict[str, Tool], ctx: RunContext, messages: list[dict]) -> bool:
    """Run all tool calls of one turn in parallel; all results go back in ONE user message.
    Returns True when the run has stopped (finished or waiting for a human)."""

    def run_one(use: dict) -> ToolResult:
        tool = tools.get(use["name"])
        if tool is None:
            return ToolResult(text=f"Unknown tool {use['name']}", is_error=True)
        try:
            return tool.handler(use.get("input") or {}, ctx)
        except Exception as e:  # noqa: BLE001 - a tool failure is information for the model, not a crash
            return ToolResult(text=f"{type(e).__name__}: {e}", is_error=True)

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(run_one, uses))

    blocks, finished, gate = [], None, None
    for use, res in zip(uses, results):
        content: list[dict] = [{"type": "text", "text": res.text[:20000] or "(empty)"}]
        for jpeg, _url in res.images:
            content.append(llm.image_block(jpeg))
        if res.gate is not None:
            gate = {**res.gate, "tool_use_id": use["id"]}
            _log(rid, "tool_call", f"{use['name']}: waiting for a human decision", tool=use["name"],
                 input=use.get("input"), output=res.text)
            continue  # its tool_result is added when the human decides
        blocks.append({"type": "tool_result", "tool_use_id": use["id"], "content": content, "is_error": res.is_error})
        _log(rid, "tool_call", _summarize_call(use), tool=use["name"], input=use.get("input"))
        _log(rid, "tool_result", (("ERROR: " if res.is_error else "") + res.text.strip().split("\n")[0])[:300],
             tool=use["name"], output=res.text, images=[u for _, u in res.images], is_error=res.is_error)
        if res.finish is not None:
            finished = res.finish

    run = _run_row(rid)
    if gate is not None:
        # Keep the other results; the gated call's result is appended by decide().
        gate["other_results"] = blocks
        _update(rid, messages_json=db.dumps(messages), state_json=db.dumps(ctx.state), status="waiting_human",
                pending_json=db.dumps(gate))
        return True
    messages.append({"role": "user", "content": blocks})
    _update(rid, messages_json=db.dumps(messages), state_json=db.dumps(ctx.state))
    if finished is not None:
        _update(rid, status="done", result_json=db.dumps(finished))
        _log(rid, "system", f"Finished. Total ${run['cost_usd']:.3f} in {run['steps_count']} model turns")
        return True
    return False


def _summarize_call(use: dict) -> str:
    args = use.get("input") or {}
    short = ", ".join(f"{k}={json.dumps(v, ensure_ascii=False)[:60]}" for k, v in args.items() if k != "code")
    return f"{use['name']}({short})"[:300]
