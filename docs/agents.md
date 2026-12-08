# Agent harness — developer notes

Cognitix runs its autonomous agents on one small harness: `backend/cognitix/harness.py`. It is a manual tool-use
loop on the Claude Messages API with persistence, a human gate, budgets and key failover. Agents are plain Python
modules that register a factory: `backend/cognitix/agent_audit.py` (label auditor) and
`backend/cognitix/agent_ml.py` (ML engineer).

The single-shot structured-output roles (planner, labeler, engineer plan, copilot) do **not** use the harness; they
live in `backend/cognitix/agents.py` and call `llm.call_structured` (see the end of this file).

## Building blocks

### `Tool`
```python
@dataclass
class Tool:
    name: str
    description: str
    schema: dict          # JSON schema of the input; strict: additionalProperties false, every property required
    handler: Callable[[dict, RunContext], ToolResult]
```
`Tool.definition()` sends `{"name", "description", "input_schema", "strict": True}`. Because tools are strict,
optional arguments are modelled as required strings that may be empty (e.g. `object_id` in `flag_frame`).

A handler gets the validated input and a `RunContext`. It may raise: the exception becomes an `is_error` tool result
(`"<ExceptionType>: <message>"`) that the model can react to; it does not crash the run.

### `ToolResult`
```python
@dataclass
class ToolResult:
    text: str
    images: list[tuple[bytes, str]] = []   # (jpeg bytes for the model, public URL for the UI feed)
    is_error: bool = False
    finish: dict | None = None             # ends the run; becomes run.result
    gate: dict | None = None               # pauses the run until a human decides
```
- `text` is truncated to 20 000 characters for the model and to 6 000 characters in the step log.
- `images` are sent to the model as base64 JPEG image blocks inside the same `tool_result`.
- `finish`: the run status becomes `done` and the dict is stored as `result_json`.
- `gate`: the run status becomes `waiting_human`. The dict may carry `title`, `detail`, `code`, `path`; only these
  keys are exposed to the UI as `pending_approval`. The gated call's `tool_result` is withheld until
  `decide()` is called; results of other tool calls from the same turn are kept and sent together with it.

### `AgentSpec`
```python
@dataclass
class AgentSpec:
    name: str
    system: str
    tools: list[Tool]
    effort: str = "high"       # output_config.effort
    max_steps: int = 30        # model turns
    budget_usd: float = 25.0   # per-run spend cap
    max_tokens: int = 32000
    goal: str = ""
```

### `RunContext`
`RunContext(run_id, project_id, state)`. `state` is a tool-owned dict persisted after every tool batch
(`agent_runs.state_json`). The ML agent keeps `code_version`, `smoke_attempts`, `smoke_passed`, `last_log`, `plan`
there; the harness writes `last_decision` into it when a human answers a gate.

### Registering an agent
```python
@harness.register("label_auditor")
def make(project_id: str, params: dict) -> tuple[AgentSpec, str]:
    return AgentSpec(...), "first user message"
```
The factory is called on start and again on every resume (to rebuild tools and the system prompt); the first message
is only used on start. On resume it receives `state_json` as `params`.

## The loop (`_loop`)
```
start()/resume()/decide()  -> status queued -> thread -> status running
  if the last stored message is an assistant turn with unanswered tool_use blocks: run those tools first
  repeat:
    stop if cancelled                      -> cancelled
    stop if steps_count >= max_steps       -> failed ("Step limit N reached")
    stop if cost_usd   >= budget_usd       -> failed ("Run budget $X reached")
    call the model (streaming, get_final_message) with key failover
    record spend, append response.content unchanged, log thinking / text blocks
    stop_reason:
      refusal    -> failed
      pause_turn -> send the history back as is
      max_tokens -> append "continue, keep tool inputs compact" and loop
      no tool_use -> append "continue with your tools, call finish when done" and loop
    run all tool_use blocks of the turn in parallel (thread pool, 4 workers)
    append ONE user message with all tool_result blocks
    finish -> done      gate -> waiting_human
```
Request parameters on every turn: `model=config.MODEL`, `system`, strict `tools`, `tool_choice={"type": "auto"}`,
`thinking={"type": "adaptive", "display": "summarized"}`, `output_config={"effort": spec.effort}`, top-level
`cache_control={"type": "ephemeral"}` (caches the stable prefix: tools + system + earlier history).

Notes:
- The budget and step checks run **before** a model turn, so a run can end up to one turn above its cap.
- The harness checks the per-run budget and the remaining budget of the key slot; it does not check the project
  spend limit used by the structured calls.
- History is append-only and assistant content is stored as returned (thinking blocks and signatures included),
  which is what lets a run continue after a restart.

### Key failover (`_call_model`)
The run starts on the key slot of the `engineer` role (ML agent) or the `labeler` role (auditor). On
`RateLimitError`, `AuthenticationError`, `PermissionDeniedError`, a 400 that mentions credit/balance, or when the
slot's budget is exhausted, the call is retried on the next configured slot (up to 3). A switch is logged as a
`system` step and the run keeps the new slot. If no slot works, the run fails with `No usable API key`.

## Run lifecycle

| status | meaning | can move to |
|---|---|---|
| `queued` | created / resumed / decided, thread about to start | `running` |
| `running` | loop active | `done`, `failed`, `cancelled`, `waiting_human`, `interrupted` |
| `waiting_human` | a tool returned a `gate` | `queued` (via decision), `cancelled` |
| `done` | a tool returned `finish` | — |
| `failed` | exception, refusal, step limit or budget | `queued` (via resume), `cancelled` |
| `interrupted` | server restarted while `queued`/`running` (`mark_interrupted()` on startup) | `queued` (via resume), `cancelled` |
| `cancelled` | user cancelled | — |

Only one `queued`/`running` run per project and agent: `start()` returns the active run instead of starting another.

## Persistence (SQLite)
- `agent_runs`: id, project, agent, status, model, effort, steps_count, cost_usd, budget_usd, max_steps, key_slot,
  `messages_json` (full API history), `state_json`, `result_json`, `error`, `pending_json` (gate incl. withheld
  results), timestamps.
- `agent_steps`: the feed. One row per logged event with `kind` in `system | thinking | text | tool_call |
  tool_result | human | error`, a short `summary`, tool name, input, output, image URLs, `is_error`, `cost_usd`,
  tokens in/out, key slot. The cost of a model turn is attached to its first thinking/text row.
- `agent_findings` (auditor): frame, object, `kind` (`flag` | `box_fix`), reason, proposed box, `status`
  (`open` | `applied` | `dismissed`).

## HTTP API
| method | path | what it does |
|---|---|---|
| GET | `/api/projects/{pid}/agents/runs` | last 30 runs of the project |
| POST | `/api/projects/{pid}/agents/{agent}/start` | start `label_auditor` or `ml_engineer` (or return the active run) |
| GET | `/api/agents/runs/{rid}?after=N` | run + steps with `idx > N` (the UI polls this for the live feed) |
| POST | `/api/agents/runs/{rid}/cancel` | cancel (running runs stop before the next model turn) |
| POST | `/api/agents/runs/{rid}/resume` | resume an `interrupted` or `failed` run from stored history |
| POST | `/api/agents/runs/{rid}/decision` | body `{"approved": bool, "note": str<=1000}`; answers the gate |
| GET | `/api/agents/runs/{rid}/images/{name}.jpg` | frames rendered by the auditor's `view_frames` |
| GET | `/api/projects/{pid}/agents/findings` | auditor findings |
| POST | `/api/agents/findings/{fid}/resolve` | body `{"action": "apply" \| "dismiss"}`; `apply` only for `box_fix` |

Unknown run/agent → 404, invalid state (e.g. deciding a run that is not waiting) → the service's validation error.

## The two agents

### Label auditor (`label_auditor`, effort `high`, 25 steps, $25)
First message: task, spec, zone, rule, cut points and **every frame and box of the project** (with Claude's original
box when a human changed it). Tools: `view_frames` (≤6 frames, boxes drawn and numbered, zone in orange),
`flag_frame`, `propose_box_fix`, `check_events` (re-runs the zone rule on cached tracks), `finish`.
It never edits labels. A finding marks the frame disputed so it comes first in Validate; a human applies or
dismisses it there.

### ML engineer (`ml_engineer`, effort `xhigh`, 30 steps, $25, max_tokens 64000)
Tools: `inspect_dataset`, `read_interface` (script contract + the built-in trainer as reference), `write_code`,
`run_smoke_test` (≤4 attempts: 1 epoch, imgsz 320, 8 train + 4 val images, then `result.json` and the ONNX are
checked by loading them in the Cognitix runtime), `read_log`, `request_approval` (gate; only after a passed smoke
test), `start_full_training` (only after `APPROVED`; runs the script as a background job with a wall-clock budget),
`finish`.

Execution controls for agent-written code:
- AST check before saving: imports limited to an allow-list, no `eval/exec/compile/__import__`, no attributes such as
  `system`, `popen`, `remove`, `unlink`, `rmtree`, `kill`.
- Runs as `python -I train_agent.py ...` in the run folder, a separate process with a timeout (420 s smoke, budget +
  600 s full), environment with every variable containing `ANTHROPIC`, `KEY`, `TOKEN`, `SECRET`, `PASSWORD` removed.

**This is not a sandbox.** The process has the same user rights, file system and network as the server, and a
static check can be bypassed. The control that matters is the human reading and approving the code before the
full run.

## Structured-output roles (`agents.py` + `llm.call_structured`)
`client.beta.messages.parse` with a Pydantic `output_format`, explicit effort (planner and training plan `medium`,
labeler / copilot `low`), and the server-side fallback beta (`betas=["server-side-fallback-2026-07-01"]`,
`fallbacks="default"`). `stop_reason == "refusal"`, `max_tokens` and schema misses become user-readable errors.
Before a call: key-slot budget and project spend limit are checked against an estimate. Labeler results are cached
in `llm_cache` under `sha256(frame sha, model, prompt version, spec version, class list)`, so re-opening a project
costs nothing and a changed spec is re-labeled. These calls do not fail over between key slots.

## Adding an agent
1. New module with `TOOLS: list[harness.Tool]` and a `@harness.register("name")` factory.
2. Import it where the API starts so registration runs; add the name to the UI list in
   `web/src/components/Agents.tsx` (`AGENTS`) and to `web/src/i18n.ts`.
3. Anything with side effects outside the project data goes behind a `gate`.
